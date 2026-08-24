"""
POPE Evaluation 

"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

# Force single-GPU visibility automatically (pick first visible GPU if multiple).
_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
if _visible:
    if "," in _visible:
        os.environ["CUDA_VISIBLE_DEVICES"] = _visible.split(",")[0].strip()
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import yaml
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cfvi.engines.llava7b import LLaVACFVIEngine, EngineConfig
from cfvi.steer import CFVIConfig


def load_pope_data(pope_root: str, split: str = "adversarial"):
    """
    Compatible with both:
    - JSON array format: [ {...}, {...} ]
    - JSONL format: one JSON object per line
    """
    pope_file = Path(pope_root) / f"coco_pope_{split}.json"
    if not pope_file.exists():
        raise FileNotFoundError(f"POPE file not found: {pope_file}")

    raw = pope_file.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return [parsed]
    except json.JSONDecodeError:
        pass

    data = []
    with open(pope_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.endswith(","):
                line = line[:-1]
            line = line.strip()
            if line in {"[", "]"}:
                continue
            data.append(json.loads(line))
    return data


def evaluate_pope(predictions, labels):
    assert len(predictions) == len(labels)

    tp = sum(1 for p, l in zip(predictions, labels) if p == "yes" and l == "yes")
    fp = sum(1 for p, l in zip(predictions, labels) if p == "yes" and l == "no")
    tn = sum(1 for p, l in zip(predictions, labels) if p == "no" and l == "no")
    fn = sum(1 for p, l in zip(predictions, labels) if p == "no" and l == "yes")

    accuracy = (tp + tn) / (tp + fp + tn + fn + 1e-12)
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def extract_yes_no(text: str) -> str:
    if not text:
        return "no"
    text = text.lower().strip()
    prefix = text[:30]
    if "yes" in prefix:
        return "yes"
    if "no" in prefix:
        return "no"
    return "no"


class LLaVACorrFlipWeightedEngine(LLaVACFVIEngine):
    """Reuse LLaVA loading/input pipeline, replace CFVI with weighted flip-token injection."""

    @torch.no_grad()
    def generate_flip_weighted(
        self,
        prompt: str,
        image: str | Image.Image,
        *,
        tau_pos: float,
        tau_neg: float,
        lambda_inject: float,
        temp_w: float,
        use_v26_for_last: bool = False,
        max_new_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        batch = self._build_inputs(prompt, image)
        max_steps = max_new_tokens or self.eng_cfg.max_new_tokens

        input_ids = batch["input_ids"]
        images = batch.get("images")

        past_key_values = None
        generated_ids: List[int] = []
        certs: List[Dict[str, float]] = []

        first_pass = True
        cached_vis_mid = None
        cached_vis_last = None
        num_image_tokens = 576

        for _ in range(max_steps):
            outputs = self.model(
                input_ids=input_ids,
                images=images if first_pass else None,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )

            past_key_values = outputs.past_key_values
            hidden_states = outputs.hidden_states

            num_layers = len(hidden_states) - 1
            mid_layer = self.eng_cfg.anchor_layer
            if mid_layer == -1:
                mid_layer = num_layers

            mid_hidden = hidden_states[mid_layer]
            last_hidden = hidden_states[-1]

            if first_pass:
                seq_len = mid_hidden.shape[1]
                vision_end_idx = min(1 + num_image_tokens, seq_len - 1)
                cached_vis_mid = mid_hidden[0, 1:vision_end_idx, :].clone()
                cached_vis_last = last_hidden[0, 1:vision_end_idx, :].clone()
                first_pass = False

            h_mid = mid_hidden[0, -1, :]
            h_last = last_hidden[0, -1, :]

            target_device = h_last.device
            vis_mid_corr = cached_vis_mid.to(target_device)
            vis_last_corr = cached_vis_last.to(target_device)
            h_mid_corr = h_mid.to(target_device)
            h_last_corr = h_last.to(target_device)

            c_mid = torch.nn.functional.cosine_similarity(
                vis_mid_corr, h_mid_corr.unsqueeze(0), dim=-1, eps=1e-6
            )
            vis_for_last = vis_mid_corr if use_v26_for_last else vis_last_corr
            c_last = torch.nn.functional.cosine_similarity(
                vis_for_last, h_last_corr.unsqueeze(0), dim=-1, eps=1e-6
            )

            flip_mask = (c_mid > tau_pos) & (c_last < -tau_neg)
            flip_count = int(flip_mask.sum().item())

            h_edited = h_last_corr
            if flip_count > 0:
                v_flip = vis_mid_corr[flip_mask]  # use v_i^26 for anchor
                c_mid_flip = c_mid[flip_mask]
                c_last_flip = c_last[flip_mask]

                # Weighted score: s_i = relu(c_mid_i) * relu(-c_last_i)
                score = torch.relu(c_mid_flip) * torch.relu(-c_last_flip)
                temp = max(float(temp_w), 1e-6)
                w = torch.softmax(score / temp, dim=0)

                v_flip_norm = v_flip / (torch.linalg.norm(v_flip, dim=-1, keepdim=True) + 1e-6)
                anchor = (w.unsqueeze(-1) * v_flip_norm).sum(dim=0)
                h_edited = h_last_corr + float(lambda_inject) * anchor

            lm_head_device = next(self.model.lm_head.parameters()).device
            logits = self.model.lm_head(h_edited.to(lm_head_device).unsqueeze(0))

            if self.eng_cfg.temperature <= 1e-6:
                next_token_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = torch.softmax(logits / self.eng_cfg.temperature, dim=-1)
                if self.eng_cfg.top_p < 1.0:
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    sorted_indices_to_remove = cumulative_probs > self.eng_cfg.top_p
                    sorted_indices_to_remove[..., 0] = False
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        -1, sorted_indices, sorted_indices_to_remove
                    )
                    probs[indices_to_remove] = 0.0
                    probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-8)
                next_token_id = torch.multinomial(probs, num_samples=1)

            generated_ids.append(next_token_id.item())
            certs.append(
                {
                    "flip_count": float(flip_count),
                    "flip_ratio": float(flip_count / max(1, c_mid.shape[0])),
                    "c_mid_mean": float(c_mid.mean().detach().cpu()),
                    "c_last_mean": float(c_last.mean().detach().cpu()),
                }
            )

            input_ids = next_token_id
            if next_token_id.item() == self.tokenizer.eos_token_id:
                break

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return {"text": generated_text, "certs": certs, "tokens": generated_ids}


def main():
    parser = argparse.ArgumentParser(
        description="POPE Evaluation (LLaVA, Correlation-Flip Weighted Injection)"
    )
    parser.add_argument("--config", type=str, default='path/to/configs/pope_minigpt4_run.yaml', help="Config file path")
    parser.add_argument(
        "--split",
        type=str,
        default="random",
        choices=["random", "popular", "adversarial"],
        help="POPE dataset split",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples")
    parser.add_argument("--output", type=str, default = 'outputs.json', help="Output JSON path")
    parser.add_argument("--model-name", type=str, default=None, help="Model name override")
    parser.add_argument("--model-path", type=str, default=None, help="Model path override")

    parser.add_argument("--tau-pos", type=float, default=0.0, help="flip condition: c_mid > tau_pos")
    parser.add_argument("--tau-neg", type=float, default=0.0, help="flip condition: c_last < -tau_neg")
    parser.add_argument("--lambda-inject", type=float, default=1.0, help="h' = h_last + lambda * anchor")
    parser.add_argument("--temp-w", type=float, default=1.0, help="weighted anchor temperature")
    parser.add_argument(
        "--anchor-layer",
        type=int,
        default=None,
        help="Anchor/mid layer override for layer ablation. Defaults to config anchor_layer.",
    )
    parser.add_argument(
        "--use-v26-for-last",
        action="store_true",
        help="if set: c_last = cos(v_i^26, h_last), else use v_i^last",
    )

    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.model_path:
        cfg["model_path"] = args.model_path

    model_name = args.model_name or cfg.get("model_name", "")
    model_name_lower = str(model_name).lower()

    if "llava" not in model_name_lower and "weights" not in model_name_lower:
        raise ValueError(
            f"This script currently supports only LLaVA-style models. Got model_name={model_name}"
        )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[POPE-CFVI] Initializing weighted CorrFlip engine: {model_name} on {device}")

    cfvi_cfg = CFVIConfig()
    anchor_layer = args.anchor_layer if args.anchor_layer is not None else cfg.get("anchor_layer", 26)
    eng_cfg = EngineConfig(
        model_name=cfg["model_name"],
        anchor_layer=anchor_layer,
        max_new_tokens=cfg.get("max_new_tokens", 128),
        top_p=cfg.get("top_p", 0.9),
        temperature=cfg.get("temperature", 0.12),
        precision=cfg.get("precision", "bf16"),
    )
    engine = LLaVACorrFlipWeightedEngine(eng_cfg, cfvi_cfg, device=device)

    print(f"[POPE-CFVI] Loading dataset split: {args.split}")
    pope_data = load_pope_data(cfg["pope_root"], args.split)
    if args.max_samples:
        pope_data = pope_data[: args.max_samples]
    print(f"[POPE-CFVI] Number of samples: {len(pope_data)}")

    results = []
    predictions = []
    labels = []

    coco_img_dir = Path(cfg["coco_images"])
    print_every = max(1, len(pope_data) // 100) if len(pope_data) > 100 else 1

    for idx, item in enumerate(tqdm(pope_data, desc="POPE Weighted CorrFlip [CFVI]")):
        if "/" in item["image"] and Path(item["image"]).exists():
            image_path = Path(item["image"])
        else:
            image_path = coco_img_dir / item["image"]

        if not image_path.exists():
            tqdm.write(f"[WARNING] Image not found: {image_path}")
            continue

        question = item["text"]
        label = item["label"]
        prompt = f"USER: <image>\n{question}\nASSISTANT:"

        try:
            image = Image.open(image_path).convert("RGB")
            output_dict = engine.generate_flip_weighted(
                prompt,
                image,
                tau_pos=args.tau_pos,
                tau_neg=args.tau_neg,
                lambda_inject=args.lambda_inject,
                temp_w=args.temp_w,
                use_v26_for_last=args.use_v26_for_last,
                max_new_tokens=cfg.get("max_new_tokens", 128),
            )

            pred_text = output_dict.get("text", "")
            pred_label = extract_yes_no(pred_text)
            certs = output_dict.get("certs", [])

            results.append(
                {
                    "image": item["image"],
                    "question": question,
                    "label": label,
                    "prediction": pred_label,
                    "raw_output": pred_text,
                    "certs": certs,
                }
            )
            predictions.append(pred_label)
            labels.append(label)

            if idx % print_every == 0 or idx < 10:
                if certs:
                    pass

            if len(predictions) > 0 and len(predictions) % 100 == 0:
                interm = evaluate_pope(predictions, labels)
                tqdm.write(
                    f"[intermediate {len(predictions)}] "
                    f"acc={interm['accuracy']:.4f}, f1={interm['f1']:.4f}, "
                    f"prec={interm['precision']:.4f}, rec={interm['recall']:.4f}"
                )

        except Exception as e:
            tqdm.write(f"[ERROR] Sample {idx+1} ({image_path}): {e}")
            traceback.print_exc()
            continue

    if not predictions:
        print("[ERROR] No valid predictions.")
        return

    metrics = evaluate_pope(predictions, labels)
    print("\n[POPE-CFVI Weighted CorrFlip Results]")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    print(f"  TP/FP/TN/FN: {metrics['tp']}/{metrics['fp']}/{metrics['tn']}/{metrics['fn']}")

    output_data = {
        "config": args.config,
        "model_name": model_name,
        "split": args.split,
        "num_samples": len(results),
        "method": {
            "name": "corr_flip_weighted_injection",
            "anchor_layer": anchor_layer,
            "tau_pos": args.tau_pos,
            "tau_neg": args.tau_neg,
            "lambda_inject": args.lambda_inject,
            "temp_w": args.temp_w,
            "use_v26_for_last": args.use_v26_for_last,
        },
        "metrics": metrics,
        "results": results,
    }

    out_parent = os.path.dirname(args.output)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n[POPE-WFLIP] Results saved: {args.output}")


if __name__ == "__main__":
    main()
