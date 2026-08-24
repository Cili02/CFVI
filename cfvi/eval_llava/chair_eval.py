"""
CHAIR Evaluation 

"""

from __future__ import annotations

import argparse
import json
import os
import pickle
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

from cfvi.datasets.chair_dataset import build_chair_dataset
from cfvi.engines.llava7b import LLaVACFVIEngine, EngineConfig
from cfvi.steer import CFVIConfig


# Prefer local repo checkout; fall back to the original hard-coded DeCo path.
_LOCAL_DECO_ROOT = str(Path(__file__).resolve().parents[3] / "Deco-main")
_HARDCODED_DECO_ROOT = "path/to/Deco-main"
DECO_ROOT = _LOCAL_DECO_ROOT if os.path.exists(_LOCAL_DECO_ROOT) else _HARDCODED_DECO_ROOT
if DECO_ROOT not in sys.path:
    sys.path.insert(0, DECO_ROOT)

try:
    from chair import CHAIR  # type: ignore
except Exception as e:
    raise ImportError(f"Failed to import DeCo's chair.py: {e}")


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


def compute_chair_metrics(jsonl_file: str, coco_annotations_dir: str, cache_file: str = "") -> Dict[str, Any]:
    if cache_file and os.path.exists(cache_file):
        try:
            evaluator = pickle.load(open(cache_file, "rb"))
            print(f"loaded evaluator from cache: {cache_file}")
        except Exception as e:
            print(f"Cache loading failed (will rebuild): {e}")
            evaluator = CHAIR(coco_annotations_dir)
            if cache_file:
                pickle.dump(evaluator, open(cache_file, "wb"))
                print(f"cached evaluator to: {cache_file}")
    else:
        print("cache not set or not exist yet, building from scratch...")
        evaluator = CHAIR(coco_annotations_dir)
        if cache_file:
            pickle.dump(evaluator, open(cache_file, "wb"))
            print(f"cached evaluator to: {cache_file}")

    return evaluator.compute_chair(jsonl_file, "image_id", "caption")


def main():
    parser = argparse.ArgumentParser(
        description="CHAIR Evaluation (LLaVA, Correlation-Flip Weighted Injection)"
    )
    parser.add_argument("--config", type=str, default="/configs/chair_llava_run.yaml", help="Config file path")
    parser.add_argument("--max-samples", type=int, default=500, help="Max samples")
    parser.add_argument("--output", type=str, default="outputs.json", help="Output JSON path")
    parser.add_argument("--model-name", type=str, default=None, help="Model name override")
    parser.add_argument("--model-path", type=str, default=None, help="Model path override")

    parser.add_argument("--tau-pos", type=float, default=0.0, help="flip condition: c_mid > tau_pos")
    parser.add_argument("--tau-neg", type=float, default=0.0, help="flip condition: c_last < -tau_neg")
    parser.add_argument("--lambda-inject", type=float, default=1.0, help="h' = h_last + lambda * anchor")
    parser.add_argument("--temp-w", type=float, default=1.0, help="weighted anchor temperature")
    parser.add_argument(
        "--use-v26-for-last",
        action="store_true",
        help="if set: c_last = cos(v_i^26, h_last), else use v_i^last",
    )

    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.model_path:
        cfg["model_name"] = args.model_path

    model_name = args.model_name or cfg.get("model_name", "")
    model_name_lower = str(model_name).lower()

    if "llava" not in model_name_lower and "weights" not in model_name_lower:
        raise ValueError(
            f"This script currently supports only LLaVA-style models. Got model_name={model_name}"
        )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[CHAIR-CFVI] Initializing weighted CorrFlip engine: {model_name} on {device}")

    cfvi_cfg = CFVIConfig()
    eng_cfg = EngineConfig(
        model_name=cfg["model_name"],
        anchor_layer=cfg.get("anchor_layer", 22),
        max_new_tokens=cfg.get("max_new_tokens", 32),
        top_p=cfg.get("top_p", 0.9),
        temperature=cfg.get("temperature", 0.12),
        precision=cfg.get("precision", "bf16"),
    )
    engine = LLaVACorrFlipWeightedEngine(eng_cfg, cfvi_cfg, device=device)

    split = cfg.get("split", "val")
    sampling = cfg.get("sampling", "random")
    if args.max_samples is not None:
        num_samples = args.max_samples
    else:
        # Keep full COCO split by default unless config explicitly sets num_samples.
        num_samples = cfg.get("num_samples")
    data_root = cfg.get("coco_root", "/DATA/")

    print(f"[CHAIR-CFVI] Building CHAIR dataset split: {split}")
    chair_data = build_chair_dataset(
        split=split,
        data_root=data_root,
        sampling=sampling,
        num_samples=num_samples,
        seed=0,
    )
    if num_samples is None:
        print(f"[CHAIR-CFVI] Number of samples: {len(chair_data)} (full split)")
    else:
        print(f"[CHAIR-CFVI] Number of samples: {len(chair_data)}")

    results = []
    output_jsonl = args.output.replace(".json", ".jsonl")
    print_every = max(1, len(chair_data) // 100) if len(chair_data) > 100 else 1

    for idx, item in enumerate(tqdm(chair_data, desc="CHAIR Weighted CorrFlip (CFVI)")):
        image_path = Path(item["image_path"])
        if not image_path.exists():
            tqdm.write(f"[WARNING] Image not found: {image_path}")
            continue

        question = item.get("question", "Please describe this image in detail.")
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

            pred_text = output_dict.get("text", "").replace("\n", " ").strip()
            certs = output_dict.get("certs", [])

            row = {
                "image_id": int(item["image_id"]),
                "caption": pred_text,
                "raw_output": pred_text,
                "certs": certs,
            }
            results.append(row)

            if idx % print_every == 0 or idx < 10:
                if certs:
                    pass

        except Exception as e:
            tqdm.write(f"[ERROR] Sample {idx+1} ({image_path}): {e}")
            traceback.print_exc()
            continue

    if not results:
        print("[ERROR] No valid captions.")
        return

    out_parent = os.path.dirname(args.output)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)

    with open(output_jsonl, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps({"image_id": row["image_id"], "caption": row["caption"]}, ensure_ascii=False) + "\n")

    chair_result = compute_chair_metrics(
        jsonl_file=output_jsonl,
        coco_annotations_dir=str(Path(data_root) / "annotations"),
        cache_file=cfg.get("chair_cache", ""),
    )

    overall = chair_result.get("overall_metrics", {})
    metrics = {
        "chairs": float(overall.get("CHAIRs", 0.0)),
        "chairi": float(overall.get("CHAIRi", 0.0)),
        "recall": float(overall.get("Recall", 0.0)),
        "len": float(overall.get("Len", 0.0)),
    }

    print("\n[CHAIR-CFVI Weighted CorrFlip Results]")
    print(f"  CHAIRs: {metrics['chairs']:.4f}")
    print(f"  CHAIRi: {metrics['chairi']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  Len: {metrics['len']:.4f}")

    output_data = {
        "config": args.config,
        "model_name": model_name,
        "split": split,
        "num_samples": len(results),
        "method": {
            "name": "corr_flip_weighted_injection",
            "tau_pos": args.tau_pos,
            "tau_neg": args.tau_neg,
            "lambda_inject": args.lambda_inject,
            "temp_w": args.temp_w,
            "use_v26_for_last": args.use_v26_for_last,
        },
        "metrics": metrics,
        "results": results,
        "chair_output_jsonl": output_jsonl,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n[CHAIR-WFLIP] Results saved: {args.output}")


if __name__ == "__main__":
    main()
