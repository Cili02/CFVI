"""
MMVet Evaluation

"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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


def load_mmvet_data(mmvet_root: str):
    mmvet_file = Path(mmvet_root) / "mm-vet.json"
    if not mmvet_file.exists():
        raise FileNotFoundError(f"MMVet file not found: {mmvet_file}")

    with open(mmvet_file, "r", encoding="utf-8") as f:
        parsed = json.load(f)

    if isinstance(parsed, dict):
        items = []
        for qid, item in parsed.items():
            if not isinstance(item, dict):
                continue
            item = dict(item)
            item["id"] = qid
            items.append(item)
        return items

    if isinstance(parsed, list):
        return parsed

    raise ValueError(f"Unsupported MMVet format in {mmvet_file}")


def normalize_mmvet_answer(text: str) -> str:
    text = text.strip().lower()
    text = text.replace("\n", " ")
    text = text.replace("\t", " ")
    return " ".join(text.split())


def mmvet_score_single(pred: str, gt: str) -> float:
    pred_n = normalize_mmvet_answer(pred)
    gt_n = normalize_mmvet_answer(gt)
    if not pred_n or not gt_n:
        return 0.0

    or_parts = [normalize_mmvet_answer(p) for p in gt_n.split("<or>") if p.strip()]
    if len(or_parts) > 1:
        return 1.0 if any(part and part in pred_n for part in or_parts) else 0.0

    and_parts = [normalize_mmvet_answer(p) for p in gt_n.split("<and>") if p.strip()]
    if len(and_parts) > 1:
        return 1.0 if all(part and part in pred_n for part in and_parts) else 0.0

    return 1.0 if gt_n in pred_n or pred_n in gt_n else 0.0


def compute_mmvet_metrics(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not results:
        return {"total_score": 0.0, "avg_score": 0.0, "count": 0}

    total = 0.0
    by_capability: Dict[str, List[float]] = {}

    for item in results:
        score = mmvet_score_single(str(item.get("raw_output", "")), str(item.get("answer", "")))
        item["score"] = score
        total += score

        caps = item.get("capability", [])
        if isinstance(caps, str):
            caps = [caps]
        for cap in caps:
            by_capability.setdefault(str(cap), []).append(score)

    metrics = {"total_score": total, "avg_score": total / len(results), "count": len(results)}
    for cap, scores in by_capability.items():
        metrics[f"capability/{cap}"] = sum(scores) / len(scores)
    return metrics


def write_official_mmvet_result(results: Sequence[Dict[str, Any]], path: str) -> None:
    payload = {str(item["id"]): str(item.get("raw_output", "")) for item in results}
    out_parent = os.path.dirname(path)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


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
                v_flip = vis_mid_corr[flip_mask]
                c_mid_flip = c_mid[flip_mask]
                c_last_flip = c_last[flip_mask]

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
        description="MMVet Evaluation (LLaVA, Correlation-Flip Weighted Injection)"
    )
    parser.add_argument("--config", type=str, default='path/to/configs/amber_llava_run.yaml', help="Config file path")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples")
    parser.add_argument("--output", type=str, default='outputs.json', help="Output JSON path")
    parser.add_argument("--model-name", type=str, default='llava', help="Model name override")
    parser.add_argument("--model-path", type=str, default='path/to/weights/llava_7B', help="Model path override")
    parser.add_argument("--dataset-root", type=str, default='path/to/data/mm-vet', help="MMVet root directory")
    parser.add_argument("--official-result-file", type=str, default='outputs/mmvet/flip_weighted/mmvet_lam1p0_tw1p0_official.json', help="MMVet official evaluator input JSON path")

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
        cfg["model_path"] = args.model_path

    model_name = args.model_name or cfg.get("model_name", "")
    model_name_lower = str(model_name).lower()

    if "llava" not in model_name_lower and "weights" not in model_name_lower:
        raise ValueError(
            f"This script currently supports only LLaVA-style models. Got model_name={model_name}"
        )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[MMVET-CFVI] Initializing weighted CorrFlip engine: {model_name} on {device}")

    cfvi_cfg = CFVIConfig()
    eng_cfg = EngineConfig(
        model_name=cfg["model_name"],
        anchor_layer=cfg.get("anchor_layer", 26),
        max_new_tokens=cfg.get("max_new_tokens", 128),
        top_p=cfg.get("top_p", 0.9),
        temperature=cfg.get("temperature", 0.12),
        precision=cfg.get("precision", "bf16"),
    )
    engine = LLaVACorrFlipWeightedEngine(eng_cfg, cfvi_cfg, device=device)

    print(f"[MMVET-CFVI] Loading dataset from: {args.dataset_root}")
    mmvet_data = load_mmvet_data(args.dataset_root)
    if args.max_samples:
        mmvet_data = mmvet_data[: args.max_samples]
    print(f"[MMVET-CFVI] Number of samples: {len(mmvet_data)}")

    results = []
    image_root = Path(args.dataset_root)
    image_dir = image_root / "images" if (image_root / "images").exists() else image_root
    print_every = max(1, len(mmvet_data) // 100) if len(mmvet_data) > 100 else 1

    for idx, item in enumerate(tqdm(mmvet_data, desc="MMVet Weighted CorrFlip [CFVI]")):
        image_name = item.get("imagename") or item.get("image")
        question = item.get("question") or item.get("text") or ""
        answer = item.get("answer", "")
        sample_id = item.get("id", idx)

        if not image_name:
            tqdm.write(f"[WARNING] Missing image name for sample: {sample_id}")
            continue

        image_path = image_dir / image_name
        if not image_path.exists():
            tqdm.write(f"[WARNING] Image not found: {image_path}")
            continue

        prompt = f"USER: <image>\n{question}\nASSISTANT:"

        try:
            image = Image.open(image_path)
            if image.mode in ("P", "PA") and "transparency" in image.info:
                image = image.convert("RGBA")
            image = image.convert("RGB")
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
            certs = output_dict.get("certs", [])

            results.append(
                {
                    "id": sample_id,
                    "image": image_name,
                    "question": question,
                    "answer": answer,
                    "raw_output": pred_text,
                    "certs": certs,
                }
            )

            if idx % print_every == 0 or idx < 10:
                if certs:
                    pass

        except Exception as e:
            tqdm.write(f"[ERROR] Sample {idx+1} ({image_path}): {e}")
            traceback.print_exc()
            continue

    if not results:
        print("[ERROR] No valid predictions.")
        return

    metrics = compute_mmvet_metrics(results)
    output_data = {
        "config": args.config,
        "model_name": model_name,
        "dataset_root": args.dataset_root,
        "question_file": None,
        "image_folder": str(Path(args.dataset_root) / "images" if (Path(args.dataset_root) / "images").exists() else Path(args.dataset_root)),
        "num_samples": len(results),
        "metrics": metrics,
        "method": {
            "name": "corr_flip_weighted_injection",
            "tau_pos": args.tau_pos,
            "tau_neg": args.tau_neg,
            "lambda_inject": args.lambda_inject,
            "temp_w": args.temp_w,
            "use_v26_for_last": args.use_v26_for_last,
        },
        "results": results,
    }

    out_parent = os.path.dirname(args.output)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    if args.official_result_file:
        write_official_mmvet_result(results, args.official_result_file)
        print(f"[MMVET-CFVI] Official eval input saved: {args.official_result_file}")

    print(f"\n[MMVET-CFVI] Results saved: {args.output}")
    print(f"[MMVET-WFLIP] Total score: {metrics['total_score']:.4f}")


if __name__ == "__main__":
    main()
