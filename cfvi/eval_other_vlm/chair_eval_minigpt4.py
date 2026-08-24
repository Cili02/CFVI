"""
CHAIR Evaluation for non-LLaVA VLMs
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

import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cfvi.datasets.chair_dataset import build_chair_dataset
from cfvi.steer import CFVIConfig


_LOCAL_DECO_ROOT = str(Path(__file__).resolve().parents[3] / "Deco-main")
_HARDCODED_DECO_ROOT = "/Deco-main"
DECO_ROOT = _LOCAL_DECO_ROOT if os.path.exists(_LOCAL_DECO_ROOT) else _HARDCODED_DECO_ROOT
if DECO_ROOT not in sys.path:
    sys.path.append(DECO_ROOT)

try:
    from chair import CHAIR  # type: ignore
except Exception as e:
    raise ImportError(f"Failed to import DeCo's chair.py: {e}")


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


def build_engine(model_type: str, cfg: Dict[str, Any], cfvi_cfg: CFVIConfig, device: str):
    model_type = model_type.lower().strip()

    if model_type != "minigpt4":
        raise ValueError("Unsupported --model-type. Use 'minigpt4'.")

    if not cfg.get("minigpt4_cfg_path"):
        raise ValueError("MiniGPT-4 requires minigpt4_cfg_path in config")
    from cfvi.engines.minigpt4 import MiniGPT4EngineConfig, MiniGPT4CFVIEngine

    class MiniGPT4CorrFlipWeightedEngine(MiniGPT4CFVIEngine):
        @torch.no_grad()
        def generate_flip_weighted(
            self,
            prompt: str,
            image_path: str,
            *,
            tau_pos: float,
            tau_neg: float,
            lambda_inject: float,
            temp_w: float,
            use_v26_for_last: bool = False,
            max_new_tokens: Optional[int] = None,
        ) -> Dict[str, Any]:
            conv = self.conv_template.copy()
            img_list = []
            _ = self.chat.upload_img(image_path, conv, img_list)
            self.chat.encode_img(img_list)
            self.chat.ask(prompt, conv)

            gen_kwargs = self.chat.answer_prepare(
                conv,
                img_list,
                max_new_tokens=max_new_tokens or self.eng_cfg.max_new_tokens,
                top_p=self.eng_cfg.top_p,
                temperature=self.eng_cfg.temperature,
            )
            inputs_embeds: torch.Tensor = gen_kwargs.pop("inputs_embeds")

            if len(img_list) > 0 and isinstance(img_list[0], torch.Tensor):
                n_vis = int(img_list[0].shape[1])
            else:
                raise RuntimeError("MiniGPT-4 image embeddings were not prepared correctly")

            past_key_values = None
            generated_ids: List[int] = []
            certs: List[Dict[str, float]] = []
            first_pass = True
            cached_vis_mid = None
            cached_vis_last = None
            cached_txt_states = None
            max_steps = max_new_tokens or self.eng_cfg.max_new_tokens

            for _ in range(max_steps):
                if first_pass:
                    outputs = self.model.llama_model(
                        inputs_embeds=inputs_embeds,
                        past_key_values=None,
                        use_cache=True,
                        output_hidden_states=True,
                        return_dict=True,
                    )
                else:
                    if next_token_id.dim() == 1:
                        next_token_id = next_token_id.unsqueeze(0)
                    outputs = self.model.llama_model(
                        input_ids=next_token_id,
                        past_key_values=past_key_values,
                        use_cache=True,
                        output_hidden_states=True,
                        return_dict=True,
                    )

                past_key_values = outputs.past_key_values
                hidden_states = outputs.hidden_states

                num_layers = len(hidden_states)
                if self.eng_cfg.anchor_layer >= num_layers:
                    raise ValueError(
                        f"anchor_layer {self.eng_cfg.anchor_layer} out of range "
                        f"(model has {num_layers} layers, index range 0-{num_layers-1})"
                    )

                anchor_hidden = hidden_states[self.eng_cfg.anchor_layer]
                last_hidden = hidden_states[-1]

                if first_pass:
                    seq_len = anchor_hidden.shape[1]
                    vision_end_idx = min(n_vis, seq_len)
                    if vision_end_idx > 0:
                        cached_vis_mid = anchor_hidden[0, :vision_end_idx, :].clone()
                        cached_vis_last = last_hidden[0, :vision_end_idx, :].clone()
                    else:
                        hidden_dim = anchor_hidden.shape[2]
                        cached_vis_mid = torch.empty(0, hidden_dim, dtype=anchor_hidden.dtype, device=anchor_hidden.device)
                        cached_vis_last = torch.empty(0, hidden_dim, dtype=last_hidden.dtype, device=last_hidden.device)

                    if vision_end_idx < seq_len - 1:
                        cached_txt_states = anchor_hidden[0, vision_end_idx:-1, :].clone()
                    else:
                        hidden_dim = anchor_hidden.shape[2]
                        cached_txt_states = torch.empty(0, hidden_dim, dtype=anchor_hidden.dtype, device=anchor_hidden.device)
                    first_pass = False
                else:
                    new_txt_hidden = anchor_hidden[0, -1, :].unsqueeze(0)
                    cached_txt_states = torch.cat([cached_txt_states, new_txt_hidden], dim=0)

                h_mid = anchor_hidden[0, -1, :]
                h_last = last_hidden[0, -1, :]
                target_device = h_last.device
                vis_mid_corr = cached_vis_mid.to(target_device)
                vis_last_corr = cached_vis_last.to(target_device)
                h_mid_corr = h_mid.to(target_device)
                h_last_corr = h_last.to(target_device)

                c_mid = torch.nn.functional.cosine_similarity(vis_mid_corr, h_mid_corr.unsqueeze(0), dim=-1, eps=1e-6)
                vis_for_last = vis_mid_corr if use_v26_for_last else vis_last_corr
                c_last = torch.nn.functional.cosine_similarity(vis_for_last, h_last_corr.unsqueeze(0), dim=-1, eps=1e-6)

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

                lm_head_device = next(self.model.llama_model.lm_head.parameters()).device
                logits = self.model.llama_model.lm_head(h_edited.to(lm_head_device).unsqueeze(0))

                if self.eng_cfg.temperature <= 1e-6:
                    next_token_id = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(logits / self.eng_cfg.temperature, dim=-1)
                    if self.eng_cfg.top_p < 1.0:
                        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
                        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                        sorted_indices_to_remove = cumulative_probs > self.eng_cfg.top_p
                        sorted_indices_to_remove[..., 0] = False
                        indices_to_remove = sorted_indices_to_remove.scatter(-1, sorted_indices, sorted_indices_to_remove)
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

                if next_token_id.item() == self.model.llama_tokenizer.eos_token_id:
                    break
                if self.end_sym_token_id is not None and next_token_id.item() == self.end_sym_token_id:
                    break

            generated_text = self.model.llama_tokenizer.decode(generated_ids, skip_special_tokens=True)
            return {"text": generated_text, "certs": certs, "tokens": generated_ids}

    eng_cfg = MiniGPT4EngineConfig(
        cfg_path=cfg.get("minigpt4_cfg_path"),
        anchor_layer=cfg.get("anchor_layer", 26),
        max_new_tokens=cfg.get("max_new_tokens", 128),
        top_p=cfg.get("top_p", 0.9),
        temperature=cfg.get("temperature", 0.2),
        gpu_id=cfg.get("gpu_id", 0),
    )
    return MiniGPT4CorrFlipWeightedEngine(eng_cfg, cfvi_cfg, device=device), "minigpt4"


def main():
    parser = argparse.ArgumentParser(
        description="CHAIR Evaluation for non-LLaVA VLMs (Correlation-Flip Weighted Injection)"
    )
    parser.add_argument("--config", type=str, default="path/to/configs/chair_minigpt4_run.yaml", help="Config file path")
    parser.add_argument("--max-samples", type=int, default=500, help="Max samples")
    parser.add_argument("--output", type=str, default="outputs/chair/random.json", help="Output JSON path")
    parser.add_argument(
        "--model-type",
        type=str,
        default='minigpt4',
        choices=["minigpt4"],
        help="Choose which VLM backend to run",
    )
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

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[CHAIR-CFVI] Initializing weighted CorrFlip engine: {args.model_type} on {device}")

    cfvi_cfg = CFVIConfig()
    engine, resolved_model_type = build_engine(args.model_type, cfg, cfvi_cfg, device)

    split = cfg.get("split", "val")
    sampling = cfg.get("sampling", "random")
    if args.max_samples is not None:
        num_samples = args.max_samples
    else:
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

    for idx, item in enumerate(tqdm(chair_data, desc=f"CHAIR Weighted CorrFlip ({resolved_model_type}) [CFVI]")):
        image_path = Path(item["image_path"])
        if not image_path.exists():
            tqdm.write(f"[WARNING] Image not found: {image_path}")
            continue

        question = item.get("question", "Please describe this image in detail.")
        prompt = question

        try:
            output_dict = engine.generate_flip_weighted(
                prompt,
                str(image_path),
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
        "model_name": resolved_model_type,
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
