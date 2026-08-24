"""
MME: reference from icd

"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CFVI_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))
# Prefer current CFVI checkout for llava imports.
ICD_CANDIDATES = [
    os.path.abspath(os.path.join(CFVI_ROOT, "..", "..", "..", "ICD-main")),
    os.path.abspath(os.path.join(CFVI_ROOT, "..", "..", "ICD-main")),
]
ICD_ROOT = next((p for p in ICD_CANDIDATES if os.path.isdir(p)), ICD_CANDIDATES[0])
LOCAL_TRANSFORMERS = os.path.abspath(os.path.join(ICD_ROOT, "experiments", "transformers"))

for p in [CFVI_ROOT, LOCAL_TRANSFORMERS, ICD_ROOT]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from transformers import set_seed  # noqa: E402
from llava.constants import (  # noqa: E402
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    IMAGE_TOKEN_INDEX,
)
from llava.conversation import conv_templates  # noqa: E402
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token  # noqa: E402
from llava.model.builder import load_pretrained_model  # noqa: E402
from llava.utils import disable_torch_init  # noqa: E402
from cfvi.engines.llava7b import LLaVACFVIEngine, EngineConfig  # noqa: E402
from cfvi.steer import CFVIConfig  # noqa: E402


def get_args_parser():
    p = argparse.ArgumentParser(description="MME: Corr-Flip weighted injection with CD script outputs")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_path", type=str, default="path/to/data/MME")
    p.add_argument("--save_folder", type=str, default="./mme/llava_flip_weighted")
    p.add_argument("--format", type=str, default="yn_format", choices=["no_format", "ow_format", "yn_format"])
    p.add_argument("--llava_model_path", type=str, default="path/to/weights/llava_7B")
    p.add_argument("--llava_model_base", type=str, default=None)
    p.add_argument("--llava_conv_mode", type=str, default="llava_v1")
    p.add_argument("--llava_temperature", type=float, default=0.12)
    p.add_argument("--llava_top_p", type=float, default=0.9)
    p.add_argument("--max_new_tokens", type=int, default=128)

    # Keep anchor layer argument naming from existing scripts.
    p.add_argument("--anchor_layer", type=int, default=26)

    # Corr-Flip weighted parameters.
    p.add_argument("--tau_pos", type=float, default=0.0)
    p.add_argument("--tau_neg", type=float, default=0.0)
    p.add_argument("--lambda_inject", type=float, default=1.0)
    p.add_argument("--temp_w", type=float, default=1.0)
    p.add_argument("--use_v26_for_last", action="store_true")

    # Keep this flag for save path compatibility with old script.
    p.add_argument("--use_cd", action="store_true", default=True)
    return p


def load_llava(args):
    disable_torch_init()
    model_path = os.path.expanduser(args.llava_model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path,
        args.llava_model_base,
        model_name,
        device=args.device,
        device_map=args.device,
    )
    model.eval()
    return tokenizer, model, image_processor


def build_inputs(tokenizer, image_processor, model, prompt: str, image: Image.Image, device: str):
    image_tensor = process_images([image], image_processor, model.config)
    if isinstance(image_tensor, list):
        image_tensor = [t.to(device, dtype=torch.float16) for t in image_tensor]
    else:
        image_tensor = image_tensor.to(device, dtype=torch.float16)
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)
    return {"input_ids": input_ids, "images": image_tensor}


@torch.no_grad()
def generate_flip_weighted(
    tokenizer,
    model,
    image_processor,
    prompt: str,
    image_path: str,
    args,
    num_image_tokens: int = 576,
) -> str:
    """Single-sample generation using correlation-flip weighted injection."""
    device = next(model.parameters()).device
    image = Image.open(image_path).convert("RGB")
    batch = build_inputs(tokenizer, image_processor, model, prompt, image, str(device))
    input_ids = batch["input_ids"]
    images = batch["images"]

    past_key_values = None
    generated_ids: List[int] = []
    first_pass = True
    cached_vis_mid = None
    cached_vis_last = None

    for _ in range(args.max_new_tokens):
        outputs = model(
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
        mid_layer = num_layers if args.anchor_layer == -1 else args.anchor_layer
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
        vis_mid = cached_vis_mid.to(h_last.device)
        vis_last = cached_vis_last.to(h_last.device)

        c_mid = torch.nn.functional.cosine_similarity(vis_mid, h_mid.unsqueeze(0), dim=-1, eps=1e-6)
        vis_for_last = vis_mid if args.use_v26_for_last else vis_last
        c_last = torch.nn.functional.cosine_similarity(vis_for_last, h_last.unsqueeze(0), dim=-1, eps=1e-6)

        flip_mask = (c_mid > args.tau_pos) & (c_last < -args.tau_neg)
        h_edited = h_last
        if int(flip_mask.sum().item()) > 0:
            v_flip = vis_mid[flip_mask]
            c_mid_flip = c_mid[flip_mask]
            c_last_flip = c_last[flip_mask]

            score = torch.relu(c_mid_flip) * torch.relu(-c_last_flip)
            temp = max(float(args.temp_w), 1e-6)
            w = torch.softmax(score / temp, dim=0)
            v_flip_norm = v_flip / (torch.linalg.norm(v_flip, dim=-1, keepdim=True) + 1e-6)
            anchor = (w.unsqueeze(-1) * v_flip_norm).sum(dim=0)
            h_edited = h_last + float(args.lambda_inject) * anchor

        logits = model.lm_head(h_edited.unsqueeze(0))
        if logits.dim() == 3:
            logits = logits[:, -1, :]

        if args.llava_temperature <= 1e-6:
            next_token_id = torch.argmax(logits, dim=-1, keepdim=True).squeeze().item()
        else:
            probs = F.softmax(logits / args.llava_temperature, dim=-1)
            if args.llava_top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
                cum = torch.cumsum(sorted_probs, dim=-1)
                mask = cum > args.llava_top_p
                mask[..., 0] = False
                indices_to_remove = mask.scatter(-1, sorted_indices, mask)
                probs = probs.masked_fill(indices_to_remove, 0.0)
                probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-8)
            next_token_id = torch.multinomial(probs, num_samples=1).squeeze().item()

        generated_ids.append(next_token_id)
        input_ids = torch.tensor([[next_token_id]], device=device, dtype=torch.long)
        if next_token_id == tokenizer.eos_token_id:
            break

    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def _read_mme_folder(folder_path: str) -> Tuple[Dict[str, List[Tuple[str, str]]], str]:
    """Return data {image_id: [(question, answer)]} and image root."""
    data: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    images_root = os.path.join(folder_path, "images")
    qa_root = os.path.join(folder_path, "questions_answers_YN")

    if os.path.isdir(qa_root):
        for file in os.listdir(qa_root):
            if not file.endswith(".txt"):
                continue
            with open(os.path.join(qa_root, file), "r", encoding="utf-8") as f:
                for line in f:
                    sentences = line.strip().split("\t")
                    if not sentences:
                        continue
                    question = sentences[0]
                    answer = sentences[1] if len(sentences) > 1 else None
                    data[file.replace(".txt", "")].append((question, answer))
    else:
        if not os.path.isdir(images_root):
            images_root = folder_path
        for file in os.listdir(folder_path):
            if not file.endswith(".txt"):
                continue
            with open(os.path.join(folder_path, file), "r", encoding="utf-8") as f:
                for line in f:
                    sentences = line.strip().split("\t")
                    if not sentences:
                        continue
                    question = sentences[0]
                    answer = sentences[1] if len(sentences) > 1 else None
                    data[file.replace(".txt", "")].append((question, answer))

    return data, images_root


def main(args):
    set_seed(args.seed)
    tokenizer, model, image_processor = load_llava(args)

    if args.format == "yn_format":
        format_str = " Please answer this question with yes or no."
    elif args.format == "ow_format":
        format_str = " Please answer this question with one word."
    else:
        format_str = ""

    sub_folder = "icd" if args.use_cd else "baseline"
    normal_folder = os.path.join(args.save_folder, sub_folder, args.format)
    question_folder = os.path.join(args.save_folder, sub_folder, args.format + "_question")
    Path(normal_folder).mkdir(parents=True, exist_ok=True)
    Path(question_folder).mkdir(parents=True, exist_ok=True)

    for task_name in os.listdir(args.data_path):
        folder_path = os.path.join(args.data_path, task_name)
        if not os.path.isdir(folder_path):
            continue

        data, images_root = _read_mme_folder(folder_path)
        if len(data) == 0:
            continue

        results_normal = []
        results_question = []

        for item_id in tqdm(list(data.keys()), desc=task_name):
            image_path_jpg = os.path.join(images_root, item_id + ".jpg")
            image_path_png = os.path.join(images_root, item_id + ".png")
            image_path = image_path_jpg if os.path.isfile(image_path_jpg) else image_path_png
            if not os.path.isfile(image_path):
                continue

            for qa in data[item_id]:
                raw_q = qa[0]
                question = raw_q.split("?")[0] + "?"
                question_for_prompt = question + format_str

                qs = question_for_prompt
                if model.config.mm_use_im_start_end:
                    qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
                else:
                    qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
                conv = conv_templates[args.llava_conv_mode].copy()
                conv.append_message(conv.roles[0], qs)
                conv.append_message(conv.roles[1], None)
                prompt = conv.get_prompt()

                ans = generate_flip_weighted(
                    tokenizer,
                    model,
                    image_processor,
                    prompt,
                    image_path,
                    args,
                )
                item_out = {"image": image_path, "question": raw_q, "gt_ans": qa[1], "pred_ans": ans}
                results_normal.append(item_out)
                results_question.append(item_out)

        with open(os.path.join(normal_folder, f"{task_name}.json"), "w", encoding="utf-8") as f:
            json.dump(results_normal, f, indent=2, ensure_ascii=False)
        with open(os.path.join(question_folder, f"{task_name}.json"), "w", encoding="utf-8") as f:
            json.dump(results_question, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = get_args_parser()
    main(parser.parse_args())

