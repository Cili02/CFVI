# Correlation-Flip Visual Injection for Hallucination Mitigation in Large Vision-Language Models

This repository provides the implementation of **CFVI**, a training-free inference-time intervention method for mitigating hallucinations in Large Vision-Language Models (LVLMs).

---

## Getting Started

### Environment Installation

```bash
# Clone the repository
git clone https://github.com/Cili02/CFVI.git
cd CFVI

# Create and activate environment
conda create -n cfvi python=3.10
conda activate cfvi

# Install dependencies
pip install -r requirements.txt
```

### Model Setup

Our method generalizes well and supports the following models. We recommend starting with **LLaVA-1.5-7B**:

| Model                             | Download Link                                                |
| :-------------------------------- | :----------------------------------------------------------- |
| **LLaVA-1.5 7B**                | [liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b) |
| **LLaVA-1.5 13B**               | [liuhaotian/llava-v1.5-13b](https://huggingface.co/liuhaotian/llava-v1.5-13b) |
| **MiniGPT-4 (LLaMA-2 Chat 7B)** | [Vision-CAIR/MiniGPT-4](https://github.com/Vision-CAIR/MiniGPT-4) |
| **MiniGPT-4 LLM**               | [meta-llama/Llama-2-7b-chat-hf](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf) |
| **QwenVL**                      | [Qwen/Qwen-VL](https://huggingface.co/Qwen/Qwen-VL)          |

### Dataset Preparation

#### MSCOCO 2014

Download from [COCO Dataset](https://cocodataset.org/#download) and organize as:

```
DATA/
├── annotations/
│   ├── instances_val2014.json
│   └── captions_val2014.json
└── val2014/
    ├── COCO_val2014_000000000042.jpg
    └── ...
```

#### POPE Dataset

Download from [POPE](https://github.com/shikiw/OPERA/blob/main/pope_coco) and place under:

```
DATA/POPE/
├── pope_random.json
├── pope_popular.json
└── pope_adversarial.json
```

---

## Evaluation

CFVI currently provides evaluation entry points for hallucination and vision-language benchmarks, including **CHAIR**, **POPE**, **MME**, and **MMVet**.

### CHAIR Evaluation

```bash
python -m cfvi.eval_llava.chair_eval \
  --config configs/chair_llava_run.yaml \
  --max-samples 500 \
  --output outputs/chair_cfvi.json
```

### POPE Evaluation

```bash
python -m cfvi.eval_llava.pope_eval \
  --config configs/pope_llava_run.yaml \
  --split random \
  --output outputs/pope_cfvi.json
```

### MiniGPT-4 CHAIR Evaluation

```bash
python -m cfvi.eval_other_vlm.chair_eval_minigpt4 \
  --config configs/chair_minigpt4_run.yaml \
  --model-type minigpt4 \
  --output outputs/chair_minigpt4_cfvi.json
```


