# WorldValuesBench Qwen Fine-Tuning

This project studies data synthesis for LLM fine-tuning on WorldValuesBench, comparing zero-shot baselines, direct supervision, and synthetic reasoning-chain bootstrapping with Qwen3.

## Repository Structure

```text
.
|-- bootstrap.py
|-- finetune_qwen.py
|-- finetune_qwen_no_reasoning.py
|-- qwen.py
|-- qwen_no_demo.py
|-- qwen_no_demo_chinese.py
|-- qwen_finetuned.py
|-- qwen_finetuned_no_reasoning.py
|-- results.ipynb
|-- outputs/
`-- utils.py
```

## Installation

Create a Python 3.10+ environment and install:

```bash
pip install -r requirements.txt
```

## Data Setup

```python
from utils import download_and_unzip

download_and_unzip('1_Yt1RyTdewsGATMnetJHvBT_Z2efnuX2', '.')
```

## Workflow

1. Generate synthetic reasoning data with `bootstrap.py`
2. Fine-tune Qwen with or without reasoning chains
3. Evaluate zero-shot and fine-tuned variants
4. Analyze outputs in `results.ipynb`

## Notes

- Experiments were tested on A100 hardware
- `outputs/` stores saved predictions and comparison artifacts
- `Homework4-sri.md` contains the longer writeup
