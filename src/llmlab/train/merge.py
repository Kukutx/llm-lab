"""Merge a LoRA adapter into its base model and save a plain Hugging Face checkpoint (safetensors).

Runs in the training virtualenv; imports nothing from llmlab.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=dtype, trust_remote_code=False, use_safetensors=True)
    model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.adapter).save_pretrained(out)
    # Keep files the converter reads (generation defaults, separate chat template) from the base snapshot.
    for name in ("generation_config.json", "chat_template.jinja"):
        src = Path(a.base) / name
        if src.is_file() and not (out / name).exists():
            shutil.copyfile(src, out / name)
    print(json.dumps({"merged": str(out), "class": type(model).__name__}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
