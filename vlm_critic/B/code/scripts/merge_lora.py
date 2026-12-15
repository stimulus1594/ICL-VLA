"""Merge a LoRA adapter into its base model and save a full model directory for vLLM (bf16 safetensors, processor and
chat template of the base copied), with sha256 of every file.

  python scripts/merge_lora.py --adapter outputs/checkpoints/sft_demo/final --out models/sft_demo [--base models/...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil

import torch


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=None)
    args = ap.parse_args()
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    pc = PeftConfig.from_pretrained(args.adapter)
    base = args.base or pc.base_model_name_or_path
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    tmp = args.out.rstrip("/") + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    model.save_pretrained(tmp, safe_serialization=True, max_shard_size="5GB")
    AutoProcessor.from_pretrained(base).save_pretrained(tmp)
    for fn in ("chat_template.json", "generation_config.json", "preprocessor_config.json",
               "video_preprocessor_config.json"):
        if os.path.exists(f"{base}/{fn}"):
            shutil.copy(f"{base}/{fn}", f"{tmp}/{fn}")
    with open(f"{tmp}/MERGED_FROM.json", "w") as f:
        json.dump({"base": os.path.abspath(base), "adapter": os.path.abspath(args.adapter)}, f, indent=1)
    with open(f"{tmp}/SHA256SUMS", "w") as f:
        for fn in sorted(os.listdir(tmp)):
            if fn != "SHA256SUMS" and os.path.isfile(f"{tmp}/{fn}"):
                f.write(f"{sha256(f'{tmp}/{fn}')}  {fn}\n")
    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    os.replace(tmp, args.out)
    print("merged ->", args.out)


if __name__ == "__main__":
    main()
