"""How often a model's sampled answers to the reasoning-mode prompt carry the <answer> tag and the full format
(GRPO-style sampling: temperature 1.0, n completions per prompt, up to 384 tokens), on training prompts.

  CUDA_VISIBLE_DEVICES=7 python scripts/probe_format.py --model_dir models/sft_demo --data data/train_queries/sft_demo.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n_prompts", type=int, default=64)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--gpu_mem", type=float, default=0.35)
    args = ap.parse_args()
    from vcb import guard

    guard.install("train")
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    import grpo
    from vc import prompts as PR
    from vcb import chat
    from vcb import trainq as TQ

    rows = TQ.load(args.data)
    step = max(1, len(rows) // args.n_prompts)
    rows = rows[::step][:args.n_prompts]
    proc = AutoProcessor.from_pretrained(args.model_dir)
    llm = LLM(model=args.model_dir, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=args.gpu_mem,
              limit_mm_per_prompt={"image": {"count": 9, "width": 256, "height": 256}}, seed=0)
    ins = []
    for q in rows:
        parts = PR.prompt(q, "reason")
        ins.append({"prompt": chat.prompt_text(proc, parts), "multi_modal_data": {"image": chat.load_images(parts)}})
    outs = llm.generate(ins, SamplingParams(temperature=1.0, n=args.n, max_tokens=384, seed=0), use_tqdm=False)
    c = collections.Counter()
    groups_signal = 0
    for q, o in zip(rows, outs):
        texts = [x.text for x in o.outputs]
        acc = grpo.accuracy_reward(None, texts, [q["label"]] * len(texts))
        fmt = grpo.format_reward(None, texts)
        r = [a + f for a, f in zip(acc, fmt)]
        groups_signal += int(len(set(r)) > 1)
        for t, a, f in zip(texts, acc, fmt):
            c["completions"] += 1
            c["has_answer_tag"] += int("<answer>" in t)
            c["format_ok"] += int(f > 0)
            c["correct"] += int(a > 0)
            c["bare_yes_no"] += int(t.strip().lower() in ("yes", "no"))
    res = {"model_dir": args.model_dir, "prompts": len(rows), "n": args.n, **c,
           "groups_with_reward_spread": groups_signal, "example": outs[0].outputs[0].text[:300]}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
