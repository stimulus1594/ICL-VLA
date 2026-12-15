"""Training and inference build the same prompt (GOAL.md 3.2: training and inference process images the same way):
the token ids the HF processor makes for training (iv.policy_data.tokenize, without masking) equal, up to the
generation prompt, the prompt token ids vLLM computes in the server (iv.server.vllm_prompt), for R1 and R3 prompts
of 8 policy training queries. Also checks 49 visual tokens per image. VLM environment, one GPU:

  python tests/check_prompt_tokens.py --model models/Qwen3-VL-4B-Instruct --out outputs/m1/prompt_tokens.json
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    from iv import prompts
    from iv.consts import DATA, IMG
    from iv.policy_data import Corpus, build_messages, set_pixels, tokenize
    from iv.server import vllm_prompt
    from iv.vlm import MM_KWARGS

    c = Corpus()
    q = c.policy_queries()
    top3 = np.load(DATA / "retrieval" / "policy_top3.npy")
    proc = AutoProcessor.from_pretrained(a.model)
    set_pixels(proc, IMG * IMG)
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.5, max_model_len=6144,
              limit_mm_per_prompt={"image": 8, "video": 0}, mm_processor_kwargs=dict(MM_KWARGS), seed=0)
    pad_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    rows = np.random.default_rng(0).choice(len(q), 8, replace=False)
    res = []
    for kind in ("r1", "icl"):
        for i in rows:
            ep, f = (int(x) for x in q[i])
            msgs, target = build_messages(c, "r1" if kind == "r1" else "r3", ep, f, top3[i])
            tr = tokenize(proc, msgs, None, None)["input_ids"].tolist()
            gen = msgs[:-1]  # without the assistant turn
            out = llm.generate([vllm_prompt(proc, gen)], SamplingParams(max_tokens=1, temperature=0.0),
                               use_tqdm=False)[0]
            inf = list(out.prompt_token_ids)
            # training ids = generation-prompt ids + target + <|im_end|>\n
            ok = tr[:len(inf)] == inf
            n_img = len(prompts.images_of(gen))
            res.append({"kind": kind, "query": int(i), "train_len": len(tr), "prompt_len": len(inf), "equal": ok,
                        "images": n_img, "image_pad_tokens": int(sum(t == pad_id for t in inf)),
                        "per_image": int(sum(t == pad_id for t in inf)) / n_img})
            print(res[-1], flush=True)
    allok = all(r["equal"] and r["per_image"] == 49 for r in res)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"model": a.model, "ok": allok, "cases": res}, open(a.out, "w"), indent=1)
    print("ok" if allok else "MISMATCH")


if __name__ == "__main__":
    main()
