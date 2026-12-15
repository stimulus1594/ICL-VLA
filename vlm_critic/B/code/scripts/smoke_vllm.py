"""M0 smoke test (GOAL.md 5.2): Qwen3-VL-8B-Instruct reads 9 images (8 top frames + the wrist frame of a done query) and
generates, with vLLM on one GPU, in answer mode and in reasoning mode; prints speed, memory and a few outputs.

  CUDA_VISIBLE_DEVICES=0 python scripts/smoke_vllm.py --n 64
Uses the first done queries with 9 images of A's demo_gx val file (val only). Writes outputs/smoke/vllm_<mode>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--model_dir", default=None)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    from vcb import guard
    from vcb import paths as P

    guard.install("val")
    import torch

    import infer
    from vc import queries as Q

    qs = [q for q in Q.load("demo_gx", "val", "done") if len(q["top"]) == 8]
    step = max(1, len(qs) // args.n)
    qs = qs[::step][:args.n]
    os.makedirs(f"{P.OUTPUTS}/smoke", exist_ok=True)
    model_dir = args.model_dir or P.BASE_MODEL
    t0 = time.time()
    w = infer.Worker(model_dir, "answer", args.gpu_mem, 6144)
    t_load = time.time() - t0
    free, total = torch.cuda.mem_get_info()
    res = {"model_dir": model_dir, "n_queries": len(qs), "images_per_query": 9, "engine_load_seconds": round(t_load, 1),
           "gpu_used_gib_after_load": round((total - free) / 2 ** 30, 1)}
    for mode in ("answer", "reason"):
        w.mode = mode
        sp = w.sampling()
        inputs = [w.build(q) for q in qs]
        n_img = [len(x["multi_modal_data"]["image"]) for x in inputs]
        t1 = time.time()
        outs = w.llm.generate(inputs, sp, use_tqdm=False)
        dt = time.time() - t1
        rows = [{"qid": q["qid"], "label": q["label"], **w.readout(o)} for q, o in zip(qs, outs)]
        n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        n_prompt = sum(len(o.prompt_token_ids) for o in outs)
        with open(f"{P.OUTPUTS}/smoke/vllm{args.tag}_{mode}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        st = {}
        for r in rows:
            st[r["status"]] = st.get(r["status"], 0) + 1
        res[mode] = {"seconds": round(dt, 2), "queries_per_second": round(len(qs) / dt, 2),
                     "generated_tokens": n_tok, "prompt_tokens_mean": round(n_prompt / len(qs), 1),
                     "images_per_prompt": sorted(set(n_img)), "status": st,
                     "example": rows[0].get("text", rows[0].get("first_token"))[:600],
                     "example_score": rows[0]["score"]}
    res["torch_max_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
    print(json.dumps(res, indent=1))
    with open(f"{P.OUTPUTS}/smoke/vllm{args.tag}_smoke.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
