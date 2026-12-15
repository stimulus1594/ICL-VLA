"""Diagnostic (after the R3 val, GOAL.md 9): how well a trained policy reproduces its own training targets offline.
For N random policy-split queries (training samples, seed 0) the policy generates greedily from the exact training
prompt (R3 / R2: the query's 3 retrieved demos from data/retrieval/policy_top3.npy; R1: the query alone) and the
175 integers are compared with the target: mean absolute error in bins (0-1000) per action dimension, and the share of
steps whose gripper command has the target's sign. Baselines: copying the first retrieved demo's 25 actions, and the
target's first action repeated 25 times (what a policy that only knows the current motion would get). VLM env:

  python scripts/offline_fit.py --kind r3 --ckpt outputs/policy/r3/step_4000 --n 96 --out outputs/m3/offline_fit_r3.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from iv import prompts, text
from iv.consts import DATA, IMG, NUM_BINS
from iv.policy_data import Corpus
from iv.server import vllm_prompt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["r1", "r2", "r3"], required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--gpu_util", type=float, default=0.3)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoProcessor
    from vllm import SamplingParams

    from iv.policy_data import set_pixels
    from iv.vlm import make_llm

    c = Corpus()
    q = c.policy_queries()
    top3 = np.load(DATA / "retrieval" / "policy_top3.npy")
    idx = np.random.default_rng(0).choice(len(q), a.n, replace=False)
    proc = AutoProcessor.from_pretrained(a.ckpt)
    set_pixels(proc, IMG * IMG)
    tok = proc.tokenizer
    allowed = sorted({tok.convert_tokens_to_ids(str(d)) for d in range(10)} | {tok.convert_tokens_to_ids("Ġ"),
                                                                               tok.convert_tokens_to_ids("<|im_end|>")})
    reqs, tgts, copy = [], [], []
    for i in idx:
        ep, f = (int(x) for x in q[i])
        qq = c.frame(ep, f, with_actions=False)
        demos = [c.demo(int(j)) for j in top3[i]]
        msgs = prompts.messages("r1", qq) if a.kind == "r1" else prompts.messages("icl", qq, demos)
        reqs.append(vllm_prompt(proc, msgs))
        tgts.append(text.to_bins(c.targets(ep, f), c.stats["actions_min"], c.stats["actions_max"]))
        m = c.demos[int(top3[i][0])]
        copy.append(text.to_bins(c.targets(m["episode_index"], m["start"]), c.stats["actions_min"], c.stats["actions_max"]))
    llm = make_llm(a.ckpt, a.gpu_util, 6144 if a.kind != "r1" else 2048, 8 if a.kind != "r1" else 2, max_num_seqs=16)
    sp = SamplingParams(temperature=0.0, max_tokens=890, allowed_token_ids=allowed, seed=0)
    outs = llm.generate(reqs, sp)
    pred = np.stack([text.parse_action_ints(o.outputs[0].text)[0] for o in outs])
    tgts, copy = np.stack(tgts), np.stack(copy)
    first = np.repeat(tgts[:, :1], tgts.shape[1], axis=1)
    mid = NUM_BINS / 2

    def stats(x):
        return {"mae_bins_per_dim": np.abs(x - tgts).mean(axis=(0, 1)).round(2).tolist(),
                "mae_bins_xyz_rot": float(np.abs(x - tgts)[..., :6].mean().round(2)),
                "gripper_sign_match": float((((x[..., 6] > mid) == (tgts[..., 6] > mid))).mean().round(4)),
                "mae_first_step_xyz_rot": float(np.abs(x - tgts)[:, 0, :6].mean().round(2))}

    rep = {"kind": a.kind, "ckpt": a.ckpt, "n": a.n, "queries": idx.tolist(), "policy": stats(pred),
           "copy_first_demo": stats(copy), "repeat_target_first_action": stats(first),
           "target_mean_abs_dev_from_500": float(np.abs(tgts[..., :6] - mid).mean().round(2))}
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "queries"}, indent=1))


if __name__ == "__main__":
    main()
