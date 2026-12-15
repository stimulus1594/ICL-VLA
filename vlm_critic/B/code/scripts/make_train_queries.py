"""Write B's training query files (vlm_critic/GOAL.md 5.3) from A's episode index, train role only.

  python scripts/make_train_queries.py --datasets demo x          # M1 (stage 1: hdf5, gxllll, minhao)
  python scripts/make_train_queries.py --datasets s s32           # M2 (stage 2: + rollouts)

Files: data/train_queries/sft_<dataset>.jsonl (60,000 queries, blocks of 64) and grpo_s.jsonl (dataset s32: 800 steps x
32 prompts = 25,600, blocks of 32), plus summary.json (counts, the vc version, sha256 of episodes.jsonl).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess

N_SFT = 60_000
N_GRPO = 800 * 32
FILES = {"demo": ("sft_demo", N_SFT), "x": ("sft_x", N_SFT), "s": ("sft_s", N_SFT), "s32": ("grpo_s", N_GRPO)}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True, choices=list(FILES))
    args = ap.parse_args()
    from vcb import guard
    from vcb import paths as P

    guard.install("train")
    from vc import episodes as E
    from vc import paths as VP
    from vcb import trainq as TQ

    eps = list(E.load())
    os.makedirs(P.TRAIN_QUERIES, exist_ok=True)
    sp = f"{P.TRAIN_QUERIES}/summary.json"
    summ = json.load(open(sp)) if os.path.exists(sp) else {}
    vc_ver = subprocess.run(["git", "-C", P.VC_CODE, "describe", "--tags", "--always", "--dirty"], capture_output=True,
                            text=True).stdout.strip()
    for ds in args.datasets:
        name, n = FILES[ds]
        rows = TQ.generate(eps, ds, n)
        path = f"{P.TRAIN_QUERIES}/{name}.jsonl"
        s = TQ.write(rows, path)
        s.update({"dataset": ds, "cells_per_block": TQ.CELLS[ds], "vc_version": vc_ver,
                  "episodes_jsonl": VP.EPISODES, "episodes_sha256": sha256(VP.EPISODES), "file_sha256": sha256(path)})
        summ[name] = s
        print(name, json.dumps(s), flush=True)
    with open(sp, "w") as f:
        json.dump(summ, f, indent=1)


if __name__ == "__main__":
    main()
