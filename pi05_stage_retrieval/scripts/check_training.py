"""M3 training checks (GOAL.md M3) -> outputs/m3/training_check.json:
  every run has its midpoint and final checkpoint (params + metadata), no non-finite logged value, the query ids it
  trained on cover steps 0 .. S-1 exactly once each, the four models of one seed trained on identical id streams, and
  the stage coverage of the trained queries.

  python scripts/check_training.py --steps 20000
"""
import argparse
import glob
import json
import math
import os
import re

import numpy as np

PSR = "/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval"
STAGES = ("GRASP", "PLACE", "OPEN", "CLOSE", "TURN_ON", "TURN_OFF", "DONE")


def ids_of(cfg, exp, S):
    files = sorted(glob.glob(f"{PSR}/outputs/train_logs/{cfg}/{exp}/query_ids_*.npy"))
    spans = []
    for f in files:
        a, b = (int(x) for x in re.findall(r"(\d+)_(\d+)\.npy", f)[0])
        spans.append((a, b, f))
    spans.sort()
    # a resumed run rewrites from its restart step: keep, for every step, the last file that covers it
    by_step = {}
    for a, b, f in spans:
        arr = np.load(f)
        assert len(arr) == b - a + 1, (f, arr.shape)
        for k in range(len(arr)):
            by_step[a + k] = arr[k]
    steps = sorted(by_step)
    return steps, (np.stack([by_step[s] for s in steps]) if steps else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, required=True)
    a = p.parse_args()
    S = a.steps
    qst = np.load(f"{PSR}/data/queries/policy_stage_type.npy")
    res = {"steps": S, "runs": {}, "ok": True}
    streams = {}
    for seed, exp in ((42, "run"), (43, "s43")):
        for m in "bgrk":
            cfg = f"psr_{m}"
            ck = f"{PSR}/outputs/checkpoints/{cfg}/{exp}"
            r = {"final": os.path.isdir(f"{ck}/{S - 1}/params") and os.path.exists(f"{ck}/{S - 1}/_CHECKPOINT_METADATA"),
                 "midpoint": os.path.isdir(f"{ck}/{S // 2}/params")}
            log = f"{PSR}/logs/train/{cfg}_{exp}.log"
            vals = []
            if os.path.exists(log):
                for line in open(log, errors="replace"):
                    mm = re.search(r"Step (\d+): grad_norm=([^,]+), loss=([^,]+),", line)
                    if mm:
                        vals.append((int(mm.group(1)), float(mm.group(2)), float(mm.group(3))))
            r["logged"] = len(vals)
            r["nonfinite"] = sum(1 for _, g, l in vals if not (math.isfinite(g) and math.isfinite(l)))
            r["loss_first_last"] = [vals[0][2], vals[-1][2]] if vals else None
            r["loss_mean_last_1000_steps"] = float(np.mean([l for s, _, l in vals if s >= S - 1000])) if vals else None
            steps, ids = ids_of(cfg, exp, S)
            r["id_steps"] = len(steps)
            r["id_steps_complete"] = steps == list(range(S))
            if ids is not None:
                streams[(seed, m)] = ids
                cov = np.bincount(qst[ids.reshape(-1)], minlength=len(STAGES))
                r["stage_coverage"] = {s: int(c) for s, c in zip(STAGES, cov)}
                r["distinct_queries"] = int(len(np.unique(ids)))
            r["ok"] = r["final"] and r["midpoint"] and r["nonfinite"] == 0 and r["id_steps_complete"]
            res["ok"] &= r["ok"]
            res["runs"][f"{cfg}_{exp}"] = r
    for seed in (42, 43):
        ref = streams.get((seed, "b"))
        same = {m: (ref is not None and (seed, m) in streams and np.array_equal(ref, streams[(seed, m)])) for m in "grk"}
        res[f"identical_id_streams_seed{seed}"] = same
        res["ok"] &= all(same.values())
    if (42, "b") in streams and (43, "b") in streams:
        res["seed42_vs_43_streams_differ"] = not np.array_equal(streams[(42, "b")], streams[(43, "b")])
    os.makedirs(f"{PSR}/outputs/m3", exist_ok=True)
    json.dump(res, open(f"{PSR}/outputs/m3/training_check.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
