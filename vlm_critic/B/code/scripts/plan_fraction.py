"""A's subset rule (DONE_STAGE1.json decisions.subset_rule, vc.queries.choose_fraction) for one of B's models: the time
of all its val and test queries on 8 GPUs is estimated from its own val throughput (per query type, from the meta files
of its val runs); f = the largest of 1, 1/2, 1/3, 1/4 that fits in 2 h (test_unseen files never reduced).

  python scripts/plan_fraction.py --method rl_base     # prints the estimate and f, writes outputs/plans/<method>.json
The query counts come from A's DONE_DATA.json (no test query file is opened).
"""

from __future__ import annotations

import argparse
import glob
import json
import os


def count_lines(path: str) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--startup_s", type=float, default=240.0, help="engine start-up per run (merge excluded)")
    ap.add_argument("--pred_root", default=None, help="where the val (or throughput) runs of the method are")
    args = ap.parse_args()
    from vcb import guard
    from vcb import paths as P

    guard.install("val")
    from vc import queries as Q

    # val throughput per query file (queries / s / GPU) from the method's val run meta files
    root = args.pred_root or P.PREDICTIONS
    rate = {}
    for mp in sorted(glob.glob(f"{root}/{args.method}/run_*.meta.json")):
        m = json.load(open(mp))
        for name, fm in m["files"].items():
            if "_val_" in name and fm["scored"]:
                rate[name] = None
        # per-file timing is not in the meta: use the worker logs (q/s of each file's last progress line)
    for wl in glob.glob(f"{root}/{args.method}/worker*.log"):
        cur, last = None, {}
        for line in open(wl):
            if " to do, " in line and "-> " in line:
                cur = os.path.basename(line.split("-> ")[1].strip()).split(".shard")[0]
            elif cur and line.rstrip().endswith("q/s)") and "_val_" in cur:
                last[cur] = float(line.rsplit("(", 1)[1].split()[0])  # the file's overall rate on this GPU
        for name, qps in last.items():  # slowest GPU of each file
            rate[name] = qps if rate.get(name) is None else min(rate[name], qps)
    by_type = {}
    for name, qps in rate.items():
        if qps:
            t = name.rsplit("_", 1)[1]
            by_type.setdefault(t, []).append(qps)
    qps_type = {t: min(v) for t, v in by_type.items()}
    counts = {k[:-len(".jsonl")]: v["queries"] for k, v in json.load(open(P.DONE_DATA))["queries"].items()}
    files = sorted(f for f in counts if f.rsplit("_", 1)[1] in ("done", "sub"))
    unseen, other = 0.0, 0.0
    detail = {}
    for f in files:
        n = counts[f]
        t = f.rsplit("_", 1)[1]
        if t not in qps_type:
            raise SystemExit(f"no val throughput for {t} queries of {args.method}")
        sec = n / (qps_type[t] * args.gpus)
        detail[f] = {"queries": n, "seconds": round(sec, 1)}
        if "_test_unseen_" in f:
            unseen += sec
        else:
            other += sec
    unseen += args.startup_s
    f = Q.choose_fraction(unseen, other)
    plan = {"method": args.method, "throughput_from": f"{root}/{args.method}", "qps_per_gpu_by_type": qps_type, "seconds_unseen_incl_startup": round(unseen),
            "seconds_val_and_test_seen": round(other), "budget_seconds": Q.BUDGET_SECONDS, "fraction": f,
            "files": detail}
    os.makedirs(f"{P.OUTPUTS}/plans", exist_ok=True)
    with open(f"{P.OUTPUTS}/plans/{args.method}.json", "w") as fo:
        json.dump(plan, fo, indent=1)
    print(json.dumps({k: v for k, v in plan.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
