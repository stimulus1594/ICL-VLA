"""Time estimate and subset fraction of one method (GOAL.md 3.4, vc.queries.choose_fraction), from its val throughput
(queries / s / GPU per query type and set) and the query counts of the final query files.

  python scripts/estimate_time.py --method zs_qwen3vl8b_cot --rate done=5.39 sub=7.39 [--rate_branch 0] [--gpus 8]
Writes outputs/m3/estimate_<method>.json.
"""

from __future__ import annotations

import argparse
import json
import os

from vc import paths as P
from vc import queries as Q

STARTUP = 300.0  # seconds: model load, compile and graph capture per run


def rates_from_logs(method: str, gpus: int = 8) -> dict[str, float]:
    """Per query type, the mean per-GPU rate of the method's runs: parsed from outputs/predictions/<method>/worker*.log
    ('[m] N queries, ... -> .../<file>.shardNN.jsonl' followed by '[m] n/n in Ts (r q/s)')."""
    import glob
    import re

    per = {}
    for p in glob.glob(f"{P.PREDICTIONS}/{method}/worker*.log"):
        cur = None
        for line in open(p, errors="replace"):
            m = re.search(r"-> .*/((demo_gx|rollout|branch)_(val|test_seen|test_unseen)_(done|sub|gvl))\.shard\d+\.jsonl", line)
            if m:
                cur = m.group(4)
                continue
            m = re.search(r"\] (\d+)/(\d+) in (\d+)s \(([\d.]+) q/s\)", line)
            if m and cur and m.group(1) == m.group(2) and int(m.group(2)) > 500:
                per.setdefault(cur, []).append(float(m.group(4)))
    return {k: sum(v) / len(v) for k, v in per.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--rate", nargs="*", default=[], help="type=queries/s/GPU (done=..., sub=...)")
    ap.add_argument("--from_logs", action="store_true", help="rates from the method's worker logs (its val runs)")
    ap.add_argument("--rate_branch", type=float, default=0.0, help="branch done rate if different (0: use done)")
    ap.add_argument("--types", nargs="+", default=["done", "sub"])
    ap.add_argument("--gpus", type=int, default=8)
    args = ap.parse_args()
    rate = {k: float(v) for k, v in (x.split("=") for x in args.rate)}
    if args.from_logs:
        rate = {**rates_from_logs(args.method), **rate}
    args.types = [t for t in args.types if t in rate]
    summ = json.load(open(f"{P.QUERIES}/summary.json"))
    unseen, other = STARTUP, 0.0
    rows = {}
    for name, v in sorted(summ.items()):
        import re

        m = re.fullmatch(r"(demo_gx|rollout|branch)_(val|test_seen|test_unseen)_(done|sub|gvl)\.jsonl", name)
        if not m:
            continue
        s, role, qt = m.groups()
        if qt not in args.types:
            continue
        r = args.rate_branch if (name.startswith("branch") and args.rate_branch) else rate[qt]
        sec = v["queries"] / (r * args.gpus)
        rows[name] = {"queries": v["queries"], "rate": r, "seconds": round(sec, 1)}
        if role == "test_unseen":
            unseen += sec
        else:
            other += sec
    f = Q.choose_fraction(unseen, other)
    out = {"method": args.method, "rates_per_gpu": rate, "gpus": args.gpus, "startup_seconds": STARTUP,
           "seconds_unseen_plus_startup": round(unseen, 1), "seconds_val_and_seen_full": round(other, 1),
           "hours_full": round((unseen + other) / 3600, 2), "fraction": f,
           "hours_with_fraction": round((unseen + f * other) / 3600, 2), "budget_hours": Q.BUDGET_SECONDS / 3600,
           "files": rows}
    os.makedirs(f"{P.OUTPUTS}/m3", exist_ok=True)
    with open(f"{P.OUTPUTS}/m3/estimate_{args.method}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
