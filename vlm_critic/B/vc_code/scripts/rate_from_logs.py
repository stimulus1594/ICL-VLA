"""Per-GPU throughput of a run from its worker logs (run_vlm.py: '[m] N queries, ... -> .../<file>.shardNN.jsonl' then
'[m] n/N in Ts (r q/s)'; run_robometer.py: '<file>: n/N in Ts (r q/s)'): for every worker and query file the last
progress line, averaged per query type. Prints 'done=<r> sub=<r>' for estimate_time.py --rate.

  python scripts/rate_from_logs.py outputs/predictions/_runs/zs_sole_speed
"""

from __future__ import annotations

import glob
import re
import sys


def rates(d: str) -> dict[str, float]:
    per: dict[str, list[float]] = {}
    for p in glob.glob(f"{d}/worker*.log"):
        last: dict[str, float] = {}
        cur = None
        for line in open(p, errors="replace"):
            m = re.search(r"-> .*_(done|sub|gvl)\.shard\d+\.jsonl", line)
            if m:
                cur = m.group(1)
                continue
            m = re.search(r"(?:^|\] |\b)(?:(\w+_(?:val|test_seen|test_unseen)_(done|sub|gvl)): )?(\d+)/(\d+) in (\d+)s \(([\d.]+) q/s\)", line)
            if m:
                qt = m.group(2) or cur
                if qt and int(m.group(4)) >= 100:
                    last[qt] = float(m.group(6))
        for k, v in last.items():
            per.setdefault(k, []).append(v)
    return {k: sum(v) / len(v) for k, v in per.items()}


if __name__ == "__main__":
    r = rates(sys.argv[1])
    print(" ".join(f"{k}={v:.3f}" for k, v in sorted(r.items())))
