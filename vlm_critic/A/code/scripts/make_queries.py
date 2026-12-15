"""Write the query files data/queries/<set>_<role>_<type>.jsonl (vc.queries) and a summary.

  python scripts/make_queries.py --sets demo_gx branch       # stage 1
  python scripts/make_queries.py --sets rollout              # stage 2 (after the rollout episodes are indexed)
"""

from __future__ import annotations

import argparse
import json
import os

from vc import episodes as E
from vc import paths as P
from vc import queries as Q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", choices=Q.SETS, required=True)
    args = ap.parse_args()
    eps = list(E.load())
    summary_path = f"{P.QUERIES}/summary.json"
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    for s in args.sets:
        qs = {"demo_gx": Q.demo_gx, "branch": Q.branch, "rollout": Q.rollout}[s](eps)
        info = Q.write_set(s, qs)
        summary.update(info)
        for k, v in info.items():
            print(k, v, flush=True)
    with open(summary_path, "w") as f:
        json.dump(dict(sorted(summary.items())), f, indent=1)


if __name__ == "__main__":
    main()
