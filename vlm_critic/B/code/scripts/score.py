"""Metrics of B's methods with A's vc.score (vlm_critic/GOAL.md 3.6, 5.5): predictions from outputs/predictions/<method>/,
metrics to outputs/metrics/<method>.json (or --out).

  python scripts/score.py --methods sft_demo sft_x [--sets demo_gx branch] [--n_boot 1000] [--pred_root ...]

Before M4 only val predictions exist, so only val metrics come out (vc.score skips roles without predictions). The
guard is 'val' (no test predictions, nothing of A's outputs), 'test' with --test, 'm5' with --m5.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=None)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--pred_root", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--m5", action="store_true")
    args = ap.parse_args()
    from vcb import guard
    from vcb import paths as P

    guard.install("m5" if args.m5 else "test" if args.test else "val")
    from vc import queries as Q
    from vc import score as SC

    root = args.pred_root or P.PREDICTIONS
    out_dir = args.out_dir or P.METRICS
    vc_ver = subprocess.run(["git", "-C", P.VC_CODE, "describe", "--tags", "--always", "--dirty"], capture_output=True,
                            text=True).stdout.strip()
    for m in args.methods:
        res = SC.score_method(m, sets=tuple(args.sets) if args.sets else Q.SETS, root=root, n_boot=args.n_boot)
        res["vc_version"] = vc_ver
        res["pred_root"] = root
        path = SC.write_metrics(res, f"{out_dir}/{m}.json")
        print(m, "->", path)
        for s, sres in res["sets"].items():
            for role, r in sres["roles"].items():
                brief = {k: (v["value"] if isinstance(v, dict) and "value" in v else v) for k, v in r.items()
                         if k in ("auc_end", "auc_first", "f1@10", "f1@5", "rho", "fork_rank")}
                print(f"  {s} {role}: {json.dumps(brief)}  theta_sub={sres.get('theta_sub')} "
                      f"theta_done={sres.get('theta_done')}")


if __name__ == "__main__":
    main()
