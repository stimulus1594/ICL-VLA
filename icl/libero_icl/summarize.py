"""Summarize LIBERO eval results (task_XX.json files written by eval_libero.py).

  python -m libero_icl.summarize icl/outputs/eval/<run> [icl/outputs/eval/<run2> ...] [--subset 20,22,...]

Prints per-task successes side by side and the overall success rate of every run, plus the rate on the tasks where
`--ref` (default: the first run) has at least one success (the task filter of arXiv:2610.05492).
"""

from __future__ import annotations

import argparse
import json
import pathlib


def load(run_dir: str) -> dict[int, dict]:
    out = {}
    for f in sorted(pathlib.Path(run_dir).glob("task_*.json")):
        r = json.loads(f.read_text())
        out[r["task_id"]] = r
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--ref", type=int, default=0, help="index of the run that defines the >=1-success task subset")
    p.add_argument("--json", default=None, help="write the summary table to this file")
    args = p.parse_args()
    runs = [load(r) for r in args.runs]
    names = [pathlib.Path(r).name for r in args.runs]
    tasks = sorted(set().union(*[r.keys() for r in runs]))
    width = max(12, *(len(n) for n in names))
    print("task  " + "  ".join(f"{n:>{width}}" for n in names) + "  prompt")
    for t in tasks:
        cells = []
        for r in runs:
            cells.append(f"{r[t]['num_success']:>{width - 3}}/{r[t]['num_trials']:<2}" if t in r else f"{'-':>{width}}")
        prompt = next(r[t]["prompt"] for r in runs if t in r)
        print(f"{t:>4}  " + "  ".join(cells) + f"  {prompt}")
    summary = {}
    ref_subset = [t for t in tasks if t in runs[args.ref] and runs[args.ref][t]["num_success"] > 0]
    for name, r in zip(names, runs, strict=True):
        succ = sum(x["num_success"] for x in r.values())
        trials = sum(x["num_trials"] for x in r.values())
        sub = [t for t in ref_subset if t in r]
        s_succ = sum(r[t]["num_success"] for t in sub)
        s_trials = sum(r[t]["num_trials"] for t in sub)
        summary[name] = {"tasks": len(r), "success": succ, "trials": trials, "rate": succ / max(trials, 1),
                         "subset_tasks": len(sub), "subset_rate": s_succ / max(s_trials, 1)}
        print(f"{name}: {succ}/{trials} = {100 * succ / max(trials, 1):.1f}% over {len(r)} tasks; "
              f"on the {len(sub)} tasks where {names[args.ref]} succeeds at least once: {100 * s_succ / max(s_trials, 1):.1f}%")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(summary, indent=1))
    # Paired comparison of every run against the reference on the same (task, init state) trials.
    ref = runs[args.ref]
    for name, r in zip(names, runs, strict=True):
        if r is ref:
            continue
        n10 = n01 = 0
        for t in set(ref) & set(r):
            a = {tr["init_state"]: tr["success"] for tr in ref[t]["trials"]}
            b = {tr["init_state"]: tr["success"] for tr in r[t]["trials"]}
            for i in set(a) & set(b):
                n10 += a[i] and not b[i]
                n01 += b[i] and not a[i]
        print(f"McNemar {names[args.ref]} vs {name}: only-{names[args.ref]} {n10}, only-{name} {n01}, "
              f"exact p = {mcnemar_exact(n10, n01):.4g}")
    for name, r in zip(names, runs, strict=True):
        retrieval_stats(name, r)


def retrieval_stats(name: str, run: dict[int, dict]) -> None:
    """On-policy retrieval statistics from the per-inference retrieval logs (eval_libero --save_retrieval 1)."""
    same, total, weights, dists = 0, 0, [], []
    for t, r in run.items():
        for tr in r["trials"]:
            for inf in tr.get("retrieval") or []:
                for task_id, _ep, _step in inf.get("retrieved", []):
                    same += task_id == t
                    total += 1
                dists.append(inf.get("query_distance", float("nan")))
                weights.append(inf.get("interp_weight", 0.0))
    if total:
        import numpy as np

        print(f"{name}: on-policy same-task retrieval {100 * same / total:.1f}% of {total} retrieved frames; "
              f"normalized query distance median {np.nanmedian(dists):.3f}; mean interpolation weight {np.mean(weights):.4f}")


def mcnemar_exact(n10: int, n01: int) -> float:
    """Two-sided exact McNemar test (binomial test on the discordant pairs)."""
    from math import comb

    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


if __name__ == "__main__":
    main()
