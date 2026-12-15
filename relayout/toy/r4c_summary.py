"""Summary of the two-dimensional model's two-way-memory and task-scene runs (PROGRESS.md 2026-12-03): unseen-task
success (none / shift / swap, %) per seed, the mean, and for task-scene runs the share of first grasps at the target of
the most similar training scene (picked_mate_first).

  python toy/r4c_summary.py [--json toy/runs/r4c_summary.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re

RUNS = pathlib.Path(__file__).resolve().parent / "runs"
GROUPS = [
    ("shapepool_fixmix0.4", "random looks, shared shape from the training targets (v5 analogue)"),
    ("shapepool_absent_fixmix0.4", "same, unseen tasks' objects absent from training"),
    ("bankpool_fixmix0.4", "bank looks, never a held-out look on a target (v4 / v5 texture rule)"),
    ("banktex_fixmix0.4", "bank looks, held-out looks allowed on targets"),
    ("bankheld_fixmix0.4", "bank looks allowed + held-out shared shape with p 0.02 (v5-held analogue)"),
    ("shapesame_fixmix0.4", "random looks, shared shape from all 12 objects"),
    ("tsfix", "task scenes, fixed features, no re-drawing"),
    ("tsmix0.4", "task scenes, 40% of pairs re-drawn"),
    ("tsmix0.4_shuf0.4", "task scenes, 40% re-drawn, 40% shuffled scenes"),
    ("tsmix0.4_shuf1.0", "task scenes, 40% re-drawn, all scenes shuffled"),
]


def load(prefix: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(RUNS / f"{prefix}_s*_10k.json"))):
        if not re.fullmatch(re.escape(prefix) + r"_s\d+_10k\.json", pathlib.Path(f).name):
            continue
        e = json.loads(pathlib.Path(f).read_text())["evals"][-1]
        r = {"seed": int(re.search(r"_s(\d+)_10k", f).group(1)), "train_none": e["train_tasks/none"]["success"]}
        for c in ("none", "shift", "swap"):
            r[c] = e[f"held_tasks/{c}"]["success"]
        if "picked_mate_first" in e["held_tasks/none"]:
            r["mate_first"] = e["held_tasks/none"]["picked_mate_first"]
            r["target_first"] = e["held_tasks/none"]["picked_target_first"]
        out.append(r)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", default=None)
    a = p.parse_args()
    res = {}
    for prefix, desc in GROUPS:
        rs = load(prefix)
        if not rs:
            continue
        mean = {k: sum(r[k] for r in rs) / len(rs) for k in ("none", "shift", "swap", "train_none")}
        line = "; ".join(f"s{r['seed']} {100 * r['none']:.1f}/{100 * r['shift']:.1f}/{100 * r['swap']:.1f}"
                         + (f" (mate {100 * r['mate_first']:.0f}%)" if "mate_first" in r else "") for r in rs)
        print(f"{prefix:28s} mean none {100 * mean['none']:5.1f}  train {100 * mean['train_none']:5.1f} | {line}  [{desc}]")
        res[prefix] = {"desc": desc, "runs": rs, "mean": mean}
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
