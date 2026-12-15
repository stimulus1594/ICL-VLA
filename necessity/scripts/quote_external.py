"""M3: copy the numbers of the existing offline probes that the report quotes (GOAL.md section 1, not recomputed)
into outputs/report/external_probes.json, with their source files, so that every number of the report is in a file
under necessity/outputs.

  demo_swap action probe   demo_swap/outputs/probe/{cf_a2,cf_a2_demo_siglip}.json: MAE of the first 5 predicted
                           actions (env units) with the task's demo (all_task), the paired task's demo (all_mm) and no
                           demo, and the mean change of the prediction against all_task
  video_icl probe          video_icl/outputs/eval/<model>/<seed>/probe.json: the same metrics for true / other_task /
                           masked / shuffled / same_task_other, with and without the instruction
  icl decay                outputs/icl_exploration_20261126/numbers.json gap_training/*: [error with random frames or
                           another task's demo - error with kNN context, tasks where kNN is better, n tasks, p]

  python necessity/scripts/quote_external.py   (no jax; PYTHONPATH must contain necessity/lib)
"""

from __future__ import annotations

import json
import pathlib
import time

import numpy as np

from nec.registry import DS_ROOT, HELD, NE, RUNS, VID_ROOT, ZW


def main() -> None:
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "doc": __doc__, "demo_swap_probe": {}, "video_probe": {},
           "icl_gap_training": {}}
    for m in ("cf_a2", "cf_a2_demo_siglip"):
        src = f"{DS_ROOT}/outputs/probe/{m}.json"
        d = json.load(open(src))
        rec = {"source": src, "checkpoint": d["checkpoint"], "metric": d["metric"], "per_task": {}}
        for n in HELD:
            rec["per_task"][n] = {v: d["tasks"][n]["mean"][v] for v in ("all_task", "all_mm", "no_demo")}
        rec["mean_over_tasks"] = {v: {k: float(np.mean([rec["per_task"][n][v][k] for n in HELD])) for k in ("mae", "change")}
                                  for v in ("all_task", "all_mm", "no_demo")}
        out["demo_swap_probe"][f"{m}_s42"] = rec
    for key, r in RUNS.items():
        if r.family != "V":
            continue
        src = f"{VID_ROOT}/outputs/eval/{r.config}/{r.seed}/probe.json"
        d = json.load(open(src))
        out["video_probe"][key] = {"source": src, "checkpoint": d["checkpoint"], "demo_kind": d["demo_kind"],
                                   "mean_over_tasks": d["mean_over_tasks"],
                                   "per_task": {n: {pm: {v: {k: d["results"][n][pm][v][k] for k in ("mae", "change")}
                                                         for v in d["variants"]} for pm in ("with", "without")}
                                                for n in HELD}}
    src = f"{ZW}/outputs/icl_exploration_20261126/numbers.json"
    nums = json.load(open(src))
    out["icl_gap_training"] = {"source": src, "fields": "[gap, tasks where kNN is better, n tasks, sign-test p]",
                               "values": {k: v for k, v in nums.items() if k.startswith("gap_training/")}}
    p = pathlib.Path(NE, "outputs/report/external_probes.json")
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
