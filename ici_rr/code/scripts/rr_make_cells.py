"""ici_rr cell files (ici_rr/GOAL.md 3.2, 3.3): one outputs/cells/<group>.json per group, 16 cells each, in this order:
the 8 init_offset-40 cells by task_index 0, 1, 10, 11, 20, 21, 30, 31, then the 8 init_offset-45 cells in the same
order (5 trials each, replan 25). out_dir = $RC/outputs/rr/<group>/i<init_offset>/<suite>. Also writes
outputs/cells/groups.json (model, library, planner, policy checkpoint, encoder, --threshold of every group).

  python3 scripts/rr_make_cells.py
"""

from __future__ import annotations

import json
import pathlib

RC = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ici_rr/code")
IV0 = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ici_vla")
VAL_TASKS = (0, 1, 10, 11, 20, 21, 30, 31)
R3 = str(IV0 / "outputs" / "policy" / "r3" / "step_4000")
R1 = str(IV0 / "outputs" / "policy" / "r1" / "step_4000")
ENC = str(IV0 / "outputs" / "retriever" / "round_1")
# GOAL.md 3.2; run order (3.3): M1 b0, r1; M2 a, a0, b, c
GROUPS = {
    "b0": {"model": "r3", "library": "train", "planner": "vlm", "threshold": 0.65},
    "r1": {"model": "r1", "library": "none", "planner": "none", "threshold": 0.65},
    "a": {"model": "r3", "library": "train", "planner": "gt", "threshold": 1.01},
    "a0": {"model": "r3", "library": "train", "planner": "gt", "threshold": 0.65},
    "b": {"model": "r3", "library": "train", "planner": "vlm", "threshold": 1.01},
    "c": {"model": "r3", "library": "train", "planner": "vlm", "threshold": 0.9062889431437331},
}


def main() -> None:
    tm = json.load(open(RC / "data" / "task_map.json"))
    libero_of = {t["task_index"]: (t["suite"], t["task_id"]) for t in tm}
    out_root = RC / "outputs" / "cells"
    out_root.mkdir(parents=True, exist_ok=True)
    groups = {}
    for g, s in GROUPS.items():
        cells = []
        for off in (40, 45):
            for ti in VAL_TASKS:
                suite, tid = libero_of[ti]
                cells.append({"model": s["model"], "library": s["library"], "planner": s["planner"], "suite": suite,
                              "task_id": tid, "task_index": ti, "init_offset": off, "num_trials": 5,
                              "replan_steps": 25, "out_dir": str(RC / "outputs" / "rr" / g / f"i{off}" / suite)})
        assert len(cells) == 16 and sum(c["num_trials"] for c in cells) == 80
        json.dump(cells, open(out_root / f"{g}.json", "w"), indent=1)
        groups[g] = dict(s, policy=f"{s['model']}={R1 if s['model'] == 'r1' else R3}",
                         encoder=None if s["model"] == "r1" else ENC, cells=str(out_root / f"{g}.json"))
    json.dump(groups, open(out_root / "groups.json", "w"), indent=1)
    print(json.dumps(groups, indent=1))


if __name__ == "__main__":
    main()
