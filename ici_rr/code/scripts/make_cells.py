"""Cell lists for scripts/run_queue.py (GOAL.md 3.1 closed-loop val, 5 the test cells).

  python3 scripts/make_cells.py val --models r3 > outputs/cells/val_r3.json
  python3 scripts/make_cells.py m4 > outputs/cells/m4.json

val: 8 training tasks (the two smallest task_index of each suite: 0, 1, 10, 11, 20, 21, 30, 31) x init states 40-44
     per model; results under outputs/val/<model>/<library>/<planner>/<suite>/.
m4 (2,680 trials; the VLA-0 check's 40 are run by scripts/vla0_gate.sh), results under
     outputs/eval/<model>/<library>/<planner>/<suite>/; replan_steps 25; seed 7 (in run_queue). Order:
  1. the held-out cells that are never cut, the models interleaved task by task (S1, S2, O1, O2):
     r3 L1 vlm, r1, r3 L0 vlm, r2 L1 vlm, r3 L1 gt;
  2. the 36 training tasks x init 0-9, interleaved: r3 train vlm, r1, r2 train vlm;
  3. the cells section 4.4 cuts first, last and in reverse cut order: r3 L_all vlm, r3 L_all gt, r2 L_all vlm.
"""

from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "/high_perf_store3/users/fuhu/zero-wam/ici_vla")

from iv.consts import HELD_OUT, IV  # noqa: E402
from iv.tasks import libero_of  # noqa: E402

VAL_TASKS = (0, 1, 10, 11, 20, 21, 30, 31)
HELD_ORDER = ("S1", "S2", "O1", "O2")


def cell(root: str, model: str, library: str, planner: str, task_index: int, init_offset: int, n: int) -> dict:
    suite, tid = libero_of(task_index)
    return {"model": model, "library": library, "planner": planner, "suite": suite, "task_id": tid,
            "task_index": task_index, "init_offset": init_offset, "num_trials": n, "replan_steps": 25,
            "out_dir": str(IV / "outputs" / root / model / library / planner / suite)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["val", "m4"])
    p.add_argument("--models", default="r1,r2,r3")
    a = p.parse_args()
    out = []
    if a.what == "val":
        for m in a.models.split(","):
            lib, pl = ("none", "none") if m == "r1" else ("train", "vlm")
            out += [cell("val", m, lib, pl, t, 40, 5) for t in VAL_TASKS]
    else:
        key_to_ti = {v[0]: k for k, v in HELD_OUT.items()}
        for key in HELD_ORDER:
            t = key_to_ti[key]
            out += [cell("eval", "r3", "L1", "vlm", t, 0, 50), cell("eval", "r1", "none", "none", t, 0, 50),
                    cell("eval", "r3", "L0", "vlm", t, 0, 50), cell("eval", "r2", "L1", "vlm", t, 0, 50),
                    cell("eval", "r3", "L1", "gt", t, 0, 50)]
        train = json.load(open(IV / "data" / "splits.json"))["train_tasks"]
        for t in train:
            out += [cell("eval", "r3", "train", "vlm", t, 0, 10), cell("eval", "r1", "none", "none", t, 0, 10),
                    cell("eval", "r2", "train", "vlm", t, 0, 10)]
        for m, lib, pl in (("r3", "L_all", "vlm"), ("r3", "L_all", "gt"), ("r2", "L_all", "vlm")):
            out += [cell("eval", m, lib, pl, key_to_ti[k], 0, 50) for k in HELD_ORDER]
        assert sum(c["num_trials"] for c in out) == 2680, sum(c["num_trials"] for c in out)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
