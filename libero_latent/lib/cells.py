"""Evaluation cells of libero_latent (GOAL.md sections 4.4, 5.1, 5.2). A cell is one multi_attempt process for one task;
its id is the result path under outputs/eval without the file name: EXP/COND/SUITE/TASK_ID, result
outputs/eval/EXP/COND/SUITE/task_XX.json.

  smoke      GPU smoke tests of M1: O2 init states 0-4, K = 2 (smoke/k2); L1 bowl, empty instruction, init states 0-1
             (smoke/l1_bowl_empty); L2 theta 45 and its compensated expert on TS1, init state 0 (smoke/l2_t45, l2_t45c)
  e50        E5.0: L1 experts (l1_<group>_<candidate>, 7 cells) and empty instruction (l1_<group>_empty, 3 cells) on the
             group's scene; L2 curve l2_t<theta> for theta 0, 15, 30, 45, 60, 90 and compensated experts l2_t45c, l2_t90c
             on TS1, TS2, TO1, TO2 and LIBERO-Goal "put the bowl on the plate" / "turn on the stove" (48 cells);
             50 init states, K = 1
  e04_screen E0.4 screening: LIBERO-90 tasks 0, 3, ..., 87, init states 0-9, K = 1 (e04_screen/k1)
  e04        E0.4: the 10 selected LIBERO-90 tasks (outputs/report/e04_selection.json), init states 0-29, and the 4
             held-out tasks S1, S2, O1, O2, init states 0-49; K = 4, --save_states 1 (e04/k4)
  e71        E7.1 (GOAL_e71.md section 1.5): the 10 E0.4 tasks, test init states 30-49 (--init_offset 30 --num_trials 20),
             K = 4, --save_states 1, three conditions:
               h   e71_h step 9999, --demo history --branches 1 (attempt 1 shared, then the history and no_history
                   branches: H and R)
               nh  e71_nh step 9999, --demo history --history none (NH, the context is always empty)
               b0  B0, --history none (R0)
  e71_repro  E0.4 task 6, init states 0-4, K = 1, B0, with the E7.1 code (GOAL_e71.md section 6, M5)
Every cell: --policy contextflow, --exclude "" --seed 7 --replan_steps 5, texture colour fix (inside multi_attempt);
B0 (--config b0, checkpoint b0/run/29999) and --init_offset 0 unless the group says otherwise.

  python -m cells list GROUP...     cell ids
  python -m cells args CELL         the multi_attempt arguments of a cell, one per line
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import re
import sys

ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
LL = ZW / "libero_latent"
CHECKPOINT = ZW / "contextflow_pi05/outputs/checkpoints/b0/run/29999"
# E7.1: model and checkpoint of each condition (the 10k-step checkpoints, directory 9999)
E71_MODEL = {"h": ("e71_h", LL / "outputs/checkpoints/e71_h/run/9999"),
             "nh": ("e71_nh", LL / "outputs/checkpoints/e71_nh/run/9999"),
             "b0": ("b0", CHECKPOINT)}
E71_INIT_OFFSET, E71_TRIALS = 30, 20
SELECTION = LL / "outputs/report/e04_selection.json"

L2_TASKS = [("libero_spatial", 6, "TS1"), ("libero_spatial", 4, "TS2"), ("libero_object", 9, "TO1"),
            ("libero_object", 4, "TO2"), ("libero_goal", 8, "put the bowl on the plate"),
            ("libero_goal", 7, "turn on the stove")]
L2_THETAS = [0, 15, 30, 45, 60, 90]
L2_COMP = [45, 90]
HELD = [("libero_spatial", 3, "S1"), ("libero_spatial", 8, "S2"), ("libero_object", 7, "O1"), ("libero_object", 5, "O2")]
SCREEN_TASKS = list(range(0, 90, 3))


def l1_cells() -> list[str]:
    import latent

    out = []
    for g, spec in latent.GROUPS.items():
        scene = latent.resolve_group(g)["scene_task_id"]
        out += [f"e50/l1_{g}_{key}/libero_goal/{scene}" for key, _ in spec["candidates"]]
    for g in latent.GROUPS:
        out.append(f"e50/l1_{g}_empty/libero_goal/{latent.resolve_group(g)['scene_task_id']}")
    return out


def l2_cells() -> list[str]:
    out = [f"e50/l2_t{t:02d}/{s}/{i}" for t in L2_THETAS for s, i, _ in L2_TASKS]
    return out + [f"e50/l2_t{t:02d}c/{s}/{i}" for t in L2_COMP for s, i, _ in L2_TASKS]


def selection() -> list[int]:
    return [int(t) for t in json.loads(SELECTION.read_text())["selected"]]


def cells(group: str) -> list[str]:
    if group == "smoke":
        return ["smoke/k2/libero_object/5", "smoke/l1_bowl_empty/libero_goal/1", "smoke/l2_t45/libero_spatial/6",
                "smoke/l2_t45c/libero_spatial/6"]
    if group == "e50":
        return l1_cells() + l2_cells()
    if group == "e50_l1":
        return l1_cells()
    if group == "e50_l2":
        return l2_cells()
    if group == "e04_screen":
        return [f"e04_screen/k1/libero_90/{t}" for t in SCREEN_TASKS]
    if group == "e04_held":
        return [f"e04/k4/{s}/{i}" for s, i, _ in HELD]
    if group == "e04_l90":
        return [f"e04/k4/libero_90/{t}" for t in selection()]
    if group == "e04":
        return cells("e04_held") + cells("e04_l90")
    if group == "e71":
        return [f"e71/{c}/libero_90/{t}" for c in E71_MODEL for t in selection()]
    if group == "e71_repro":
        return ["e71_repro/k1/libero_90/6"]
    raise ValueError(f"unknown cell group {group!r}")


def parse(cell: str) -> tuple[str, str, str, int]:
    exp, cond, suite, tid = cell.split("/")
    return exp, cond, suite, int(tid)


def result_path(cell: str) -> pathlib.Path:
    exp, cond, suite, tid = parse(cell)
    return LL / "outputs/eval" / exp / cond / suite / f"task_{tid:02d}.json"


def cell_args(cell: str) -> list[str]:
    exp, cond, suite, tid = parse(cell)
    a: list[str] = []
    config, checkpoint, offset = "b0", CHECKPOINT, 0
    m = re.fullmatch(r"l1_([a-z]+)_([a-z]+)", cond)
    if m:
        a += ["--l1_group", m.group(1), "--l1_instruction", m.group(2)]
    m = re.fullmatch(r"l2_t(\d+)(c?)", cond)
    if m:
        a += ["--theta", str(int(m.group(1)))] + (["--compensate", "1"] if m.group(2) else [])
    if exp == "smoke":
        n = {"k2": 5, "l1_bowl_empty": 2}.get(cond, 1)
        a += ["--attempts", "2" if cond == "k2" else "1"]
    elif exp == "e50":
        n = 50
        a += ["--attempts", "1"]
    elif exp == "e04_screen":
        n = 10
        a += ["--attempts", "1"]
    elif exp == "e04":
        n = 30 if suite == "libero_90" else 50
        a += ["--attempts", "4", "--save_states", "1"]
    elif exp == "e71":
        if cond not in E71_MODEL or suite != "libero_90":
            raise ValueError(f"unknown E7.1 cell {cell!r}")
        n, offset = E71_TRIALS, E71_INIT_OFFSET
        config, checkpoint = E71_MODEL[cond]
        a += ["--attempts", "4", "--save_states", "1"]
        a += {"h": ["--branches", "1", "--demo", "history"], "nh": ["--history", "none", "--demo", "history"],
              "b0": ["--history", "none"]}[cond]
    elif exp == "e71_repro":
        if cond != "k1":
            raise ValueError(f"unknown condition {cond!r}")
        n = 5
        a += ["--attempts", "1"]
    else:
        raise ValueError(f"unknown experiment {exp!r}")
    if not (m or cond.startswith("l1_") or cond in ("k1", "k2", "k4") or exp == "e71"):
        raise ValueError(f"unknown condition {cond!r}")
    a += ["--policy", "contextflow", "--config", config, "--checkpoint", str(checkpoint), "--suite", suite,
          "--task_ids", str(tid), "--exclude", "", "--num_trials", str(n), "--init_offset", str(offset), "--seed", "7",
          "--replan_steps", "5", "--out_dir", str(result_path(cell).parent)]
    return a


def main(argv: list[str]) -> None:
    # LIBERO and robosuite print to stdout when imported; keep stdout for the answer only
    with contextlib.redirect_stdout(sys.stderr):
        if argv[0] == "list":
            out = [c for g in argv[1:] for c in cells(g)]
        elif argv[0] == "args":
            out = cell_args(argv[1])
        elif argv[0] == "result":
            out = [str(result_path(argv[1]))]
        else:
            raise SystemExit(__doc__)
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
