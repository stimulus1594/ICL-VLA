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
  E5.1 data (latent_e51/GOAL.md section 1.3), B0 (no history input), --save_states 1 in every cell; the experiment name is
  the group, so that equal angles of two groups never share a result path:
  e51_curve  L2 curve l2_t<theta>, theta 20, 25, 35, 40, on the 6 L2 tasks, init states 0-49, K = 1 (the only E5.1
             cells with test init states 35-49: they decide the training angles and never enter training data)
  e51_repro  l2_t30 on the 6 L2 tasks, init states 0-9, K = 1 (compared with e50/l2_t30 init state by init state)
  e51_l1     L1 experts l1_bowl_{stove,cabinet,plate} and l1_switch_{stove,drawer} on the group's scene (the
             candidate's instruction, judge instructed), init states 0-34, K = 2
  e51_l2     the training angles of outputs/report/e51_theta.json (written by python -m e51_theta; no file, no cells:
             an error, never a default) on the 6 L2 tasks, init states 0-34: l2_t<theta> (B0 without compensation,
             K = 3) and l2_t<theta>c (compensated expert, K = 2); the B0 cells come first in the list
  E5.1 training and evaluation (latent_e51/GOAL_train.md section 1.6), test scenes, --save_states 1 --seed 7
  --replan_steps 5 in every cell; scene conditions: L1 l1h_<group>_<hidden goal> (bowl, switch: init states 35-49,
  --init_offset 35 --num_trials 15; wine: 0-49, --init_offset 0 --num_trials 50; empty instruction, --l1_judge hidden
  --l1_hidden fixed:<hidden goal>; not l1_<group>_<x>, whose second part is an instruction), L2 l2_t<theta> (the 6 L2
  tasks, init states 35-49, theta = the training and test angles of e51_theta.json, an error without the file):
  e51t_h     e51_h step 9999, --demo history --branches 1 --attempts 4 --save_context 1 (H and R)
  e51t_nh    e51_nh step 9999, --demo history --history none --attempts 4 (NH)
  e51t_b0    B0, --history none --attempts 4 (R0)
  e51t_or    B0, the oracle, --attempts 1: L1 the hidden goal's instruction (judge still hidden) and --save_context 1,
             L2 --compensate 1
  e51t_ca    e51_h step 9999, --demo history --attempts 2 --context_bank outputs/bank/<cell>.json (control a: another
             scene's attempt; the bank file is written by lib/e51_bank.py, no file: an error)
  e51t_cb    as e51t_ca with the bank of the oracle's attempts (control b, L1 only)
  e51t_repro B0 with E5.0's arguments, K = 1, init states 0-4: l1_bowl_empty (vs e50/l1_bowl_empty) and l2_t30 on the
             6 L2 tasks (vs e50/l2_t30)
  e51t_main  the queue order of section 5 after the reproduction: e51t_h, the L1 cells of e51t_or, the other e51t_or,
             e51t_nh, e51t_b0 (wine first in every condition: 50 init states)
  e51t       e51t_main + e51t_ca + e51t_cb (the 192 test cells)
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
# this repository (latent_e51/ll, env.sh's LL_ROOT): results, logs and caches of the cells run here
LL = pathlib.Path(os.environ.get("LL_ROOT", pathlib.Path(__file__).resolve().parents[1]))
# the original libero_latent, read only: the E5.0 and E0.4 results are read from it, nothing is written there
LL_SRC = pathlib.Path(os.environ.get("LL_SRC", ZW / "libero_latent"))
CHECKPOINT = ZW / "contextflow_pi05/outputs/checkpoints/b0/run/29999"
# E7.1: model and checkpoint of each condition (the 10k-step checkpoints, directory 9999)
E71_MODEL = {"h": ("e71_h", LL / "outputs/checkpoints/e71_h/run/9999"),
             "nh": ("e71_nh", LL / "outputs/checkpoints/e71_nh/run/9999"),
             "b0": ("b0", CHECKPOINT)}
E71_INIT_OFFSET, E71_TRIALS = 30, 20
SELECTION = LL_SRC / "outputs/report/e04_selection.json"  # E0.4's result (read only)

L2_TASKS = [("libero_spatial", 6, "TS1"), ("libero_spatial", 4, "TS2"), ("libero_object", 9, "TO1"),
            ("libero_object", 4, "TO2"), ("libero_goal", 8, "put the bowl on the plate"),
            ("libero_goal", 7, "turn on the stove")]
L2_THETAS = [0, 15, 30, 45, 60, 90]
L2_COMP = [45, 90]
HELD = [("libero_spatial", 3, "S1"), ("libero_spatial", 8, "S2"), ("libero_object", 7, "O1"), ("libero_object", 5, "O2")]
SCREEN_TASKS = list(range(0, 90, 3))
# E5.1 (latent_e51/GOAL.md section 1.3): init states (from 0) and K of every group; the L1 groups with training scenes
E51_GROUPS = ("e51_curve", "e51_repro", "e51_l1", "e51_l2")
E51_TRIALS = {"e51_curve": 50, "e51_repro": 10, "e51_l1": 35, "e51_l2": 35}
E51_K = {"e51_curve": 1, "e51_repro": 1, "e51_l1": 2, "e51_l2": 3, "e51_l2c": 2}  # e51_l2c: compensated experts
E51_CURVE_THETAS = [20, 25, 35, 40]
E51_REPRO_THETA = 30
E51_L1_GROUPS = ("bowl", "switch")  # wine is test only (not run here)
THETA_FILE = LL / "outputs/report/e51_theta.json"  # written by python -m e51_theta (GOAL.md section 1.2)
# E5.1 training and evaluation (latent_e51/GOAL_train.md section 1.6)
E51T_CONDS = ("h", "nh", "b0", "or", "ca", "cb")
E51T_GROUPS = tuple(f"e51t_{c}" for c in E51T_CONDS)
E51T_MODEL = {"h": ("e51_h", LL / "outputs/checkpoints/e51_h/run/9999"),
              "nh": ("e51_nh", LL / "outputs/checkpoints/e51_nh/run/9999"),
              "b0": ("b0", CHECKPOINT), "or": ("b0", CHECKPOINT),
              "ca": ("e51_h", LL / "outputs/checkpoints/e51_h/run/9999"),
              "cb": ("e51_h", LL / "outputs/checkpoints/e51_h/run/9999")}
E51T_K = {"h": 4, "nh": 4, "b0": 4, "or": 1, "ca": 2, "cb": 2}
E51T_L1 = ("wine", "bowl", "switch")  # wine first: 50 init states; bowl and switch were trained on
E51T_TRAINED = ("bowl", "switch")
E51T_INITS = {"trained": (35, 15), "wine": (0, 50), "l2": (35, 15)}  # (--init_offset, --num_trials)
BANK_DIR = LL / "outputs/bank"  # context banks of e51t_ca / e51t_cb (lib/e51_bank.py)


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


def e51_train_thetas() -> list[int]:
    """The L2 training angles chosen by the rule of lib/e51_theta.py, from outputs/report/e51_theta.json. Without the
    file (the curve has not decided them yet) this is an error, never a default."""
    if not THETA_FILE.exists():
        raise FileNotFoundError(f"{THETA_FILE} does not exist: run python -m e51_theta after the e51_curve cells "
                                "(latent_e51/GOAL.md section 1.2); the e51_l2 cells have no default angles")
    d = json.loads(THETA_FILE.read_text())
    th = d["train_thetas"]
    if not th or any(not isinstance(t, int) or isinstance(t, bool) or not 0 < t < 90 for t in th) or th != sorted(set(th)):
        raise ValueError(f"{THETA_FILE}: bad train_thetas {th!r}")
    return list(th)


def e51_l1_cells() -> list[str]:
    import latent

    out = []
    for g in E51_L1_GROUPS:
        scene = latent.resolve_group(g)["scene_task_id"]
        out += [f"e51_l1/l1_{g}_{key}/libero_goal/{scene}" for key, _ in latent.GROUPS[g]["candidates"]]
    return out


def e51_l2_cells() -> list[str]:
    th = e51_train_thetas()
    return ([f"e51_l2/l2_t{t:02d}/{s}/{i}" for t in th for s, i, _ in L2_TASKS]
            + [f"e51_l2/l2_t{t:02d}c/{s}/{i}" for t in th for s, i, _ in L2_TASKS])


def e51t_thetas() -> dict[str, list[int]]:
    """The L2 angles of the E5.1 evaluation from outputs/report/e51_theta.json: {"train": [...], "test": [...]}.
    Missing file or bad content: an error, never a default."""
    train = e51_train_thetas()
    d = json.loads(THETA_FILE.read_text())
    test = d.get("test_thetas")
    if d.get("ok") is not True or not test or any(not isinstance(t, int) or isinstance(t, bool) or not 0 < t < 90
                                                   for t in test) or test != sorted(set(test)) or set(test) & set(train):
        raise ValueError(f"{THETA_FILE}: bad test_thetas {test!r} (ok {d.get('ok')!r}, train {train})")
    return {"train": train, "test": list(test)}


def e51t_l2_thetas() -> list[int]:
    th = e51t_thetas()
    return sorted(th["train"] + th["test"])


def e51t_scene_conds(cond: str) -> list[tuple[str, str, int]]:
    """(scene condition, suite, task id) of one E5.1 test condition, L1 first (wine, bowl, switch), then L2 by angle."""
    import latent

    out = []
    groups = E51T_L1
    for g in groups:
        scene = latent.resolve_group(g)["scene_task_id"]
        out += [(f"l1h_{g}_{key}", latent.L1_SUITE, scene) for key, _ in latent.GROUPS[g]["candidates"]]
    if cond != "cb":  # control b (the oracle's successes as context) is L1 only
        out += [(f"l2_t{t:02d}", s, i) for t in e51t_l2_thetas() for s, i, _ in L2_TASKS]
    return out


def e51t_cells(cond: str) -> list[str]:
    if cond not in E51T_CONDS:
        raise ValueError(f"unknown E5.1 test condition {cond!r}")
    return [f"e51t_{cond}/{sc}/{s}/{i}" for sc, s, i in e51t_scene_conds(cond)]


def bank_path(cell: str) -> pathlib.Path:
    """The context bank of a control cell (e51t_ca / e51t_cb): outputs/bank/<cell id>.json."""
    exp, cond, suite, tid = parse(cell)
    if exp not in ("e51t_ca", "e51t_cb"):
        raise ValueError(f"{cell}: only the control cells have a context bank")
    return BANK_DIR / exp / cond / suite / f"task_{tid:02d}.json"


def e51t_inits(cond: str) -> tuple[int, int]:
    """(--init_offset, --num_trials) of a scene condition."""
    m = re.fullmatch(r"l1h_([a-z]+)_([a-z]+)", cond)
    if m:
        return E51T_INITS["wine" if m.group(1) == "wine" else "trained"]
    if re.fullmatch(r"l2_t\d+", cond):
        return E51T_INITS["l2"]
    raise ValueError(f"unknown E5.1 scene condition {cond!r}")


def e51t_args(cell: str) -> tuple[list[str], str, pathlib.Path, int, int]:
    """multi_attempt options, config, checkpoint, init offset and number of init states of an E5.1 test cell."""
    import latent

    exp, cond, suite, tid = parse(cell)
    c = exp[len("e51t_"):]
    if cell not in e51t_cells(c):
        raise ValueError(f"{cell!r} is not a cell of group {exp}")
    config, checkpoint = E51T_MODEL[c]
    offset, n = e51t_inits(cond)
    a: list[str] = []
    m = re.fullmatch(r"l1h_([a-z]+)_([a-z]+)", cond)
    if m:
        g, hidden = m.group(1), m.group(2)
        if hidden not in [k for k, _ in latent.GROUPS[g]["candidates"]]:
            raise ValueError(f"{cell}: {hidden} is not a candidate of {g}")
        a += ["--l1_group", g, "--l1_instruction", hidden if c == "or" else "empty", "--l1_judge", "hidden",
              "--l1_hidden", f"fixed:{hidden}"]
    else:
        a += ["--theta", str(int(cond[4:]))] + (["--compensate", "1"] if c == "or" else [])
    a += ["--attempts", str(E51T_K[c]), "--save_states", "1"]
    if c == "h":
        a += ["--demo", "history", "--branches", "1", "--save_context", "1"]
    elif c == "nh":
        a += ["--demo", "history", "--history", "none"]
    elif c == "b0":
        a += ["--history", "none"]
    elif c == "or":
        a += ["--save_context", "1"] if m else []
    else:  # ca, cb
        bank = bank_path(cell)
        if not bank.exists():
            raise FileNotFoundError(f"{cell}: the context bank {bank} does not exist (python -m e51_bank after the "
                                    "e51t_h and L1 e51t_or cells; there is no fallback to an empty context)")
        a += ["--demo", "history", "--context_bank", str(bank)]
    return a, config, checkpoint, offset, n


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
    if group == "e51_curve":
        return [f"e51_curve/l2_t{t:02d}/{s}/{i}" for t in E51_CURVE_THETAS for s, i, _ in L2_TASKS]
    if group == "e51_repro":
        return [f"e51_repro/l2_t{E51_REPRO_THETA:02d}/{s}/{i}" for s, i, _ in L2_TASKS]
    if group == "e51_l1":
        return e51_l1_cells()
    if group == "e51_l2":
        return e51_l2_cells()
    if group == "e51_phase1":  # GOAL.md section 5: the L1 cells first (70 attempts each, the longest), then repro, curve
        return cells("e51_l1") + cells("e51_repro") + cells("e51_curve")
    if group in E51T_GROUPS:
        return e51t_cells(group[len("e51t_"):])
    if group == "e51t_repro":
        return ["e51t_repro/l1_bowl_empty/libero_goal/1"] + [f"e51t_repro/l2_t30/{s}/{i}" for s, i, _ in L2_TASKS]
    if group == "e51t_main":  # GOAL_train.md section 5: H first (the longest), the oracle's L1 cells, the rest
        orc = e51t_cells("or")
        return (e51t_cells("h") + [c for c in orc if "/l1h_" in c] + [c for c in orc if "/l1h_" not in c]
                + e51t_cells("nh") + e51t_cells("b0"))
    if group == "e51t":
        return cells("e51t_main") + e51t_cells("ca") + e51t_cells("cb")
    raise ValueError(f"unknown cell group {group!r}")


def parse(cell: str) -> tuple[str, str, str, int]:
    exp, cond, suite, tid = cell.split("/")
    return exp, cond, suite, int(tid)


def result_path(cell: str) -> pathlib.Path:
    exp, cond, suite, tid = parse(cell)
    return LL / "outputs/eval" / exp / cond / suite / f"task_{tid:02d}.json"


def cell_args(cell: str) -> list[str]:
    exp, cond, suite, tid = parse(cell)
    if exp in E51T_GROUPS:  # E5.1 test cells: their own condition names (l1h_..., l2_t...)
        a, config, checkpoint, offset, n = e51t_args(cell)
        return a + ["--policy", "contextflow", "--config", config, "--checkpoint", str(checkpoint), "--suite", suite,
                    "--task_ids", str(tid), "--exclude", "", "--num_trials", str(n), "--init_offset", str(offset),
                    "--seed", "7", "--replan_steps", "5", "--out_dir", str(result_path(cell).parent)]
    if exp == "e51t_repro" and cell not in cells("e51t_repro"):
        raise ValueError(f"{cell!r} is not a cell of group e51t_repro")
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
    elif exp == "e51t_repro":  # E5.0's cells (e50/l1_bowl_empty, e50/l2_t30) with K = 1 on init states 0-4
        n = 5
        a += ["--attempts", "1"]
    elif exp in E51_GROUPS:
        if cell not in cells(exp):  # e51_l2: only the training angles of e51_theta.json (error without the file)
            raise ValueError(f"{cell!r} is not a cell of group {exp}")
        n = E51_TRIALS[exp]
        k = E51_K["e51_l2c" if exp == "e51_l2" and cond.endswith("c") else exp]
        if exp == "e51_l1":
            a += ["--l1_judge", "instructed"]
        a += ["--attempts", str(k), "--save_states", "1"]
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
