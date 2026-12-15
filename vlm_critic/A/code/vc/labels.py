"""Subtask labels, done / sub labels and subtask texts (vlm_critic/GOAL.md 1.4, 3.2, 3.3, 3.4).

Frames and steps
  hdf5      the labels of embodied_icl (eicl.libero_subtasks, outputs/subtasks/libero_raw) are simulator-state steps; step e
            is the e-th recorded state and obs[t] is recorded after action t, so the frame of step e is obs[e - 1]
            (reports/libero_subtasks_viz_20261205/REPORT.md line 41). Episode frame f is obs[f].
  rollout   the StepLabeler outputs are recorded on the frame's own simulation state: event frames are frame numbers.

Rollout subtasks (GOAL.md 3.2), one rule for successes and failures: "grasp X" ends at the frame where the first grasp
run of X starts (StepLabeler grasp flags, runs of at least 3 frames, runs closer than 10 frames merged, as in eicl);
every other subtask as in eicl: the frame from which its predicate is true until the end of the episode; implicit steps
are the task's canonical_implicit of its hdf5 labels. eicl itself (demos) uses the last grasp run before the placement.

Subtask texts: fixed rules from the name (subtask_text), e.g. "in milk_1 basket_1_contain_region" -> "the milk is in the
basket". An object gets its instance number only when another instance of the same object appears in the task's
subtask names (e.g. "black bowl 1" and "black bowl 2" in the stacking tasks).
"""

from __future__ import annotations

import functools
import json
import re

import numpy as np

from vc import paths as P

GRASP_MIN_STEPS = 3   # eicl.libero_subtasks.MIN_GRASP_STEPS
GRASP_MERGE_GAP = 10  # eicl.libero_subtasks.MERGE_GAP


@functools.lru_cache(maxsize=None)
def task_labels(suite: str, task: str) -> dict:
    with open(f"{P.SUBTASK_ROOT}/{suite}/{task}.json") as f:
        return json.load(f)


def demo_label(suite: str, task: str, demo: int) -> dict:
    """{T, success, success_any, names, end_steps, end_frames} of an hdf5 demo (end_frames = end_steps - 1)."""
    d = task_labels(suite, task)["demos"][f"demo_{demo}"]
    names = [s["name"] for s in d["subtasks"]]
    ends = [int(s["end"]) for s in d["subtasks"]]
    return {"T": int(d["T"]), "success": bool(d["success"]), "success_any": bool(d["success_any"]), "names": names,
            "end_steps": ends, "end_frames": [e - 1 for e in ends]}


def progress_from_ends(n_frames: int, ends: list[int]) -> np.ndarray:
    """Label progress in [0, 1] per frame from subtask end frames: eicl.libero_subtasks.progress_from_subtasks (also
    critic's crit.data.progress_from_subtasks) with consecutive subtasks [previous end, end)."""
    p = np.zeros(n_frames, dtype=np.float32)
    M = len(ends)
    if M == 0:
        return p
    start = 0
    for k, e in enumerate(ends):
        if e > start:
            p[start:e] = (k + (np.arange(start, e) - start) / (e - start)) / M
        start = max(start, e)
    p[ends[-1]:] = 1.0
    return p


# ---------------------------------------------------------------------------------------------------------------------
# rollouts

def grasp_runs(flags: np.ndarray) -> list[list[int]]:
    """eicl.libero_subtasks._intervals(flags, MIN_GRASP_STEPS) with its merge gap (runs as [start, end))."""
    from eicl.libero_subtasks import _intervals

    return _intervals(np.asarray(flags, bool), GRASP_MIN_STEPS, GRASP_MERGE_GAP)


def rollout_events(goal, moved, tracked, preds, grasps, aux, rule: str = "first") -> dict:
    """Events of one rollout from its recorded StepLabeler outputs. rule 'first' (GOAL.md 3.2): grasp X ends at the
    start of X's first grasp run, for successes and failures alike; rule 'eicl': eicl.libero_subtasks.demo_events
    unchanged (the last grasp run that starts before the placement, only for placements that happened)."""
    from eicl.libero_subtasks import PLACE_PREDICATES, demo_events

    preds, grasps, aux = (np.asarray(x, bool) for x in (preds, grasps, aux))
    F = preds.shape[0]
    ev = demo_events([list(g) for g in goal], list(moved), [list(a) for a in tracked], preds,
                     grasps.reshape(F, len(moved)), aux.reshape(F, len(tracked)))
    if rule == "eicl":
        return ev
    runs = ev["grasps"]
    events = [e for e in ev["events"] if e[2] != "grasp"]
    for i, s in enumerate(goal):
        d = ev["pred_done"][i]
        if d == 0:  # already true at the first frame: no subtask (as in eicl)
            continue
        if s[0].lower() in PLACE_PREDICATES and s[1] in runs and runs[s[1]]:
            events.append([int(runs[s[1]][0][0]), f"grasp {s[1]}", "grasp"])
    events.sort(key=lambda e: e[0])
    return {**ev, "events": events}


def rollout_subtasks(rec_meta: dict, preds, grasps, aux, canonical_implicit: list[str], rule: str = "first") -> list[dict]:
    from eicl.libero_subtasks import assemble_subtasks

    ev = rollout_events(rec_meta["goal_predicates"], rec_meta["moved_objects"], rec_meta["tracked_implicit"], preds,
                        grasps, aux, rule)
    return assemble_subtasks(ev["events"], set(canonical_implicit))


# ---------------------------------------------------------------------------------------------------------------------
# subtask texts

OBJECT = {
    "akita_black_bowl": "black bowl", "alphabet_soup": "alphabet soup", "bbq_sauce": "bbq sauce",
    "black_book": "black book", "butter": "butter", "chefmate_8_frypan": "frying pan",
    "chocolate_pudding": "chocolate pudding", "cream_cheese": "cream cheese", "ketchup": "ketchup", "milk": "milk",
    "moka_pot": "moka pot", "new_salad_dressing": "salad dressing", "salad_dressing": "salad dressing",
    "orange_juice": "orange juice", "plate": "plate", "porcelain_mug": "white mug", "red_coffee_mug": "red coffee mug",
    "tomato_sauce": "tomato sauce", "white_bowl": "white bowl", "white_yellow_mug": "white and yellow mug",
    "wine_bottle": "wine bottle", "yellow_book": "yellow book",
}
# target regions of in / on: the phrase after "is"
PLACE_REGION = {
    "basket_1_contain_region": "in the basket",
    "desk_caddy_1_back_contain_region": "in the back compartment of the caddy",
    "desk_caddy_1_front_contain_region": "in the front compartment of the caddy",
    "desk_caddy_1_left_contain_region": "in the left compartment of the caddy",
    "desk_caddy_1_right_contain_region": "in the right compartment of the caddy",
    "flat_stove_1_cook_region": "on the stove",
    "kitchen_table_plate_right_region": "to the right of the plate",
    "kitchen_table_porcelain_mug_front_region": "in front of the white mug",
    "living_room_table_plate_left_region": "to the left of the plate",
    "living_room_table_plate_right_region": "to the right of the plate",
    "main_table_stove_front_region": "in front of the stove",
    "microwave_1_heating_region": "in the microwave",
    "study_table_desk_caddy_right_region": "to the right of the caddy",
    "white_cabinet_1_bottom_region": "in the bottom drawer of the white cabinet",
    "white_cabinet_1_top_region": "in the top drawer of the white cabinet",
    "white_cabinet_1_top_side": "on top of the white cabinet",
    "wine_rack_1_top_region": "on the wine rack",
    "wooden_cabinet_1_bottom_region": "in the bottom drawer of the cabinet",
    "wooden_cabinet_1_middle_region": "in the middle drawer of the cabinet",
    "wooden_cabinet_1_top_region": "in the top drawer of the cabinet",
    "wooden_cabinet_1_top_side": "on top of the cabinet",
    "wooden_tray_1_contain_region": "in the tray",
    "wooden_two_layer_shelf_1_bottom_region": "on the bottom layer of the shelf",
    "wooden_two_layer_shelf_1_top_region": "on the top layer of the shelf",
    "wooden_two_layer_shelf_1_top_side": "on top of the shelf",
}
# articulated things of open / close / turnon / turnoff
FIXTURE = {
    "flat_stove_1": "the stove", "flat_stove_1_cook_region": "the stove", "microwave_1": "the microwave",
    "microwave_1_heating_region": "the microwave",
    "white_cabinet_1_bottom_region": "the bottom drawer of the white cabinet",
    "white_cabinet_1_top_region": "the top drawer of the white cabinet",
    "wooden_cabinet_1_bottom_region": "the bottom drawer of the cabinet",
    "wooden_cabinet_1_middle_region": "the middle drawer of the cabinet",
    "wooden_cabinet_1_top_region": "the top drawer of the cabinet",
}
STATE = {"open": "is open", "close": "is closed", "turnon": "is turned on", "turnoff": "is turned off"}


def _split_instance(name: str) -> tuple[str, int | None]:
    m = re.fullmatch(r"(.+)_(\d+)", name)
    return (m.group(1), int(m.group(2))) if m else (name, None)


def object_phrase(name: str, task_objects: set[str] | frozenset = frozenset()) -> str:
    """'akita_black_bowl_2' -> 'the black bowl 2' if another black bowl is among task_objects, else 'the black bowl'."""
    base, n = _split_instance(name)
    if base not in OBJECT:
        raise KeyError(f"no phrase for object {name!r}")
    same = {o for o in task_objects if _split_instance(o)[0] == base}
    return f"the {OBJECT[base]}" + (f" {n}" if n is not None and len(same | {name}) > 1 else "")


def subtask_objects(names) -> set[str]:
    """Objects named by a task's subtask names (movers of grasp / in / on, and objects used as on-targets)."""
    out = set()
    for nm in names:
        p = nm.split()
        if p[0] in ("grasp", "in", "on"):
            out.add(p[1])
        if p[0] in ("in", "on") and p[2] not in PLACE_REGION:
            out.add(p[2])
    return out


def subtask_text(name: str, task_names=()) -> str:
    """The English statement of a subtask that is true once the subtask is completed."""
    objs = subtask_objects(set(task_names) | {name})
    p = name.split()
    if p[0] == "grasp" and len(p) == 2:
        return f"the robot has grasped {object_phrase(p[1], objs)}"
    if p[0] in ("in", "on") and len(p) == 3:
        x = object_phrase(p[1], objs)
        if p[2] in PLACE_REGION:
            return f"{x} is {PLACE_REGION[p[2]]}"
        return f"{x} is {p[0]} {object_phrase(p[2], objs)}"  # on another object, e.g. a bowl on a plate
    if p[0] in STATE and len(p) == 2:
        if p[1] not in FIXTURE:
            raise KeyError(f"no phrase for fixture {p[1]!r}")
        return f"{FIXTURE[p[1]]} {STATE[p[0]]}"
    raise ValueError(f"cannot phrase subtask {name!r}")


@functools.lru_cache(maxsize=None)
def task_subtask_names(suite: str, task: str) -> tuple[str, ...]:
    """Every subtask name of the task's demos (all 50), sorted."""
    return tuple(sorted({s["name"] for d in task_labels(suite, task)["demos"].values() for s in d["subtasks"]}))


def text_table() -> list[dict]:
    """Name -> text for every subtask name of the 130 tasks (for the report)."""
    from vc import tasks as T

    rows = {}
    for suite, task in T.all_tasks():
        names = task_subtask_names(suite, task)
        for nm in names:
            rows.setdefault((nm, subtask_text(nm, names)), []).append(f"{suite}/{task}")
    return [{"name": n, "text": t, "tasks": v} for (n, t), v in sorted(rows.items())]
