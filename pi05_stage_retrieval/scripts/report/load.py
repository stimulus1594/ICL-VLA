"""Read evaluation cells (scripts/eval_cell.sh outputs) into flat per-trial records (report and checks).

A cell directory is <root>/<cell>/<perturb>/<suite>/ with task_XX.json (libero_icl.eval_libero, the policy's
per-query records in trials[i].retrieval, the policy's per-trial stage summaries in demo.trials) and task_XX.layout.json
(layout_eval: perturbation, first gripper close, lifted objects, goal predicates, old / new target place).
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

HELD = {("libero_spatial", 3): "S1", ("libero_spatial", 8): "S2", ("libero_object", 7): "O1", ("libero_object", 5): "O2"}
TRAIN = {("libero_spatial", 6): "TS1", ("libero_spatial", 4): "TS2", ("libero_object", 9): "TO1", ("libero_object", 4): "TO2"}
VAL = {("libero_goal", 8): "G8", ("libero_goal", 9): "G9", ("libero_10", 4): "L4", ("libero_10", 6): "L6"}
TARGET = {"S1": "akita_black_bowl_1", "S2": "akita_black_bowl_1", "O1": "milk_1", "O2": "tomato_sauce_1",
          "TS1": "akita_black_bowl_1", "TS2": "akita_black_bowl_1", "TO1": "orange_juice_1", "TO2": "ketchup_1"}
NEAR_M = 0.05
CELL = re.compile(r"^psr_([bgrk])_s(\d+)_([A-Za-z0-9]+)((?:_nofilter|_nodemo)*)(?:@(\d+))?$")


def parse_cell(name: str) -> dict:
    m = CELL.match(name)
    assert m, name
    lib = {"supp": "support_only"}.get(m.group(3), m.group(3))
    return {"model": m.group(1).upper(), "seed": int(m.group(2)), "library": lib, "filter": "nofilter" not in m.group(4),
            "demo": "nodemo" not in m.group(4), "step": m.group(5)}


def task_key(suite: str, tid: int) -> str:
    return HELD.get((suite, tid)) or TRAIN.get((suite, tid)) or VAL.get((suite, tid)) or f"{suite}:{tid}"


def outcome(tr: dict, lay: dict | None, key: str) -> str:
    """success / wrong_object / grasp_failure / place_failure / no_close (first failure point, simulator records)."""
    if tr["success"]:
        return "success"
    if lay is None:
        return "unknown"
    tgt = lay.get("target") or TARGET.get(key)
    lifted = lay.get("lifted") or []
    fc = lay.get("first_close")
    if tgt is None:
        return "failure"
    if tgt in lifted:
        return "place_failure"
    if [o for o in lifted if o != tgt]:
        return "wrong_object"
    if fc is None:
        return "no_close"
    d = fc.get("dist_objects_now") or {}
    others = {o: v for o, v in d.items() if o != tgt and v is not None}
    if others and tgt in d and min(others.values()) < NEAR_M and min(others.values()) < d[tgt]:
        return "wrong_object"  # first close within 5 cm (xy) of another object, nearer to it than to the target
    return "grasp_failure"


def load(root: str, with_queries: bool = False) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(f"{root}/*/*/*/task_*.json")):
        if f.endswith(".layout.json"):
            continue
        cell, perturb, suite = f.split("/")[-4:-1]
        try:
            c = parse_cell(cell)
        except AssertionError:
            continue
        r = json.load(open(f))
        lf = f.replace(".json", ".layout.json")
        lay = json.load(open(lf)) if os.path.exists(lf) else None
        lt = {t["init_state"]: t for t in (lay or {}).get("trials", [])}
        demo = r.get("demo") or {}
        st = {t.get("init_state"): t for t in demo.get("trials", [])}
        key = task_key(suite, r["task_id"])
        for tr in r["trials"]:
            i = tr["init_state"]
            L = lt.get(i)
            q = tr.get("retrieval") or []
            rec = {"cell": cell, **c, "perturb": perturb, "suite": suite, "task_id": r["task_id"], "task": key,
                   "task_index": demo.get("task_index"), "init_state": i, "success": bool(tr["success"]), "steps": tr["steps"],
                   "num_queries": tr.get("num_inferences"), "outcome": outcome(tr, L, key),
                   "first_close_nearest": None if not L or not L.get("first_close") else L["first_close"].get("nearest_object_now"),
                   "first_close_dist_old": None if not L or not L.get("first_close") else L["first_close"].get("dist_target_old"),
                   "first_close_dist_new": None if not L or not L.get("first_close") else L["first_close"].get("dist_target_new"),
                   "lifted": None if not L else L.get("lifted"), "condition_met": None if not L else L.get("condition_met"),
                   "stage_final": (st.get(i) or {}).get("final_stage"), "stage_timeline": (st.get(i) or {}).get("timeline"),
                   "stage_events": (st.get(i) or {}).get("events"), "scene_hash": (st.get(i) or {}).get("scene_hash"),
                   "code_version": r.get("code_version"), "layout_eval": (r.get("args") or {}).get("layout_eval")}
            if q:
                ref = [x for x in q if x.get("refreshed")]
                rec["refresh_rate"] = len(ref) / len(q)
                srcs = [s for x in ref for s in (x.get("src") or []) if s]
                ti = demo.get("task_index")
                rec["retrieved_same_task"] = float(np.mean([s["task"] == ti for s in srcs])) if srcs else None
                rec["retrieved_top1_same_task"] = float(np.mean([x["src"][0]["task"] == ti for x in ref if x.get("src") and x["src"][0]])) if ref else None
                rec["retrieved_support"] = float(np.mean([s["support"] for s in srcs])) if srcs else None
                rec["retrieved_stage_match"] = float(np.mean([s["stage"] == x["stage_type"] for x in ref for s in x["src"] if s])) if srcs else None
                rec["changed_ids_rate"] = float(np.mean([a["ids"] != b["ids"] for a, b in zip(ref[:-1], ref[1:])])) if len(ref) > 1 else None
                rec["empty_slots"] = int(sum(not m for x in ref for m in x.get("mask", [])))
                tim = {}
                for k in ("encode_ms", "rank_ms", "build_ms", "kv_ms", "sample_ms", "total_ms"):
                    v = [x["timing"][k] for x in q[1:] if k in x.get("timing", {})]
                    if v:
                        tim[k] = float(np.median(v))
                rec["timing_median"] = tim
                if with_queries:
                    rec["queries"] = q
            rows.append(rec)
    return rows
