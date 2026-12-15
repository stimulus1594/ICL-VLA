"""Inputs of the cf_official visual report (all read only).

  cf_official/outputs/report/numbers.json            main task: M2a (official client), M2b cells and aggregates of the
                                                     official runs and of CF*, CF*+DS, B1, B0, open-loop replay (layout)
  cf_official/outputs/eval/ext/report/numbers_ext.json  extension: translated demos, no instruction / no demo / other demos,
                                                     offline probe (official, CF*, CF*+DS)
  cf_official/outputs/eval/official/<perturb>/<suite>/task_XX.layout.json  per-trial first gripper closure (run 1)
  layout_test/outputs/eval/cf_a2/<perturb>/<suite>/task_XX.layout.json     the same for CF*
  cf_official/outputs/eval/{official,ext}/<cond>/libero_object/videos/task_05_trial_0_*.mp4  frames (O2, trial 0)
  contextflow_pi05/outputs/report/REPORT.md          the paper's ContextFlow row (per-task percentages)
"""

from __future__ import annotations

import json
import math
import pathlib
import re

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
CO = ZW / "cf_official"
NUM = CO / "outputs/report/numbers.json"
EXT = CO / "outputs/eval/ext/report/numbers_ext.json"
HELD = ("S1", "S2", "O1", "O2")
TASK = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
RUNS = {"official": "run 1", "official_run2": "run 2", "official_run3": "run 3"}
M2A = {"run1_colorspace_linear": "run 1", "run2_colorspace_linear": "run 2", "run3_colorspace_linear": "run 3"}
PERT = ("none", "shift5", "shift10", "swap")


def rel(p) -> str:
    return str(pathlib.Path(p).relative_to(ZW))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def paper() -> dict:
    md = (ZW / "contextflow_pi05/outputs/report/REPORT.md").read_text()
    m = re.search(r"^\| 论文：ContextFlow \| ([\d.]+) \| ([\d.]+) \| [\d.]+ \| ([\d.]+) \| ([\d.]+) \|", md, re.M)
    pct = dict(zip(HELD, map(float, m.groups())))
    return {k: round(v / 2) for k, v in pct.items()}  # % of 50 trials


def first_closures(base: pathlib.Path, perturb: str, keys) -> list[dict]:
    out = []
    for k in keys:
        suite, tid = TASK[k]
        lay = json.loads((base / perturb / suite / f"task_{tid:02d}.layout.json").read_text())["trials"]
        res = {int(t["init_state"]): t["success"] for t in json.loads((base / perturb / suite / f"task_{tid:02d}.json").read_text())["trials"]}
        for t in lay:
            fc = t.get("first_close")
            if fc:
                out.append({"task": k, "old": 100 * fc["dist_target_old"], "new": 100 * fc["dist_target_new"],
                            "success": bool(res[int(t["init_state"])])})
    return out


def load() -> dict:
    n = json.loads(NUM.read_text())
    e = json.loads(EXT.read_text())
    lt = ZW / "layout_test/outputs/eval/cf_a2"
    off = CO / "outputs/eval/official"
    scatter = {"official": {p: first_closures(off, p, HELD if p != "swap" else ("O1", "O2")) for p in ("shift10", "swap")},
               "cf_a2": {p: first_closures(lt, p, HELD if p != "swap" else ("O1", "O2")) for p in ("shift10", "swap")}}
    vids = {c: sorted((CO / f"outputs/eval/{c}/libero_object/videos").glob("task_05_trial_0_*.mp4"))[0]
            for c in ("official/none", "official/swap", "ext/rt_swap")}
    info = {}
    for c in vids:
        t = json.loads((CO / f"outputs/eval/{c}/libero_object/task_05.layout.json").read_text())["trials"][0]
        fc = t["first_close"]
        info[c] = {"lifted": t["lifted"], "in_basket": [k for k, v in t["goal_predicates"].items() if v.get("at_end")],
                   "old_cm": 100 * fc["dist_target_old"], "new_cm": 100 * fc["dist_target_new"]}
    return {"n": n, "e": e, "paper": paper(), "scatter": scatter, "videos": {k: str(v) for k, v in vids.items()}, "frames_info": info,
            "src": {"numbers": rel(NUM), "ext": rel(EXT), "layout_official": rel(off), "layout_cf": rel(lt)}}
