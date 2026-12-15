"""layout_test M2 check and M3 report (GOAL.md sections 6-7). Reads outputs/eval/<model>/<perturb>/<suite>/task_XX.json
(written by the models' eval script) and task_XX.layout.json (written by layout_eval), and writes outputs/report/:
  checks.json            protocol check of every result file (M2)
  previous_results.json  per-init-state results of the earlier runs used by the reproduction check, with their paths
  repro.json             none versus the earlier runs, init state by init state
  numbers.json           every number of REPORT.md
  REPORT.md              the report (M3)

  source $LT/env_cf.sh; cd $LT
  PYTHONDONTWRITEBYTECODE=1 python -m layout_report check     # M2: 88 result pairs against the protocol
  PYTHONDONTWRITEBYTECODE=1 python -m layout_report repro     # M2: reproduction check of none
  PYTHONDONTWRITEBYTECODE=1 python -m layout_report report    # M3: numbers.json and REPORT.md
"""

from __future__ import annotations

import os

os.environ["JAX_PLATFORMS"] = "cpu"  # never take GPU memory from the evaluations
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import collections
import json
import math
import pathlib
import statistics
import subprocess
import sys
import time

ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
LT = ZW / "layout_test"
CF = ZW / "contextflow_pi05"
VID = ZW / "video_icl"
EVAL = LT / "outputs" / "eval"
REP = LT / "outputs" / "report"

MODELS = ["cf_a2", "cf_a2_demo_siglip", "b1", "vid_a_robot", "b0"]
LABEL = {"cf_a2": "CF-A'（cf_a2）", "cf_a2_demo_siglip": "cf_a2_demo_siglip", "b1": "B1（微调 100 步，lr 2.5e-6）",
         "vid_a_robot": "vid_a_robot（只给机器人视频）", "b0": "B0（只给指令）"}
SHORT = {"cf_a2": "CF-A'", "cf_a2_demo_siglip": "cf_a2_demo_siglip", "b1": "B1", "vid_a_robot": "vid_a_robot", "b0": "B0"}
TASKS = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7),
         "O2": ("libero_object", 5), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
HELD, TRAIN = ["S1", "S2", "O1", "O2"], ["TO1", "TO2"]
MODEL_TASKS = {"cf_a2": HELD + TRAIN, "cf_a2_demo_siglip": HELD + TRAIN, "b1": HELD, "vid_a_robot": HELD + TRAIN,
               "b0": TRAIN}
PERTURBS = ["none", "shift5", "shift10", "swap"]
P_DESC = {"none": "不动", "shift5": "挪 5 cm", "shift10": "挪 10 cm", "swap": "交换"}
N_TRIALS = 50
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280}
WRAPPER_TAG = "layout_m1"
CODE_TAG = {"cf_a2": "demo_swap_m1", "cf_a2_demo_siglip": "demo_swap_m1", "b1": "demo_swap_m1", "b0": "demo_swap_m1",
            "vid_a_robot": "video_icl_m2"}
OBJ_DESC = {"akita_black_bowl_1": "目标碗", "akita_black_bowl_2": "另一只碗", "cookies_1": "饼干盒", "plate_1": "盘子",
            "glazed_rim_porcelain_ramekin_1": "小碗（ramekin）", "milk_1": "牛奶", "tomato_sauce_1": "番茄酱罐",
            "cream_cheese_1": "奶油奶酪", "butter_1": "黄油", "orange_juice_1": "橙汁", "chocolate_pudding_1": "巧克力布丁",
            "basket_1": "篮子", "bbq_sauce_1": "烧烤酱", "ketchup_1": "番茄酱瓶", "salad_dressing_1": "沙拉酱",
            "alphabet_soup_1": "字母汤"}


def perturbs_of(key: str) -> list[str]:
    return ["none", "shift5", "shift10"] + (["swap"] if TASKS[key][0] == "libero_object" else [])


def cells() -> list[tuple[str, str, str]]:
    return [(m, p, k) for m in MODELS for k in MODEL_TASKS[m] for p in perturbs_of(k)]


def result_path(model: str, perturb: str, key: str) -> pathlib.Path:
    s, t = TASKS[key]
    return EVAL / model / perturb / s / f"task_{t:02d}.json"


def layout_path(model: str, perturb: str, key: str) -> pathlib.Path:
    p = result_path(model, perturb, key)
    return p.with_name(p.name.replace(".json", ".layout.json"))


def checkpoint(model: str, key: str) -> str:
    return {"cf_a2": f"{CF}/outputs/checkpoints/cf_a2/run/19999",
            "cf_a2_demo_siglip": f"{CF}/outputs/checkpoints/cf_a2_demo_siglip/run/19999",
            "b1": f"{CF}/outputs/checkpoints/b1_paper/{key}/99", "b0": f"{CF}/outputs/checkpoints/b0/run/29999",
            "vid_a_robot": f"{VID}/outputs/checkpoints/vid_a_robot/s42/19999"}[model]


EXPECTED_ARGS = {  # model -> args of the eval script (GOAL.md section 6)
    "cf_a2": {"policy": "contextflow", "config": "cf_a2", "demo": "task", "no_prompt": 0},
    "cf_a2_demo_siglip": {"policy": "contextflow", "config": "cf_a2_demo_siglip", "demo": "task", "no_prompt": 0},
    "b1": {"policy": "contextflow", "config": "b0", "demo": "task", "no_prompt": 0},
    "b0": {"policy": "contextflow", "config": "b0", "demo": "task", "no_prompt": 0},
    "vid_a_robot": {"policy": "contextflow", "config": "vid_a_robot", "demo": "robot_video", "demo_index": 0,
                    "no_prompt": 1, "video": 1},
}
PROTOCOL_ARGS = {"num_trials": N_TRIALS, "init_offset": 0, "seed": 7, "replan_steps": 5, "exclude": ""}


def git_describe(path) -> str:
    r = subprocess.run(["git", "-C", str(path), "describe", "--tags", "--always", "--dirty"], capture_output=True,
                       text=True)
    return r.stdout.strip() or "unknown"


def load(model: str, perturb: str, key: str) -> tuple[dict, dict]:
    return json.loads(result_path(model, perturb, key).read_text()), json.loads(layout_path(model, perturb, key).read_text())


# ----------------------------------------------------------------------------------------------------------------------
# statistics (same formulas as libero_icl/report.py wilson and libero_icl/summarize.py mcnemar_exact)

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def fmt_p(p: float) -> str:
    if p >= 0.01:
        return f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.3f}"
    return f"{p:.1e}"


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.0f}%" if n else "—"


# ----------------------------------------------------------------------------------------------------------------------
# M2 check

def demo_episode(key: str) -> int:
    from contextflow.policy import TaskInfo

    s, t = TASKS[key]
    return TaskInfo().demo_episode(s, t, "task")


def check_cell(model: str, perturb: str, key: str, plans: dict) -> list[str]:
    bad = []
    rp, lp = result_path(model, perturb, key), layout_path(model, perturb, key)
    if not rp.exists() or not lp.exists():
        return [f"missing {'task_XX.json' if not rp.exists() else ''} {'layout.json' if not lp.exists() else ''}"]
    r, lay = json.loads(rp.read_text()), json.loads(lp.read_text())
    a = r["args"]
    s, t = TASKS[key]

    def want(what, got, exp):
        if got != exp:
            bad.append(f"{what}: {got!r} != {exp!r}")

    want("suite", r["suite"], s)
    want("task_id", r["task_id"], t)
    want("num_trials", r["num_trials"], N_TRIALS)
    want("trials", len(r["trials"]), N_TRIALS)
    want("init states", [x["init_state"] for x in r["trials"]], list(range(N_TRIALS)))
    want("num_success", r["num_success"], sum(x["success"] for x in r["trials"]))
    for k, v in {**PROTOCOL_ARGS, **EXPECTED_ARGS[model]}.items():
        want(f"args.{k}", a.get(k), v)
    want("args.checkpoint", os.path.normpath(a["checkpoint"]), os.path.normpath(checkpoint(model, key)))
    want("args.suite / task_ids", (a["suite"], str(a["task_ids"])), (s, str(t)))
    want("args.perturb", a.get("perturb"), perturb)
    want("args.layout_eval", a.get("layout_eval"), WRAPPER_TAG)
    # demo / instruction
    demo = r.get("demo")
    if model in ("b0", "b1"):
        want("demo", demo, None)
    else:
        want("demo.mode", (demo or {}).get("mode"), EXPECTED_ARGS[model]["demo"])
        want("demo.lerobot_episode", (demo or {}).get("lerobot_episode"), demo_episode(key))
        if model == "vid_a_robot":
            want("demo.no_prompt", (demo or {}).get("no_prompt"), True)
            want("demo.camera", (demo or {}).get("camera"), "top_image")
        else:
            want("demo.parts", (demo or {}).get("parts"), {"images": "task", "state": "task", "actions": "task"})
    # render and code
    tex = lay.get("texture_colorspace") or {}
    if "srgb" in tex or not tex.get("linear"):
        bad.append(f"texture colour fix not active: {tex}")
    if CODE_TAG[model] == "demo_swap_m1":
        want("render", r.get("render"), "colorspace_linear")
        want("code_version", r.get("code_version"), "demo_swap_m1")
    else:
        want("argv[0]", (r.get("argv") or [None])[0], "layout_eval")
    want("layout.model_code_version", lay.get("model_code_version"), CODE_TAG[model])
    want("layout.layout_eval", lay.get("layout_eval"), WRAPPER_TAG)
    want("layout.perturb", lay.get("perturb"), perturb)
    want("layout.task", (lay.get("suite"), lay.get("task_id"), lay.get("task_key")), (s, t, key))
    want("layout.argv perturb", (lay.get("argv") or [])[1:3], ["--perturb", perturb])
    want("layout.gpu", (lay.get("gpu") or {}).get("CUDA_VISIBLE_DEVICES"), (lay.get("gpu") or {}).get("MUJOCO_EGL_DEVICE_ID"))
    lt = lay.get("trials", [])
    want("layout trials", len(lt), N_TRIALS)
    want("layout init states", [x["init_state"] for x in lt], list(range(N_TRIALS)))
    for x, y in zip(r["trials"], lt):
        i = x["init_state"]
        if y["perturb"] != perturb:
            bad.append(f"init {i}: layout perturb {y['perturb']}")
        if bool(y["done"]) != bool(x["success"]):
            bad.append(f"init {i}: layout done {y['done']} != success {x['success']}")
        exp_steps = x["steps"] + 1 if x["success"] else MAX_STEPS[s]
        if y["policy_steps"] != exp_steps or (not x["success"] and x["steps"] != MAX_STEPS[s]):
            bad.append(f"init {i}: policy steps {y['policy_steps']} / steps {x['steps']}")
        if perturb == "none":
            if y["moved"]:
                bad.append(f"init {i}: none moved {list(y['moved'])}")
        else:
            if not y["condition_met"]:
                bad.append(f"init {i}: spacing / settle condition not met")
            mv = {n: tuple(v["displacement"]) for n, v in y["moved"].items()}
            ref = plans.setdefault((perturb, key, i), mv)
            if ref != mv:
                bad.append(f"init {i}: displacement differs from the other models' {ref} vs {mv}")
    return bad


def cmd_check() -> dict:
    plans: dict = {}
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "layout_eval_head": git_describe(LT),
           "expected": {"wrapper": WRAPPER_TAG, "code": CODE_TAG, "args": EXPECTED_ARGS, "protocol": PROTOCOL_ARGS,
                        "trials": N_TRIALS}, "cells": {}}
    for m, p, k in cells():
        bad = check_cell(m, p, k, plans)
        out["cells"][f"{m}/{p}/{k}"] = {"ok": not bad, "problems": bad,
                                         "files": [str(result_path(m, p, k).relative_to(LT)),
                                                   str(layout_path(m, p, k).relative_to(LT))]}
    out["n_cells"] = len(out["cells"])
    out["n_ok"] = sum(v["ok"] for v in out["cells"].values())
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "checks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{out['n_ok']}/{out['n_cells']} cells pass the check (outputs/report/checks.json)")
    for c, v in out["cells"].items():
        if not v["ok"]:
            print(f"  {c}: {v['problems'][:5]}")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# M2 reproduction check

PREVIOUS = {  # (model, task) -> (earlier result file, expected to match: True / False / None = unknown, note)
    **{("vid_a_robot", k): (VID / f"outputs/eval/vid_a_robot/s42/held/r4/{TASKS[k][0]}/task_{TASKS[k][1]:02d}.json", True,
                            "video_icl 的 r4：每个任务都有渲染修正") for k in HELD},
    **{("vid_a_robot", k): (VID / f"outputs/eval/vid_a_robot/s42/train/r4/{TASKS[k][0]}/task_{TASKS[k][1]:02d}.json", True,
                            "video_icl 的 r4：每个任务都有渲染修正") for k in TRAIN},
    **{(m, k): (CF / f"outputs/eval/{m}_19999/task/{TASKS[k][0]}/task_{TASKS[k][1]:02d}.json", TASKS[k][0] == "libero_object",
                "eval_cf.sh：Object 有渲染修正" if TASKS[k][0] == "libero_object" else "eval_cf.sh：Spatial 是原始渲染")
       for m in ("cf_a2", "cf_a2_demo_siglip") for k in HELD},
    ("b1", "O1"): (CF / "outputs/eval/b1_paper/libero_object/task_07.json", True, "eval_b1_paper.sh：有渲染修正"),
    ("b1", "O2"): (CF / "outputs/eval/b1_paper/libero_object/task_05.json", None, "渲染方式没有记录"),
    ("b1", "S1"): (CF / "outputs/eval/b1_paper/libero_spatial/task_03.json", False, "eval_b1_paper.sh：原始渲染"),
    ("b1", "S2"): (CF / "outputs/eval/b1_paper/libero_spatial/task_08.json", False, "eval_b1_paper.sh：原始渲染"),
    ("b0", "TO1"): (CF / "outputs/eval/b0/libero_object/task_09.json", False, "contextflow.pipeline：原始渲染（不在任务书的复现清单里）"),
    ("b0", "TO2"): (CF / "outputs/eval/b0/libero_object/task_04.json", False, "contextflow.pipeline：原始渲染（不在任务书的复现清单里）"),
}


def cmd_repro() -> dict:
    prev, rows = {}, []
    for (m, k), (path, expect, note) in PREVIOUS.items():
        old = json.loads(path.read_text())
        new = json.loads(result_path(m, "none", k).read_text())
        o = {t["init_state"]: (bool(t["success"]), t["steps"]) for t in old["trials"]}
        n = {t["init_state"]: (bool(t["success"]), t["steps"]) for t in new["trials"]}
        common = sorted(set(o) & set(n))
        same_s = sum(o[i][0] == n[i][0] for i in common)
        same_all = sum(o[i] == n[i] for i in common)
        prev[f"{m}/{k}"] = {"path": str(path), "num_success": old["num_success"], "num_trials": old["num_trials"],
                            "render": old.get("render"), "argv0": (old.get("argv") or [None])[0],
                            "trials": {str(i): {"success": o[i][0], "steps": o[i][1]} for i in sorted(o)}}
        rows.append({"model": m, "task": k, "expected_equal": expect, "note": note, "previous": str(path),
                     "previous_success": old["num_success"], "new_success": new["num_success"], "pairs": len(common),
                     "same_success": same_s, "same_success_and_steps": same_all,
                     "differ_init_states": [i for i in common if o[i] != n[i]],
                     "mcnemar": {"only_previous": sum(o[i][0] and not n[i][0] for i in common),
                                 "only_new": sum(n[i][0] and not o[i][0] for i in common)}})
        r = rows[-1]
        r["mcnemar"]["p"] = mcnemar_exact(r["mcnemar"]["only_previous"], r["mcnemar"]["only_new"])
    vid_held = [r for r in rows if r["model"] == "vid_a_robot" and r["task"] in HELD]
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "rows": rows,
           "vid_a_robot_held_total": {"previous": sum(r["previous_success"] for r in vid_held),
                                      "new": sum(r["new_success"] for r in vid_held)},
           "expected_equal_all_match": all(r["same_success_and_steps"] == r["pairs"] == N_TRIALS
                                           for r in rows if r["expected_equal"]),
           "n_expected_equal": sum(1 for r in rows if r["expected_equal"]),
           "n_expected_equal_identical": sum(1 for r in rows if r["expected_equal"]
                                             and r["same_success_and_steps"] == r["pairs"] == N_TRIALS),
           "unknown_identical": [f"{r['model']}/{r['task']}" for r in rows if r["expected_equal"] is None
                                 and r["same_success_and_steps"] == r["pairs"] == N_TRIALS]}
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "previous_results.json").write_text(json.dumps(prev, indent=1))
    (REP / "repro.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for r in rows:
        print(f"{r['model']:18s} {r['task']:4s} expected {({True: '=', False: 'x', None: '?'})[r['expected_equal']]}: previous "
              f"{r['previous_success']}/50, new {r['new_success']}/50, same success {r['same_success']}/50, same success "
              f"and steps {r['same_success_and_steps']}/50 ({r['note']})")
    print(f"vid_a_robot held-out: previous {out['vid_a_robot_held_total']['previous']}/200, new "
          f"{out['vid_a_robot_held_total']['new']}/200; all expected-equal cells identical: {out['expected_equal_all_match']}")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# M3 numbers

def where(t: dict) -> str:
    """First gripper close of a layout trial: 'none' (never closed), 'closed' (no perturbation: old = new), 'old' /
    'new' (closer to the target's old / new place)."""
    fc = t["first_close"]
    if fc is None:
        return "none"
    if t["perturb"] == "none":
        return "closed"
    return "old" if fc["dist_target_old"] < fc["dist_target_new"] else "new"


def cell_numbers(model: str, perturb: str, key: str) -> dict:
    r, lay = load(model, perturb, key)
    succ = {t["init_state"]: bool(t["success"]) for t in r["trials"]}
    lt = lay["trials"]
    w = collections.Counter(where(t) for t in lt)
    lifted = collections.Counter(n for t in lt for n in t["lifted"])
    d_old = [t["first_close"]["dist_target_old"] for t in lt if t["first_close"]]
    d_new = [t["first_close"]["dist_target_new"] for t in lt if t["first_close"]]
    spec = lay["spec"]
    out = {"success": sum(succ.values()), "n": len(succ), "succ": succ,
           "where": {t["init_state"]: where(t) for t in lt},
           "first_close": {k: w.get(k, 0) for k in ("old", "new", "closed", "none")},
           "median_dist_old_cm": round(100 * statistics.median(d_old), 1) if d_old else None,
           "median_dist_new_cm": round(100 * statistics.median(d_new), 1) if d_new else None,
           "lifted": dict(lifted.most_common()), "target": spec["target"],
           "nearest_at_close": dict(collections.Counter(t["first_close"]["nearest_object_now"] for t in lt
                                                        if t["first_close"]).most_common()),
           "target_lifted": lifted.get(spec["target"], 0),
           "lifted_other": sum(any(n != spec["target"] and n not in (spec.get("reference"),) for n in t["lifted"])
                               for t in lt),
           "old_and_success": sum(where(t) == "old" and succ[t["init_state"]] for t in lt),
           "new_and_success": sum(where(t) == "new" and succ[t["init_state"]] for t in lt)}
    if perturb == "swap":
        o = spec["swap"]
        out["partner"] = o
        out["partner_lifted"] = lifted.get(o, 0)
        out["partner_in_basket"] = sum(bool(t["swap_partner_in_basket"]) for t in lt)
    return out


def layout_stats(key: str, perturb: str, model: str = "cf_a2") -> dict:
    """Displacements actually applied (from one model's layout.json; check_cell verified that all models got the same)."""
    m = model if key in MODEL_TASKS[model] else next(x for x in MODELS if key in MODEL_TASKS[x])
    _, lay = load(m, perturb, key)
    lt = lay["trials"]
    d = [t["distance_m"] for t in lt]
    out = {"model_file": str(layout_path(m, perturb, key).relative_to(LT)), "n": len(lt),
           "condition_met": sum(bool(t["condition_met"]) for t in lt), "fallback": sum(bool(t["fallback"]) for t in lt),
           "distance_cm": [round(100 * min(d), 1), round(100 * sum(d) / len(d), 1), round(100 * max(d), 1)],
           "min_center_dist_cm": round(100 * min(t["spacing"]["min_center_dist"] for t in lt), 1),
           "min_footprint_gap_cm": round(100 * min(t["spacing"]["min_footprint_gap"] for t in lt), 1),
           "settle_rejections": sum(1 for t in lt for x in t["tried"] if x["spacing_ok"] and x["settle_ok"] is False),
           "settle_err_cm": round(100 * max(t["settle_check"]["err_xy"] for t in lt), 2),
           "directions": dict(sorted(collections.Counter(t["direction"] for t in lt if t["direction"] is not None).items()))}
    # how far the target ends from where it would be without the perturbation, measured at the first policy step
    sep = [math.dist(t["target_xy_old"], t["target_xy_new"]) for t in lt]
    out["old_new_separation_cm"] = [round(100 * min(sep), 1), round(100 * sum(sep) / len(sep), 1), round(100 * max(sep), 1)]
    return out


def native_settle(key: str) -> dict:
    """How far the target moves during the 10 settle steps without any perturbation (none runs: init-state xy versus the
    settled xy), from every model's none file of the task; they must agree (the physics before the first policy step
    does not depend on the model)."""
    per_model = {}
    for m in MODELS:
        if key not in MODEL_TASKS[m]:
            continue
        _, lay = load(m, "none", key)
        t = lay["spec"]["target"]
        per_model[m] = [math.dist(x["pos_before"][t][:2], x["pos_settled"][t][:2]) for x in lay["trials"]]
    ref = next(iter(per_model.values()))
    moved = [d for d in ref if d > 0.01]
    return {"models": list(per_model), "same_across_models": all(v == ref for v in per_model.values()),
            "n_over_1cm": len(moved), "n": len(ref), "min_over_1cm_cm": round(100 * min(moved), 1) if moved else None,
            "max_cm": round(100 * max(ref), 1)}


def aggregate(N: dict, model: str, perturb: str, keys: list[str]) -> dict | None:
    ks = [k for k in keys if k in MODEL_TASKS[model] and perturb in perturbs_of(k)]
    if not ks:
        return None
    k_s = sum(N["cells"][f"{model}/{perturb}/{k}"]["success"] for k in ks)
    n = sum(N["cells"][f"{model}/{perturb}/{k}"]["n"] for k in ks)
    lo, hi = wilson(k_s, n)
    base = sum(N["cells"][f"{model}/none/{k}"]["success"] for k in ks)
    fc = collections.Counter()
    for k in ks:
        fc.update(N["cells"][f"{model}/{perturb}/{k}"]["first_close"])
    pairs = [(N["cells"][f"{model}/none/{k}"]["succ"][str(i)], N["cells"][f"{model}/{perturb}/{k}"]["succ"][str(i)])
             for k in ks for i in range(N_TRIALS)]
    n10 = sum(a and not b for a, b in pairs)
    n01 = sum(b and not a for a, b in pairs)
    # what became of the trials that succeed without the perturbation (paired by task and init state)
    fate = collections.Counter()
    for k in ks:
        c0, c1 = N["cells"][f"{model}/none/{k}"], N["cells"][f"{model}/{perturb}/{k}"]
        for i in range(N_TRIALS):
            if c0["succ"][str(i)]:
                fate["success" if c1["succ"][str(i)] else f"fail_{c1['where'][str(i)]}"] += 1
    return {"tasks": ks, "success": k_s, "n": n, "wilson": [lo, hi], "none_success": base, "drop": base - k_s,
            "first_close": dict(fc), "closed": fc["old"] + fc["new"] + fc["closed"],
            "none_success_fate": dict(fate),
            "mcnemar": {"pairs": len(pairs), "only_none": n10, "only_perturbed": n01, "p": mcnemar_exact(n10, n01)}}


def compute() -> dict:
    N = {"time_utc": time.strftime("%F %T", time.gmtime()), "cells": {}, "agg": {}, "layout": {}}
    for m, p, k in cells():
        c = cell_numbers(m, p, k)
        c["succ"] = {str(i): v for i, v in c["succ"].items()}
        c["where"] = {str(i): v for i, v in c["where"].items()}
        N["cells"][f"{m}/{p}/{k}"] = c
    for m in MODELS:
        for p in PERTURBS:
            for name, keys in (("held", HELD), ("train", TRAIN), ("held_object", ["O1", "O2"]),
                               ("held_spatial", ["S1", "S2"])):
                a = aggregate(N, m, p, keys)
                if a is not None:
                    N["agg"][f"{m}/{p}/{name}"] = a
            for k in MODEL_TASKS[m]:
                if p in perturbs_of(k):
                    a = aggregate(N, m, p, [k])
                    N["agg"][f"{m}/{p}/{k}"] = a
    for k in TASKS:
        for p in perturbs_of(k):
            if p != "none":
                N["layout"][f"{p}/{k}"] = layout_stats(k, p)
    N["native_settle"] = {k: native_settle(k) for k in TASKS}
    return N


def cmd_numbers() -> dict:
    N = compute()
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "numbers.json").write_text(json.dumps(N, indent=1, ensure_ascii=False))
    print("outputs/report/numbers.json written")
    return N


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "repro", "numbers", "report"])
    a = p.parse_args()
    if a.cmd == "check":
        cmd_check()
    elif a.cmd == "repro":
        cmd_repro()
    elif a.cmd == "numbers":
        cmd_numbers()
    else:
        from layout_report_md import write_report

        write_report(cmd_numbers())


if __name__ == "__main__":
    main()
