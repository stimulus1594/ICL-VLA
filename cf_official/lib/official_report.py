"""M2 checks and M3 numbers of cf_official (GOAL.md sections 6-7). Reads the result files under $CO/outputs/eval/ and the
earlier projects' result files (read only), writes $CO/outputs/report/:
  checks.json   protocol check of every M2 / T2 result file and the determinism checks
  numbers.json  every number of REPORT.md (with the paths of the files they come from)
REPORT.md itself is written by official_report_md.py from numbers.json.

  source $CO/env_client.sh; cd $CO
  python -m official_report check      # M2 (and T2) protocol check
  python -m official_report numbers    # numbers.json
  python -m official_report report     # numbers.json and REPORT.md

Statistics and the per-trial record logic are copied from layout_test lib/layout_report.py at e60d758 (wilson,
mcnemar_exact, fmt_p, where, cell_numbers, aggregate; adapted to several sources and runs).
"""

from __future__ import annotations

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import collections
import json
import math
import pathlib
import re
import statistics
import subprocess
import time

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
CO = ZW / "cf_official"
EVAL = CO / "outputs" / "eval"
REP = CO / "outputs" / "report"
LT_EVAL = ZW / "layout_test" / "outputs" / "eval"
RL_EVAL = ZW / "relayout" / "outputs" / "eval"
DS_EVAL = ZW / "demo_swap" / "outputs" / "eval" / "cf_a2"

TASKS = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7),
         "O2": ("libero_object", 5), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
HELD, TRAIN = ["S1", "S2", "O1", "O2"], ["TO1", "TO2"]
PERTURBS = ["none", "shift5", "shift10", "swap"]
P_DESC = {"none": "不动", "shift5": "挪 5 cm", "shift10": "挪 10 cm", "swap": "交换"}
PAPER = {"S1": 43, "S2": 21, "O1": 38, "O2": 45}
DEMO_EP = {"S1": 1278, "S2": 1280, "O1": 814, "O2": 821, "TO1": 807, "TO2": 808}
TASK_INDEX = {"S1": 35, "S2": 36, "O1": 25, "O2": 28, "TO1": 20, "TO2": 21}
PAIR = {"S1": "S2", "S2": "S1", "O1": "O2", "O2": "O1"}
LANG = {"S1": "pick up the black bowl on the cookie box and place it on the plate",
        "S2": "pick up the black bowl next to the plate and place it on the plate",
        "O1": "pick up the milk and place it in the basket", "O2": "pick up the tomato sauce and place it in the basket"}
N_TRIALS = 50
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280}
RUNS = ["run1", "run2", "run3"]
OFFICIAL_COMMIT = "c6dee891f0afd520aec5a8869891e9b06b99f856"
PARTS_CONDS = ["images", "states", "actions", "states_actions", "all"]
PARTS_REPLACED = {"images": ("images",), "states": ("states",), "actions": ("actions",),
                  "states_actions": ("states", "actions"), "all": ("images", "states", "actions")}
DS_COND = {"task": "all_task", "images": "img_mm", "states": "state_mm", "actions": "act_mm",
           "states_actions": "state_act_mm", "all": "all_mm"}
M2A_NAMES = ["run1_colorspace_linear", "run2_colorspace_linear", "run3_colorspace_linear", "run1_default"]
# sources of per-trial results: name -> (label, root, kind)
SOURCES = {
    "official": ("官方 run1", EVAL / "official", "ours"),
    "official_run2": ("官方 run2", EVAL / "official_run2", "ours"),
    "official_run3": ("官方 run3", EVAL / "official_run3", "ours"),
    "cf_a2": ("CF*", LT_EVAL / "cf_a2", "layout_test"),
    "cf_a2_demo_siglip": ("CF*+DS", LT_EVAL / "cf_a2_demo_siglip", "layout_test"),
    "b1": ("B1", LT_EVAL / "b1", "layout_test"),
    "vid_a_robot": ("V-R", LT_EVAL / "vid_a_robot", "layout_test"),
    "b0": ("B0", LT_EVAL / "b0", "layout_test"),
    "replay_open": ("开环重放", RL_EVAL / "replay_open", "relayout"),
    "replay_state": ("按状态重放", RL_EVAL / "replay_state", "relayout"),
}
SOURCE_TASKS = {"official": HELD + TRAIN, "official_run2": HELD + TRAIN, "official_run3": HELD + TRAIN,
                "cf_a2": HELD + TRAIN, "cf_a2_demo_siglip": HELD + TRAIN, "b1": HELD, "vid_a_robot": HELD + TRAIN,
                "b0": TRAIN, "replay_open": HELD + TRAIN, "replay_state": HELD + TRAIN}
OBJ_DESC = {"akita_black_bowl_1": "目标碗", "akita_black_bowl_2": "另一只碗", "cookies_1": "饼干盒", "plate_1": "盘子",
            "glazed_rim_porcelain_ramekin_1": "小碗（ramekin）", "milk_1": "牛奶", "tomato_sauce_1": "番茄酱罐",
            "cream_cheese_1": "奶油奶酪", "butter_1": "黄油", "orange_juice_1": "橙汁", "chocolate_pudding_1": "巧克力布丁",
            "basket_1": "篮子", "bbq_sauce_1": "烧烤酱", "ketchup_1": "番茄酱瓶", "salad_dressing_1": "沙拉酱",
            "alphabet_soup_1": "字母汤"}


def perturbs_of(key: str) -> list[str]:
    return ["none", "shift5", "shift10"] + (["swap"] if TASKS[key][0] == "libero_object" else [])


def rel(p) -> str:
    p = pathlib.Path(p)
    for root, name in ((CO, "$CO"), (ZW, "$ZW")):
        try:
            return f"{name}/{p.relative_to(root)}"
        except ValueError:
            pass
    return str(p)


def git_describe(path) -> str:
    r = subprocess.run(["git", "-C", str(path), "describe", "--tags", "--always", "--dirty"], capture_output=True,
                       text=True)
    return r.stdout.strip() or "unknown"


# ----------------------------------------------------------------------------------------------------------------------
# statistics (layout_test e60d758)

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


# ----------------------------------------------------------------------------------------------------------------------
# files

def result_path(src: str, cond: str, key: str) -> pathlib.Path:
    s, t = TASKS[key]
    if src == "demo_swap":
        return DS_EVAL / DS_COND[cond] / s / f"task_{t:02d}.json"
    return SOURCES[src][1] / cond / s / f"task_{t:02d}.json"


def layout_path(src: str, cond: str, key: str) -> pathlib.Path:
    p = result_path(src, cond, key)
    return p.with_name(p.name.replace(".json", ".layout.json"))


def load(src: str, cond: str, key: str, with_layout: bool = True):
    r = json.loads(result_path(src, cond, key).read_text())
    return (r, json.loads(layout_path(src, cond, key).read_text())) if with_layout else r


def exists(src: str, cond: str, key: str) -> bool:
    return result_path(src, cond, key).exists() and layout_path(src, cond, key).exists()


# ----------------------------------------------------------------------------------------------------------------------
# M2a

M2A_DEMO_RE = re.compile(r"\[InjectDemoFromCustomDataset\] Test task: '(.*)' \(index=(\d+)\), demo episode\(s\): \[([\d, ]+)\]")


def m2a_files(name: str, suite: str, idx: str = "all") -> dict:
    base = suite if idx == "all" else f"{suite}_unseen{idx}"
    d = EVAL / "m2a" / name
    return {"results": d / f"{base}.json", "episodes": d / f"{base}.episodes.json", "server_log": d / f"server_{base}.log",
            "videos": d / "videos" / base}


def m2a_job(name: str, suite: str, idx: str = "all") -> dict:
    f = m2a_files(name, suite, idx)
    res = json.loads(f["results"].read_text())
    eps = json.loads(f["episodes"].read_text())
    log = f["server_log"].read_text()
    demo_lines = [{"prompt": p, "task_index": int(i), "episodes": [int(x) for x in e.split(",")]}
                  for p, i, e in M2A_DEMO_RE.findall(log)]
    by_task: dict[str, dict] = {}
    for e in eps["episodes"]:
        by_task.setdefault(e["task"], {})[e["episode"]] = e
    tasks = {}
    for pt in res["per_task_results"]:
        key = next(k for k in HELD if LANG[k] == pt["task_description"])
        ep = by_task.get(pt["task_description"], {})
        succ = {i: bool(ep[i]["success"]) for i in sorted(ep)}
        steps = {i: (ep[i]["replay_frames"] - 1 if ep[i]["success"] else ep[i]["replay_frames"]) for i in sorted(ep)}
        lo, hi = wilson(pt["successes"], pt["episodes"])
        tasks[key] = {"success": pt["successes"], "n": pt["episodes"], "wilson": [lo, hi], "succ": succ,
                      "steps": steps, "episodes_recorded": len(ep),
                      "episode_success_sum": sum(succ.values()),
                      "videos": sorted(p.name for p in f["videos"].glob(
                          f"rollout_{pt['task_description'].replace(' ', '_')}_ep*.mp4")) if f["videos"].exists() else []}
    return {"files": {k: rel(v) for k, v in f.items()}, "config": res["config"], "summary": res["summary"],
            "tasks": tasks, "demo_log_lines": demo_lines, "render": eps["render"], "argv": eps["argv"]}


def m2a_numbers() -> dict:
    out = {"jobs": {}, "runs": {}}
    for name in M2A_NAMES:
        for suite in ("libero_spatial", "libero_object"):
            if m2a_files(name, suite)["results"].exists():
                out["jobs"][f"{name}/{suite}"] = m2a_job(name, suite)
    rep = "run1_colorspace_linear_repeat/libero_object_unseen0"
    if m2a_files("run1_colorspace_linear_repeat", "libero_object", "0")["results"].exists():
        out["jobs"][rep] = m2a_job("run1_colorspace_linear_repeat", "libero_object", "0")
    for name in M2A_NAMES:
        t = {}
        for suite in ("libero_spatial", "libero_object"):
            j = out["jobs"].get(f"{name}/{suite}")
            if j:
                t.update(j["tasks"])
        if len(t) == 4:
            tot = sum(t[k]["success"] for k in HELD)
            out["runs"][name] = {"tasks": {k: {x: t[k][x] for x in ("success", "n", "wilson")} for k in HELD},
                                 "total": tot, "total_wilson": list(wilson(tot, 200)),
                                 "paper_outside_ci": [k for k in HELD if not (t[k]["wilson"][0] <= PAPER[k] / 50
                                                                              <= t[k]["wilson"][1])]}
    fix = [n for n in M2A_NAMES if n.endswith("colorspace_linear") and n in out["runs"]]
    if len(fix) == 3:
        out["across_runs_fix"] = {k: {"mean": statistics.mean(out["runs"][n]["tasks"][k]["success"] for n in fix),
                                      "min": min(out["runs"][n]["tasks"][k]["success"] for n in fix),
                                      "max": max(out["runs"][n]["tasks"][k]["success"] for n in fix)} for k in HELD}
        tots = [out["runs"][n]["total"] for n in fix]
        out["across_runs_fix"]["total"] = {"mean": statistics.mean(tots), "min": min(tots), "max": max(tots)}
        out["stop_condition"] = {
            "rule": "GOAL.md 9: stop if in every run 2 or more tasks (2 个以上) have the paper value outside our 95% interval",
            "per_run": {n: len(out["runs"][n]["paper_outside_ci"]) for n in fix},
            "triggered": all(len(out["runs"][n]["paper_outside_ci"]) >= 2 for n in fix)}
    j0, j1 = out["jobs"].get("run1_colorspace_linear/libero_object"), out["jobs"].get(rep)
    if j0 and j1:
        a, b = j0["tasks"]["O2"], j1["tasks"]["O2"]
        common = sorted(set(a["succ"]) & set(b["succ"]))
        out["determinism_o2"] = {
            "first": a["success"], "repeat": b["success"], "pairs": len(common),
            "same_success": sum(a["succ"][i] == b["succ"][i] for i in common),
            "same_success_and_steps": sum(a["succ"][i] == b["succ"][i] and a["steps"][i] == b["steps"][i] for i in common),
            "differ": [i for i in common if (a["succ"][i], a["steps"][i]) != (b["succ"][i], b["steps"][i])]}
    return out


# ----------------------------------------------------------------------------------------------------------------------
# per-trial records (layout_test e60d758)

def where(t: dict) -> str:
    fc = t["first_close"]
    if fc is None:
        return "none"
    if t["perturb"] == "none":
        return "closed"
    return "old" if fc["dist_target_old"] < fc["dist_target_new"] else "new"


def cell_numbers(src: str, cond: str, key: str) -> dict:
    r, lay = load(src, cond, key)
    succ = {t["init_state"]: bool(t["success"]) for t in r["trials"]}
    steps = {t["init_state"]: t["steps"] for t in r["trials"]}
    lt = lay["trials"]
    w = collections.Counter(where(t) for t in lt)
    lifted = collections.Counter(n for t in lt for n in t["lifted"])
    d_old = [t["first_close"]["dist_target_old"] for t in lt if t["first_close"]]
    d_new = [t["first_close"]["dist_target_new"] for t in lt if t["first_close"]]
    spec = lay["spec"]
    out = {"file": rel(result_path(src, cond, key)), "success": sum(succ.values()), "n": len(succ),
           "succ": {str(i): v for i, v in succ.items()}, "steps": {str(i): v for i, v in steps.items()},
           "where": {str(t["init_state"]): where(t) for t in lt},
           "first_close": {k: w.get(k, 0) for k in ("old", "new", "closed", "none")},
           "median_dist_old_cm": round(100 * statistics.median(d_old), 1) if d_old else None,
           "median_dist_new_cm": round(100 * statistics.median(d_new), 1) if d_new else None,
           "lifted": dict(lifted.most_common()), "target": spec["target"],
           "nearest_at_close": dict(collections.Counter(t["first_close"]["nearest_object_now"] for t in lt
                                                        if t["first_close"]).most_common()),
           "target_lifted": lifted.get(spec["target"], 0)}
    other = [t.get("other_success") for t in r["trials"]]
    if any(o is not None for o in other):
        out["other_success"] = sum(bool(o) for o in other)
        out["other_succ"] = {str(t["init_state"]): bool(t.get("other_success")) for t in r["trials"]}
    if cond == "swap" or spec.get("swap") and lay.get("perturb") == "swap":
        o = spec["swap"]
        out["partner"] = o
        out["partner_lifted"] = lifted.get(o, 0)
        out["partner_in_basket"] = sum(bool(t.get("swap_partner_in_basket")) for t in lt)
    return out


def aggregate(C: dict, src: str, cond: str, keys: list[str], base_cond: str = "none") -> dict | None:
    ks = [k for k in keys if f"{src}/{cond}/{k}" in C and f"{src}/{base_cond}/{k}" in C]
    if not ks or len(ks) < len(keys):
        return None
    k_s = sum(C[f"{src}/{cond}/{k}"]["success"] for k in ks)
    n = sum(C[f"{src}/{cond}/{k}"]["n"] for k in ks)
    lo, hi = wilson(k_s, n)
    base = sum(C[f"{src}/{base_cond}/{k}"]["success"] for k in ks)
    fc = collections.Counter()
    for k in ks:
        fc.update(C[f"{src}/{cond}/{k}"]["first_close"])
    pairs = [(C[f"{src}/{base_cond}/{k}"]["succ"][str(i)], C[f"{src}/{cond}/{k}"]["succ"][str(i)])
             for k in ks for i in range(N_TRIALS)]
    n10 = sum(a and not b for a, b in pairs)
    n01 = sum(b and not a for a, b in pairs)
    fate = collections.Counter()
    for k in ks:
        c0, c1 = C[f"{src}/{base_cond}/{k}"], C[f"{src}/{cond}/{k}"]
        for i in range(N_TRIALS):
            if c0["succ"][str(i)]:
                fate["success" if c1["succ"][str(i)] else f"fail_{c1['where'][str(i)]}"] += 1
    out = {"tasks": ks, "success": k_s, "n": n, "wilson": [lo, hi], "none_success": base, "drop": base - k_s,
           "first_close": dict(fc), "closed": fc["old"] + fc["new"] + fc["closed"],
           "none_success_fate": dict(fate),
           "mcnemar": {"pairs": len(pairs), "only_none": n10, "only_perturbed": n01, "p": mcnemar_exact(n10, n01)}}
    if all("other_success" in C[f"{src}/{cond}/{k}"] for k in ks):
        out["other_success"] = sum(C[f"{src}/{cond}/{k}"]["other_success"] for k in ks)
    return out


def paired(a: dict, b: dict) -> dict:
    """Two cells (same task, protocol) paired by init state: success counts, only-a / only-b, exact McNemar p."""
    common = sorted(set(a["succ"]) & set(b["succ"]), key=int)
    n10 = sum(a["succ"][i] and not b["succ"][i] for i in common)
    n01 = sum(b["succ"][i] and not a["succ"][i] for i in common)
    return {"a": sum(a["succ"][i] for i in common), "b": sum(b["succ"][i] for i in common), "pairs": len(common),
            "only_a": n10, "only_b": n01, "p": mcnemar_exact(n10, n01),
            "same_success": sum(a["succ"][i] == b["succ"][i] for i in common),
            "same_success_and_steps": (sum(a["succ"][i] == b["succ"][i] and a["steps"][i] == b["steps"][i]
                                           for i in common) if "steps" in a and "steps" in b else None)}


def paired_sum(rows: list[dict]) -> dict:
    n10, n01 = sum(r["only_a"] for r in rows), sum(r["only_b"] for r in rows)
    return {"a": sum(r["a"] for r in rows), "b": sum(r["b"] for r in rows), "pairs": sum(r["pairs"] for r in rows),
            "only_a": n10, "only_b": n01, "p": mcnemar_exact(n10, n01)}


# ----------------------------------------------------------------------------------------------------------------------
# M2 / T2 protocol check

def manifest_sha(run: str) -> str:
    import hashlib

    return hashlib.sha256((CO / "checkpoints" / f"MANIFEST_ContextFlow_{run}.txt").read_bytes()).hexdigest()


def cond_spec(cond: str) -> dict:
    """perturbation, demo part condition and render of a cell of our protocol (scripts/eval_cell.sh)."""
    if cond in ("none", "none_repeat"):
        return {"perturb": "none", "demo_parts": "task", "render": "colorspace_linear"}
    if cond in ("shift5", "shift10", "swap"):
        return {"perturb": cond, "demo_parts": "task", "render": "colorspace_linear"}
    if cond == "render_default":
        return {"perturb": "none", "demo_parts": "task", "render": "default"}
    if cond.startswith("parts_"):
        return {"perturb": "none", "demo_parts": cond[len("parts_"):], "render": "colorspace_linear"}
    raise ValueError(cond)


def our_cells(run: str) -> list[tuple[str, str]]:
    cells = [(p, k) for k in HELD + TRAIN for p in perturbs_of(k)]
    if run == "run1":
        cells += [("render_default", k) for k in HELD]
        cells += [(f"parts_{d}", k) for d in PARTS_CONDS for k in HELD]
        cells += [("none_repeat", "O2")]
    return cells


def expected_parts(cond: str, key: str) -> dict:
    d = cond_spec(cond)["demo_parts"]
    own = DEMO_EP[key]
    if d == "task":
        return dict.fromkeys(("images", "states", "actions"), own)
    return {p: (DEMO_EP[PAIR[key]] if p in PARTS_REPLACED[d] else own) for p in ("images", "states", "actions")}


def check_cell(src: str, run: str, cond: str, key: str, ref_moves: dict) -> list[str]:
    bad = []
    rp, lp = result_path(src, cond, key), layout_path(src, cond, key)
    if not rp.exists() or not lp.exists():
        return [f"missing {rp.name if not rp.exists() else ''} {lp.name if not lp.exists() else ''}"]
    r, lay = json.loads(rp.read_text()), json.loads(lp.read_text())
    a = r["args"]
    s, t = TASKS[key]
    spec = cond_spec(cond)

    def want(what, got, exp):
        if got != exp:
            bad.append(f"{what}: {got!r} != {exp!r}")

    want("suite / task", (r["suite"], r["task_id"]), (s, t))
    want("num_trials", r["num_trials"], N_TRIALS)
    want("init states", [x["init_state"] for x in r["trials"]], list(range(N_TRIALS)))
    want("num_success", r["num_success"], sum(x["success"] for x in r["trials"]))
    for k, v in {"num_trials": N_TRIALS, "init_offset": 0, "seed": 7, "replan_steps": 5, "exclude": "",
                 "perturb": spec["perturb"], "layout_eval": "layout_m1", "demo_parts": spec["demo_parts"],
                 "render": spec["render"], "run": run, "official_commit": OFFICIAL_COMMIT,
                 "checkpoint_manifest_sha256": manifest_sha(run), "layout_lib_version": "layout_m1",
                 "state_dtype": "float64 (obs_to_state_f64)"}.items():
        want(f"args.{k}", a.get(k), v)
    want("args.checkpoint", a.get("checkpoint"), str(CO / "checkpoints" / "ContextFlow" / f"ContextFlow_{run}" / "19999"))
    want("args.suite / task_ids", (a["suite"], str(a["task_ids"])), (s, str(t)))
    if not str(a.get("co_version", "")).startswith("official_m1") or not str(a.get("server_co_version", "")).startswith("official_m1"):
        bad.append(f"CO version {a.get('co_version')} / server {a.get('server_co_version')}")
    if not (isinstance(a.get("port"), int) and 8100 <= a["port"] <= 8172):
        bad.append(f"port {a.get('port')}")
    want("render (detected)", r.get("render"), spec["render"])
    want("code_version", r.get("code_version"), "demo_swap_m1")
    d = r.get("demo") or {}
    want("demo.mode", d.get("mode"), "official_server")
    want("demo.condition", d.get("condition"), spec["demo_parts"])
    want("demo.part_episodes", d.get("part_episodes"), expected_parts(cond, key))
    want("demo.expected_part_episodes", d.get("expected_part_episodes"), expected_parts(cond, key))
    want("demo.server.run", (d.get("server") or {}).get("run"), run)
    want("demo inferences", d.get("num_inferences"), sum(x["num_inferences"] for x in r["trials"]))
    want("one demo source for the cell", len(d.get("server_sources") or {}), 1)
    tex = lay.get("texture_colorspace") or {}
    if spec["render"] == "colorspace_linear" and ("srgb" in tex or not tex.get("linear")):
        bad.append(f"texture colour fix not active: {tex}")
    if spec["render"] == "default" and "srgb" not in tex:
        bad.append(f"default render without the sRGB texture: {tex}")
    want("layout.layout_eval", lay.get("layout_eval"), "layout_m1")
    want("layout.perturb", lay.get("perturb"), spec["perturb"])
    want("layout.task", (lay.get("suite"), lay.get("task_id"), lay.get("task_key")), (s, t, key))
    want("layout.model_code_version", lay.get("model_code_version"), "demo_swap_m1")
    want("layout.argv[0]", (lay.get("argv") or [None])[0], "official_eval")
    want("layout.gpu", (lay.get("gpu") or {}).get("CUDA_VISIBLE_DEVICES"), (lay.get("gpu") or {}).get("MUJOCO_EGL_DEVICE_ID"))
    lt = lay.get("trials", [])
    want("layout init states", [x["init_state"] for x in lt], list(range(N_TRIALS)))
    for x, y in zip(r["trials"], lt):
        i = x["init_state"]
        if bool(y["done"]) != bool(x["success"]):
            bad.append(f"init {i}: layout done {y['done']} != success {x['success']}")
        exp_steps = x["steps"] + 1 if x["success"] else MAX_STEPS[s]
        if y["policy_steps"] != exp_steps or (not x["success"] and x["steps"] != MAX_STEPS[s]):
            bad.append(f"init {i}: policy steps {y['policy_steps']} / steps {x['steps']}")
        if spec["perturb"] == "none":
            if y["moved"]:
                bad.append(f"init {i}: none moved {list(y['moved'])}")
        else:
            if not y["condition_met"]:
                bad.append(f"init {i}: spacing / settle condition not met")
            mv = {n: tuple(v["displacement"]) for n, v in y["moved"].items()}
            ref = ref_moves.get((spec["perturb"], key, i))
            if ref is None:
                bad.append(f"init {i}: no layout_test reference displacement")
            elif ref != mv:
                bad.append(f"init {i}: displacement {mv} != layout_test {ref}")
    return bad


def layout_test_moves() -> dict:
    """(perturb, task, init state) -> {object: displacement} of layout_test's CF* cells (cf_a2; layout_test checked
    that all its models got the same)."""
    ref = {}
    for k in HELD + TRAIN:
        for p in perturbs_of(k):
            if p == "none":
                continue
            lay = json.loads(layout_path("cf_a2", p, k).read_text())
            for y in lay["trials"]:
                ref[(p, k, y["init_state"])] = {n: tuple(v["displacement"]) for n, v in y["moved"].items()}
    return ref


def check_m2a() -> dict:
    out = {}
    jobs = [(n, s, "all") for n in M2A_NAMES for s in ("libero_spatial", "libero_object")]
    jobs.append(("run1_colorspace_linear_repeat", "libero_object", "0"))
    for name, suite, idx in jobs:
        f = m2a_files(name, suite, idx)
        bad = []
        if not (f["results"].exists() and f["episodes"].exists() and f["server_log"].exists()):
            out[f"{name}/{suite}/{idx}"] = {"ok": False, "problems": ["missing files"]}
            continue
        j = m2a_job(name, suite, idx)
        keys = [k for k in HELD if TASKS[k][0] == suite]
        if idx != "all":
            keys = ["O2"] if suite == "libero_object" else ["S1"]
        if sorted(j["tasks"]) != sorted(keys):
            bad.append(f"tasks {sorted(j['tasks'])} != {sorted(keys)}")
        if j["config"] != {"task_suite_name": suite, "num_trials_per_task": N_TRIALS, "seed": 7}:
            bad.append(f"config {j['config']}")
        render = name.split("_", 1)[1].replace("_repeat", "")
        if j["render"] != render:
            bad.append(f"render {j['render']} != {render}")
        for k, v in j["tasks"].items():
            if v["n"] != N_TRIALS or v["episodes_recorded"] != N_TRIALS or sorted(v["succ"]) != list(range(N_TRIALS)):
                bad.append(f"{k}: {v['n']} episodes, {v['episodes_recorded']} recorded")
            if v["episode_success_sum"] != v["success"]:
                bad.append(f"{k}: recorded successes {v['episode_success_sum']} != {v['success']}")
            if len(v["videos"]) != 5 or not all(f"_ep00{i}_" in "".join(v["videos"]) for i in range(5)):
                bad.append(f"{k}: videos {v['videos']}")
        want_lines = {(TASK_INDEX[k], DEMO_EP[k]) for k in keys}
        got_lines = {(d["task_index"], tuple(d["episodes"])) for d in j["demo_log_lines"]}
        if got_lines != {(ti, (ep,)) for ti, ep in want_lines}:
            bad.append(f"server demo lines {sorted(got_lines)} != {sorted(want_lines)}")
        log = f["server_log"].read_text()
        run = name.split("_", 1)[0]
        if manifest_sha(run) not in log or OFFICIAL_COMMIT not in log or "official_serve_policy" not in log:
            bad.append("server log lacks the manifest sha / official commit / mode")
        out[f"{name}/{suite}/{idx}"] = {"ok": not bad, "problems": bad, "files": j["files"],
                                        "demo_log_lines": j["demo_log_lines"]}
    return out


def cmd_check(runs: list[str]) -> dict:
    ref = layout_test_moves()
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "co_version": git_describe(CO), "cells": {},
           "m2a": check_m2a() if "run1" in runs else {}}
    for run in runs:
        src = "official" if run == "run1" else f"official_{run}"
        for cond, key in our_cells(run):
            bad = check_cell(src, run, cond, key, ref)
            out["cells"][f"{src}/{cond}/{key}"] = {"ok": not bad, "problems": bad,
                                                    "files": [rel(result_path(src, cond, key)), rel(layout_path(src, cond, key))]}
    out["n_cells"], out["n_ok"] = len(out["cells"]), sum(v["ok"] for v in out["cells"].values())
    out["m2a_n"], out["m2a_ok"] = len(out["m2a"]), sum(v["ok"] for v in out["m2a"].values())
    if exists("official", "none", "O2") and exists("official", "none_repeat", "O2"):
        a = cell_numbers("official", "none", "O2")
        b = cell_numbers("official", "none_repeat", "O2")
        out["determinism_m2b_o2"] = paired(a, b)
        out["determinism_m2b_o2"]["differ"] = [i for i in a["succ"] if (a["succ"][i], a["steps"][i]) != (b["succ"][i], b["steps"][i])]
    REP.mkdir(parents=True, exist_ok=True)
    name = "checks.json" if runs == ["run1"] else "checks_" + "_".join(runs) + ".json"
    (REP / name).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{out['n_ok']}/{out['n_cells']} cells and {out['m2a_ok']}/{out['m2a_n']} M2a jobs pass (outputs/report/{name})")
    for c, v in list(out["cells"].items()) + list(out["m2a"].items()):
        if not v["ok"]:
            print(f"  {c}: {v['problems'][:4]}")
    if "determinism_m2b_o2" in out:
        print("M2b O2 none vs none_repeat:", {k: v for k, v in out["determinism_m2b_o2"].items() if k != "differ"})
    return out


# ----------------------------------------------------------------------------------------------------------------------
# M3 numbers

def simple_cell(path: pathlib.Path) -> dict:
    """A result file without layout records (demo_swap): success, steps and the paired-task record per init state."""
    r = json.loads(path.read_text())
    out = {"file": rel(path), "success": r["num_success"], "n": r["num_trials"],
           "succ": {str(t["init_state"]): bool(t["success"]) for t in r["trials"]},
           "steps": {str(t["init_state"]): t["steps"] for t in r["trials"]}, "render": r.get("render")}
    if any(t.get("other_success") is not None for t in r["trials"]):
        out["other_success"] = sum(bool(t.get("other_success")) for t in r["trials"])
        out["other_succ"] = {str(t["init_state"]): bool(t.get("other_success")) for t in r["trials"]}
    return out


def official_conds(src: str, key: str) -> list[str]:
    c = list(perturbs_of(key))
    if src == "official":
        if key in HELD:
            c += ["render_default"] + [f"parts_{d}" for d in PARTS_CONDS]
        if key == "O2":
            c += ["none_repeat"]
    return c


GROUPS = {"held": HELD, "held_object": ["O1", "O2"], "held_spatial": ["S1", "S2"], "train": TRAIN}


def compute() -> dict:
    N = {"time_utc": time.strftime("%F %T", time.gmtime()), "co_version": git_describe(CO), "m2a": m2a_numbers(),
         "cells": {}, "agg": {}, "compare": {}, "parts": {}, "protocol": {}, "layout": {}}
    C = N["cells"]
    for src in SOURCES:
        for key in SOURCE_TASKS[src]:
            conds = official_conds(src, key) if src.startswith("official") else perturbs_of(key)
            for cond in conds:
                if exists(src, cond, key):
                    C[f"{src}/{cond}/{key}"] = cell_numbers(src, cond, key)
    for cond in ["task"] + PARTS_CONDS:
        for key in HELD:
            p = result_path("demo_swap", cond, key)
            if p.exists():
                C[f"demo_swap/{cond}/{key}"] = simple_cell(p)
    # aggregates per source, perturbation and task group (+ per task)
    for src in SOURCES:
        for p in PERTURBS:
            for g, keys in GROUPS.items():
                ks = [k for k in keys if k in SOURCE_TASKS[src] and p in perturbs_of(k)]
                if ks:
                    a = aggregate(C, src, p, ks)
                    if a is not None:
                        N["agg"][f"{src}/{p}/{g}"] = a
            for k in SOURCE_TASKS[src]:
                if p in perturbs_of(k):
                    a = aggregate(C, src, p, [k])
                    if a is not None:
                        N["agg"][f"{src}/{p}/{k}"] = a
    # official run1 against every other source, paired by (task, init state), per perturbation and group
    for other in [s for s in SOURCES if s != "official"]:
        for p in PERTURBS:
            for g, keys in list(GROUPS.items()) + [(k, [k]) for k in HELD + TRAIN]:
                rows = []
                for k in keys:
                    a, b = C.get(f"official/{p}/{k}"), C.get(f"{other}/{p}/{k}")
                    if a and b:
                        rows.append(paired(a, b))
                ks = [k for k in keys if p in perturbs_of(k) and k in SOURCE_TASKS[other]]
                if rows and len(rows) == len(ks):
                    N["compare"][f"{other}/{p}/{g}"] = paired_sum(rows) if len(rows) > 1 else rows[0]
    # demo-part replacement: official run1 vs demo_swap's CF*, success and paired-task completions
    for d in ["task"] + PARTS_CONDS:
        oc = "none" if d == "task" else f"parts_{d}"
        for k in HELD:
            o, c = C.get(f"official/{oc}/{k}"), C.get(f"demo_swap/{d}/{k}")
            if not o:
                continue
            row = {"official": o["success"], "official_other": o.get("other_success"), "official_file": o["file"]}
            if c:
                row.update(cf=c["success"], cf_other=c.get("other_success"), cf_render=c["render"], cf_file=c["file"])
                if TASKS[k][0] == "libero_object":
                    row["paired_official_vs_cf"] = paired(o, c)
            if d != "task" and f"official/none/{k}" in C:
                row["paired_vs_task"] = paired(C[f"official/none/{k}"], o)
            N["parts"][f"{d}/{k}"] = row
        rows = [N["parts"].get(f"{d}/{k}") for k in HELD]
        if all(rows):
            N["parts"][f"{d}/held"] = {"official": sum(r["official"] for r in rows),
                                       "official_other": sum(r["official_other"] or 0 for r in rows),
                                       "cf": sum(r.get("cf", 0) for r in rows),
                                       "cf_other": sum(r.get("cf_other") or 0 for r in rows)}
            ob = [r["paired_official_vs_cf"] for k, r in zip(HELD, rows) if "paired_official_vs_cf" in r]
            if len(ob) == 2:
                N["parts"][f"{d}/held_object"] = {"paired_official_vs_cf": paired_sum(ob)}
            if d != "task":
                N["parts"][f"{d}/held"]["paired_vs_task"] = paired_sum([r["paired_vs_task"] for r in rows])
    # where the paired demo's state path leads in this scene: the paired demo's target place in its own scene
    # (relayout/outputs/retarget/demo_sources.json) and the objects' settled places in this cell (layout.json)
    src = json.loads((ZW / "relayout" / "outputs" / "retarget" / "demo_sources.json").read_text())
    tgt = {"S1": "akita_black_bowl_1", "S2": "akita_black_bowl_1", "O1": "milk_1", "O2": "tomato_sauce_1"}
    for k in HELD:
        if not exists("official", "parts_states", k):
            continue
        _, lay = load("official", "parts_states", k)
        pair_xy = src[PAIR[k]]["settled_xy"][tgt[PAIR[k]]]
        names = list(lay["trials"][0]["pos_settled"])
        mean = {n: [statistics.mean(t["pos_settled"][n][i] for t in lay["trials"]) for i in (0, 1)] for n in names}
        dist = {n: math.dist(mean[n], pair_xy) for n in names}
        near = min(dist, key=dist.get)
        N["parts"][f"states/{k}/paired_target_place"] = {
            "paired_demo": src[PAIR[k]]["lerobot_episode"], "paired_target": tgt[PAIR[k]],
            "paired_target_xy_in_its_scene": [round(x, 4) for x in pair_xy],
            "nearest_object_here": near, "nearest_object_mean_xy": [round(x, 4) for x in mean[near]],
            "distance_cm": round(100 * dist[near], 1),
            "sources": ["$ZW/relayout/outputs/retarget/demo_sources.json", rel(layout_path("official", "parts_states", k))]}
    # protocol comparison: M2a (official client) vs M2b (our client), none
    m2a = N["m2a"]["runs"]
    for k in HELD:
        row = {}
        for name in ("run1_colorspace_linear", "run1_default"):
            if name in m2a:
                row[f"m2a_{name}"] = m2a[name]["tasks"][k]["success"]
        for cond in ("none", "render_default"):
            if f"official/{cond}/{k}" in C:
                row[f"m2b_{cond}"] = C[f"official/{cond}/{k}"]["success"]
        if f"official/none/{k}" in C and f"official/render_default/{k}" in C:
            row["paired_fix_vs_default"] = paired(C[f"official/none/{k}"], C[f"official/render_default/{k}"])
        for name, cond in (("run1_colorspace_linear", "none"), ("run1_default", "render_default")):
            j = N["m2a"]["jobs"].get(f"{name}/{TASKS[k][0]}")
            if j and f"official/{cond}/{k}" in C:
                a = {"succ": {str(i): v for i, v in j["tasks"][k]["succ"].items()},
                     "steps": {str(i): v for i, v in j["tasks"][k]["steps"].items()}}
                row[f"paired_m2a_{name}_vs_m2b_{cond}"] = paired(a, C[f"official/{cond}/{k}"])
        N["protocol"][k] = row
    # displacement statistics of the cells (from the official run1 layout files)
    for k in HELD + TRAIN:
        for p in perturbs_of(k):
            if p != "none" and exists("official", p, k):
                _, lay = load("official", p, k)
                lt = lay["trials"]
                sep = [math.dist(t["target_xy_old"], t["target_xy_new"]) for t in lt]
                d = [t["distance_m"] for t in lt]
                N["layout"][f"{p}/{k}"] = {"n": len(lt), "condition_met": sum(bool(t["condition_met"]) for t in lt),
                                           "distance_cm": [round(100 * min(d), 1), round(100 * sum(d) / len(d), 1),
                                                           round(100 * max(d), 1)],
                                           "old_new_separation_cm": [round(100 * min(sep), 1),
                                                                     round(100 * sum(sep) / len(sep), 1),
                                                                     round(100 * max(sep), 1)]}
    return N


def cmd_numbers() -> dict:
    N = compute()
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "numbers.json").write_text(json.dumps(N, indent=1, ensure_ascii=False))
    print(f"outputs/report/numbers.json written ({len(N['cells'])} cells)")
    return N


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "numbers", "report"])
    p.add_argument("--runs", default="run1", help="check: comma-separated runs (run1 = M2a + M2b, run2,run3 = T2)")
    a = p.parse_args()
    if a.cmd == "check":
        cmd_check(a.runs.split(","))
    elif a.cmd == "numbers":
        cmd_numbers()
    else:
        from official_report_md import write_report

        write_report(cmd_numbers())


if __name__ == "__main__":
    main()
