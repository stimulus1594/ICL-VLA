"""X2 checks and X3 numbers of the extension task (GOAL_EXT.md section 6). Reads $CO/outputs/eval/ext/ (this task),
the main task's results ($CO/outputs/eval/official/, $CO/outputs/report/numbers.json) and the earlier projects' result
files, all read only; writes $CO/outputs/eval/ext/report/{checks_ext,numbers_ext}.json; REPORT_EXT.md is written by
ext_report_md.py.

  source $EXT/env_ext.sh; cd $EXT
  python -m ext_report check | numbers | report

Statistics and per-trial record logic are copied from layout_test lib/layout_report.py at e60d758 (wilson,
mcnemar_exact, fmt_p, where, the fate of the unperturbed successes), as in the main task's official_report.py (which
is not imported: it is not part of the tagged core).
"""

from __future__ import annotations

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import collections
import hashlib
import json
import math
import pathlib
import statistics
import subprocess
import time

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
CO = ZW / "cf_official"
EXT = CO / "ext"
XEVAL = CO / "outputs" / "eval" / "ext"
XREP = XEVAL / "report"
MAIN_EVAL = CO / "outputs" / "eval" / "official"
LT_EVAL = ZW / "layout_test" / "outputs" / "eval"
RL_EVAL = ZW / "relayout" / "outputs" / "eval"
CFP_EVAL = ZW / "contextflow_pi05" / "outputs" / "eval"
TASKS = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7),
         "O2": ("libero_object", 5), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
HELD = ["S1", "S2", "O1", "O2"]
DEMO_EP = {"S1": 1278, "S2": 1280, "O1": 814, "O2": 821}
TASK_INDEX = {"S1": 35, "S2": 36, "O1": 25, "O2": 28}
EP_RANK = {}  # filled from the LeRobot meta: task -> [episodes ascending]
SPEC = {"S1": ("akita_black_bowl_1", "plate_1"), "S2": ("akita_black_bowl_1", "plate_1"),
        "O1": ("milk_1", "basket_1"), "O2": ("tomato_sauce_1", "basket_1")}
N_TRIALS = 50
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280}
RT = ["rt_none", "rt_shift5", "rt_shift10", "rt_swap"]
OTHER = ["no_prompt", "no_demo", "demo_ep2", "demo_ep3"]
CONDS = RT + ["arrays_identity"] + OTHER
COND_PERTURB = {"rt_none": "none", "rt_shift5": "shift5", "rt_shift10": "shift10", "rt_swap": "swap"}
OFFICIAL_COMMIT = "c6dee891f0afd520aec5a8869891e9b06b99f856"


def cond_tasks(cond: str) -> list[str]:
    if cond == "rt_swap":
        return ["O1", "O2"]
    if cond == "arrays_identity":
        return ["O2"]
    return HELD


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


def where(t: dict) -> str:
    fc = t["first_close"]
    if fc is None:
        return "none"
    if t["perturb"] == "none":
        return "closed"
    return "old" if fc["dist_target_old"] < fc["dist_target_new"] else "new"


# ----------------------------------------------------------------------------------------------------------------------
# files

def path(root: pathlib.Path, cond: str, key: str) -> pathlib.Path:
    s, t = TASKS[key]
    return root / cond / s / f"task_{t:02d}.json"


def lpath(p: pathlib.Path) -> pathlib.Path:
    return p.with_name(p.name.replace(".json", ".layout.json"))


def cell(p: pathlib.Path) -> dict | None:
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    out = {"file": rel(p), "success": r["num_success"], "n": r["num_trials"],
           "succ": {str(t["init_state"]): bool(t["success"]) for t in r["trials"]},
           "steps": {str(t["init_state"]): t["steps"] for t in r["trials"]}, "render": r.get("render")}
    if any(t.get("other_success") is not None for t in r["trials"]):
        out["other_success"] = sum(bool(t.get("other_success")) for t in r["trials"])
    lp = lpath(p)
    if lp.exists():
        lay = json.loads(lp.read_text())
        lt = lay["trials"]
        out["where"] = {str(t["init_state"]): where(t) for t in lt}
        w = collections.Counter(out["where"].values())
        out["first_close"] = {k: w.get(k, 0) for k in ("old", "new", "closed", "none")}
        lifted = collections.Counter(n for t in lt for n in t["lifted"])
        out["lifted"] = dict(lifted.most_common())
        spec = lay["spec"]
        if lay["perturb"] == "swap":
            out["partner"] = spec["swap"]
            out["partner_in_basket"] = sum(bool(t.get("swap_partner_in_basket")) for t in lt)
            out["partner_lifted"] = lifted.get(spec["swap"], 0)
        out["target_lifted"] = lifted.get(spec["target"], 0)
    return out


def paired(a: dict, b: dict) -> dict:
    common = sorted(set(a["succ"]) & set(b["succ"]), key=int)
    n10 = sum(a["succ"][i] and not b["succ"][i] for i in common)
    n01 = sum(b["succ"][i] and not a["succ"][i] for i in common)
    return {"a": sum(a["succ"][i] for i in common), "b": sum(b["succ"][i] for i in common), "pairs": len(common),
            "only_a": n10, "only_b": n01, "p": mcnemar_exact(n10, n01),
            "same_success": sum(a["succ"][i] == b["succ"][i] for i in common),
            "same_success_and_steps": sum(a["succ"][i] == b["succ"][i] and a["steps"][i] == b["steps"][i] for i in common)}


def psum(rows: list[dict]) -> dict:
    n10, n01 = sum(r["only_a"] for r in rows), sum(r["only_b"] for r in rows)
    return {"a": sum(r["a"] for r in rows), "b": sum(r["b"] for r in rows), "pairs": sum(r["pairs"] for r in rows),
            "only_a": n10, "only_b": n01, "p": mcnemar_exact(n10, n01)}


def fate(base_cells: list[dict], pert_cells: list[dict]) -> dict:
    f = collections.Counter()
    for c0, c1 in zip(base_cells, pert_cells):
        for i, s in c0["succ"].items():
            if s:
                f["success" if c1["succ"][i] else f"fail_{c1['where'][i]}"] += 1
    return {"base_success": sum(c["success"] for c in base_cells), **dict(f)}


# ----------------------------------------------------------------------------------------------------------------------
# X2 check

def layout_test_moves() -> dict:
    ref = {}
    for k in HELD:
        for p in ("shift5", "shift10") + (("swap",) if TASKS[k][0] == "libero_object" else ()):
            lay = json.loads(lpath(path(LT_EVAL / "cf_a2", p, k)).read_text())
            for y in lay["trials"]:
                ref[(p, k, y["init_state"])] = {n: tuple(v["displacement"]) for n, v in y["moved"].items()}
    return ref


def episodes_of(ti: int) -> list[int]:
    meta = CO / ".cache/lerobot/physical-intelligence/libero/meta"
    names = {json.loads(l)["task"]: json.loads(l)["task_index"] for l in open(meta / "tasks.jsonl")}
    eps = [json.loads(l)["episode_index"] for l in open(meta / "episodes.jsonl") if names[json.loads(l)["tasks"][0]] == ti]
    return sorted(eps)


def check_cell(cond: str, key: str, ref: dict, sources: dict) -> list[str]:
    bad = []
    p = path(XEVAL, cond, key)
    if not p.exists() or not lpath(p).exists():
        return ["missing"]
    r, lay = json.loads(p.read_text()), json.loads(lpath(p).read_text())
    a = r["args"]
    s, t = TASKS[key]
    pert = COND_PERTURB.get(cond, "none")

    def want(what, got, exp):
        if got != exp:
            bad.append(f"{what}: {got!r} != {exp!r}")

    want("suite / task", (r["suite"], r["task_id"]), (s, t))
    want("num_trials", r["num_trials"], N_TRIALS)
    want("init states", [x["init_state"] for x in r["trials"]], list(range(N_TRIALS)))
    for k, v in {"num_trials": N_TRIALS, "init_offset": 0, "seed": 7, "replan_steps": 5, "exclude": "", "perturb": pert,
                 "layout_eval": "layout_m1", "render": "colorspace_linear", "run": "run1", "condition": cond,
                 "official_commit": OFFICIAL_COMMIT, "layout_lib_version": "layout_m1", "ext_core_version": "official_m1",
                 "server_co_version": "official_m1", "co_version": "official_m1"}.items():
        want(f"args.{k}", a.get(k), v)
    if not str(a.get("ext_version", "")).startswith("ext_m1"):
        bad.append(f"ext_version {a.get('ext_version')}")
    mode = {"rt": "retarget", "arrays_identity": "arrays_identity", "no_prompt": "no_prompt", "no_demo": "demo_off",
            "demo_ep2": "demo_episode", "demo_ep3": "demo_episode"}[cond.split("_")[0] if cond.startswith("rt_") else cond]
    want("args.ext_flags.mode", (a.get("ext_flags") or {}).get("mode"), mode)
    want("render (detected)", r.get("render"), "colorspace_linear")
    d = r.get("demo") or {}
    want("demo.ext_mode", d.get("ext_mode"), mode)
    own = DEMO_EP[key]
    if mode in ("retarget", "arrays_identity"):
        want("demo.part_episodes", d.get("part_episodes"), {"images": own, "states": "arrays", "actions": "arrays"})
        want("demo.arrays_base.episode", (d.get("arrays_base") or {}).get("episode"), own)
    elif mode == "demo_episode":
        ep = episodes_of(TASK_INDEX[key])[int(cond[-1]) - 1]
        want("demo.part_episodes", d.get("part_episodes"), dict.fromkeys(("images", "states", "actions"), ep))
    else:
        want("demo.part_episodes", d.get("part_episodes"), dict.fromkeys(("images", "states", "actions"), own))
    srcs = [json.loads(x) for x in (d.get("server_sources") or {})]
    if mode == "demo_off" and not all(x.get("demo_off") for x in srcs):
        bad.append("demo_off not reported by the server")
    if mode == "no_prompt" and not all(x.get("official") for x in srcs):
        bad.append("no_prompt demo is not the official one")
    want("demo inferences", d.get("num_inferences"), sum(x["num_inferences"] for x in r["trials"]))
    lt = lay.get("trials", [])
    want("layout perturb", lay.get("perturb"), pert)
    want("layout init states", [x["init_state"] for x in lt], list(range(N_TRIALS)))
    tex = lay.get("texture_colorspace") or {}
    if "srgb" in tex or not tex.get("linear"):
        bad.append(f"texture colour fix not active: {tex}")
    for x, y in zip(r["trials"], lt):
        i = x["init_state"]
        if bool(y["done"]) != bool(x["success"]):
            bad.append(f"init {i}: layout done != success")
        if pert == "none":
            if y["moved"]:
                bad.append(f"init {i}: moved {list(y['moved'])}")
        else:
            mv = {n: tuple(v["displacement"]) for n, v in y["moved"].items()}
            if ref.get((pert, key, i)) != mv or not y["condition_met"]:
                bad.append(f"init {i}: displacement {mv} != layout_test {ref.get((pert, key, i))}")
        info = (x.get("retrieval") or [{}])[0] if x.get("retrieval") else {}
        if mode == "retarget":
            if not ("d_target_xy" in info and "d_place_xy" in info and "arrays_sha1" in info and info.get("t") == 0):
                bad.append(f"init {i}: retarget record {info}")
            else:
                # d_T = settled target xy now - its settled xy in the demo's scene (demo_sources.json)
                tgt, plc = SPEC[key]
                exp_t = [round(float(u - v), 5) for u, v in zip(y["pos_settled"][tgt][:2], sources[key]["settled_xy"][tgt])]
                if max(abs(u - v) for u, v in zip(exp_t, info["d_target_xy"])) > 2e-5:
                    bad.append(f"init {i}: d_T {info['d_target_xy']} vs layout settled {exp_t}")
        if mode == "arrays_identity" and not info.get("arrays_sha1"):
            bad.append(f"init {i}: no arrays sha1")
    return bad


def cmd_check() -> dict:
    ref = layout_test_moves()
    sources = json.loads((ZW / "relayout/outputs/retarget/demo_sources.json").read_text())
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "ext_version": git_describe(EXT), "cells": {}}
    for cond in CONDS:
        for key in cond_tasks(cond):
            bad = check_cell(cond, key, ref, sources)
            out["cells"][f"{cond}/{key}"] = {"ok": not bad, "problems": bad, "file": rel(path(XEVAL, cond, key))}
    out["n_cells"], out["n_ok"] = len(out["cells"]), sum(v["ok"] for v in out["cells"].values())
    a, b = cell(path(XEVAL, "arrays_identity", "O2")), cell(path(MAIN_EVAL, "none", "O2"))
    if a and b:
        out["arrays_identity_vs_main_none_O2"] = paired(a, b)
        out["arrays_identity_vs_main_none_O2"]["identical"] = (
            out["arrays_identity_vs_main_none_O2"]["same_success_and_steps"] == N_TRIALS)
    XREP.mkdir(parents=True, exist_ok=True)
    (XREP / "checks_ext.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{out['n_ok']}/{out['n_cells']} extension cells pass ({rel(XREP / 'checks_ext.json')})")
    for c, v in out["cells"].items():
        if not v["ok"] and v["problems"] != ["missing"]:
            print(f"  {c}: {v['problems'][:4]}")
    if "arrays_identity_vs_main_none_O2" in out:
        print("arrays_identity vs main none O2:", out["arrays_identity_vs_main_none_O2"])
    return out


# ----------------------------------------------------------------------------------------------------------------------
# X3 numbers

def compute() -> dict:
    N = {"time_utc": time.strftime("%F %T", time.gmtime()), "ext_version": git_describe(EXT), "cells": {}, "rt": {},
         "other": {}, "probe": {}, "cf_side": {}}
    C = N["cells"]
    for cond in CONDS:
        for key in cond_tasks(cond):
            c = cell(path(XEVAL, cond, key))
            if c:
                C[f"ext/{cond}/{key}"] = c
    for p in ("none", "shift5", "shift10", "swap"):
        for key in HELD:
            for name, root in (("official", MAIN_EVAL), ("cf_a2", LT_EVAL / "cf_a2"), ("cf_a2_rt", RL_EVAL / "cf_a2_rt")):
                c = cell(path(root, p, key))
                if c:
                    C[f"{name}/{p}/{key}"] = c
    # re-targeted demo: per group, against the same perturbation without re-targeting, and CF*'s same experiment
    for rc, p in COND_PERTURB.items():
        for g, keys in (("held", HELD), ("held_object", ["O1", "O2"]), ("held_spatial", ["S1", "S2"])) + tuple((k, [k]) for k in HELD):
            ks = [k for k in keys if k in cond_tasks(rc)]
            if not ks or len(ks) < len([k for k in keys if p != "swap" or TASKS[k][0] == "libero_object"]):
                continue
            cs = [C.get(f"ext/{rc}/{k}") for k in ks]
            if not all(cs):
                continue
            row = {"tasks": ks, "success": sum(c["success"] for c in cs), "n": sum(c["n"] for c in cs)}
            row["wilson"] = list(wilson(row["success"], row["n"]))
            fc = collections.Counter()
            for c in cs:
                fc.update(c["first_close"])
            row["first_close"] = dict(fc)
            for other in ("official", "cf_a2", "cf_a2_rt"):
                os_ = [C.get(f"{other}/{p}/{k}") for k in ks]
                if all(os_):
                    row[f"{other}_success"] = sum(c["success"] for c in os_)
                    fo = collections.Counter()
                    for c in os_:
                        fo.update(c.get("first_close", {}))
                    row[f"{other}_first_close"] = dict(fo)
            o = [C.get(f"official/{p}/{k}") for k in ks]
            if all(o):
                row["paired_rt_vs_official"] = psum([paired(c, oc) for c, oc in zip(cs, o)])
            if p != "none":
                base = [C.get(f"ext/rt_none/{k}") for k in ks]
                if all(base):
                    row["fate_vs_rt_none"] = fate(base, cs)
                    row["paired_vs_rt_none"] = psum([paired(b0, c) for b0, c in zip(base, cs)])
                ob = [C.get(f"official/none/{k}") for k in ks]
                if all(ob):
                    row["fate_vs_official_none"] = fate(ob, cs)
                    if all(o):
                        row["official_fate_vs_official_none"] = fate(ob, o)
                cb = [C.get(f"cf_a2_rt/none/{k}") for k in ks]
                cr = [C.get(f"cf_a2_rt/{p}/{k}") for k in ks]
                if all(cb) and all(cr):
                    row["cf_a2_rt_fate"] = fate(cb, cr)
            N["rt"][f"{rc}/{g}"] = row
    # instruction / demo controls and other demo episodes, against the main task's none (paired)
    for cond in OTHER:
        rows = []
        for k in HELD:
            c, b = C.get(f"ext/{cond}/{k}"), C.get(f"official/none/{k}")
            if c and b:
                pr = paired(b, c)
                N["other"][f"{cond}/{k}"] = {"success": c["success"], "none": b["success"], "paired_none_vs_cond": pr,
                                             "other_success": c.get("other_success"), "file": c["file"]}
                rows.append(pr)
        if len(rows) == 4:
            N["other"][f"{cond}/held"] = {"success": sum(N["other"][f"{cond}/{k}"]["success"] for k in HELD),
                                          "none": sum(N["other"][f"{cond}/{k}"]["none"] for k in HELD),
                                          "paired_none_vs_cond": psum(rows)}
    # the earlier models' controls (contextflow_pi05; S1, S2 rendered without the colour fix)
    for name, root, conds in (("CF-R", CFP_EVAL / "cf_a", {"no_demo": "c2", "no_prompt": "c4"}),
                              ("CF-P", CFP_EVAL / "cf_b", {"no_demo": "c2", "no_prompt": "c4"}),
                              ("CF*+DS", CFP_EVAL / "cf_a2_demo_siglip_19999", {"no_demo": "none"})):
        for cond, sub in conds.items():
            per = {}
            for k in HELD:
                c = cell(path(root, sub, k))
                if c:
                    per[k] = c["success"]
            if per:
                N["cf_side"][f"{name}/{cond}"] = {"per_task": per, "total": sum(per.values()), "dir": rel(root / sub)}
    # probe
    pr = XEVAL / "probe" / "official.json"
    if pr.exists():
        d = json.loads(pr.read_text())
        N["probe"]["official"] = {k: d["tasks"][k]["mean"] for k in d["tasks"]}
        N["probe"]["official_file"] = rel(pr)
    for name in ("cf_a2", "cf_a2_demo_siglip"):
        f = ZW / "demo_swap" / "outputs" / "probe" / f"{name}.json"
        d = json.loads(f.read_text())
        N["probe"][name] = {k: d["tasks"][k]["mean"] for k in d["tasks"]}
        N["probe"][f"{name}_file"] = rel(f)
    # retargeting records: d_T / d_P per cell
    for rc in RT:
        for k in cond_tasks(rc):
            p = path(XEVAL, rc, k)
            if p.exists():
                r = json.loads(p.read_text())
                dt = [math.hypot(*t["retrieval"][0]["d_target_xy"]) for t in r["trials"] if t.get("retrieval")]
                dp = [math.hypot(*t["retrieval"][0]["d_place_xy"]) for t in r["trials"] if t.get("retrieval")]
                N["cells"][f"ext/{rc}/{k}"]["d_target_cm"] = [round(100 * min(dt), 1), round(100 * statistics.mean(dt), 1),
                                                              round(100 * max(dt), 1)]
                N["cells"][f"ext/{rc}/{k}"]["d_place_cm"] = [round(100 * min(dp), 1), round(100 * statistics.mean(dp), 1),
                                                             round(100 * max(dp), 1)]
    return N


def cmd_numbers() -> dict:
    N = compute()
    XREP.mkdir(parents=True, exist_ok=True)
    (XREP / "numbers_ext.json").write_text(json.dumps(N, indent=1, ensure_ascii=False))
    print(f"{rel(XREP / 'numbers_ext.json')} written ({len(N['cells'])} cells)")
    return N


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "numbers", "report"])
    a = p.parse_args()
    if a.cmd == "check":
        cmd_check()
    elif a.cmd == "numbers":
        cmd_numbers()
    else:
        from ext_report_md import write_report

        write_report(cmd_numbers())


if __name__ == "__main__":
    main()
