"""demo_swap checks and report (GOAL.md sections 5 and 7).

  source $SW/env.sh
  python -m contextflow.demo_swap_report check     # -> outputs/report/checks.json (protocol checks of the 48 result files)
  python -m contextflow.demo_swap_report report    # -> outputs/report/{REPORT.md, numbers.json, previous_results.json}

Every number of REPORT.md is computed here from the files under $SW/outputs: the closed-loop results
(outputs/eval/<model>/<cond>/<suite>/task_XX.json), the probes (outputs/probe/<model>.json) and, for the comparison with
the earlier runs in contextflow_pi05/outputs/eval, a copy of their per-trial results (outputs/report/previous_results.json,
with the source paths).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import time

import numpy as np

SW = pathlib.Path(os.environ.get("SW_ROOT", "/high_perf_store3/users/fuhu/zero-wam/demo_swap"))
CF = pathlib.Path(os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05"))
EVAL, PROBE, REPORT = SW / "outputs" / "eval", SW / "outputs" / "probe", SW / "outputs" / "report"
MODELS = ["cf_a2_demo_siglip", "cf_a2"]
LABEL = {"cf_a2_demo_siglip": "cf_a2_demo_siglip（示范帧用独立 SigLIP）", "cf_a2": "cf_a2（CF-A'，共用 SigLIP，示范一路截断梯度）"}
CONDS = {  # name -> (images, state, actions)
    "all_task": ("task", "task", "task"),
    "img_mm": ("mismatch", "task", "task"),
    "state_mm": ("task", "mismatch", "task"),
    "act_mm": ("task", "task", "mismatch"),
    "state_act_mm": ("task", "mismatch", "mismatch"),
    "all_mm": ("mismatch", "mismatch", "mismatch"),
}
COND_DESC = {"all_task": "本任务示范", "img_mm": "只换图像", "state_mm": "只换状态", "act_mm": "只换动作",
             "state_act_mm": "状态和动作一起换", "all_mm": "三部分都换"}
TASKS = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
PAIR = {"S1": "S2", "S2": "S1", "O1": "O2", "O2": "O1"}
RENDER = {"libero_spatial": "default", "libero_object": "colorspace_linear"}
CODE_TAG = "demo_swap_m1"
N_TRIALS = 50
LIFT = 0.05  # metres: an object counts as lifted if it rose at least this much above its height at the first step
OLD = {  # earlier closed-loop runs (contextflow_pi05/outputs/eval/<dir>/<suite>/task_XX.json)
    ("cf_a2_demo_siglip", "c1"): "cf_a2_demo_siglip_19999/task",
    ("cf_a2_demo_siglip", "c2"): "cf_a2_demo_siglip_19999/none",
    ("cf_a2_demo_siglip", "c3"): "cf_a2_demo_siglip_19999/mismatch",
    ("cf_a2", "c1"): "cf_a2_19999/task",
}


def ckpt(model: str) -> str:
    return f"{CF}/outputs/checkpoints/{model}/run/19999"


def code_version_here() -> str:
    from libero_icl.eval_libero import code_version

    return code_version()


def result_path(model: str, cond: str, key: str) -> pathlib.Path:
    suite, tid = TASKS[key]
    return EVAL / model / cond / suite / f"task_{tid:02d}.json"


def demo_episodes() -> dict[str, int]:
    sp = json.load(open(CF / "data" / "splits.json"))["held_out"]
    return {k: sp[k]["demo_lerobot_episode_index"] for k in TASKS}


# ------------------------------------------------------------------------------------------------------------- checks
def check_file(model: str, cond: str, key: str) -> list[str]:
    from libero_icl.eval_libero import OTHER_TASK

    f = result_path(model, cond, key)
    if not f.exists():
        return ["missing"]
    r = json.loads(f.read_text())
    suite, tid = TASKS[key]
    eps = demo_episodes()
    parts = dict(zip(("images", "state", "actions"), CONDS[cond]))
    bad = []

    def want(what, got, exp):
        if got != exp:
            bad.append(f"{what}: {got!r} != {exp!r}")

    want("suite", r["suite"], suite)
    want("task_id", r["task_id"], tid)
    want("num_trials", r["num_trials"], N_TRIALS)
    want("len(trials)", len(r["trials"]), N_TRIALS)
    want("trial ids", [t["trial"] for t in r["trials"]], list(range(N_TRIALS)))
    want("init states", [t["init_state"] for t in r["trials"]], list(range(N_TRIALS)))
    want("num_success", r["num_success"], sum(t["success"] for t in r["trials"]))
    a = r["args"]
    for k, v in {"policy": "contextflow", "config": model, "checkpoint": ckpt(model), "suite": suite, "task_ids": str(tid),
                 "exclude": "", "num_trials": N_TRIALS, "init_offset": 0, "seed": 7, "replan_steps": 5, "demo": "task",
                 "no_prompt": 0, "demo_images": parts["images"], "demo_state": parts["state"],
                 "demo_actions": parts["actions"], "out_dir": str(f.parent)}.items():
        want(f"args.{k}", a.get(k), v)
    d = r["demo"] or {}
    want("demo.mode", d.get("mode"), "task")
    want("demo.lerobot_episode", d.get("lerobot_episode"), eps[key])
    want("demo.frames", d.get("frames"), 8)
    want("demo.parts", d.get("parts"), parts)
    want("demo.part_episodes", d.get("part_episodes"),
         {p: eps[key] if m == "task" else eps[PAIR[key]] for p, m in parts.items()})
    want("render", r.get("render"), RENDER[suite])
    want("code_version", r.get("code_version"), CODE_TAG)
    want("other_task", r.get("other_task"), OTHER_TASK[(suite, tid)])
    for t in r["trials"]:
        ok = (isinstance(t.get("other_success"), bool) and isinstance(t.get("max_lift_target"), float)
              and isinstance(t.get("max_lift_other"), float) and isinstance(t.get("max_lift_objects"), dict)
              and (t["other_success_step"] is None) == (not t["other_success"]))
        if not ok:
            bad.append(f"trial {t['trial']}: new fields missing or inconsistent")
            break
    return bad


def cmd_check() -> dict:
    out = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()),
           "checks": "50 trials, init states 0-49, seed 7, replan 5, config / checkpoint / the three demo-part flags / "
                     "demo episodes per part as the directory says, render mode (Spatial default, Object colour fix), "
                     f"code {CODE_TAG}, new per-trial fields present", "files": {}}
    for m in MODELS:
        for c in CONDS:
            for k in TASKS:
                out["files"][str(result_path(m, c, k).relative_to(SW))] = check_file(m, c, k)
    out["n_files"] = len(out["files"])
    out["n_ok"] = sum(not v for v in out["files"].values())
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "checks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for f, v in out["files"].items():
        if v:
            print(f, v)
    print(f"{out['n_ok']}/{out['n_files']} result files pass the checks")
    return out


# --------------------------------------------------------------------------------------------------------- statistics
def wilson(k: int, n: int) -> tuple[float, float]:
    from libero_icl.report import wilson as _w

    return _w(k, n)


def mcnemar(a: dict, b: dict) -> dict:
    """a, b: (task, init_state) -> bool. Two-sided exact McNemar on the common pairs."""
    from libero_icl.summarize import mcnemar_exact

    common = sorted(set(a) & set(b))
    n10 = sum(a[i] and not b[i] for i in common)
    n01 = sum(b[i] and not a[i] for i in common)
    return {"pairs": len(common), "only_a": n10, "only_b": n01, "p": mcnemar_exact(n10, n01)}


def spearman(x, y) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(x, y).statistic)


def fmt_p(p: float) -> str:
    return f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


def pct(k, n) -> str:
    return f"{100 * k / n:.1f}%"


# ------------------------------------------------------------------------------------------------------------- report
def load_results() -> dict:
    res = {}
    for m in MODELS:
        for c in CONDS:
            for k in TASKS:
                f = result_path(m, c, k)
                if f.exists():
                    res[(m, c, k)] = json.loads(f.read_text())
    return res


def previous_results() -> dict:
    out = {}
    for (m, c), d in OLD.items():
        for k, (suite, tid) in TASKS.items():
            f = CF / "outputs" / "eval" / d / suite / f"task_{tid:02d}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            out.setdefault(m, {}).setdefault(c, {})[k] = {
                "source": str(f), "num_success": r["num_success"], "num_trials": r["num_trials"], "demo": r["demo"],
                "seed": r["args"]["seed"], "replan_steps": r["args"]["replan_steps"],
                "success": {str(t["init_state"]): t["success"] for t in r["trials"]}}
    return out


def classify(t: dict, other_task: dict, th: float = LIFT) -> str:
    """Failure class by the lifts: other (the paired task's object lifted, or the paired goal reached), target (only
    the target lifted), third (neither, but another movable object of the scene lifted), none."""
    if t["max_lift_other"] >= th or t["other_success"]:
        return "other"
    if t["max_lift_target"] >= th:
        return "target"
    skip = {other_task["target"], other_task["other"], other_task["goal"][2].replace("_contain_region", "")}
    if any(v >= th for n, v in t["max_lift_objects"].items() if n not in skip):
        return "third"
    return "none"


def cmd_report() -> None:
    res = load_results()
    prev = previous_results()
    (REPORT / "previous_results.json").write_text(json.dumps(prev, indent=1, ensure_ascii=False))
    checks = json.loads((REPORT / "checks.json").read_text()) if (REPORT / "checks.json").exists() else None
    probes = {m: json.loads((PROBE / f"{m}.json").read_text()) for m in MODELS if (PROBE / f"{m}.json").exists()}
    N = {}  # every number of the report

    def succ(m, c):  # (task, init_state) -> success
        return {(k, t["init_state"]): t["success"] for k in TASKS if (m, c, k) in res for t in res[(m, c, k)]["trials"]}

    def other(m, c):
        return {(k, t["init_state"]): t["other_success"] for k in TASKS if (m, c, k) in res for t in res[(m, c, k)]["trials"]}

    # closed-loop tables
    N["closed_loop"] = {}
    for m in MODELS:
        for c in CONDS:
            row = {}
            for k in TASKS:
                if (m, c, k) not in res:
                    continue
                tr = res[(m, c, k)]["trials"]
                row[k] = {"success": sum(t["success"] for t in tr), "other_success": sum(t["other_success"] for t in tr),
                          "both": sum(t["success"] and t["other_success"] for t in tr), "n": len(tr)}
            if row:
                K = sum(v["success"] for v in row.values()); O = sum(v["other_success"] for v in row.values())
                n = sum(v["n"] for v in row.values())
                row["total"] = {"success": K, "other_success": O, "n": n, "wilson95": wilson(K, n),
                                "other_wilson95": wilson(O, n)}
                N["closed_loop"].setdefault(m, {})[c] = row
    # paired tests
    N["mcnemar"] = {}
    for m in MODELS:
        base = succ(m, "all_task")
        for c in CONDS:
            if c != "all_task" and base:
                N["mcnemar"].setdefault(m, {})[f"{c} vs all_task"] = mcnemar(succ(m, c), base)
        N["mcnemar"].setdefault(m, {})["state_mm vs act_mm"] = mcnemar(succ(m, "state_mm"), succ(m, "act_mm"))
        bo = other(m, "all_task")
        for c in CONDS:
            if c != "all_task" and bo:
                N["mcnemar"][m][f"other_success {c} vs all_task"] = mcnemar(other(m, c), bo)
    N["mcnemar_models"] = {c: mcnemar(succ(MODELS[0], c), succ(MODELS[1], c)) for c in CONDS}
    N["mcnemar_models_other"] = {c: mcnemar(other(MODELS[0], c), other(MODELS[1], c)) for c in CONDS}
    N["mcnemar_per_task"] = {}  # condition vs all_task within each task (50 pairs)
    for m in MODELS:
        base = succ(m, "all_task")
        for c in CONDS:
            if c == "all_task":
                continue
            s = succ(m, c)
            for k in TASKS:
                N["mcnemar_per_task"].setdefault(m, {}).setdefault(c, {})[k] = mcnemar(
                    {i: v for i, v in s.items() if i[0] == k}, {i: v for i, v in base.items() if i[0] == k})
    # failure classes
    N["failures"] = {}
    for m in MODELS:
        for c in CONDS:
            cls = {}
            for k in TASKS:
                if (m, c, k) not in res:
                    continue
                r = res[(m, c, k)]
                cnt = {"failures": 0, "other": 0, "target": 0, "third": 0, "none": 0}
                for t in r["trials"]:
                    if not t["success"]:
                        cnt["failures"] += 1
                        cnt[classify(t, r["other_task"])] += 1
                cls[k] = cnt
            if cls:
                cls["total"] = {x: sum(v[x] for v in cls.values()) for x in ("failures", "other", "target", "third", "none")}
                N["failures"].setdefault(m, {})[c] = cls
    # lift distributions (threshold choice)
    N["lifted_objects"] = {}
    for m in MODELS:
        for c in CONDS:
            for k in TASKS:
                if (m, c, k) not in res:
                    continue
                cnt = {}
                for t in res[(m, c, k)]["trials"]:
                    for n, v in t["max_lift_objects"].items():
                        if v >= LIFT:
                            cnt[n] = cnt.get(n, 0) + 1
                N["lifted_objects"].setdefault(m, {}).setdefault(c, {})[k] = dict(sorted(cnt.items(), key=lambda x: -x[1]))
    layout = REPORT / "scene_layout.json"
    N["layout"] = json.loads(layout.read_text())["nearest_to_paired_target"] if layout.exists() else None
    N["lift"] = {}
    for m in MODELS:
        for k in TASKS:
            tgt_succ, tgt_fail, untouched, cont = [], [], [], []
            for c in CONDS:
                if (m, c, k) not in res:
                    continue
                r = res[(m, c, k)]
                box = r["other_task"]["goal"][2].replace("_contain_region", "")
                skip = {r["other_task"]["target"], r["other_task"]["other"], box}
                for t in r["trials"]:
                    (tgt_succ if t["success"] else tgt_fail).append(t["max_lift_target"])
                    untouched += [v for n, v in t["max_lift_objects"].items() if n not in skip]
                    cont.append(t["max_lift_objects"][box])
            if not tgt_succ:
                continue
            u, f, b = np.asarray(untouched), np.asarray(tgt_fail), np.asarray(cont)
            N["lift"].setdefault(m, {})[k] = {
                "n_success": len(tgt_succ), "success_target_min": float(np.min(tgt_succ)),
                "success_target_p05": float(np.percentile(tgt_succ, 5)), "success_target_median": float(np.median(tgt_succ)),
                "success_target_below": int((np.asarray(tgt_succ) < LIFT).sum()),
                "n_failure": int(f.size), "failure_target_below_1cm": int((f < 0.01).sum()),
                "failure_target_1cm_to_threshold": int(((f >= 0.01) & (f < LIFT)).sum()),
                "failure_target_above": int((f >= LIFT).sum()),
                "n_other_objects": int(u.size), "other_objects_below_1cm": int((u < 0.01).sum()),
                "other_objects_1cm_to_threshold": int(((u >= 0.01) & (u < LIFT)).sum()),
                "other_objects_above": int((u >= LIFT).sum()),
                "container": box, "container_below_1cm": int((b < 0.01).sum()),
                "container_1cm_to_threshold": int(((b >= 0.01) & (b < LIFT)).sum()), "container_above": int((b >= LIFT).sum())}
    # sensitivity of the failure classes to the threshold
    N["failures_threshold"] = {}
    for m in MODELS:
        for th in (0.03, LIFT, 0.08):
            for c in CONDS:
                cnt = {"failures": 0, "other": 0, "target": 0, "third": 0, "none": 0}
                for k in TASKS:
                    if (m, c, k) not in res:
                        continue
                    r = res[(m, c, k)]
                    for t in r["trials"]:
                        if not t["success"]:
                            cnt["failures"] += 1
                            cnt[classify(t, r["other_task"], th)] += 1
                N["failures_threshold"].setdefault(m, {}).setdefault(f"{th:.2f}", {})[c] = cnt
    # probes next to the closed loop
    N["probe"] = {}
    for m, pr in probes.items():
        for k, v in pr["tasks"].items():
            N["probe"].setdefault(m, {})[k] = {c: v["mean"][c] for c in v["mean"]}
    N["probe_vs_closed_loop"] = {}
    for m in MODELS:
        if m not in N["probe"] or m not in N["closed_loop"] or "all_task" not in N["closed_loop"][m]:
            continue
        xs, ys, zs = [], [], []
        for c in CONDS:
            if c == "all_task" or c not in N["closed_loop"][m]:
                continue
            for k in TASKS:
                if k in N["probe"][m] and k in N["closed_loop"][m][c]:
                    xs.append(N["probe"][m][k][c]["change"])
                    zs.append(N["probe"][m][k][c]["mae"] - N["probe"][m][k]["all_task"]["mae"])
                    ys.append(N["closed_loop"][m]["all_task"][k]["success"] - N["closed_loop"][m][c][k]["success"])
        if len(xs) >= 3:
            N["probe_vs_closed_loop"][m] = {"n_points": len(xs), "spearman_change_vs_success_drop": spearman(xs, ys),
                                            "spearman_mae_increase_vs_success_drop": spearman(zs, ys)}
    # reproduction check
    N["repro"] = {}
    for m in MODELS:
        if "c1" not in prev.get(m, {}) or "all_task" not in N["closed_loop"].get(m, {}):
            continue
        old = {(k, int(i)): s for k, v in prev[m]["c1"].items() for i, s in v["success"].items()}
        new = succ(m, "all_task")
        per = {}
        for k in TASKS:
            o = {i: s for (kk, i), s in old.items() if kk == k}
            nw = {i: s for (kk, i), s in new.items() if kk == k}
            com = sorted(set(o) & set(nw))
            per[k] = {"old": sum(o.values()), "new": sum(nw.values()), "both": sum(o[i] and nw[i] for i in com),
                      "only_old": sum(o[i] and not nw[i] for i in com), "only_new": sum(nw[i] and not o[i] for i in com),
                      "neither": sum(not o[i] and not nw[i] for i in com), "agree": sum(o[i] == nw[i] for i in com)}
        tot = {x: sum(v[x] for v in per.values()) for x in per["S1"]}
        N["repro"][m] = {"per_task": per, "total": tot, "mcnemar": mcnemar(new, old)}
    N["previous"] = {m: {c: {k: v["num_success"] for k, v in d.items()} for c, d in pm.items()} for m, pm in prev.items()}
    N["checks"] = None if checks is None else {"n_files": checks["n_files"], "n_ok": checks["n_ok"]}
    (REPORT / "numbers.json").write_text(json.dumps(N, indent=1, ensure_ascii=False, default=float))
    write_report(N, res, probes, checks)


def write_report(N: dict, res: dict, probes: dict, checks: dict | None) -> None:
    L = []
    w = L.append
    code = sorted({r.get("code_version") for r in res.values()})
    w("# 示范成分替换实验（demo_swap）报告")
    w("")
    w(f"生成：{time.strftime('%F %T', time.gmtime())} UTC，{socket.gethostname()}，`python -m contextflow.demo_swap_report report`"
      f"（`$SW/code`，分支 demo_swap，报告脚本版本 {code_version_here()}）。评测代码 {', '.join(code)}。")
    w("本文的数都由这个脚本从 `$SW/outputs/` 下的文件算出：闭环结果 `outputs/eval/<模型>/<条件>/<suite>/task_XX.json`，"
      "探针 `outputs/probe/<模型>.json`，以前的闭环结果（contextflow_pi05）复制在 `outputs/report/previous_results.json`（带原路径），"
      "所有数汇总在 `outputs/report/numbers.json`。")
    w("")
    w("## 1. 设置")
    w("")
    w("| 项目 | 内容 |")
    w("| --- | --- |")
    w(f"| 模型 | `cf_a2_demo_siglip`、`cf_a2`，都是第 19999 步（`$ZW/contextflow_pi05/outputs/checkpoints/<模型>/run/19999`） |")
    w("| 任务 | S1 = libero_spatial 3，S2 = libero_spatial 8，O1 = libero_object 7，O2 = libero_object 5；配对 S1↔S2、O1↔O2 |")
    w("| 示范 | 本任务示范 = 该任务 episode 编号最小的一条（S1 1278、S2 1280、O1 814、O2 821）；配对任务示范 = 配对任务的那一条 |")
    w("| 协议 | 每格 50 次，初始状态 0–49，seed 7，replan 5，给指令，`--demo task`；Spatial 用原始渲染（`libero_icl.eval_libero`），"
      "Object 用纹理颜色修正（`eicl.cf_colorspace_eval`）；`XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`，`MUJOCO_EGL_DEVICE_ID`=`CUDA_VISIBLE_DEVICES` |")
    w("| 做了别的任务 | 配对任务的目标在某一步成立过：S1/S2 `(On akita_black_bowl_2 plate_1)`，O1 `(In tomato_sauce_1 basket_1_contain_region)`，"
      "O2 `(In milk_1 basket_1_contain_region)`（LIBERO 的 `_eval_predicate`）。成功仍是本任务目标成立，episode 随即结束 |")
    w(f"| 抬起 | 物体高度（`body_xpos` 的 z）比第一个策略步（10 步等待之后）高出至少 {LIFT * 100:.0f} cm |")
    w("")
    w("条件（三部分各自来自本任务示范 task 或配对任务示范 mismatch，各自按原规则下采样：图像 8 帧，状态和动作 128 步）：")
    w("")
    w("| 条件 | 图像 | 状态 | 动作 | 说明 |")
    w("| --- | --- | --- | --- | --- |")
    for c, p in CONDS.items():
        w(f"| `{c}` | {p[0]} | {p[1]} | {p[2]} | {COND_DESC[c]} |")
    w("")
    # closed loop
    w("## 2. 闭环结果")
    w("")
    w("每格：成功 x/50，做了别的任务 y/50。合计列另给 Wilson 95% 区间。")
    for m in MODELS:
        if m not in N["closed_loop"]:
            continue
        w("")
        w(f"### {LABEL[m]}")
        w("")
        w("| 条件 | S1 | S2 | O1 | O2 | 合计 成功 | 合计 做了别的任务 |")
        w("| --- | --- | --- | --- | --- | --- | --- |")
        for c in CONDS:
            row = N["closed_loop"][m].get(c)
            if not row:
                continue
            cells = [f"成功 {row[k]['success']}/{row[k]['n']}，做了别的任务 {row[k]['other_success']}/{row[k]['n']}" if k in row else "—"
                     for k in TASKS]
            t = row["total"]
            lo, hi = t["wilson95"]; olo, ohi = t["other_wilson95"]
            w(f"| `{c}` | " + " | ".join(cells) + f" | {t['success']}/{t['n']}（{pct(t['success'], t['n'])}，"
              f"{100 * lo:.1f}–{100 * hi:.1f}%） | {t['other_success']}/{t['n']}（{100 * olo:.1f}–{100 * ohi:.1f}%） |")
        both = sum(v["both"] for c in N["closed_loop"][m].values() for k, v in c.items() if k != "total")
        w("")
        w(f"同一次试验里本任务和配对任务的目标都成立过的次数（所有条件合计）：{both}。")
    if "previous" in N and "cf_a2_demo_siglip" in N["previous"] and "c2" in N["previous"]["cf_a2_demo_siglip"]:
        p2 = N["previous"]["cf_a2_demo_siglip"]["c2"]
        w("")
        w("参考（以前的运行，没有重跑）：cf_a2_demo_siglip 不给示范（c2）"
          + "，".join(f"{k} {p2[k]}/50" for k in TASKS if k in p2) + f"，合计 {sum(p2.values())}/200"
          "（`outputs/report/previous_results.json`）。")
    # paired tests
    w("")
    w("## 3. 配对检验")
    w("")
    w("双侧精确 McNemar，按（任务，初始状态）配对，200 对。a/b = 只有 a 成功的对数 / 只有 b 成功的对数。")
    for m in MODELS:
        if m not in N["mcnemar"]:
            continue
        w("")
        w(f"**{m}**")
        w("")
        w("| 比较 (a vs b) | 对数 | 只有 a 成功 | 只有 b 成功 | p |")
        w("| --- | --- | --- | --- | --- |")
        for name, v in N["mcnemar"][m].items():
            if name.startswith("other_success"):
                continue
            w(f"| 成功：`{name}` | {v['pairs']} | {v['only_a']} | {v['only_b']} | {fmt_p(v['p'])} |")
        for name, v in N["mcnemar"][m].items():
            if name.startswith("other_success"):
                w(f"| 做了别的任务：`{name[len('other_success '):]}` | {v['pairs']} | {v['only_a']} | {v['only_b']} | {fmt_p(v['p'])} |")
    w("")
    w(f"**两个模型同一条件（a = {MODELS[0]}，b = {MODELS[1]}）**")
    w("")
    w("| 条件 | 对数 | 成功：只有 a / 只有 b | 成功 p | 做了别的任务：只有 a / 只有 b | 做了别的任务 p |")
    w("| --- | --- | --- | --- | --- | --- |")
    for c in CONDS:
        v, o = N["mcnemar_models"][c], N["mcnemar_models_other"][c]
        if v["pairs"]:
            w(f"| `{c}` | {v['pairs']} | {v['only_a']} / {v['only_b']} | {fmt_p(v['p'])} | {o['only_a']} / {o['only_b']} | {fmt_p(o['p'])} |")
    w("")
    w("**每个任务内，各条件对 `all_task`**（50 对；每格：只有该条件成功 / 只有 all_task 成功，p）")
    for m in MODELS:
        if m not in N["mcnemar_per_task"]:
            continue
        w("")
        w(f"{m}：")
        w("")
        w("| 条件 | S1 | S2 | O1 | O2 |")
        w("| --- | --- | --- | --- | --- |")
        for c, d in N["mcnemar_per_task"][m].items():
            w(f"| `{c}` | " + " | ".join(f"{d[k]['only_a']} / {d[k]['only_b']}，p {fmt_p(d[k]['p'])}" for k in TASKS) + " |")
    # failures
    w("")
    w("## 4. 失败分类")
    w("")
    w(f"失败的 episode 按抬起高度分类，阈值 {LIFT * 100:.0f} cm：")
    w("- **另一个物体**：配对任务的物体（S1/S2 另一只碗，O1 番茄酱，O2 牛奶）抬起过，或配对任务的目标成立过（抓错了东西）；")
    w("- **只有目标物体**：只抬起过目标物体（抓对了但没放好）；")
    w("- **第三个物体**：目标和配对任务的物体都没抬起，但场景里别的可移动物体（不算盘子和篮子）抬起过（也是抓错了东西）；")
    w("- **什么都没抬起来**。")
    w("")
    w("任务书分三类（只抬起过目标物体、抬起过另一个物体、什么都没抬起来），这里把“第三个物体”单列：按三类算，它会落进“什么都没抬起来”，"
      "可换了动作以后机器人常去抓第三个物体（见本节最后的表）。")
    w("")
    for m in MODELS:
        lf = N["lift"].get(m)
        if not lf:
            continue
        w(f"阈值的依据（{m}，6 个条件合在一起；300 次试验 / 任务；单位 cm）：")
        w("")
        w("| 任务 | 成功次数 | 成功时目标最多抬高：最小 / 5% 分位 / 中位数 | 成功但目标抬高不到阈值 | 失败时目标：<1 / 1–5 / ≥5 | "
          "盘子或篮子：<1 / 1–5 / ≥5 | 其余物体（试验 × 物体）：<1 / 1–5 / ≥5 |")
        w("| --- | --- | --- | --- | --- | --- | --- |")
        for k, v in lf.items():
            w(f"| {k} | {v['n_success']} | {100 * v['success_target_min']:.1f} / {100 * v['success_target_p05']:.1f} / "
              f"{100 * v['success_target_median']:.1f} | {v['success_target_below']} | {v['failure_target_below_1cm']} / "
              f"{v['failure_target_1cm_to_threshold']} / {v['failure_target_above']} | {v['container']}：{v['container_below_1cm']} / "
              f"{v['container_1cm_to_threshold']} / {v['container_above']} | {v['other_objects_below_1cm']} / "
              f"{v['other_objects_1cm_to_threshold']} / {v['other_objects_above']} |")
        w("")
    for m in MODELS:
        if m not in N["failures"]:
            continue
        w(f"**{m}**（每格：失败次数；另一个物体 / 只有目标 / 第三个物体 / 什么都没抬起来）")
        w("")
        w("| 条件 | S1 | S2 | O1 | O2 | 合计 |")
        w("| --- | --- | --- | --- | --- | --- |")
        for c in CONDS:
            f = N["failures"][m].get(c)
            if not f:
                continue
            cell = lambda v: f"{v['failures']}；{v['other']} / {v['target']} / {v['third']} / {v['none']}"
            w(f"| `{c}` | " + " | ".join(cell(f[k]) if k in f else "—" for k in TASKS) + f" | {cell(f['total'])} |")
        w("")
        ft = N["failures_threshold"].get(m, {})
        if ft:
            w(f"阈值换成 3 cm 和 8 cm 时 {m} 各条件的合计（失败次数；另一个物体 / 只有目标 / 第三个物体 / 什么都没抬起来）：")
            w("")
            w("| 阈值 | " + " | ".join(f"`{c}`" for c in CONDS) + " |")
            w("| --- |" + " --- |" * len(CONDS))
            for th, v in ft.items():
                w(f"| {float(th) * 100:.0f} cm | " + " | ".join(
                    f"{v[c]['failures']}；{v[c]['other']} / {v[c]['target']} / {v[c]['third']} / {v[c]['none']}" for c in CONDS) + " |")
            w("")
    # which objects were lifted
    w("### 抬起过哪些物体")
    w("")
    if N.get("layout"):
        w("配对任务示范里的目标物体，在配对任务场景里的起始位置上，本任务场景里放的是什么（50 个初始状态的平均 xy，"
          "`outputs/report/scene_layout.json`）：")
        w("")
        w("| 任务 | 配对任务示范搬的物体 | 那个位置（配对场景，m） | 本场景里离那个位置最近的物体（距离） | 第二近 |")
        w("| --- | --- | --- | --- | --- |")
        for k, v in N["layout"].items():
            d = list(v["distance_m"].items())
            w(f"| {k} | {v['paired_target']}（{PAIR[k]} 的目标） | ({v['paired_target_xy'][0]:.3f}, {v['paired_target_xy'][1]:.3f}) | "
              f"{d[0][0]}（{100 * d[0][1]:.1f} cm） | {d[1][0]}（{100 * d[1][1]:.1f} cm） |")
        w("")
    w(f"每格：50 次试验里抬高至少 {LIFT * 100:.0f} cm 的物体和次数（成功和失败都算）。")
    for m in MODELS:
        if m not in N["lifted_objects"]:
            continue
        w("")
        w(f"**{m}**")
        w("")
        w("| 条件 | S1 | S2 | O1 | O2 |")
        w("| --- | --- | --- | --- | --- |")
        for c in CONDS:
            lo = N["lifted_objects"][m].get(c, {})
            w(f"| `{c}` | " + " | ".join(("，".join(f"{n} {x}" for n, x in lo[k].items()) or "无") if k in lo else "—"
                                       for k in TASKS) + " |")
    w("")
    # probes
    w("## 5. 离线探针和闭环结果并排")
    w("")
    w("探针：留出任务的数据集帧（每个任务第 1–3 条 episode，各 8 帧，共 24 帧），每帧所有示范变体用同一个噪声；"
      "“变化”= 前 5 步预测动作相对“本任务示范”的平均绝对变化，MAE = 相对真实动作的平均绝对误差（环境单位）。"
      "闭环一栏是第 2 节的成功次数 / 50。`no_demo` 的闭环数是以前的 c2（只有 cf_a2_demo_siglip 有）。")
    for m in MODELS:
        if m not in N["probe"]:
            continue
        w("")
        w(f"**{m}**（每格：探针变化 / 探针 MAE / 闭环成功）")
        w("")
        w("| 条件 | S1 | S2 | O1 | O2 |")
        w("| --- | --- | --- | --- | --- |")
        prevc2 = N.get("previous", {}).get(m, {}).get("c2", {})
        for c in list(CONDS) + ["no_demo"]:
            cells = []
            for k in TASKS:
                pv = N["probe"][m].get(k, {}).get(c)
                cl = (N["closed_loop"].get(m, {}).get(c, {}).get(k, {}).get("success") if c != "no_demo" else prevc2.get(k))
                cells.append((f"{pv['change']:.4f} / {pv['mae']:.4f}" if pv else "—") + f" / {cl if cl is not None else '—'}")
            w(f"| `{c}` | " + " | ".join(cells) + " |")
        pc = N["probe_vs_closed_loop"].get(m)
        if pc:
            w("")
            w(f"5 个替换条件 × 4 个任务（{pc['n_points']} 个点）上，闭环成功次数下降（all_task 减该条件）和探针的 Spearman 相关："
              f"和探针变化 {pc['spearman_change_vs_success_drop']:.2f}，和探针 MAE 的增加（该条件减 all_task）"
              f"{pc['spearman_mae_increase_vs_success_drop']:.2f}。")
    # reproduction
    w("")
    w("## 6. 复现检查")
    w("")
    w("新跑的 `all_task` 和以前的 c1（`contextflow_pi05/outputs/eval/<模型>_19999/task/`）逐个初始状态对比。")
    for m in MODELS:
        rp = N["repro"].get(m)
        if not rp:
            continue
        w("")
        w(f"**{m}**")
        w("")
        w("| 任务 | 以前 c1 | 新 all_task | 都成功 | 只有以前成功 | 只有新的成功 | 都失败 | 结果相同的初始状态 |")
        w("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for k, v in list(rp["per_task"].items()) + [("合计", rp["total"])]:
            w(f"| {k} | {v['old']} | {v['new']} | {v['both']} | {v['only_old']} | {v['only_new']} | {v['neither']} | {v['agree']} |")
        mc = rp["mcnemar"]
        w("")
        w(f"合计差 {rp['total']['new'] - rp['total']['old']:+d} 次，McNemar p = {fmt_p(mc['p'])}。")
    c3 = N.get("previous", {}).get("cf_a2_demo_siglip", {}).get("c3")
    am = N["closed_loop"].get("cf_a2_demo_siglip", {}).get("all_mm")
    if c3 and am:
        w("")
        w("`all_mm` 重跑了以前的 c3（`--demo mismatch`，cf_a2_demo_siglip）：以前 " + "，".join(f"{k} {c3[k]}/50" for k in TASKS)
          + f"，新的 " + "，".join(f"{k} {am[k]['success']}/50" for k in TASKS) + "。")
    # checks
    w("")
    w("## 7. 结果文件核对")
    w("")
    if checks:
        w(f"`outputs/report/checks.json`：{checks['n_ok']}/{checks['n_files']} 个结果文件通过核对（{checks['checks']}）。")
        bad = {f: v for f, v in checks["files"].items() if v}
        for f, v in bad.items():
            w(f"- {f}: {'; '.join(v)}")
    else:
        w("还没有核对（`python -m contextflow.demo_swap_report check`）。")
    concl = conclusions(N)
    if concl:
        w("")
        L.extend(concl)
    w("")
    w("## 9. 文件")
    w("")
    w("| 内容 | 位置（`$SW` = `/high_perf_store3/users/fuhu/zero-wam/demo_swap`） |")
    w("| --- | --- |")
    w("| 闭环结果（48 个，每个 50 次） | `outputs/eval/<模型>/<条件>/<suite>/task_XX.json`，第 0 次试验的视频在同目录 `videos/` |")
    w("| 评测日志 | `logs/eval/<模型>_<条件>_<suite>_<id>.log`；调度 `logs/m3_run_cells.log` |")
    w("| 离线探针 | `outputs/probe/<模型>.json`（每帧的数）、`.txt` |")
    w("| 核对、汇总 | `outputs/report/checks.json`、`numbers.json`、`previous_results.json`、`scene_layout.json`、`render_check_m0.json` |")
    w("| 代码 | `$SW/code`（分支 demo_swap，tag demo_swap_m1）：`contextflow/policy.py`、`libero_icl/eval_libero.py`、"
      "`contextflow/demo_probe_swap.py`、`contextflow/demo_swap_report.py`；驱动脚本 `scripts/` |")
    (REPORT / "REPORT.md").write_text("\n".join(L) + "\n")
    print(f"wrote {REPORT / 'REPORT.md'}")


def conclusions(N: dict) -> list[str]:
    """Section 8: answers to the six questions of GOAL.md section 0. Every number is read from N (the tables above);
    the asserts make the run fail instead of printing a sentence that the numbers no longer support."""
    A, B = MODELS
    cl, mc, pt, fl, lo, pr = (N["closed_loop"], N["mcnemar"], N["mcnemar_per_task"], N["failures"], N["lifted_objects"],
                              N["probe"])
    if not all(m in cl and len(cl[m]) == len(CONDS) for m in MODELS) or not all(m in pr for m in MODELS):
        return []
    S = lambda m, c, k="total": cl[m][c][k]["success"]  # noqa: E731
    O = lambda m, c, k="total": cl[m][c][k]["other_success"]  # noqa: E731
    P = lambda m, name: mc[m][name]  # noqa: E731
    T = lambda m, c, k: pt[m][c][k]  # noqa: E731
    ch = lambda m, c, k: pr[m][k][c]["change"]  # noqa: E731
    mae = lambda m, c, k: pr[m][k][c]["mae"]  # noqa: E731
    lift = lambda m, c, k, n: lo[m][c][k].get(n, 0)  # noqa: E731
    F = lambda m, c, k="total": fl[m][c][k]  # noqa: E731
    rng = lambda vals: f"{min(vals):.4f}–{max(vals):.4f}"  # noqa: E731
    lay = N["layout"]
    swaps = [c for c in CONDS if c != "all_task"]
    L = ["## 8. 结论", ""]
    w = L.append

    # 1
    a = cl[A]["all_task"]["total"]
    sm = {c: P(A, f"{c} vs all_task") for c in swaps}
    assert sm["img_mm"]["p"] > 0.05 and sm["state_mm"]["p"] < 0.001 and S(A, "act_mm") == S(A, "state_act_mm") == S(A, "all_mm") == 0
    assert T(A, "state_mm", "S2")["p"] < 0.001 and T(A, "state_mm", "O1")["p"] < 0.05
    assert T(A, "state_mm", "S1")["p"] > 0.05 and T(A, "state_mm", "O2")["p"] > 0.05
    w(f"**1. cf_a2_demo_siglip 换掉一部分以后的闭环成功率**（第 2、3 节）。本任务示范 {a['success']}/200（{pct(a['success'], 200)}）。")
    w(f"- 只换图像：{S(A, 'img_mm')}/200（{pct(S(A, 'img_mm'), 200)}），和本任务示范没有显著差别（McNemar {sm['img_mm']['only_a']}/{sm['img_mm']['only_b']}，p = {fmt_p(sm['img_mm']['p'])}）。")
    w(f"- 只换状态：{S(A, 'state_mm')}/200（{pct(S(A, 'state_mm'), 200)}），p = {fmt_p(sm['state_mm']['p'])}。主要掉在 S2"
      f"（{S(A, 'all_task', 'S2')} → {S(A, 'state_mm', 'S2')}，p = {fmt_p(T(A, 'state_mm', 'S2')['p'])}）和 O1"
      f"（{S(A, 'all_task', 'O1')} → {S(A, 'state_mm', 'O1')}，p = {fmt_p(T(A, 'state_mm', 'O1')['p'])}）；S1"
      f"（{S(A, 'all_task', 'S1')} → {S(A, 'state_mm', 'S1')}）和 O2（{S(A, 'all_task', 'O2')} → {S(A, 'state_mm', 'O2')}）的变化不显著。")
    w(f"- 只换动作：{S(A, 'act_mm')}/200；状态和动作一起换：{S(A, 'state_act_mm')}/200。和三部分都换（{S(A, 'all_mm')}/200）一样，"
      f"四个任务都是 0/50（对本任务示范 p = {fmt_p(sm['act_mm']['p'])}）。")
    w("")

    # 2
    o2a = {c: O(A, c, "O2") for c in ("act_mm", "state_act_mm", "all_mm")}
    o2b = {c: O(B, c, "O2") for c in ("act_mm", "state_act_mm", "all_mm")}
    o1o = [O(m, c, "O1") for m in MODELS for c in CONDS]
    sp_o = [O(A, c, k) for c in CONDS for k in ("S1", "S2")]
    sp_ob = [O(B, c, k) for c in CONDS for k in ("S1", "S2")]
    cc = {m: [lift(m, c, "O1", "cream_cheese_1") for c in ("act_mm", "state_act_mm", "all_mm")] for m in MODELS}
    ck = {m: [lift(m, c, "S2", "cookies_1") for c in ("act_mm", "state_act_mm", "all_mm")] for m in MODELS}
    s1none = [F(A, c, "S1")["none"] for c in ("act_mm", "state_act_mm", "all_mm")]
    ram = [lift(A, c, "S1", "glazed_rim_porcelain_ramekin_1") for c in ("state_act_mm", "all_mm")]
    ramb = [lift(B, c, "S1", "glazed_rim_porcelain_ramekin_1") for c in ("act_mm", "state_act_mm", "all_mm")]
    lyO1, lyO2, lyS1, lyS2 = (list(lay[k]["distance_m"].items()) for k in ("O1", "O2", "S1", "S2"))
    assert min(o2a.values()) >= 40 and max(o1o) == 0 and max(sp_o) == 0 and max(sp_ob) <= 2
    assert O(B, "all_task", "S2") == max(sp_ob) and min(s1none) > 25 and min(ramb) > 25
    assert lyO1[0][0] == "cream_cheese_1" and lyO2[0][0] == "milk_1" and lyS2[0][0] == "cookies_1" and lyS1[0][0] == "plate_1"
    assert min(cc[A]) >= 40 and O(A, "img_mm") == 0 and O(A, "state_mm") == 0
    w("**2. 机器人是不是照着被换掉的那部分去做了**（第 2 节“别的任务”，第 4 节“抬起过哪些物体”）。照着做了。从抬起了哪个物体看，"
      "机器人去的是配对示范里手臂去的位置，而不是去找配对示范里的那个物体；只有配对任务的物体正好在那个位置上时（O2），才算“做了别的任务”。")
    w(f"- O2（番茄酱）换上 O1 示范的动作：机器人把牛奶放进篮子，cf_a2_demo_siglip 只换动作 {o2a['act_mm']}/50、状态和动作一起换 "
      f"{o2a['state_act_mm']}/50、三部分都换 {o2a['all_mm']}/50；cf_a2 分别是 {o2b['act_mm']}/50、{o2b['state_act_mm']}/50、{o2b['all_mm']}/50。"
      f"O2 场景里的牛奶就在 O1 场景里牛奶的位置上（相距 {100 * lyO2[0][1]:.1f} cm）。")
    w(f"- O1（牛奶）换上 O2 示范的动作：番茄酱一次也没进篮子（两个模型、6 个条件都是 0/50）。机器人抬起的是奶油奶酪（cream_cheese_1）："
      f"cf_a2_demo_siglip 在只换动作、状态和动作一起换、三部分都换时分别是 {cc[A][0]}/50、{cc[A][1]}/50、{cc[A][2]}/50，cf_a2 是 "
      f"{cc[B][0]}/50、{cc[B][1]}/50、{cc[B][2]}/50。O1 场景里奶油奶酪正好在 O2 场景里番茄酱的位置上（相距 {100 * lyO1[0][1]:.1f} cm）。")
    w(f"- Spatial：另一只碗一次也没有被放到盘子上（cf_a2_demo_siglip 两个任务 6 个条件都是 0/50；cf_a2 最多 {max(sp_ob)}/50，是 S2 的本任务示范）。"
      f"S2 换上 S1 示范的动作后，机器人去抬 S1 示范里碗所在位置上的饼干盒（相距 {100 * lyS2[0][1]:.1f} cm），cf_a2_demo_siglip "
      f"{ck[A][0]}/50、{ck[A][1]}/50、{ck[A][2]}/50，cf_a2 {ck[B][0]}/50、{ck[B][1]}/50、{ck[B][2]}/50。S2 示范里碗的位置在 S1 场景里是空的"
      f"（最近的是 {100 * lyS1[0][1]:.1f} cm 外的盘子），cf_a2_demo_siglip 多数什么都没抬起来（{s1none[0]}/50、{s1none[1]}/50、{s1none[2]}/50），"
      f"状态和动作一起换、三部分都换时有 {ram[0]}/50、{ram[1]}/50 次抬起了 ramekin，只换动作时有 {F(A, 'act_mm', 'S1')['target']}/50 次抬起了本任务的碗；"
      f"cf_a2 多数去抬 ramekin（{ramb[0]}/50、{ramb[1]}/50、{ramb[2]}/50）。")
    w(f"- 只换图像时没有“做了别的任务”（cf_a2_demo_siglip {O(A, 'img_mm')}/200，cf_a2 {O(B, 'img_mm')}/200，本任务示范时 "
      f"{O(A, 'all_task')}/200 和 {O(B, 'all_task')}/200）。只换状态时 cf_a2_demo_siglip 仍然去抬本任务的目标（S1 "
      f"{lift(A, 'state_mm', 'S1', 'akita_black_bowl_1')}/50、O1 {lift(A, 'state_mm', 'O1', 'milk_1')}/50、O2 "
      f"{lift(A, 'state_mm', 'O2', 'tomato_sauce_1')}/50；S2 只有 {lift(A, 'state_mm', 'S2', 'akita_black_bowl_1')}/50，"
      f"{F(A, 'state_mm', 'S2')['failures']} 次失败里 {F(A, 'state_mm', 'S2')['none']} 次什么都没抬起来），从不做别的任务；"
      f"cf_a2 在 Object 上会跟着换来的状态走（O1 抬奶油奶酪 {lift(B, 'state_mm', 'O1', 'cream_cheese_1')}/50，O2 把牛奶放进篮子 "
      f"{O(B, 'state_mm', 'O2')}/50）。")
    w("")

    # 3
    sa, sb = P(A, "state_mm vs act_mm"), P(B, "state_mm vs act_mm")
    assert sa["p"] < 0.001 and sb["p"] < 0.001 and S(A, "act_mm") <= S(A, "state_mm") / 10 and S(B, "act_mm") <= S(B, "state_mm") / 10
    assert T(B, "state_mm", "O1")["p"] < 0.001 and T(B, "state_mm", "O2")["p"] < 0.001
    w(f"**3. 状态序列和动作序列哪一个起决定作用**：动作序列。动作换成配对任务的，两个模型都几乎不成功（{S(A, 'act_mm')}/200、"
      f"{S(B, 'act_mm')}/200）；状态换掉还有 {S(A, 'state_mm')}/200 和 {S(B, 'state_mm')}/200。只有本任务的状态完全不够；只有本任务的动作也不总够，"
      "有的任务上状态换掉会掉很多。")
    w(f"- cf_a2_demo_siglip：只换动作 {S(A, 'act_mm')}/200，只换状态 {S(A, 'state_mm')}/200（McNemar {sa['only_a']}/{sa['only_b']}，"
      f"p = {fmt_p(sa['p'])}）。状态对、动作换掉，一次也不成功；动作对、状态换掉，还有 {S(A, 'state_mm')}/200（本任务示范 "
      f"{S(A, 'all_task')}/200），但 S2 从 {S(A, 'all_task', 'S2')} 掉到 {S(A, 'state_mm', 'S2')}、O1 从 {S(A, 'all_task', 'O1')} 掉到 "
      f"{S(A, 'state_mm', 'O1')}。")
    w(f"- cf_a2：只换动作 {S(B, 'act_mm')}/200，只换状态 {S(B, 'state_mm')}/200（{sb['only_a']}/{sb['only_b']}，p = {fmt_p(sb['p'])}），"
      f"也是动作决定。不同的是 cf_a2 在 Object 上也离不开状态：只换状态时 O1 {S(B, 'all_task', 'O1')} → {S(B, 'state_mm', 'O1')}、"
      f"O2 {S(B, 'all_task', 'O2')} → {S(B, 'state_mm', 'O2')}。")
    acts = [ch(A, "act_mm", k) for k in TASKS]; sas = [ch(A, "state_act_mm", k) for k in TASKS]
    sts = [ch(A, "state_mm", k) for k in TASKS]
    assert max(sts) < min(acts)
    w(f"- 探针结果一样：cf_a2_demo_siglip 只换动作的变化（{rng(acts)}）接近状态和动作一起换（{rng(sas)}），只换状态只有 {rng(sts)}。")
    w("")

    # 4
    mm = N["mcnemar_models"]; mo = N["mcnemar_models_other"]
    imb = P(B, "img_mm vs all_task")
    ia = [ch(A, "img_mm", k) for k in TASKS]; ib = [ch(B, "img_mm", k) for k in TASKS]
    assert mm["all_task"]["p"] > 0.05 and imb["p"] > 0.05 and sm["img_mm"]["p"] > 0.05 and max(ib) < 0.001
    assert T(B, "state_mm", "S1")["p"] < 0.05 and S(B, "state_mm", "S1") > S(B, "all_task", "S1") and S(B, "state_mm", "S2") > S(B, "all_task", "S2")
    assert T(B, "state_mm", "S2")["p"] > 0.05
    assert mo["state_mm"]["p"] < 0.01 and mo["act_mm"]["p"] < 0.001 and mm["state_mm"]["p"] > 0.05
    w("**4. CF-A'（cf_a2）和 cf_a2_demo_siglip 有什么不同**：")
    w(f"- 本任务示范时没有显著差别：{S(A, 'all_task')}/200 和 {S(B, 'all_task')}/200（McNemar {mm['all_task']['only_a']}/{mm['all_task']['only_b']}，"
      f"p = {fmt_p(mm['all_task']['p'])}）。")
    w(f"- 示范图像：两个模型换图像都不影响闭环（cf_a2 {S(B, 'img_mm')} 对 {S(B, 'all_task')}，p = {fmt_p(imb['p'])}；cf_a2_demo_siglip "
      f"{S(A, 'img_mm')} 对 {S(A, 'all_task')}，p = {fmt_p(sm['img_mm']['p'])}）。这和探针一致：cf_a2 换图像只改变 {rng(ib)}，确实不读示范图像；"
      f"cf_a2_demo_siglip 改变 {rng(ia)}，独立的示范 SigLIP 让预测对示范图像稍微敏感，但闭环里看不出来。")
    w(f"- 状态序列：cf_a2 更依赖它，而且依赖的方式和任务有关。只换状态时 cf_a2 在 Object 上掉得多（O1 {S(B, 'all_task', 'O1')} → "
      f"{S(B, 'state_mm', 'O1')}，O2 {S(B, 'all_task', 'O2')} → {S(B, 'state_mm', 'O2')}），还会照着换来的状态去配对示范的位置"
      f"（做了别的任务 {O(B, 'state_mm')}/200，cf_a2_demo_siglip {O(A, 'state_mm')}/200，模型间 p = {fmt_p(mo['state_mm']['p'])}）；"
      f"在 Spatial 上反而升高（S1 {S(B, 'all_task', 'S1')} → {S(B, 'state_mm', 'S1')}，p = {fmt_p(T(B, 'state_mm', 'S1')['p'])}；S2 "
      f"{S(B, 'all_task', 'S2')} → {S(B, 'state_mm', 'S2')}，p = {fmt_p(T(B, 'state_mm', 'S2')['p'])}，不显著）。cf_a2_demo_siglip 只换状态时掉在 S2 和 O1。"
      f"两者合计相近（{S(A, 'state_mm')} 和 {S(B, 'state_mm')}，p = {fmt_p(mm['state_mm']['p'])}）。")
    w(f"- 动作序列：只换动作时 cf_a2_demo_siglip 完全跟着换来的动作走（O2 把牛奶放进篮子 {O(A, 'act_mm', 'O2')}/50），cf_a2 只有 "
      f"{O(B, 'act_mm', 'O2')}/50（模型间 p = {fmt_p(mo['act_mm']['p'])}），另有 {S(B, 'act_mm', 'O2')}/50 次完成了本任务；状态和动作一起换时两者一样"
      f"（{O(A, 'state_act_mm', 'O2')}/50 和 {O(B, 'state_act_mm', 'O2')}/50）。也就是说 cf_a2 要状态和动作都换掉才完全跟着配对示范走，"
      "cf_a2_demo_siglip 换掉动作就够了。")
    w("")

    # 5
    pc = N["probe_vs_closed_loop"]
    dsa = max(abs(ch(m, "state_act_mm", k) - ch(m, "all_mm", k)) for m in MODELS for k in TASKS)
    ao = [ch(m, "act_mm", k) for m in MODELS for k in ("O1", "O2")]
    assert dsa < 0.001 and ch(B, "state_mm", "O1") > ch(A, "state_mm", "O1") and ch(B, "state_mm", "O2") > ch(A, "state_mm", "O2")
    assert mae(A, "state_mm", "S2") < mae(A, "all_task", "S2") and mae(B, "state_mm", "S1") < mae(B, "all_task", "S1")
    w("**5. 闭环结果和离线探针一致吗**：方向和排序大体一致，大小对不上。")
    w(f"- 一致的地方：换图像时探针变化最小，闭环没有显著变化；换动作时探针变化大，闭环降到 {S(A, 'act_mm')}/200 和 {S(B, 'act_mm')}/200；"
      f"状态和动作一起换与三部分都换的探针变化几乎相同（cf_a2_demo_siglip 的 S1 {ch(A, 'state_act_mm', 'S1'):.4f} 和 {ch(A, 'all_mm', 'S1'):.4f}、"
      f"S2 {ch(A, 'state_act_mm', 'S2'):.4f} 和 {ch(A, 'all_mm', 'S2'):.4f}，其余任务和 cf_a2 更接近），闭环也一样（都是 0/200）；cf_a2 在 Object 上对状态的探针变化"
      f"（O1 {ch(B, 'state_mm', 'O1'):.4f}、O2 {ch(B, 'state_mm', 'O2'):.4f}）比 cf_a2_demo_siglip（{ch(A, 'state_mm', 'O1'):.4f}、"
      f"{ch(A, 'state_mm', 'O2'):.4f}）大，闭环里也是 cf_a2 掉得多。20 个（条件，任务）点上，闭环成功次数下降和探针变化的 Spearman 相关是 "
      f"{pc[A]['spearman_change_vs_success_drop']:.2f}（cf_a2_demo_siglip）和 {pc[B]['spearman_change_vs_success_drop']:.2f}（cf_a2），"
      f"和探针 MAE 增加的相关是 {pc[A]['spearman_mae_increase_vs_success_drop']:.2f} 和 {pc[B]['spearman_mae_increase_vs_success_drop']:.2f}。")
    w(f"- 对不上的地方：cf_a2_demo_siglip 在 S2 只换状态，探针变化 {ch(A, 'state_mm', 'S2'):.4f}，MAE 还从 {mae(A, 'all_task', 'S2'):.4f} 降到 "
      f"{mae(A, 'state_mm', 'S2'):.4f}，闭环却从 {S(A, 'all_task', 'S2')} 掉到 {S(A, 'state_mm', 'S2')}；cf_a2 在 S1 只换状态，探针变化 "
      f"{ch(B, 'state_mm', 'S1'):.4f}，闭环从 {S(B, 'all_task', 'S1')} 升到 {S(B, 'state_mm', 'S1')}。Object 上只换动作的探针变化只有 "
      f"{rng(ao)}，闭环却是 0–{max(S(m, 'act_mm', k) for m in MODELS for k in ('O1', 'O2'))}/50。探针只看数据集帧上的前 5 步动作，"
      "闭环里小的偏差会累积成去了哪里、抓了什么。")
    w(f"- 闭环对很小的动作差别也敏感：cf_a2 换图像时预测动作只变 {rng(ib)}，闭环里仍有 {imb['only_a']} + {imb['only_b']} 对结果不同，"
      f"而重跑本任务示范时 200 对全部相同（第 6 节）。所以比较闭环条件要看净差和配对检验，不能看单次是否翻转。")
    assert N["repro"][B]["total"]["agree"] == N["repro"][A]["total"]["agree"] == 200
    w("")

    # 6
    fa, fb = F(A, "all_task"), F(B, "all_task")
    ta, tb = N["failures_threshold"][A], N["failures_threshold"][B]
    assert fa["target"] > fa["none"] > fa["other"] + fa["third"] and fb["target"] > fb["none"] > fb["other"] + fb["third"]
    wrong = {m: {th: v["all_task"]["other"] + v["all_task"]["third"] for th, v in N["failures_threshold"][m].items()} for m in MODELS}
    assert all(len(set(v.values())) == 1 for v in wrong.values())
    fmt4 = lambda v: f"{v['other']}/{v['target']}/{v['third']}/{v['none']}"  # noqa: E731
    lf = N["lift"]
    omin = min(lf[m][k]["success_target_min"] for m in MODELS for k in ("O1", "O2"))
    sp05 = [lf[m][k]["success_target_p05"] for m in MODELS for k in ("S1", "S2")]
    sbelow = sum(lf[m][k]["success_target_below"] for m in MODELS for k in ("S1", "S2"))
    sn = sum(lf[m][k]["n_success"] for m in MODELS for k in ("S1", "S2"))
    pl = {x: sum(lf[m][k][f"container_{x}"] for m in MODELS for k in ("S1", "S2")) for x in ("below_1cm", "1cm_to_threshold", "above")}
    oo = {x: sum(lf[m][k][f"other_objects_{x}"] for m in MODELS for k in ("O1", "O2")) for x in ("below_1cm", "1cm_to_threshold", "above")}
    assert omin > 2 * LIFT and pl["1cm_to_threshold"] > 3 * pl["above"] and oo["1cm_to_threshold"] < 0.05 * sum(oo.values())
    w(f"**6. 本任务示范时失败的 episode 是怎么失败的**（第 4 节，抬起阈值 {LIFT * 100:.0f} cm）：主要是抓对了但没放好，其次是什么都没抓起来，几乎不抓错。")
    w(f"- cf_a2_demo_siglip 失败 {fa['failures']} 次：抓错东西 {fa['other'] + fa['third']} 次（另一个物体 {fa['other']}，第三个物体 {fa['third']}），"
      f"抓对了但没放好 {fa['target']} 次（S1 {F(A, 'all_task', 'S1')['target']}、S2 {F(A, 'all_task', 'S2')['target']}、O1 "
      f"{F(A, 'all_task', 'O1')['target']}、O2 {F(A, 'all_task', 'O2')['target']}），什么都没抓起来 {fa['none']} 次（其中 O1 "
      f"{F(A, 'all_task', 'O1')['none']} 次）。")
    w(f"- cf_a2 失败 {fb['failures']} 次：抓错东西 {fb['other'] + fb['third']} 次（S2 另一只碗 {F(B, 'all_task', 'S2')['other']} 次，"
      f"第三个物体 {fb['third']} 次），抓对了但没放好 {fb['target']} 次，什么都没抓起来 {fb['none']} 次。")
    w(f"- 阈值改成 3 cm 或 8 cm（另一个物体/只有目标/第三个物体/什么都没抬起来）：cf_a2_demo_siglip {fmt4(ta['0.03']['all_task'])} 和 "
      f"{fmt4(ta['0.08']['all_task'])}，cf_a2 {fmt4(tb['0.03']['all_task'])} 和 {fmt4(tb['0.08']['all_task'])}。抓错东西的次数不随阈值变"
      f"（{wrong[A]['0.05']} 和 {wrong[B]['0.05']}）；“只有目标”和“什么都没抬起来”之间有几次随阈值移动，8 cm 时 cf_a2 的这两类是 "
      f"{tb['0.08']['all_task']['target']} 和 {tb['0.08']['all_task']['none']}，因为 Spatial 上碗只需抬高几厘米就能放到盘子上。")
    def seq(keys, fn):  # values of the two models x the given tasks, in that order
        return "、".join(fn(lf[m][k]) for m in MODELS for k in keys)

    o_min = seq(("O1", "O2"), lambda v: f"{100 * v['success_target_min']:.1f}")
    o_mid = seq(("O1", "O2"), lambda v: str(v["other_objects_1cm_to_threshold"]))
    s_p05 = seq(("S1", "S2"), lambda v: f"{100 * v['success_target_p05']:.1f}")
    s_low = seq(("S1", "S2"), lambda v: f"{v['success_target_below']}/{v['n_success']}")
    p_mid = seq(("S1", "S2"), lambda v: str(v["container_1cm_to_threshold"]))
    p_hi = seq(("S1", "S2"), lambda v: str(v["container_above"]))
    w(f"- 阈值取 {LIFT * 100:.0f} cm 的理由（第 4 节的阈值表，下面每组数依次是 cf_a2_demo_siglip 和 cf_a2 的两个任务）：Object 上成功时目标最少也升高了 "
      f"{o_min} cm，其余物体抬高在 1–5 cm 之间的只有 {o_mid} 个；Spatial 上成功时目标抬高的 5% 分位是 {s_p05} cm，"
      f"低于 {LIFT * 100:.0f} cm 的成功只有 {s_low}，而盘子被碰到时多是翘起 1–5 cm（{p_mid} 次），翘起 5 cm 以上的只有 {p_hi} 次。"
      f"{LIFT * 100:.0f} cm 在“碰到、推动”和“抓起来”之间。")
    return L


def cmd_layout() -> None:
    """Mean initial xy of every movable object over the 50 evaluation init states of each held-out task (after the 10
    settle steps), and for each task the objects of its scene nearest to where the paired task's target object starts
    in the paired scene -> outputs/report/scene_layout.json."""
    from libero_icl import common
    from libero_icl.eval_libero import OTHER_TASK

    pos = {}
    for key, (suite_name, tid) in TASKS.items():
        suite = common.get_suite(suite_name)
        env = common.make_env(suite.get_task(tid), common.LIBERO_ENV_RESOLUTION, seed=7)
        acc = {}
        for i, st in enumerate(suite.get_task_init_states(tid)[:N_TRIALS]):
            env.reset()
            env.set_init_state(st)
            for _ in range(common.NUM_STEPS_WAIT):
                env.step(common.DUMMY_ACTION)
            e = env.env
            for n in e.objects_dict:
                acc.setdefault(n, []).append(np.asarray(e.sim.data.body_xpos[e.obj_body_id[n]][:3], float))
        env.close()
        pos[key] = {n: {"mean_xyz": np.mean(v, 0).round(4).tolist(), "std_xy": np.std(np.asarray(v)[:, :2], 0).round(4).tolist()}
                    for n, v in acc.items()}
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "objects": pos, "nearest_to_paired_target": {}}
    for key, (suite_name, tid) in TASKS.items():
        pk = PAIR[key]
        ptarget = OTHER_TASK[TASKS[pk]]["target"]
        p = np.asarray(pos[pk][ptarget]["mean_xyz"][:2])
        d = {n: float(np.linalg.norm(np.asarray(v["mean_xyz"][:2]) - p)) for n, v in pos[key].items()}
        out["nearest_to_paired_target"][key] = {"paired_target": ptarget, "paired_target_xy": p.round(4).tolist(),
                                                "distance_m": dict(sorted(((n, round(x, 4)) for n, x in d.items()), key=lambda t: t[1]))}
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "scene_layout.json").write_text(json.dumps(out, indent=1))
    for key, v in out["nearest_to_paired_target"].items():
        print(key, v["paired_target"], v["paired_target_xy"], list(v["distance_m"].items())[:3])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "report", "layout"])
    args = p.parse_args()
    {"check": cmd_check, "report": cmd_report, "layout": cmd_layout}[args.cmd]()


if __name__ == "__main__":
    main()
