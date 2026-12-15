"""REPORT_E51_DATA.md (latent_e51/GOAL.md section 1.6, M3) from the files under outputs/:

  python -m e51_report    -> outputs/report/REPORT_E51_DATA.md and outputs/report/numbers_e51_data.json

Inputs: outputs/report/e51_theta.json, e51_checks.json, e51_index.json, e51_counts.json, render_check_m0.json, the
result files outputs/eval/e51_*/ (and E5.0's $LL/outputs/eval/e50/, read only, through e51_theta.json and
e51_checks.json), logs/driver.log (start and end of every cell, copied into numbers_e51_data.json -> times) and the
sizes on disk (du -sb, numbers_e51_data.json -> space_bytes). Every number of the report is in numbers_e51_data.json
or in the file its section names, all under outputs/ (or E5.0's results under $LL/outputs/).

Before anything is written the script asserts (verify()):
  - e51_counts.json equals the counts recomputed from the result files (e51_index.build, counts, npz_sizes);
  - the counts equal a second, independent count over the entries of e51_index.json;
  - every cell's successes per attempt (e51_checks.json, the tables) equal the result file's trials and header;
  - e51_theta.json's per-task successes equal the result files, and its training angles equal the rule applied again;
  - e51_checks.json's reproduction numbers equal a new comparison with E5.0's files.
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import re
import subprocess
import sys
import time

import cells as C
import e51_checks as K
import multi_attempt as M
import e51_index as I
import e51_theta as T

LL = C.LL
REP = LL / "outputs/report"
E51 = LL.parent
DRIVER_LOG = LL / "logs/driver.log"
SRC = {"theta": "outputs/report/e51_theta.json", "checks": "outputs/report/e51_checks.json",
       "index": "outputs/report/e51_index.json", "counts": "outputs/report/e51_counts.json",
       "render": "outputs/report/render_check_m0.json", "driver_log": "logs/driver.log",
       "results": "outputs/eval/e51_*/*/*/task_XX.json", "e50": "$LL/outputs/eval/e50/*/*/task_XX.json"}
META = ("time_utc", "code", "doc")


def load(name: str) -> dict:
    return json.loads((LL / SRC[name]).read_text())


def pct(k: int, n: int, nd: int = 0) -> str:
    return f"{k}/{n}（{100 * k / n:.{nd}f}%）" if n else "–"


def table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return out + [""]


# ----------------------------------------------------------------------------------------------------------------------
# assertions

def strip_meta(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in META}


def independent_counts(index: dict) -> dict:
    """with_target / with_failure / with_both and target / failure attempts, counted again from the index entries."""
    out = {}
    for e in index["scenes"]:
        if e["kind"] == "l1":
            for h, r in e["hidden"].items():
                z = out.setdefault(("l1", e["split"], e["group"], h), [0, 0, 0, 0, 0])
                t, f = len(r["targets"]), len(r["failures"])
                z[0] += t > 0
                z[1] += f > 0
                z[2] += t > 0 and f > 0
                z[3] += t
                z[4] += f
        else:
            z = out.setdefault(("l2", e["split"], str(e["theta_abs"])), [0, 0, 0, 0, 0])
            t = sum(a["compensate"] and a["success"] for a in e["attempts"])
            f = sum((not a["compensate"]) and (not a["success"]) for a in e["attempts"])
            z[0] += t > 0
            z[1] += f > 0
            z[2] += t > 0 and f > 0
            z[3] += t
            z[4] += f
    return out


def verify(theta: dict, checks: dict, index: dict, cnt: dict) -> dict:
    """The assertions of the module docstring; returns what was compared."""
    thetas = C.e51_train_thetas()
    assert thetas == theta["train_thetas"], (thetas, theta["train_thetas"])
    results = I.load_results(C.cells("e51_l1") + C.cells("e51_l2"))
    idx2 = I.build(results, thetas)
    assert strip_meta(index) == idx2, "e51_index.json differs from the index rebuilt from the result files"
    cnt2 = I.counts(idx2, I.npz_sizes({g: C.cells(g) for g in C.E51_GROUPS}))
    assert strip_meta(cnt) == cnt2, "e51_counts.json differs from the counts rebuilt from the result files"
    ind = independent_counts(index)
    n_cmp = 0
    for (kind, sp, *rest), z in ind.items():
        c = cnt["l1"][sp][rest[0]][rest[1]] if kind == "l1" else cnt["l2"][sp][rest[0]]["pooled"]
        assert [c["with_target"], c["with_failure"], c["with_both"], c["target_attempts"], c["failure_attempts"]] == z, \
            (kind, sp, rest, z, c)
        n_cmp += 1
    # every cell: successes per attempt from the trials = header = e51_checks.json
    n_cells = 0
    for g in C.E51_GROUPS:
        for cell in C.cells(g):
            d = json.loads(C.result_path(cell).read_text())
            by_k = [sum(tr["attempts"][k]["success"] for tr in d["trials"]) for k in range(d["attempts"])]
            assert by_k == d["num_success_by_attempt"] == checks["cells"][cell]["num_success_by_attempt"], cell
            n_cells += 1
    # the curve: per-task successes from the result files, and the rule applied again
    cnt_t = T.counts(require_checks=False)
    for th, tasks in cnt_t.items():
        for name, v in tasks.items():
            w = theta["per_angle_task"][str(th)][name]
            assert (v["successes"], v["n"]) == (w["successes"], w["n"]), (th, name)
    again = T.rule({th: v["rate"] for th, v in T.pooled(cnt_t).items()})
    assert again["train_thetas"] == theta["train_thetas"] and abs(again["a_deg"] - theta["a_deg"]) < 1e-12
    rep = K.repro()
    assert (rep["n"], rep["equal"], rep["extra_equal"]) == (checks["repro"]["n"], checks["repro"]["equal"],
                                                           checks["repro"]["extra_equal"])
    return {"index_rebuilt_equal": True, "counts_rebuilt_equal": True, "independent_count_groups": n_cmp,
            "cells_success_checked": n_cells, "curve_cells_checked": sum(len(v) for v in cnt_t.values()),
            "theta_rule_again": again["train_thetas"], "repro_again": [rep["n"], rep["equal"]]}


# ----------------------------------------------------------------------------------------------------------------------
# times and space

def driver_times() -> dict:
    """Start (of the try that wrote the result) and end of every cell from logs/driver.log."""
    start, end = {}, {}
    pat_s = re.compile(r"^(\S+ \S+) (\S+) -> GPU (\S+) slot (\d+) \(pid \d+, try (\d+)\)")
    pat_e = re.compile(r"^(\S+ \S+) (\S+) exited (-?\d+) on GPU \S+ slot \d+: (result written|NO RESULT)")
    for line in DRIVER_LOG.read_text().splitlines():
        m = pat_s.match(line)
        if m:
            start[m.group(2)] = m.group(1)
            continue
        m = pat_e.match(line)
        if m and m.group(4) == "result written":
            end[m.group(2)] = m.group(1)

    def sec(t):
        return time.mktime(time.strptime(t, "%Y-%m-%d %H:%M:%S"))

    out = {"cells": {}, "phases": {}}
    for c in set(start) & set(end):
        out["cells"][c] = {"start": start[c], "end": end[c], "minutes": round((sec(end[c]) - sec(start[c])) / 60, 1)}
    for ph, gs in K.PHASES.items():
        cl = [c for g in gs for c in C.cells(g) if c in out["cells"]]
        if cl:
            s0 = min(out["cells"][c]["start"] for c in cl)
            e0 = max(out["cells"][c]["end"] for c in cl)
            out["phases"][ph] = {"cells": len(cl), "start": s0, "end": e0, "minutes": round((sec(e0) - sec(s0)) / 60, 1)}
    return out


def du(path: pathlib.Path) -> int:
    r = subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout else 0


# ----------------------------------------------------------------------------------------------------------------------
# report

def e50_reference() -> dict:
    """E5.0's experts from its result files ($LL, read only): the 5 L1 candidates (init states 0-49, K = 1) and the
    compensated experts at 45 and 90 degrees (6 tasks pooled)."""
    out = {"l1": {}, "l2c": {}}
    for cell in C.cells("e51_l1"):
        s = K.spec(cell)
        p = K.e50_l1_path(*s["l1"], s["task_id"])
        d = json.loads(p.read_text())
        out["l1"][s["cond"]] = {"successes": sum(tr["attempts"][0]["success"] for tr in d["trials"]),
                                "n": len(d["trials"]), "result": K.rel(p)}
    for th in C.L2_COMP:
        k = n = 0
        for suite, tid, _ in C.L2_TASKS:
            d = json.loads(K.e50_l2_path(th, suite, tid, comp=True).read_text())
            k += sum(tr["attempts"][0]["success"] for tr in d["trials"])
            n += len(d["trials"])
        out["l2c"][str(th)] = {"successes": k, "n": n, "result": f"$LL/outputs/eval/e50/l2_t{th:02d}c/<suite>/task_XX.json"}
    return out


def build_numbers() -> dict:
    theta, checks, index, cnt = load("theta"), load("checks"), load("index"), load("counts")
    assert checks["ok"], "e51_checks.json is not ok"
    ver = verify(theta, checks, index, cnt)
    times = driver_times()
    space = {"latent_e51": du(E51), "outputs_eval": du(LL / "outputs/eval"), "code_cf": du(LL / "code_cf"),
             "cache": du(LL / ".cache"), "logs": du(LL / "logs"), "states_npz": cnt["states_bytes"]["total"]}
    cells = {}
    for g in C.E51_GROUPS:
        for c in C.cells(g):
            r = checks["cells"][c]
            cells[c] = {k: r[k] for k in ("num_success_by_attempt", "successes", "episodes", "num_trials", "attempts",
                                          "seconds", "states_bytes", "gpu", "time_utc", "ok")}
            cells[c]["wall_minutes"] = times["cells"].get(c, {}).get("minutes")
    return {"generated_utc": time.strftime("%F %T", time.gmtime()), "report_code": M.VERSION, "sources": SRC,
            "verified": ver,
            "theta": {k: theta[k] for k in ("a_deg", "b_deg", "b_minus_a", "mid_deg", "branch", "train_thetas",
                                            "test_thetas", "too_close", "pooled", "per_angle_task", "e50_only",
                                            "code", "rule")},
            "checks": {"ok": checks["ok"], "groups": checks["groups"], "phases": checks["phases"],
                       "scenes_across_cells": {k: checks["scenes_across_cells"][k] for k in ("keys", "hash_records", "ok")},
                       "repro": {k: checks["repro"][k] for k in ("n", "equal", "n_l1", "equal_l1", "n_repro",
                                                                 "equal_repro", "extra_equal", "expected", "ok")},
                       "repro_cells": {c: {k: v[k] for k in ("n", "equal", "mine_success", "ref_success", "extra_equal",
                                                             "reference")}
                                       for part in ("l1", "repro_t30") for c, v in checks["repro"][part].items()},
                       "curve_vs_l2": {k: checks["curve_vs_l2"][k] for k in ("thetas", "n", "equal", "ok")},
                       "experts": checks["experts"], "versions": checks["versions"], "test_inits": checks["test_inits"]},
            "counts": {k: cnt[k] for k in ("l1", "l2", "attempts", "states_bytes")},
            "index": {"n_scenes": index["n_scenes"], "by_kind": index["n_scenes_by_kind"],
                      "excluded_test_scenes": len(index["excluded_test_scenes"])},
            "cells": cells, "times": times, "space_bytes": space, "e50_reference": e50_reference(),
            "render_check": {k: load("render")[k] for k in ("host", "time_utc", "good_gpus")}}


def hist(h: dict) -> str:
    return ", ".join(f"{k}: {v}" for k, v in h.items())


def mb(x: int) -> str:
    return f"{x / 1e6:.1f} MB"


def write_report(N: dict) -> str:
    th, ch, cn = N["theta"], N["checks"], N["counts"]
    tasks = [n for _, _, n in C.L2_TASKS]
    train = th["train_thetas"]
    L: list[str] = []
    w = L.append
    w("# E5.1 数据准备：LIBERO-Latent 训练场景上带仿真状态的尝试")
    w("")
    w(f"生成：`python -m e51_report`，{N['generated_utc']} UTC，报告代码 `{N['report_code']}`（格子都在 `e51_m1` 上跑）。"
      "数字都在 `outputs/report/numbers_e51_data.json`，每节注明来源文件（路径相对 `$R = latent_e51/ll`；"
      "`$LL/...` 是 E5.0 的只读结果）。生成前脚本断言了：计数文件和从结果文件重算的一致、和索引逐条重数的一致，"
      "每个格子的成功数和结果文件一致，训练角度按规则重算一致，复现比较重做一致（`verified`）。")
    w("")
    # ---- 0
    w("## 0. 结论：逐条回答任务书第 0 节的 3 个问题")
    w("")
    w(f"### 问题 1：L2 训练用哪几个角度？——**{', '.join(f'{t}°' for t in train)}**")
    w("")
    pool = th["pooled"]
    curve_txt = "、".join(f"{t}° {100 * pool[str(t)]['rate']:.1f}%" for t in sorted(map(int, pool)))
    w(f"- 合并 E5.0 的 6 个角度和补测的 20°、25°、35°、40°，6 个任务合计的成功率：{curve_txt}（第 2 节）。")
    w(f"- 按第 1.2 节预先定好的规则（`lib/e51_theta.py`）：降到 50% 的角度 a = {th['a_deg']:.2f}°，降到 30% 的角度 "
      f"b = {th['b_deg']:.2f}°，b − a = {th['b_minus_a']:.2f}°（{'≥' if th['b_minus_a'] >= 6 else '<'} 6°），"
      f"分支 `{th['branch']}`，训练角度 {train}。测试角度 {th['test_thetas']}，每个训练角度离测试角度都不少于 5°。")
    e50o = th["e50_only"]
    w(f"- 只用 E5.0 的 6 个点时规则给出 {e50o['train_thetas']}（a = {e50o['a_deg']:.2f}°，b = {e50o['b_deg']:.2f}°），"
      f"补测后是 {train}。")
    w("")
    w("### 问题 2：训练和验证场景上，每个场景、每种隐藏目标，各有多少条可用的目标和失败？")
    w("")
    rng = {n: (lo, hi) for n, lo, hi in I.SPLITS}
    w("训练要用的是\"两者都有\"的场景：上下文里放失败，目标是专家的成功。每行是一种（划分，L1 组和隐藏目标 / L2 训练角度）。\"每场景目标数\"是\"目标条数: 场景数\"，失败同样；目标和失败的"
      "定义见第 5 节。L2 的一行是 6 个任务合计。")
    w("")
    rows = []
    for sp in I.INDEXED_SPLITS:
        for g, hz in cn["l1"][sp].items():
            for h, z in hz.items():
                rows.append([f"{sp}（{rng[sp][0]}–{rng[sp][1]}）", f"L1 {g}", h, z["scenes"], z["with_target"],
                             z["with_failure"], z["with_both"], hist(z["targets_per_scene"]),
                             hist(z["failures_per_scene"])])
        for t, v in cn["l2"][sp].items():
            z = v["pooled"]
            rows.append([f"{sp}（{rng[sp][0]}–{rng[sp][1]}）", "L2", f"{t}°", z["scenes"], z["with_target"],
                         z["with_failure"], z["with_both"], hist(z["targets_per_scene"]), hist(z["failures_per_scene"])])
    L += table(["划分", "类型", "隐藏目标 / 角度", "场景", "≥1 目标", "≥1 失败", "两者都有", "每场景目标数",
                "每场景失败数"], rows)
    bowl_tr = cn["l1"]["train"].get("bowl", {})
    if bowl_tr:
        w("- bowl 组每种隐藏目标下有至少 2 种不同候选的\"完成了但选错\"失败的训练场景数："
          + "、".join(f"{h} {z['with_2_wrong_goals']}/{z['scenes']}" for h, z in bowl_tr.items()) + "。")
    w("- 每个场景的明细（每次尝试的格子、第几次、成败、`l1.selected` 和结局、步数、npz 路径和数组前缀）在 "
      "`outputs/report/e51_index.json`，计数在 `e51_counts.json`（第 5 节）。")
    w("")
    rp = ch["repro"]
    w(f"### 问题 3：d9r42 上新版本运行器跑出的第 1 次尝试和 E5.0 逐个相同吗？——"
      f"**{'相同' if rp['ok'] else '不完全相同'}：{rp['equal']}/{rp['n']}**")
    w("")
    w(f"- L1 专家 5 个格子初始状态 0–34：{rp['equal_l1']}/{rp['n_l1']} 相同；`e51_repro`（30°，6 个任务，初始状态 0–9）："
      f"{rp['equal_repro']}/{rp['n_repro']} 相同。比较的是成功、步数、查询次数、末端轨迹（每步一个点）和场景哈希。")
    w(f"- 另外比较了结束原因、reset 前 numpy 状态的哈希、第一次合夹爪的记录和 L1/L2 记录：{rp['extra_equal']}/{rp['n']} 相同。")
    w("- E5.0 在 qkjhj 上用 `latent_m1` 跑，K = 1，不存状态；这次在 d9r42 上用 `e51_m1`（E7.1 的运行器加搬家），"
      "L1 格子 K = 2，所有格子带 `--save_states 1`。")
    cv = ch["curve_vs_l2"]
    if cv["thetas"]:
        w(f"- 同一台机器上的另一个对照：训练角度 {cv['thetas']} 也是补测角度，`e51_l2` 的 B0 格子（K = 3）第 1 次尝试和 "
          f"`e51_curve` 同角度格子初始状态 0–34 的第 1 次尝试 {cv['equal']}/{cv['n']} 相同（后面的尝试不影响第 1 次）。")
    w("")
    # ---- 1
    w("## 1. 设置")
    w("")
    w(f"- 机器 t-20261129233922-d9r42-worker-0，8 张 H20；渲染自检 {N['render_check']['time_utc']} 通过的卡："
      f"{N['render_check']['good_gpus']}（`{SRC['render']}`）。每卡最多 3 个进程，显存比例 0.18，"
      "`MUJOCO_EGL_DEVICE_ID` = `CUDA_VISIBLE_DEVICES`。")
    w(f"- 代码：`$R`（libero_latent 的 clone，`e51` 分支）tag `e51_m1`；模型代码 `$R/code_cf` 在 `demo_swap_m1`。"
      f"所有结果记的版本：{ch['versions']['pairs']}（`{SRC['checks']}` → `versions`）。")
    w("- 模型 B0（`--config b0`，检查点 `$CF/outputs/checkpoints/b0/run/29999`），`--policy contextflow --exclude \"\" "
      "--seed 7 --replan_steps 5 --init_offset 0 --save_states 1`，纹理颜色修正，env seed 7，10 步等待，最多步数 "
      "Spatial 220、Object 280、Goal 300。")
    ti = ch["test_inits"]
    w(f"- 划分：训练 0–29，验证 30–34，测试 35–49。有初始状态 35–49 的格子共 {ti['cells_with_init_35_or_more']} 个，"
      f"{'全是' if ti['only_curve'] else '**不全是**'} `e51_curve` 的（`{SRC['checks']}` → `test_inits`）；"
      f"索引里没有这些场景（`{SRC['index']}` → `excluded_test_scenes` 为 {N['index']['excluded_test_scenes']} 个，"
      "所有场景的初始状态都小于 35，`e51_index.build` 断言）。")
    w("")
    rows = []
    for g in C.E51_GROUPS:
        z = ch["groups"][g]
        rows.append([g, z["cells"], z["with_result"], z["ok"], z["episodes"], z["successes"], mb(z["states_bytes"])])
    rows.append(["合计", sum(r[1] for r in rows), sum(r[2] for r in rows), sum(r[3] for r in rows),
                 sum(r[4] for r in rows), sum(r[5] for r in rows), mb(sum(ch["groups"][g]["states_bytes"]
                                                                          for g in C.E51_GROUPS))])
    L += table(["组", "格子", "有结果", "通过核对", "尝试次数", "成功次数", "状态文件"], rows)
    w(f"来源：`{SRC['checks']}` → `groups`。")
    w("")
    # ---- 2
    w("## 2. L2 曲线（B0 不补偿，第 1 次尝试，初始状态 0–49）和角度的决定")
    w("")
    angles = sorted(map(int, th["per_angle_task"]))
    rows = []
    for name in tasks:
        rows.append([name] + [f"{th['per_angle_task'][str(a)][name]['successes']}/50" for a in angles])
    rows.append(["**合计**"] + [f"{pool[str(a)]['successes']}/{pool[str(a)]['n']}（{100 * pool[str(a)]['rate']:.1f}%）"
                               for a in angles])
    rows.append(["Wilson 95%"] + [f"[{100 * pool[str(a)]['wilson95'][0]:.0f}, {100 * pool[str(a)]['wilson95'][1]:.0f}]"
                                  for a in angles])
    rows.append(["来源"] + ["E5.0" if th["per_angle_task"][str(a)][tasks[0]]["source"] == "e50" else "E5.1"
                           for a in angles])
    L += table(["任务"] + [f"{a}°" for a in angles], rows)
    w(f"来源：`{SRC['theta']}` → `per_angle_task`、`pooled`；每格的结果文件记在 `per_angle_task.<角度>.<任务>.result`"
      "（E5.0：`$LL/outputs/eval/e50/l2_tXX/...`；E5.1：`outputs/eval/e51_curve/l2_tXX/...`）。")
    w("")
    w("- 规则（第 1.2 节，`lib/e51_theta.py`）：合并 10 个角度的 6 个任务合计成功率；按角度从小到大、在相邻实测点之间"
      "线性插值，找第一次降到 50% 的角度 a 和第一次降到 30% 的角度 b；训练角度 {a, (a + b)/2, b} 四舍五入（0.5 进一）；"
      "b − a < 6° 时改取 {m − 4, m, m + 4}；离测试角度 15°、45° 不到 5° 就停下来问。"
      f"原文存在 `{SRC['theta']}` → `rule`。")
    w(f"- 结果：a = {th['a_deg']:.3f}°，b = {th['b_deg']:.3f}°，(a + b)/2 = {th['mid_deg']:.3f}°，b − a = {th['b_minus_a']:.3f}°；"
      f"分支 `{th['branch']}` → 训练角度 **{train}**；测试角度 {th['test_thetas']}，离测试角度不到 5° 的：{th['too_close'] or '无'}。")
    w(f"- 规则代码：`lib/e51_theta.py`（sha1 {th['code']['e51_theta_sha1'][:12]}），在 `{th['code']['libero_latent_version']}` 上运行。")
    w("")
    # ---- 3
    w("## 3. 每个格子的成功率")
    w("")
    w("按尝试分开（第 1 次 / 第 2 次 / 第 3 次），每次的分母是初始状态数。来源：每个格子的结果文件 "
      "`outputs/eval/<格子>/task_XX.json` 的 `trials`，汇总在 `outputs/report/e51_checks.json` → `cells`。")
    w("")
    w("### 3.1 L1 专家（`e51_l1`，初始状态 0–34，K = 2，给候选的真实指令，`instructed` 判定）")
    w("")
    rows = []
    ref = N["e50_reference"]
    for c in C.cells("e51_l1"):
        z, ex = N["cells"][c], ch["experts"]["l1"][C.parse(c)[1]]
        e0 = ref["l1"][C.parse(c)[1]]
        rows.append([C.parse(c)[1], f"libero_goal {C.parse(c)[3]}"] + [pct(k, z["num_trials"]) for k in z["num_success_by_attempt"]]
                    + [pct(ex["successes"], ex["n"], 1), "是" if ex["ok"] else "**否**", pct(e0["successes"], e0["n"])])
    L += table(["格子", "场景", "第 1 次", "第 2 次", "合计", "≥ 85%", "E5.0（0–49，K = 1）"], rows)
    w("E5.0 一列读 `$LL/outputs/eval/e50/l1_<组>_<候选>/libero_goal/task_XX.json`（`numbers_e51_data.json` → `e50_reference`）。")
    w("")
    w("### 3.2 复现格子（`e51_repro`，30°，初始状态 0–9，K = 1）和 E5.0 同一批初始状态")
    w("")
    rows = []
    for c in C.cells("e51_repro"):
        z, r = N["cells"][c], ch["repro_cells"][c]
        name = next(n for s, i, n in C.L2_TASKS if (s, i) == C.parse(c)[2:])
        rows.append([name, pct(z["successes"], z["episodes"]), pct(r["ref_success"], r["n"]), f"{r['equal']}/{r['n']}"])
    L += table(["任务", "E5.1", "E5.0（`$LL/.../e50/l2_t30`）", "逐个相同"], rows)
    w("### 3.3 L2 曲线补测（`e51_curve`）见第 2 节。")
    w("")
    w("### 3.4 L2 训练角度（`e51_l2`，初始状态 0–34）：B0 不补偿（K = 3）和补偿专家（K = 2）")
    w("")
    rows = []
    for t in train:
        for s, i, name in C.L2_TASKS:
            b, e = N["cells"][f"e51_l2/l2_t{t:02d}/{s}/{i}"], N["cells"][f"e51_l2/l2_t{t:02d}c/{s}/{i}"]
            rows.append([f"{t}°", name] + [pct(k, b["num_trials"]) for k in b["num_success_by_attempt"]]
                        + [pct(k, e["num_trials"]) for k in e["num_success_by_attempt"]])
        bz = [sum(N["cells"][f"e51_l2/l2_t{t:02d}/{s}/{i}"]["num_success_by_attempt"][k] for s, i, _ in C.L2_TASKS)
              for k in range(3)]
        ez = ch["experts"]["l2c"][str(t)]
        rows.append([f"**{t}°**", "**合计**"] + [pct(k, 6 * 35) for k in bz]
                    + [pct(x["successes"], x["n"]) for x in ez["by_attempt"]])
    L += table(["角度", "任务", "B0 第 1 次", "B0 第 2 次", "B0 第 3 次", "专家第 1 次", "专家第 2 次"], rows)
    rows = [[f"{t}°", pct(ch["experts"]["l2c"][str(t)]["successes"], ch["experts"]["l2c"][str(t)]["n"], 1),
             "是" if ch["experts"]["l2c"][str(t)]["ok"] else "**否**"] for t in train]
    L += table(["训练角度", "补偿专家，6 个任务合计（全部尝试）", "≥ 85%"], rows)
    w("来源：`outputs/report/e51_checks.json` → `experts`。E5.0 的补偿专家（6 个任务合计，初始状态 0–49，K = 1）："
      + "，".join(f"{t}° {pct(v['successes'], v['n'], 1)}" for t, v in ref["l2c"].items())
      + "（`$LL/outputs/eval/e50/l2_tXXc/...`，`numbers_e51_data.json` → `e50_reference`）。")
    w("")
    # ---- 4
    w("## 4. 复现和核对")
    w("")
    rows = []
    for g in C.E51_GROUPS:
        z = ch["groups"][g]
        rows.append([f"协议核对 {g}", f"{z['ok']}/{z['cells']} 个格子通过", "是" if z["ok"] == z["cells"] else "**否**"])
    sc = ch["scenes_across_cells"]
    rows.append(["同一（任务，初始状态）的场景哈希在所有 E5.1 格子和 E5.0 格子里相同",
                 f"{sc['keys']} 个（任务，初始状态），{sc['hash_records']} 条记录", "是" if sc["ok"] else "**否**"])
    rows.append(["第 1 次尝试和 E5.0 逐个相同（L1 175 + 复现 60）", f"{rp['equal']}/{rp['n']}", "是" if rp["ok"] else "**否**"])
    if cv["thetas"]:
        rows.append([f"`e51_l2` B0 第 1 次尝试和 `e51_curve` 同角度（{cv['thetas']}）初始状态 0–34 相同", f"{cv['equal']}/{cv['n']}",
                     "是" if cv["ok"] else "**否**"])
    ex = ch["experts"]
    rows.append(["专家 ≥ 85%（L1 每个候选、补偿专家每个训练角度）",
                 "L1 " + "、".join(f"{k} {100 * v['rate']:.1f}%" for k, v in ex["l1"].items()) + "；补偿 "
                 + "、".join(f"{k}° {100 * v['rate']:.1f}%" for k, v in ex["l2c"].items()), "是" if ex["ok"] else "**否**"])
    rows.append(["版本都是 `e51_m1`、模型代码 `demo_swap_m1`，不带 dirty", str(ch["versions"]["pairs"]),
                 "是" if ch["versions"]["ok"] else "**否**"])
    rows.append(["初始状态 35–49 只出现在 `e51_curve` 里", f"{ti['cells_with_init_35_or_more']} 个格子有 35–49",
                 "是" if ti["ok"] else "**否**"])
    L += table(["核对", "结果", "通过"], rows)
    w("协议核对的项目（`lib/e51_checks.py` 的说明）：次数、初始状态、K、种子（第 1 次不重设，第 k 次按运行器的公式）、"
      "同一初始状态各次尝试的场景哈希和 reset 前 numpy 状态、条件（指令、判定、θ 的正负、是否补偿、补偿误差）、给策略的指令、"
      "颜色修正、检查点、env seed、replan、等待步数、最大步数、记录的命令行就是格子的参数、主机、GPU（渲染自检通过的卡，"
      "EGL 和 CUDA 编号相同）、版本；状态文件里每次尝试的数组形状、执行的动作和策略输出及 θ 的关系、各次尝试的第一个状态相同、"
      "初始状态就是 LIBERO 的。")
    w("")
    w(f"来源：`{SRC['checks']}`（`cells`、`groups`、`scenes_across_cells`、`repro`、`experts`、`versions`）。")
    w("")
    # ---- 5
    w("## 5. 计数")
    w("")
    w("定义（`lib/e51_index.py` 的说明）：L1 场景（组，初始状态 i）在隐藏目标 g 下，**目标**是 g 的专家成功、且途中没有满足"
      "别的候选的尝试；**失败**是途中从没满足 g 的尝试：满足过别的候选的记为\"完成了但选错\"（`wrong_goal`），什么候选都没"
      "完成的记为 `none`；其余（别的专家途中满足了 g，或 g 的专家先满足了别的候选）不用。L2 场景（任务，初始状态 i，θ 带符号）"
      "：目标是补偿专家成功的尝试，失败是不补偿的 B0 失败的尝试。步数是策略步数（npz 里的动作数）。同一次尝试可以是几种隐藏"
      "目标下的失败，所以失败的尝试数按隐藏目标分别数。")
    w("")
    w("### 5.1 L1")
    w("")
    rows = []
    for sp in I.INDEXED_SPLITS:
        for g, hz in cn["l1"][sp].items():
            for h, z in hz.items():
                rows.append([sp, g, h, z["scenes"], z["with_target"], z["with_failure"], z["with_both"],
                             z["with_2_wrong_goals"] if g == "bowl" else "–", z["target_attempts"],
                             f"{z['failure_attempts']}（{z['failure_wrong_goal']} + {z['failure_none']}）",
                             z["other_attempts"], z["target_policy_steps"], z["failure_policy_steps"]])
    L += table(["划分", "组", "隐藏目标", "场景", "≥1 目标", "≥1 失败", "两者都有", "≥2 种选错", "目标尝试",
                "失败尝试（选错 + none）", "不用", "目标步数", "失败步数"], rows)
    w("### 5.2 L2")
    w("")
    rows = []
    for sp in I.INDEXED_SPLITS:
        for t, v in cn["l2"][sp].items():
            for name, z in [("6 个任务合计", v["pooled"])] + list(v["tasks"].items()):
                rows.append([sp, f"{t}°", name, z["scenes"], z["with_target"], z["with_failure"], z["with_both"],
                             z["target_attempts"], z["failure_attempts"], z["other_attempts"], z["target_policy_steps"],
                             z["failure_policy_steps"]])
    L += table(["划分", "角度", "任务", "场景", "≥1 目标", "≥1 失败", "两者都有", "目标尝试", "失败尝试", "不用",
                "目标步数", "失败步数"], rows)
    w("### 5.3 尝试数和状态文件")
    w("")
    rows = [[sp, z["l1"], z["l1_policy_steps"], z["l2"], z["l2_policy_steps"]] for sp, z in cn["attempts"].items()]
    L += table(["划分", "L1 尝试", "L1 策略步数", "L2 尝试", "L2 策略步数"], rows)
    sb = cn["states_bytes"]
    rows = [[g, mb(v)] for g, v in sb["by_group"].items()] + [["合计", f"{mb(sb['total'])}（{sb['files']} 个 npz）"]]
    rows += [[f"索引里的（e51_l1 + e51_l2）{sp}", mb(v)] for sp, v in sb["indexed_by_split"].items() if v]
    L += table(["状态文件", "大小"], rows)
    w(f"来源：`{SRC['counts']}`（由 `python -m e51_index` 从结果文件生成，逐个场景的明细在 `{SRC['index']}`）。")
    w("")
    # ---- 6
    w("## 6. 用时和占用空间")
    w("")
    tm = N["times"]["phases"]
    rows = [[ph, v["cells"], v["start"], v["end"], f"{v['minutes']:.0f} 分钟"] for ph, v in tm.items()]
    L += table(["阶段", "格子", "第一个格子开始", "最后一个格子结束", "用时"], rows)
    secs = {g: sum(N["cells"][c]["seconds"] for c in C.cells(g)) for g in C.E51_GROUPS}
    eps = {g: ch["groups"][g]["episodes"] for g in C.E51_GROUPS}
    w("每个格子进程里的运行时间（结果文件头的 `seconds`）合计：" + "，".join(
        f"{g} {secs[g] / 3600:.1f} 小时（每次尝试 {secs[g] / eps[g]:.1f} 秒）" for g in C.E51_GROUPS) + "。")
    w("")
    sp_ = N["space_bytes"]
    w(f"占用：`latent_e51` 共 {mb(sp_['latent_e51'])}；其中结果和状态文件 `ll/outputs/eval` {mb(sp_['outputs_eval'])}"
      f"（状态文件 {mb(sp_['states_npz'])}），模型代码 clone {mb(sp_['code_cf'])}，缓存 {mb(sp_['cache'])}，日志 {mb(sp_['logs'])}。")
    w("")
    w("来源：`outputs/report/numbers_e51_data.json` → `times`（每个格子的开始、结束，从 `logs/driver.log` 摘出）、"
      "`cells.<格子>.seconds`（结果文件头）、`space_bytes`（生成报告时的 `du -sb`）。")
    w("")
    return "\n".join(L)


def main(argv: list[str]) -> None:
    with contextlib.redirect_stdout(sys.stderr):
        N = build_numbers()
        text = write_report(N)
        (REP / "numbers_e51_data.json").write_text(json.dumps(N, indent=1, default=str))
        (REP / "REPORT_E51_DATA.md").write_text(text)
    print(json.dumps({"lines": text.count("\n"), "verified": N["verified"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
