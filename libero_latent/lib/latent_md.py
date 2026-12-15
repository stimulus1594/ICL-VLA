"""REPORT.md of libero_latent (GOAL.md section 6, M4) from the JSON files under outputs/report/:
numbers.json (python -m latent_numbers), checks.json / repro.json / smoke_check.json / e04_selection.json
(python -m latent_checks ...), render_check_m0.json (scripts/m0_egl.sh), and the written conclusions in
outputs/report/conclusions.md (kept apart so that this script only formats numbers).

  python -m latent_md        -> outputs/report/REPORT.md
"""

from __future__ import annotations

import json
import time

import cells as C
import multi_attempt as M

LL = C.LL
REP = LL / "outputs/report"


def j(name: str) -> dict:
    p = REP / name
    return json.loads(p.read_text()) if p.exists() else {}


def pc(x, nd: int = 1) -> str:
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def kn(r: dict) -> str:
    return f"{r['k']}/{r['n']}"


def ci(r: dict) -> str:
    w = r.get("wilson95")
    return "" if not w else f" [{100 * w[0]:.0f}, {100 * w[1]:.0f}]"


def kr(r: dict, nd: int = 0) -> str:
    """k/n (rate)"""
    return f"{kn(r)}（{pc(r['rate'], nd)}）"


def table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def retry_rows(s: dict) -> list[list]:
    """Per-attempt, cumulative and conditional rows of one retry summary."""
    n = s["scenes"]
    return [["单次成功率"] + [f"{v}/{n}（{pc(v / n)}）" for v in s["per_attempt"]],
            ["K 次内累计"] + [f"{c}/{n}（{pc(c / n)}）[{100 * b[0]:.1f}, {100 * b[1]:.1f}]"
                             for c, b in zip(s["cumulative_counts"], s["cumulative_bootstrap_ci95"])],
            ["前面都失败时这一次"] + ["–"] + [f"{c['successes']}/{c['at_risk']}（{pc(c['rate'])}）"
                                       + (f"[{100 * c['wilson95'][0]:.1f}, {100 * c['wilson95'][1]:.1f}]"
                                          if c["wilson95"] else "") for c in s["conditional"][1:]],
            ["Beta 拟合预测的累计"] + [pc(v) for v in s["beta_cumulative"]],
            ["Beta 拟合预测的条件"] + ["–"] + [pc(v) for v in s["beta_conditional"][1:]],
            ["所有场景成功率相同时的累计"] + [pc(v) for v in s["homogeneous_cumulative"]]]


def classes(s: dict) -> str:
    c = s["scene_classes"]
    return f"{c['always_fail']} / {c['mixed']} / {c['always_success']}"


def fp(s: dict) -> str:
    f = s.get("failure_paths")
    if not f:
        return "–"
    if f["failure_consistency_ratio"] is None:
        return f"–（失败 {f['failed_attempts']} 次）"
    return (f"{f['failure_path_dist_same_scene_m']:.4f} / {f['failure_path_dist_other_scene_m']:.4f} = "
            f"{f['failure_consistency_ratio']:.3f}")


def build() -> str:
    N = j("numbers.json")
    chk, rep, smk, sel, r0 = (j("checks.json"), j("repro.json"), j("smoke_check.json"), j("e04_selection.json"),
                              j("render_check_m0.json"))
    concl = (REP / "conclusions.md").read_text() if (REP / "conclusions.md").exists() else ""
    L: list[str] = []
    w = L.append
    w("# B 线起步：LIBERO-Latent 是否成立、LIBERO 上独立重试的提升空间、多次尝试工具")
    w("")
    w(f"生成：`python -m latent_md`，{time.strftime('%F %T', time.gmtime())} UTC，libero_latent {M.VERSION}。")
    w("数字的来源：")
    w("")
    w("- `outputs/report/numbers.json`：`python -m latent_numbers` 从 `outputs/eval/` 下的结果文件算出；同一命令还写出 L2 曲线数据 `l2_curve.csv`；")
    w("- `checks.json`、`repro.json`、`smoke_check.json`、`e04_selection.json`、`scene_bug.json`：`python -m latent_checks check / repro / smoke / screen / scenebug` 生成；")
    w("- `e04_selection_screen30.json`：12-02 只用原定 30 个任务做的选择，没有采用，保留原样；")
    w("- `render_check_m0.json`：M0 的渲染检查；`render_check_resume.json`：接手时重做的渲染检查。")
    w("")
    w("这些 JSON 里写着每个数字对应的结果文件路径。")
    w("")
    w("记法：")
    w("")
    w("- k/n 是成功次数 / 次数；")
    w("- 方括号是 95% 区间：单个比例用 Wilson 区间，K 次内累计成功率用按场景重抽样 2000 次的 bootstrap 区间；")
    w("- 场景分类写成\"总失败 / 时成时败 / 总成功\"的场景数。")
    w("")
    if concl:
        w(concl.rstrip())
        w("")
    # ------------------------------------------------------------------------------------------------ setup
    w("## 1. 设置")
    w("")
    w("- **模型**：B0，配置 `b0`，checkpoint `contextflow_pi05/outputs/checkpoints/b0/run/29999`，`--policy contextflow`。")
    w("- **代码**：`libero_latent/code_cf` 是 `contextflow_pi05/code` 的 clone，停在 tag `demo_swap_m1`，没有改动。"
      "评测入口是 `$LL/lib/multi_attempt.py`（tag `latent_m1`；E0.4 LIBERO-90 29、38 两格用修过场景问题的 `latent_m1.1`，见 5.3 节）：先打颜色修正补丁，再把 `eval_libero.run_task` 换成多次尝试版本，然后调用原来的 `eval_libero.main()`。")
    w("- **协议**：")
    w("  - 官方初始状态，env seed 7，10 步等待，每 5 步重新规划；")
    w("  - 最大步数：Spatial 220、Object 280、Goal 300、LIBERO-90 400；")
    w("  - 所有任务都用纹理颜色修正。")
    w("- **每卡进程数**：每卡最多 3 个进程，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.18`，`MUJOCO_EGL_DEVICE_ID` 和 `CUDA_VISIBLE_DEVICES` 相同。")
    if r0:
        w(f"- **渲染检查（M0）**：每张卡同时起 4 个渲染进程，"
          f"{sum(len(v) for v in r0['gpus'].values())} 帧全部和以前的自检帧一致（俯视标准差 50.26、腕部 63.29）。可用的卡：{r0['good_gpus']}。")
    rr0 = j("render_check_resume.json")
    if rr0:
        w(f"  接手时（{rr0['time_utc']} UTC，{rr0['host']}）用同一个 `scripts/m0_egl.sh` 重做了一次："
          f"{sum(len(v) for v in rr0['gpus'].values())} 帧的结果和 M0 {'完全相同' if rr0['gpus'] == r0.get('gpus') else '**不同**'}，"
          f"可用的卡 {rr0['good_gpus']}（`render_check_resume.json`）。")
    w("- **运行**：所有格子由驱动 `lib/driver.py` 按 `logs/queue.txt` 在 t-20261126001512-qkjhj-worker-0 上跑完。"
      "12-02 09:52 启动的驱动跑了全部 162 格，E0.4 LIBERO-90 的 10 格是接手后（12-03 02:48）追加到队列末尾的；"
      "12-03 04:01 另起一个驱动，重跑 5.3 节的两格。")
    w(f"- **随机数**：{M.SEED_FORMULA}。")
    w("  - 第 2 次起，每次 reset 之前把全局 numpy 随机数设回第 1 次 reset 之前的状态。LIBERO 的 reset 会用 numpy 随机摆放家具，而初始状态里不包含家具位置，不设回的话场景会变。")
    w("  - 有 open / close / turnon / turnoff 初始条件的场景，每次 reset 之前还要把 LIBERO 的 `object_property_initializers` 截回第 1 次之前的长度（`latent_m1.1`，见 5.3 节）。")
    w("  - 全部尝试做完后，策略的 key 和 numpy 状态都设回第 1 次尝试结束时的值。这样下一个初始状态的第 1 次尝试，看到的随机数和标准评测一样。")
    w("")
    # ------------------------------------------------------------------------------------------------ L1
    ex, em = N.get("e50_l1_expert", {}), N.get("e50_l1_empty", {})
    w("## 2. E5.0 L1（隐藏目标）")
    w("")
    w("每组在第一个候选的场景上评测：环境用这个任务的 BDDL，初始状态用它的 50 个。任务号和 goal 谓词从 LIBERO benchmark 和各候选的 BDDL 里查出。")
    w("")
    w("### 2.1 给真实指令（专家）")
    w("")
    w("规则：只有被指定的候选的 goal 满足才结束，并算成功，和标准评测一样。")
    w("")
    rows = []
    for g, v in ex.items():
        for key, c in v["candidates"].items():
            oth = "，".join(f"{o} {n}" for o, n in c["other_goals_reached"].items())
            rows.append([g, f"{key}（任务 {c['task_id']}）", f"`{c['language']}`",
                         " ∧ ".join(" ".join(p) for p in c["goal"]), f"{kn(c)}（{pc(c['rate'], 0)}）{ci(c)}",
                         "是" if c["meets_85"] else "**否**", oth])
    w("场景：bowl 用任务 1，switch 用任务 7，wine 用任务 2。")
    w("")
    L += table(["组", "候选", "指令", "goal 谓词", "成功", "≥ 85%", "途中满足了别的候选（次）"], rows)
    w("### 2.2 空指令（不带历史）")
    w("")
    w("规则：任何一个候选的 goal 先满足，这次尝试就结束，并记下选中的候选。")
    w("")
    w("\"隐藏目标是 X 时的成功率\"是选中 X 的场景数除以 50。默认的隐藏目标分配是：初始状态 i 的隐藏目标是第 i mod N 个候选。")
    w("")
    rows = []
    for g, v in em.items():
        keys = [k for k in v["selected_counts"] if k != "none"]
        rows.append([g, v["N"], "，".join(f"{k} {v['selected_counts'][k]}" for k in keys)
                     + f"，都没满足 {v['selected_counts']['none']}",
                     "，".join(f"{k} {pc(v['success_if_hidden'][k]['rate'], 0)}" for k in keys),
                     f"{kr(v['success_default_hidden'])}{ci(v['success_default_hidden'])}",
                     pc(v["reference_1_over_N"], 0)])
    L += table(["组", "N", "选中各候选（/50）", "隐藏目标是该候选时的成功率", "默认分配下的成功率", "1/N"], rows)
    # ------------------------------------------------------------------------------------------------ L2
    l2 = N.get("e50_l2", {})
    w("## 3. E5.0 L2（动作坐标系旋转）")
    w("")
    w("规则：")
    w("")
    w("- 执行的平移变成 R_z(θ)·Δp，旋转和夹爪不变；")
    w("- 偶数号初始状态用 +θ，奇数号用 −θ；")
    w("- 补偿专家先把 B0 输出的平移乘 R_z(−θ)，再交给环境。")
    w("")
    w("每格 50 次。")
    w("")
    if l2:
        thetas = [str(t) for t in C.L2_THETAS]
        rows = []
        for name, v in l2["tasks"].items():
            cur = v["curve"]
            rows.append([name] + [kr(cur[t]) if t in cur else "–" for t in thetas]
                        + [kr(v["compensated"][str(t)]) if str(t) in v["compensated"] else "–" for t in C.L2_COMP])
        pooled, pcomp = l2["pooled"], l2["pooled_compensated"]
        rows.append(["**6 个任务合计**"] + [f"{kr(pooled[t], 1)}{ci(pooled[t])}" if t in pooled else "–" for t in thetas]
                    + [f"{kr(pcomp[str(t)], 1)}{ci(pcomp[str(t)])}" if str(t) in pcomp else "–" for t in C.L2_COMP])
        L += table(["任务"] + [f"θ = {t}°" for t in thetas] + [f"补偿 {t}°" for t in C.L2_COMP], rows)
        w("曲线数据，即成功率随 |θ| 的变化（`numbers.json` → `e50_l2`）：")
        w("")
        rows = []
        for name, v in l2["tasks"].items():
            rows.append([name] + [pc(v["curve"][t]["rate"], 0) if t in v["curve"] else "–" for t in thetas]
                        + [", ".join(f"{t}°" for t in v["theta_30_50"]) or "无",
                           "–" if v["cross_50"] is None else f"{v['cross_50']:.0f}°",
                           "–" if v["cross_30"] is None else f"{v['cross_30']:.0f}°"])
        rows.append(["合计"] + [pc(pooled[t]["rate"], 0) if t in pooled else "–" for t in thetas]
                    + [", ".join(f"{t}°" for t in l2["pooled_theta_30_50"]) or "无",
                       "–" if l2["pooled_cross_50"] is None else f"{l2['pooled_cross_50']:.0f}°",
                       "–" if l2["pooled_cross_30"] is None else f"{l2['pooled_cross_30']:.0f}°"])
        L += table(["任务"] + [f"{t}°" for t in thetas] + ["成功率在 30–50% 的角度", "降到 50% 处（插值）",
                                                         "降到 30% 处（插值）"], rows)
        w("按 θ 的正负分开，6 个任务合计（每格 150 次）：")
        w("")
        sg = l2["pooled_by_sign"]
        L += table(["", *[f"{t}°" for t in thetas]],
                   [["+θ（偶数号初始状态）"] + [kr(sg[t]["+"]) if t in sg and "+" in sg[t] else "–" for t in thetas],
                    ["−θ（奇数号初始状态）"] + [kr(sg[t]["-"]) if t in sg and "-" in sg[t] else "–" for t in thetas]])
        w("执行的平移有分量超过 1（会被控制器截断）的步数占比：")
        w("")
        L += table(["任务"] + [f"{t}°" for t in thetas],
                   [[name] + [pc(v["curve"][t]["clipped_step_fraction"], 1) if t in v["curve"] else "–" for t in thetas]
                    for name, v in l2["tasks"].items()])
    # ------------------------------------------------------------------------------------------------ E0.4
    e = N.get("e04", {})
    w("## 4. E0.4 普通任务上独立重试的提升空间")
    w("")
    w("### 4.1 选任务")
    w("")
    if sel:
        o30 = sel.get("original_30") or {}
        byid = {r["task_id"]: r for r in sel["tasks"]}
        w("**决定**：任务书第 5.2 节原定从 LIBERO-90 的第 0、3、…、87 号任务（30 个）里选。"
          f"这 30 个任务里成功率在 20%–80% 之间的只有 {len(o30.get('in_band', []))} 个"
          f"（{'、'.join(map(str, o30.get('in_band', [])))}），不到 5 个，属于任务书第 7 节要停下来问的情况。"
          "用户 12-03 的决定（`GOAL_resume.md` 第 1 节）是：从全部 90 个 LIBERO-90 任务里选，规则不变。"
          "另外 60 个任务在等回复期间（12-02 10:14 起）已经用同样的协议筛过：初始状态 0–9，各跑 1 次，K = 1。")
        w("")
        w("**规则**（`e04_selection.json` → `rule`）：10 次里成功 2–8 次（20%–80%，两端都含）的任务算在区间内；"
          "超过 10 个时取最接近 50% 的 10 个，即成功次数和 5 的差最小的，平局取任务号小的。")
        w("")
        if o30:
            w(f"**原定 30 个任务的筛选结果**（300 次，`e04_selection_screen30.json`，12-02 10:03 写出，没有改动）：")
            w("")
            by = {}
            for t in o30["tasks"]:
                by.setdefault(byid[t]["successes"], []).append(t)
            L += table(["成功次数（/10）", "任务数", "任务号"],
                       [[k, len(v), "、".join(map(str, v))] for k, v in sorted(by.items())])
            w(f"在区间内的：{'、'.join(map(str, o30['in_band']))}。按规则机械补足的结果是 "
              f"{'、'.join(map(str, o30['selected_by_rule']))}，补进来的 "
              f"{'、'.join(map(str, o30['filled_from_outside_band']))} 成功率是 0% 或 ≥ 90%，不是时成时败的任务，没有采用。")
            w("")
        w(f"**90 个任务的筛选结果**（900 次，`e04_selection.json` → `tasks`）：")
        w("")
        by = {}
        for r in sel["tasks"]:
            by.setdefault(r["successes"], []).append(r["task_id"])
        L += table(["成功次数（/10）", "任务数", "任务号（带 * 的是原定 30 个里的）"],
                   [[k, len(v), "、".join(f"{t}*" if byid[t].get("original_30") else str(t) for t in v)]
                    for k, v in sorted(by.items())])
        w(f"在区间内的 {len(sel['in_band'])} 个任务，按离 50% 的远近排列（`band_order`）：")
        w("")
        L += table(["任务", "指令", "成功（/10）", "和 5 次的差", "原定 30 个里的", "选中"],
                   [[x["task_id"], f"`{byid[x['task_id']]['language']}`", x["successes"], x["distance_from_5"],
                     "是" if byid[x["task_id"]].get("original_30") else "", "**是**" if x["task_id"] in sel["selected"]
                     else ""] for x in sel["band_order"]])
        dist = {}
        for x in sel["band_order"]:
            dist.setdefault(x["distance_from_5"], []).append(x["task_id"])
        parts, n = [], 0
        for dd in sorted(dist):
            ids = dist[dd]
            if n + len(ids) <= 10:
                parts.append(f"差 {dd} 的 {'、'.join(map(str, ids))}")
                n += len(ids)
            else:
                take = sorted(ids)[:10 - n]
                parts.append(f"差 {dd} 的有 {'、'.join(map(str, ids))} 共 {len(ids)} 个，只能再取 {10 - n} 个，"
                             f"按平局规则取任务号小的 {'、'.join(map(str, take))}")
                n = 10
            if n >= 10:
                break
        w(f"**选中的 10 个**（`selected`，`lib/cells.py` 的 `e04_l90` 组从这里读）：{'、'.join(map(str, sel['selected']))}。")
        w(f"选法：{'；'.join(parts)}。")
        missed = [t for t in o30.get("in_band", []) if t not in sel["selected"]]
        if missed:
            w("原定 30 个里在区间内、但这次没选上的："
              + "、".join(f"{t}（成功 {byid[t]['successes']} 次，差 {abs(byid[t]['successes'] - 5)}）" for t in missed)
              + "。它和别的任务同差，名额不够，按平局规则让给了任务号更小的。")
        w("")
    w("### 4.2 正式运行（K = 4，每个初始状态的 4 次尝试都从同一场景开始）")
    w("")
    tasks = e.get("tasks", {})
    if tasks:
        rows = []
        for name, s in tasks.items():
            pa = " / ".join(str(v) for v in s["per_attempt"])
            cum = " / ".join(pc(v, 0) for v in s["cumulative"])
            cond = " / ".join(f"{c['successes']}/{c['at_risk']}" for c in s["conditional"][1:])
            a, b = s["beta_mle"]
            rows.append([name, s["language"], s["scenes"], pa, cum, cond,
                         f"({a:.2f}, {b:.2f})" + ("*" if s["beta_mle_at_grid_edge"] else ""), classes(s), fp(s)])
        L += table(["任务", "指令", "场景", "单次成功（第 1–4 次）", "累计 1–4", "前面都失败时（第 2–4 次）",
                    "Beta 拟合 (a, b)", "总失败 / 时成时败 / 总成功", "失败路径：同场景 / 跨场景 = 比值（米）"], rows)
        notes = []
        for name, s in tasks.items():
            if not s["beta_mle_at_grid_edge"]:
                continue
            a, b = s["beta_mle"]
            if sum(s["per_attempt"]) == 0:
                why = "全部失败，a 趋于 0"
            elif min(a, b) > 1:
                why = (f"a、b 都大，拟合出的各场景成功率集中在均值 {pc(a / (a + b), 0)} 附近，"
                       "接近所有场景成功率相同的情况")
            elif max(a, b) < 1:
                why = "a、b 都小，成功次数集中在 0 次和 4 次两头"
            else:
                why = "参数落在网格边缘"
            notes.append(f"{name}：{why}")
        if notes:
            w("\\* 拟合落在搜索网格的边缘（|ln a| 或 |ln b| > 4），a、b 本身没有意义，均值 a/(a+b) 和预测曲线仍然有意义。"
              + "；".join(notes) + "。")
            w("")
    pooled = e.get("pooled", {})
    rt = N.get("robotwin", {})
    for g, title in (("libero_90", "LIBERO-90 选出的任务合计"), ("held_out", "4 个留出任务合计"), ("all", "全部任务合计")):
        if g in pooled:
            s = pooled[g]
            w(f"**{title}**（{s['tasks']} 个任务，{s['scenes']} 个场景）：")
            w("")
            L += table(["", "第 1 次", "第 2 次", "第 3 次", "第 4 次"], retry_rows(s))
            a, b = s["beta_mle"]
            w(f"Beta 拟合 Beta({a:.2f}, {b:.2f})，平均成功率 {pc(s['mean_p'])}；场景分类 {classes(s)}，"
              f"时成时败的占 {pc(s['mixed_fraction'])}。")
            w("")
    if rt:
        s = rt["pooled"]
        w("**RoboTwin（Zero-WAM 官方模型，8 个任务 × 10 个场景 × 4 次，`outputs/dpt_probe/run1`，本仓库的 `retry_stats` 重算）**：")
        w("")
        L += table(["", "第 1 次", "第 2 次", "第 3 次", "第 4 次"], retry_rows(s))
        a, b = s["beta_mle"]
        w(f"Beta({a:.2f}, {b:.2f})，平均成功率 {pc(s['mean_p'])}；场景分类 {classes(s)}，时成时败的占 {pc(s['mixed_fraction'])}。")
        w("")
    if rt and pooled:
        cols = [(g, t.format(n=pooled[g]["tasks"])) for g, t in (
            ("libero_90", "LIBERO-90 选出的 {n} 个"), ("held_out", "LIBERO 留出 {n} 个"), ("all", "LIBERO 全部 {n} 个"))
            if g in pooled]
        groups = [pooled[g] for g, _ in cols] + [rt["pooled"]]
        frs = [e.get("failure_ratio_summary") if g == "all" else e.get("failure_ratio_summary_by_group", {}).get(g)
               for g, _ in cols] + [rt["failure_ratio_summary"]]

        def frc(f):
            return "–" if not f or not f["tasks"] else (f"{f['min']:.3f}–{f['max']:.3f}，中位数 {f['median']:.3f}；"
                                                        f"{f['in_0.35_0.70']}/{f['tasks']} 个在 0.35–0.70")

        w("**和 RoboTwin 并排**（每列一组场景；括号里是次数）：")
        w("")
        rows = [["场景数", *[str(s["scenes"]) for s in groups]],
                ["单次成功率（第 1 / 2 / 3 / 4 次）",
                 *[" / ".join(pc(v, 0) for v in s["per_attempt_rate"]) for s in groups]],
                ["4 次内累计", *[f"{pc(s['cumulative'][-1])}（{s['cumulative_counts'][-1]}/{s['scenes']}）" for s in groups]],
                ["前面都失败时（第 2 / 3 / 4 次）",
                 *[" / ".join(pc(c["rate"], 0) for c in s["conditional"][1:]) for s in groups]],
                ["Beta 最大似然 (a, b)", *[f"({s['beta_mle'][0]:.2f}, {s['beta_mle'][1]:.2f})" for s in groups]],
                ["Beta 预测的 4 次累计", *[pc(s["beta_cumulative"][-1]) for s in groups]],
                ["所有场景成功率相同时的 4 次累计", *[pc(s["homogeneous_cumulative"][-1]) for s in groups]],
                ["总失败 / 时成时败 / 总成功", *[classes(s) for s in groups]],
                ["时成时败的场景占比（历史最多能救回的上限）",
                 *[f"{pc(s['mixed_fraction'])}（{s['scene_classes']['mixed']}/{s['scenes']}）" for s in groups]],
                ["第 1 次失败的场景里，后来独立重试成功过的",
                 *[f"{pc(s['history_headroom']['mixed_share_of_first_failures'])}"
                   f"（{s['history_headroom']['of_which_mixed']}/{s['history_headroom']['first_attempt_failed']}）"
                   for s in groups]],
                ["失败路径比值（按任务）", *[frc(f) for f in frs]]]
        L += table(["", *[t for _, t in cols], "RoboTwin（Zero-WAM）"], rows)
    if e.get("failure_ratio_summary") and rt:
        fr, rr = e["failure_ratio_summary"], rt["failure_ratio_summary"]
        w("### 4.3 同一场景的失败轨迹是否相近")
        w("")
        w("定义和 RoboTwin 的 `summary.json` 相同：")
        w("")
        w("- 每次失败尝试的末端轨迹在归一化时间上重采样成 50 个点，两条轨迹的距离是各点距离的平均；")
        w("- 同场景：同一场景内失败尝试两两之间的距离；")
        w("- 跨场景：两个场景各取第一次失败，场景对多于 200 个时随机取 200 对；")
        w("- 比值是两个平均距离之比，小于 1 说明同一场景的失败彼此更像。")
        w("")
        L += table(["", "有比值的任务数", "最小", "中位数", "最大", "在 0.35–0.70（两位小数）", "小于 1"],
                   [[title, f["tasks"], f"{f['min']:.3f}", f"{f['median']:.3f}", f"{f['max']:.3f}", f["in_0.35_0.70"],
                     f["below_1"]]
                    for title, f in (("LIBERO-90 选出的任务（B0）", e.get("failure_ratio_summary_by_group", {}).get("libero_90")),
                                     ("LIBERO 留出任务（B0）", e.get("failure_ratio_summary_by_group", {}).get("held_out")),
                                     ("LIBERO 全部（B0）", fr)) if f and f["tasks"]]
                   + [["RoboTwin（Zero-WAM）", rr["tasks"], f"{rr['min']:.3f}", f"{rr['median']:.3f}", f"{rr['max']:.3f}",
                       rr["in_0.35_0.70"],
                       sum(v["failure_paths"]["failure_consistency_ratio"] < 1 for v in rt["tasks"].values())]])
        nof = [k for k, v in e.get("failure_ratio_by_task", {}).items() if v is None]
        if nof:
            w(f"没有比值的任务：{'、'.join(nof)}（没有一个场景失败过两次，或者失败只出现在 1 个场景里）。")
            w("")
        do, ro = e.get("failure_other_scene_m_summary"), rt.get("failure_other_scene_m_summary")
        ds, rs = e.get("failure_same_scene_m_summary"), rt.get("failure_same_scene_m_summary")
        if do and ro and ds and rs:
            w("两个距离本身（米，每个任务一个数，写成中位数和范围）：")
            w("")
            L += table(["", "同场景", "跨场景"],
                       [[f"LIBERO（B0，{do['tasks']} 个任务）", f"{ds['median']:.3f}（{ds['min']:.3f}–{ds['max']:.3f}）",
                         f"{do['median']:.3f}（{do['min']:.3f}–{do['max']:.3f}）"],
                        [f"RoboTwin（Zero-WAM，{ro['tasks']} 个任务）", f"{rs['median']:.3f}（{rs['min']:.3f}–{rs['max']:.3f}）",
                         f"{ro['median']:.3f}（{ro['min']:.3f}–{ro['max']:.3f}）"]])
    if e.get("e7_candidates"):
        w("### 4.4 留给 E7 的时成时败任务")
        w("")
        w("E0.4 正式运行的 10 个 LIBERO-90 任务就是 E7 的候选，按时成时败的场景数排列：")
        w("")
        L += table(["任务", "指令", "筛选（初始状态 0–9，1 次）", "第 1 次成功率", "4 次的平均成功率", "4 次内累计",
                    "总失败 / 时成时败 / 总成功"],
                   [[f"LIBERO-90 {c['task_id']}", c["language"], f"{c['screen_successes']}/{c['screen_n']}",
                     pc(c["first_attempt_rate"], 0), pc(c["mean_rate"], 0), pc(c["cumulative_4"], 0),
                     f"{c['scene_classes']['always_fail']} / {c['mixed_scenes']} / {c['scene_classes']['always_success']}"]
                    for c in e["e7_candidates"]])
    # ------------------------------------------------------------------------------------------------ tools
    w("## 5. 工具是否可靠")
    w("")
    w("### 5.1 运行器的第 1 次尝试和标准评测逐个初始状态对比")
    w("")
    rows = []
    if smk:
        c = smk["cells"]["k2_O2"]
        rows.append(["冒烟测试：O2，初始状态 0–4，K = 2", "relayout b0h（标准评测）",
                     f"{sum(t['equal'] for t in c['trials'])}/{len(c['trials'])}", "第 2 次的轨迹 "
                     f"{sum(t['attempt2_path_differs'] for t in c['trials'])}/{len(c['trials'])} 个和第 1 次不同"])
    for name, v in rep.get("e04_held_attempt1_vs_relayout_b0h", {}).items():
        rows.append([f"E0.4 {name}，第 1 次尝试", "relayout b0h（标准评测）", f"{v['equal']}/{v['n']}",
                     f"成功 {v['mine_success']} 对 {v['ref_success']}"])
    l90s = rep.get("e04_l90_attempt1_vs_screen", {})
    if l90s:
        n_eq, n_all = sum(v["equal"] for v in l90s.values()), sum(v["n"] for v in l90s.values())
        rows.append([f"E0.4 LIBERO-90 {len(l90s)} 个任务，第 1 次尝试，初始状态 0–9",
                     "E0.4 筛选（K = 1，初始状态 0–9）", f"{n_eq}/{n_all}",
                     f"末端轨迹完全相同 {sum(v['same_eef_paths'] for v in l90s.values())}/{n_all}；成功 "
                     f"{sum(v['mine_success'] for v in l90s.values())} 对 {sum(v['ref_success'] for v in l90s.values())}"])
    for name, v in rep.get("e50_l2_theta0_vs_layout_test_b0", {}).items():
        rows.append([f"E5.0 L2 θ = 0，{name}", "layout_test b0/none（同一协议）", f"{v['equal']}/{v['n']}",
                     f"成功 {v['mine_success']} 对 {v['ref_success']}"])
    v = rep.get("e50_l2_theta0_goal7_vs_l1_switch_stove")
    if v:
        rows.append(["E5.0 L2 θ = 0，turn on the stove", "E5.0 L1 switch / stove（同一环境、指令和谓词）",
                     f"{v['equal']}/{v['n']}", f"末端轨迹完全相同 {v['same_eef_paths']}/{v['n']}"])
    v = rep.get("smoke_O2_vs_e04_O2_attempts_1_2")
    if v:
        rows.append(["冒烟测试 O2 第 1、2 次", "E0.4 O2 第 1、2 次（同一种子和场景）", f"{v['equal']}/{v['n']}",
                     "第 2 次也逐个相同：重设种子是确定的"])
    v = rep.get("e50_rerun_vs_dirty")
    if v:
        rows.append(["E5.0 重跑的格子（latent_m1）", "同一格子记成 latent_m1-dirty 的那次", f"{v['equal']}/{v['n']}",
                     f"{v['cells']} 个格子"])
    L += table(["比较", "参照", "（成功，步数，查询次数）相同", "说明"], rows)
    comp = rep.get("e50_compensated_vs_theta0", {})
    if comp:
        w("补偿专家和 θ = 0 的比较：执行的动作和 θ = 0 相同，误差在 1e-16 量级，但闭环里不要求逐次相同。")
        w("")
        L += table(["", "逐次相同", "补偿的成功", "θ = 0 的成功"],
                   [[k.replace(" theta ", "，") + "°", f"{v['equal']}/{v['n']}", v["mine_success"], v["ref_success"]]
                    for k, v in comp.items()])
    w("### 5.2 统计脚本复现 RoboTwin 的数字")
    w("")
    if rt:
        s = rt["pooled"]
        a, b = s["beta_mle"]
        cond = s["conditional"]
        w("`tests/test_retry_stats.py` 逐项断言了下表（`logs/m1/unit_tests_latent_m1.log`，"
          "在 `latent_m1.1` 上又跑过一遍：`logs/m1/unit_tests_latent_m1.1.log`），本报告的数字由 `python -m latent_numbers` 重算：")
        w("")
        rows = [["每次单独的成功（/80）", "27、27、25、20", "、".join(map(str, s["per_attempt"]))],
                ["累计", "33.8%、48.8%、57.5%、60.0%", "、".join(pc(v) for v in s["cumulative"])],
                ["前面都失败时", "22.6%（12/53）、17.1%（7/41）、5.9%（2/34）",
                 "、".join(f"{pc(c['rate'])}（{c['successes']}/{c['at_risk']}）" for c in cond[1:])],
                ["Beta 最大似然", "Beta(0.72, 1.62)", f"Beta({a:.2f}, {b:.2f})"],
                ["Beta 预测 4 次累计", "60.8%", pc(s["beta_cumulative"][3])],
                ["所有场景成功率相同（平均 30.9%）时 4 次累计", "77.3%",
                 f"{pc(s['homogeneous_cumulative'][3])}（平均 {pc(s['mean_p'])}）"],
                ["总失败 / 时成时败 / 总成功", "32 / 43 / 5", classes(s)],
                ["失败路径比值，8 个任务", "7 个在 0.35–0.70",
                 "、".join(f"{t} {v['failure_paths']['failure_consistency_ratio']}" for t, v in rt["tasks"].items())],
                ["各任务 summary.json 的失败路径、累计、场景分类", "8 个任务逐项",
                 "全部一致" if rt["all_match_summary_json"] else "**有不一致**"]]
        L += table(["项目", "任务书第 1 节", "重算"], rows)
    # ------------------------------------------------------------------------------------------------ checks
    sb = rep.get("e04_scene_bug_first_run_vs_rerun", {})
    if sb:
        w("### 5.3 正式运行时发现的运行器问题（已修，两格重跑）")
        w("")
        w("- **现象**：E0.4 的 LIBERO-90 29 和 38 第一次跑完后，核对发现同一初始状态的 4 次尝试场景哈希不同"
          "（reset 前 numpy 状态的哈希相同，仿真状态也相同，不同的是柜子 / 炉子在模型里的位置），"
          "第 1 次尝试也和筛选（同一任务的标准评测，初始状态 0–9）对不上。")
        w("- **原因**：LIBERO 的 `BDDLBaseDomain` 每次 hard reset 都给 BDDL `:init` 里的每个 open / close / turnon / "
          "turnoff 条件往 `object_property_initializers` 追加一个 sampler，从不清空；摆家具之前，列表里每一项都从 "
          "`np.random` 抽一次。所以这类场景每 reset 一次就多抽一次，把 numpy 状态设回去，家具位置还是会变。"
          "29（KITCHEN_SCENE5）的 `:init` 有 `(Open white_cabinet_1_top_region)`，38（KITCHEN_SCENE8）有 `(Turnon flat_stove_1)`；"
          "另外 8 个选中的任务和 4 个留出任务都没有这种条件。")
        w("- **修法**（tag `latent_m1.1`）：第 2 次起每次 reset 之前，把这个列表截回第 1 次尝试之前的长度。"
          "没有这种条件的场景列表是空的，这一步不起作用，所以其余格子的结果不变，没有重跑。K = 1 的格子（E5.0、筛选）每个初始状态只 reset 一次，和标准评测一样，也不受影响。")
        w("- **重跑**：两格用 `latent_m1.1` 重跑；第一次的结果保留在 `outputs/eval_scene_bug/`，不用于统计。")
        w("")
        bug = j("scene_bug.json")
        if bug:
            w("在 CPU 的 LIBERO 环境（没有相机，物理和摆放代码相同）上复现了初始状态 0 的 4 次 reset（`python -m latent_checks scenebug` → `scene_bug.json`）。"
              "复现出的场景哈希和 GPU 结果里记的逐个相同：")
            w("")
            rows = []
            for t, r in bug["tasks"].items():
                for mode, title in (("old", "latent_m1"), ("new", "latent_m1.1")):
                    x = r[mode]
                    sh = "；".join(f"{f} " + " / ".join(f"{v:.2f}" for v in s)
                                  for f, s in x["fixture_shift_from_attempt1_cm"].items()) or "全为 0"
                    rows.append([t, title, " / ".join(map(str, x["list_length_before_reset"])), sh,
                                 "相同" if x["cpu_equals_gpu"] else "**不同**"])
            L += table(["任务", "版本", "第 1–4 次 reset 前列表长度", "家具相对第 1 次的位移（cm，第 1–4 次）",
                        "场景哈希和 GPU 结果"], rows)
        rows = []
        for cell, v in sb.items():
            rows.append([cell, " → ".join(v["versions"]),
                         f"{v['init_states_with_one_scene'][0]}/{v['n']} → {v['init_states_with_one_scene'][1]}/{v['n']}",
                         f"{v['attempt1_equal_to_screen'][0]}/{v['screen_n']} → {v['attempt1_equal_to_screen'][1]}/{v['screen_n']}",
                         f"{' / '.join(map(str, v['success_by_attempt'][0]))} → {' / '.join(map(str, v['success_by_attempt'][1]))}",
                         f"{v['success_within_4'][0]} → {v['success_within_4'][1]}"])
        L += table(["格子", "版本", "4 次尝试场景相同的初始状态", "第 1 次和筛选相同（初始状态 0–9）",
                    "单次成功（第 1–4 次）", "4 次内成功的场景"], rows)
    w("## 6. 核对")
    w("")
    if chk:
        names = {"e50": "E5.0（M2）", "e04_screen90": "E0.4 筛选（M3，90 个任务）", "e04": "E0.4 正式运行（M3）"}
        want = {"e50": (58, 2900), "e04_screen90": (90, 900), "e04": (14, 2000)}
        rows = []
        for g, v in chk["groups"].items():
            wc, we = want.get(g, (None, None))
            rows.append([names.get(g, g), f"{v['cells']}（应为 {wc}）", v["with_result"], v["ok"],
                         f"{v['episodes']}（应为 {we}）", "、".join(v.get("versions", [])),
                         "通过" if (v["cells"], v["episodes"]) == (wc, we) and v["ok"] == v["cells"] == v["with_result"]
                         else "**没通过**"])
        L += table(["部分", "格子", "有结果", "通过核对", "尝试次数", "libero_latent 版本", "验收"], rows)
        bad = {c: v["problems"] for c, v in chk["cells"].items() if v["problems"]}
        w(f"- 没通过的格子：{bad if bad else '无'}。")
        if chk.get("states_spot_check"):
            sc = chk["states_spot_check"]
            w(f"- `--save_states` 抽查：E0.4 的 {len(sc)} 个格子，每格前 2 个初始状态的 4 次尝试，共 "
              f"{sum(len(x['checked']) for x in sc)} 次："
              f"{'状态数、动作的形状和记录全部一致' if all(x['ok'] for x in sc) else '有不一致'}。")
        w("- 核对项目：")
        w("  - 次数和初始状态（E5.0 每格 0–49，筛选 0–9，正式运行 LIBERO-90 0–29、留出任务 0–49）；")
        w("  - 尝试次数 K（E5.0 和筛选 1 次，正式运行 4 次）；")
        w("  - 种子：第 1 次不重设，第 k 次按公式；")
        w("  - 同一初始状态的各次尝试，场景哈希和 reset 前 numpy 状态的哈希相同；")
        w("  - 条件参数和目录名一致（L1 的组、指令、判定、给策略的指令，L2 的角度、正负、补偿误差）；不是 L1 的格子给策略的是任务自己的指令；")
        w("  - 颜色修正（文件纹理全部 linear，没有 sRGB）；")
        w("  - 版本：libero_latent `latent_m1`（不带 dirty；E0.4 LIBERO-90 29、38 重跑的两格是 `latent_m1.1`，见 5.3 节），模型代码 `demo_swap_m1`；")
        w("  - checkpoint、env seed 7、每 5 步重新规划、10 步等待、最大步数（Spatial 220、Object 280、Goal 300、LIBERO-90 400）；")
        w("  - E0.4 开了 `--save_states`，每个初始状态都有状态文件；其他格子没开。")
    w("")
    return "\n".join(L)


def main() -> None:
    text = build()
    (REP / "REPORT.md").write_text(text)
    print(f"wrote {REP / 'REPORT.md'} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
