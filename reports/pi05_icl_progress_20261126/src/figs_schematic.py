"""Schematics and progress figures: model versions, timeline, ContextFlow status and pipeline."""

from __future__ import annotations

import datetime as dt

import matplotlib.dates as mdates
import numpy as np
from matplotlib.patches import Patch

from common import (EVENTS, MACHINE_COLOR, MACHINE_NAME, PROBE, TRAIN_WINDOWS, T, cf_milestones, eval_window, utc)
from figs_style import arrow, box, plt, save

IMG, TXT, ACT, CUR, NOISY = "#c6dbef", "#fdd49e", "#fc9272", "#9ecae1", "#a1d99b"


def fig_versions() -> str:
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 9.4)
    ax.axis("off")
    ax.text(9.5, 9.0, "VLM 前缀（PaliGemma，块间因果）", fontsize=10, weight="bold")
    ax.text(74.5, 9.0, "action expert（flow matching）", fontsize=10, weight="bold")
    rows = [(6.4, "v1", "pi05_libero_ricl_mix"), (3.6, "v2", "pi05_libero_ricl_mix_ac"),
            (0.8, "v3", "pi05_libero_ricl_mix_ac_pd")]
    for y, name, cfg in rows:
        ax.text(0.2, y + 1.15, name, fontsize=14, weight="bold")
        ax.text(0.2, y + 0.35, cfg, fontsize=6.6, color="#555")
        dashed = dict(ec="#d62728", ls="--", lw=1.4) if name == "v3" else {}
        x = 9.5
        for i in range(4):
            box(ax, x, y, 13.0, 2.1, "", fc="#f3f3f3", ec="#bbbbbb")
            ax.text(x + 6.5, y + 1.78, f"检索块 {i + 1}", ha="center", fontsize=7.8)
            box(ax, x + 0.3, y + 0.25, 3.6, 1.25, "图像×2", fc=IMG, fs=7)
            box(ax, x + 4.1, y + 0.25, 4.6, 1.25, "指令+状态", fc=TXT, fs=7, **dashed)
            box(ax, x + 8.9, y + 0.25, 3.8, 1.25, "动作\nFAST", fc=ACT, fs=7)
            x += 13.5
        box(ax, x, y, 9.2, 2.1, "", fc="#eaf3fb", ec="#6baed6")
        ax.text(x + 4.6, y + 1.78, "当前块", ha="center", fontsize=7.8, weight="bold")
        box(ax, x + 0.3, y + 0.25, 3.6, 1.25, "图像×2", fc=IMG, fs=7)
        box(ax, x + 4.1, y + 0.25, 4.8, 1.25, "指令+状态", fc=TXT, fs=7, **dashed)
        if name == "v1":
            box(ax, 74.5, y + 0.25, 12.0, 1.6, "（没有这一部分）", fc="white", ec="#cccccc", ls=":", fs=7.8,
                color="#999999")
        else:
            box(ax, 74.5, y + 0.25, 12.0, 1.6, "检索到的动作块\n（连续值，4×10 个 token）", fc=ACT, fs=7.6, ec="#cb181d",
                lw=1.2)
        box(ax, 87.2, y + 0.25, 12.6, 1.6, "当前动作块\n（带噪，10 个 token）", fc=NOISY, fs=7.6)
    ax.text(9.5, 0.1, "红色虚线框（v3）：训练时以 0.5 的概率把所有块的指令去掉；评测分\"带指令\"和\"只给示范\"两种",
            fontsize=8.5, color="#d62728")
    ax.text(9.5, -0.5,
            "v2/v3 新增的通路：检索动作块用 action expert 自己的 action_in_proj 编码，能看到整个前缀和彼此，看不到当前动作；"
            "当前动作 token 能看到全部。不加新参数，pi05_libero 直接加载", fontsize=8.3, color="#555")
    return save(fig, "fig00_versions.png")


EVAL_ROWS = [
    ("π0-FAST 系闭环评测", ["pi0_fast_libero", "ricl_run1_task", "ricl_run1_priming_check", "ricl_run1_task_nointerp",
                          "ricl_run1_5000_task", "ricl_run1_task_random", "ricl_run1_shared", "ricl_run1_shared_random"]),
    ("π0.5 系闭环评测", ["pi05_libero", "pi05_ricl_mix_run1_task", "pi05_ricl_mix_run1_task_random",
                       "pi05_ricl_mix_run1_task_interp", "pi05_ricl_mix_run1_shared",
                       "pi05_ricl_mix_ac_2000_task_2trials", "pi05_ricl_mix_ac_run1_task",
                       "pi05_ricl_mix_ac_run1_task_random", "pi05_ricl_mix_ac_pd_run1_task",
                       "pi05_ricl_mix_ac_pd_run1_task_noprompt", "pi05_ricl_mix_ac_pd_run1_task_random"]),
    ("kNN 动作复制（无模型）", ["knn_copy_task", "knn_copy_shared"]),
]


def fig_timeline(now: dt.datetime, b0_eta: dt.datetime) -> str:
    rows = []  # (label, [(t0, t1, machine, planned)], markers)
    rows.append((TRAIN_WINDOWS[0][0], TRAIN_WINDOWS[0][1], []))
    rows.append((EVAL_ROWS[0][0], [(*eval_window(n)[:2], eval_window(n)[2], False) for n in EVAL_ROWS[0][1]], []))
    rows.append((TRAIN_WINDOWS[1][0], TRAIN_WINDOWS[1][1], []))
    rows.append((TRAIN_WINDOWS[2][0], TRAIN_WINDOWS[2][1], []))
    rows.append((TRAIN_WINDOWS[3][0], TRAIN_WINDOWS[3][1], []))
    rows.append((EVAL_ROWS[1][0], [(*eval_window(n)[:2], eval_window(n)[2], False) for n in EVAL_ROWS[1][1]], []))
    rows.append((EVAL_ROWS[2][0], [(*eval_window(n)[:2], eval_window(n)[2], False) for n in EVAL_ROWS[2][1]], []))
    probe_times = sorted({utc(p.stat().st_mtime).replace(second=0, microsecond=0) for p in PROBE.glob("*.json")})
    rows.append(("离线上下文探针（完成时刻）", [], [(t, "f7nx7" if t < T("11-25 16:00") else "qkjhj") for t in probe_times]))
    ms = cf_milestones()
    rows.append(("ContextFlow：M0–M3 准备（完成时刻）", [], [(t, "5fnmt" if t < T("11-25 12:00") else "4l4g9")
                                                    for t, _ in ms]))
    rows.append(("ContextFlow：B0 训练（30k 步）", [(T("11-26 05:28"), now, "4l4g9", False),
                                              (now, b0_eta, "4l4g9", True)], []))
    cf_train_end, cf_eval_end = T("11-27 05:30"), T("11-27 06:30")
    rows.append(("ContextFlow：B1、M4 关卡、CF-A ∥ CF-B", [(b0_eta, cf_train_end, "4l4g9", True)], []))
    rows.append(("ContextFlow：评测和报告", [(cf_train_end, cf_eval_end, "4l4g9", True)], []))
    fig, ax = plt.subplots(figsize=(14, 6.6))
    for i, (lab, segs, marks) in enumerate(rows):
        for t0, t1, m, planned in segs:
            ax.barh(i, mdates.date2num(t1) - mdates.date2num(t0), left=mdates.date2num(t0), height=0.56,
                    color=MACHINE_COLOR.get(m, "#999"), alpha=0.28 if planned else 0.55,
                    hatch="///" if planned else None, edgecolor=MACHINE_COLOR.get(m, "#999"), lw=0.8)
        for t, m in marks:
            ax.scatter(mdates.date2num(t), i, marker="D", s=34, color=MACHINE_COLOR[m], zorder=3, edgecolor="white")
    for k, (t, txt, c) in enumerate(EVENTS):
        ax.axvline(mdates.date2num(t), color=c, ls="--", lw=1.2)
        ax.text(mdates.date2num(t) + (-0.02 if k == 0 else 0.02), -0.95, txt, color=c, fontsize=8.5,
                ha="right" if k == 0 else "left")
    ax.axvline(mdates.date2num(now), color="black", lw=1.5)
    ax.text(mdates.date2num(now) + 0.02, -0.4, f"现在 {now:%m-%d %H:%M}", fontsize=8.5, ha="left", weight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.set_ylim(len(rows) - 0.4, -1.4)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    ax.set_xlim(mdates.date2num(T("11-23 18:00")), mdates.date2num(T("11-27 09:00")))
    ax.grid(axis="x", alpha=0.25)
    handles = [Patch(color=c, alpha=0.6, label=f"{MACHINE_NAME[m]}") for m, c in MACHINE_COLOR.items()]
    handles.append(Patch(fc="white", ec="#555", hatch="///", label="计划（按 contextflow_pi05/PROGRESS.md 的估计）"))
    ax.legend(handles=handles, fontsize=8.3, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=5, frameon=False)
    ax.set_title("实验时间线（UTC；颜色 = 机器，菱形 = 完成时刻）", loc="left")
    return save(fig, "fig02_timeline.png")


def fig_cf_b0(b0: dict, check: list[dict]) -> str:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.4, 1.0]})
    s, l = np.array(b0["steps"]), np.array(b0["losses"])
    a.plot(s, l, color="#55a868", lw=1.6, marker="o", ms=2.5)
    a.axvline(b0["total"], color="#999", ls=":", lw=1)
    a.text(b0["total"], l.max(), "30k 步", ha="right", fontsize=8.5, color="#777")
    a.set_xlim(0, b0["total"] * 1.02)
    a.set_yscale("log")
    a.set_xlabel("训练步")
    a.set_ylabel("flow matching 损失")
    pct = 100 * b0["progress_step"] / b0["total"]
    a.set_title(f"(a) B0 训练：{b0['progress_step']}/{b0['total']} 步（{pct:.0f}%），loss {l[0]:.3f} → {l[-1]:.3f}，"
                f"预计 {b0['eta']:%m-%d %H:%M} 训完", loc="left", fontsize=10.5)
    a.grid(alpha=0.25, which="both")
    names = [c["name"] for c in check]
    vals = [100 * c["succ"] / c["n"] for c in check]
    b.bar(names, vals, 0.6, color="#55a868")
    for i, c in enumerate(check):
        b.text(i, vals[i] + 2, f"{c['succ']}/{c['n']}", ha="center", fontsize=9.5)
    b.axhline(70, color="#d62728", ls="--", lw=1.2)
    b.text(len(check) - 0.5, 72, "M4 关卡 70%（最终 checkpoint、每任务 50 次）", ha="right", fontsize=8.5, color="#d62728")
    tot = sum(c["succ"] for c in check)
    b.set_ylim(0, 105)
    b.set_ylabel("成功率（%）")
    b.set_title(f"(b) B0 第 2000 步在 4 个训练任务上的检查：{tot}/40", loc="left", fontsize=10.5)
    fig.tight_layout()
    return save(fig, "fig13_cf_b0.png")


def fig_cf_pipeline(b0: dict) -> str:
    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.8, 10)
    ax.axis("off")
    DONE, RUN, PLAN = "#b7e1c1", "#ffd59e", "#e5e5e5"
    pct = 100 * b0["progress_step"] / b0["total"]
    box(ax, 0, 3.6, 13, 3.0, "M0–M3 准备\n数据、代码、单元测试\nGPU 冒烟、延迟\n✓ 11-26 05:40", fc=DONE, fs=8.3)
    box(ax, 16, 3.6, 14, 3.0, f"B0 训练\n只给指令的 π0.5，30k 步\n{b0['progress_step']}/{b0['total']}（{pct:.0f}%）\n"
                              f"预计 {b0['eta']:%m-%d %H:%M}", fc=RUN, fs=8.3, ec="#e6550d", lw=1.4)
    box(ax, 33, 6.0, 14, 2.8, "B1 × 4\n每个留出任务\n用 1 条示范微调 100 步", fc=PLAN, fs=8.3)
    box(ax, 33, 1.4, 14, 2.8, "M4 关卡\nB0 在 4 个训练任务上\n各 50 次，≥ 70% 才继续", fc=PLAN, fs=8.3)
    box(ax, 50, 6.0, 14, 2.8, "CF-A 训练\n变体 A，20k 步\nGPU 0–3", fc=PLAN, fs=8.3)
    box(ax, 50, 1.4, 14, 2.8, "CF-B 训练\n变体 B，20k 步\nGPU 4–7", fc=PLAN, fs=8.3)
    box(ax, 67, 3.6, 15, 3.0, "评测\nc1–c5（c6 可选）\nB0、B1 留出任务\n离线动作误差", fc=PLAN, fs=8.3)
    box(ax, 85, 3.6, 15, 3.0, "汇总和报告\nWilson 区间、McNemar\nREPORT.md\n回答 3 个问题", fc=PLAN, fs=8.3)
    box(ax, 67, -1.6, 33, 2.2, "可选：B0-strict、CF-B-strict（约 16 小时，检查 O2 泄漏，不影响主结果）", fc="white",
        ec="#999", ls="--", fs=8.3)
    for x0, y0, x1, y1 in [(13, 5.1, 16, 5.1), (30, 5.6, 33, 7.4), (30, 4.6, 33, 2.8), (47, 7.4, 50, 7.4),
                           (47, 2.8, 50, 2.8), (64, 7.4, 67, 5.6), (64, 2.8, 67, 4.6), (82, 5.1, 85, 5.1),
                           (83.5, 3.6, 83.5, 0.6)]:
        arrow(ax, x0, y0, x1, y1)
    ax.text(57, 9.3, "预计 11-27 05:30 训完（PROGRESS.md）", ha="center", fontsize=8.5, color="#555")
    ax.text(83.5, 9.3, "预计 11-27 06:30 出结果", ha="center", fontsize=8.5, color="#555")
    ax.legend(handles=[Patch(color=DONE, label="完成"), Patch(color=RUN, label="进行中"), Patch(color=PLAN, label="计划")],
              loc="upper left", fontsize=8.5, frameon=False, ncol=3)
    ax.set_title("ContextFlow 复现的流程（code/contextflow/pipeline.py 自动执行）", loc="left")
    return save(fig, "fig14_cf_pipeline.png")
