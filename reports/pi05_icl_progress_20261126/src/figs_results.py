"""Closed-loop result figures: overview, RICL vs the paper, paired comparisons, per-task heatmap."""

from __future__ import annotations

import textwrap

import numpy as np
from matplotlib.patches import Patch

from common import (COLOR, HATCH, LABEL, PROMPT, R, SCENE, SHORT, TASKS, paired, fmt_p, succ, trials,
                    wilson)
from figs_style import plt, save

GROUPS = [
    ("【π0-FAST 系】从 pi0_fast_libero 出发",
     ["pi0_fast_libero", "ricl_run1_task", "ricl_run1_task_nointerp", "ricl_run1_5000_task", "ricl_run1_task_random",
      "ricl_run1_shared", "ricl_run1_shared_random"]),
    ("【π0.5 系】从 pi05_libero 出发",
     ["pi05_libero", "pi05_ricl_mix_run1_task", "pi05_ricl_mix_run1_task_random", "pi05_ricl_mix_run1_shared",
      "pi05_ricl_mix_run1_task_interp", "pi05_ricl_mix_ac_run1_task", "pi05_ricl_mix_ac_run1_task_random",
      "pi05_ricl_mix_ac_pd_run1_task", "pi05_ricl_mix_ac_pd_run1_task_random",
      "pi05_ricl_mix_ac_pd_run1_task_noprompt"]),
    ("【无模型对照】", ["knn_copy_task", "knn_copy_shared"]),
]


def rate(n):
    return 100 * succ(n) / trials(n)


def fig_overview() -> str:
    fig, ax = plt.subplots(figsize=(11.5, 9.6))
    y, ticks, labels, heads = 0.0, [], [], []
    for gname, names in GROUPS:
        ticks.append(y)
        labels.append(gname)
        heads.append(len(ticks) - 1)
        y += 1
        for n in names:
            k, N = succ(n), trials(n)
            r = 100 * k / N
            lo, hi = wilson(k, N)
            ax.barh(y, r, height=0.72, color=COLOR[n], hatch=HATCH[n], edgecolor="white", lw=0.6)
            ax.errorbar(r, y, xerr=[[r - 100 * lo], [100 * hi - r]], fmt="none", ecolor="#333333", capsize=2.5, lw=0.9)
            bold = n in ("pi0_fast_libero", "pi05_libero", "knn_copy_task")
            ax.text(100 * hi + 0.8, y, f"{r:.1f}%（{k}/{N}）", va="center", fontsize=8.5,
                    weight="bold" if bold else "normal")
            ticks.append(y)
            labels.append(LABEL[n])
            y += 1
        y += 0.5
    ax.set_yticks(ticks, labels, fontsize=9)
    for i in heads:
        ax.get_yticklabels()[i].set_fontweight("bold")
        ax.get_yticklabels()[i].set_fontsize(10)
    ax.invert_yaxis()
    for base, txt in [("pi0_fast_libero", "π0-FAST 基线"), ("pi05_libero", "π0.5 基线")]:
        ax.axvline(rate(base), color=COLOR[base], ls="--", lw=1, alpha=0.7)
        ax.text(rate(base), -0.9, f"{txt} {rate(base):.1f}%", color=COLOR[base], fontsize=8.5, ha="center")
    ax.set_xlim(0, 82)
    ax.set_ylim(y - 0.3, -1.3)
    ax.set_xlabel("成功率（%），误差线为 Wilson 95% 置信区间")
    ax.set_title("49 个没训练过的 LIBERO-90 任务 × 10 次：闭环成功率", loc="left")
    ax.grid(axis="x", alpha=0.25)
    return save(fig, "fig01_success_overview.png")


def fig_ricl_vs_paper() -> str:
    sub = [t for t in TASKS if R["ricl_run1_shared"][t]["num_success"] > 0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.0, 1.25]})
    cats = [("π0-FAST 基线\n（不做 RICL 训练）", "pi0_fast_libero", None),
            ("RICL-Image\n（共享库 kNN，不插值）", "ricl_run1_shared", 40.0),
            ("RICL-Random\n（共享库随机检索）", "ricl_run1_shared_random", 26.0)]
    x = np.arange(len(cats))
    for i, (name, run, paper) in enumerate(cats):
        k, N = succ(run, sub), trials(run, sub)
        r = 100 * k / N
        lo, hi = wilson(k, N)
        a.bar(i - 0.19, r, 0.36, color=COLOR[run], edgecolor="white")
        a.errorbar(i - 0.19, r, yerr=[[r - 100 * lo], [100 * hi - r]], fmt="none", ecolor="#333", capsize=3, lw=1)
        a.text(i - 0.19, 100 * hi + 1.5, f"{r:.1f}%", ha="center", fontsize=9, weight="bold")
        if paper is None:
            a.text(i + 0.19, 3, "论文\n未报告", ha="center", fontsize=8.5, color="#777777")
        else:
            a.bar(i + 0.19, paper, 0.36, color="#bbbbbb", hatch="//", edgecolor="white")
            a.text(i + 0.19, paper + 1.5, f"{paper:.1f}%", ha="center", fontsize=9, color="#555555")
    a.set_xticks(x, [c[0] for c in cats], fontsize=9)
    a.set_ylim(0, 80)
    a.set_ylabel("成功率（%）")
    a.set_title(f"(a) 论文口径：RICL-Image 至少成功一次的 {len(sub)} 个任务", loc="left", fontsize=11)
    a.legend(handles=[Patch(color="#fd8d3c", label="我们（各 190 次）"),
                      Patch(fc="#bbbbbb", hatch="//", ec="white", label="arXiv:2610.05492 报告（25 个任务）")],
             fontsize=8.5, loc="upper right", frameon=False)
    runs = ["pi0_fast_libero", "ricl_run1_task", "ricl_run1_task_nointerp", "ricl_run1_5000_task",
            "ricl_run1_task_random", "ricl_run1_shared", "ricl_run1_shared_random"]
    for i, n in enumerate(runs):
        k, N = succ(n), trials(n)
        r = 100 * k / N
        lo, hi = wilson(k, N)
        b.bar(i, r, 0.65, color=COLOR[n], hatch=HATCH[n], edgecolor="white")
        b.errorbar(i, r, yerr=[[r - 100 * lo], [100 * hi - r]], fmt="none", ecolor="#333", capsize=3, lw=1)
        b.text(i, 100 * hi + 0.8, f"{r:.1f}%", ha="center", fontsize=9)
    b.axhline(rate("pi0_fast_libero"), color=COLOR["pi0_fast_libero"], ls="--", lw=1)
    b.set_xticks(range(len(runs)), ["\n".join(textwrap.wrap(SHORT[n], 8)) for n in runs], fontsize=8.5)
    b.set_ylim(0, 35)
    b.set_title("(b) 全部 49 个任务：所有 RICL 变体都低于 π0-FAST 基线", loc="left", fontsize=11)
    return save(fig, "fig03_ricl_vs_paper.png")


PAIRS_MODEL = [
    ("ricl_run1_task", "pi0_fast_libero"),
    ("ricl_run1_shared", "pi0_fast_libero"),
    ("ricl_run1_shared", "ricl_run1_shared_random"),
    ("pi05_ricl_mix_run1_task", "pi05_libero"),
    ("pi05_ricl_mix_run1_task", "pi05_ricl_mix_run1_task_random"),
    ("pi05_ricl_mix_ac_run1_task", "pi05_libero"),
    ("pi05_ricl_mix_ac_run1_task", "pi05_ricl_mix_ac_run1_task_random"),
    ("pi05_ricl_mix_ac_pd_run1_task", "pi05_libero"),
    ("pi05_ricl_mix_ac_pd_run1_task", "pi05_ricl_mix_ac_pd_run1_task_random"),
    ("pi05_ricl_mix_ac_pd_run1_task_noprompt", "pi05_ricl_mix_ac_pd_run1_task"),
]
PAIRS_COPY = [("knn_copy_task", "pi05_libero"), ("knn_copy_task", "pi05_ricl_mix_ac_pd_run1_task")]


def _diverging(ax, pairs, lim):
    for i, (a, b) in enumerate(pairs):
        x, y, p = paired(a, b)
        ax.barh(i, x, 0.62, color=COLOR[a], hatch=HATCH[a], edgecolor="white")
        ax.barh(i, -y, 0.62, color=COLOR[b], hatch=HATCH[b], edgecolor="white")
        ax.text(x + lim * 0.01, i, str(x), va="center", fontsize=8.5)
        ax.text(-y - lim * 0.01, i, str(y), va="center", ha="right", fontsize=8.5)
        sig = p < 0.05
        ax.text(lim * 1.02, i, f"p = {fmt_p(p)}", va="center", fontsize=8.5, weight="bold" if sig else "normal",
                color="#b2182b" if sig else "#444444")
    ax.set_yticks(range(len(pairs)), [f"{SHORT[a]}  对  {SHORT[b]}" for a, b in pairs], fontsize=9)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)


def fig_paired() -> str:
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 7.4), gridspec_kw={"height_ratios": [len(PAIRS_MODEL), 2.6]})
    _diverging(a, PAIRS_MODEL, 70)
    a.set_title("配对比较（同一任务、同一初始状态）。每行\"A 对 B\"：右侧柱 = 只有 A 成功的次数，左侧柱 = 只有 B 成功的次数",
                loc="left", fontsize=10.5)
    _diverging(b, PAIRS_COPY, 210)
    b.set_xlabel("次数（双侧精确 McNemar 检验；红色为 p < 0.05）")
    fig.tight_layout()
    return save(fig, "fig04_paired.png")


HEAT_RUNS = ["pi0_fast_libero", "ricl_run1_task", "pi05_libero", "pi05_ricl_mix_run1_task", "pi05_ricl_mix_ac_run1_task",
             "pi05_ricl_mix_ac_pd_run1_task", "pi05_ricl_mix_ac_pd_run1_task_noprompt", "knn_copy_task"]


def fig_heatmap() -> str:
    mat = np.array([[R[n][t]["num_success"] for n in HEAT_RUNS] for t in TASKS])
    fig, ax = plt.subplots(figsize=(12.5, 16))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=10, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=7.5, color="white" if v >= 6 else "#333333")
    ax.set_yticks(range(len(TASKS)), [f"{t}  {textwrap.shorten(PROMPT[t], 58, placeholder='…')}" for t in TASKS],
                  fontsize=7.8)
    ax.set_xticks(range(len(HEAT_RUNS)), ["\n".join(textwrap.wrap(SHORT[n], 7)) for n in HEAT_RUNS], fontsize=8.5)
    ax.xaxis.tick_top()
    prev = None
    for i, t in enumerate(TASKS):
        if SCENE[t] != prev:
            if prev is not None:
                ax.axhline(i - 0.5, color="#222222", lw=1.1)
            j = i
            while j + 1 < len(TASKS) and SCENE[TASKS[j + 1]] == SCENE[t]:
                j += 1
            ax.text(len(HEAT_RUNS) - 0.35, (i + j) / 2, SCENE[t].replace("_SCENE", "\nSCENE"), va="center",
                    fontsize=7.5, color="#444444")
            prev = SCENE[t]
    for xline in (1.5, 6.5):
        ax.axvline(xline, color="white", lw=3)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.12)
    cb.set_label("成功次数 / 10")
    ax.set_title("逐任务成功次数（按场景分组；横线分隔不同场景）", loc="left", pad=40)
    return save(fig, "fig05_per_task.png")
