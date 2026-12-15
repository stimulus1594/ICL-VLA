"""Closed-loop result charts: headline, RICL vs paper, paired tests, kNN copy, retrieval source, new tasks, per task."""

from __future__ import annotations

import numpy as np

from common import COL, NOVEL, R, SCENE, SCENES, SUB, TASKS, col, lab, mcnemar, note, outcomes, pct, plt, run
from common import save, scene_cn, succ, totals


def _hbar(ax, names, labels=None, xmax=None, fs=9.5):
    """Horizontal success-rate bars with Wilson 95% intervals, top to bottom in the given order."""
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names, strict=True):
        k, m = totals(n)
        p = k / m
        lo, hi = R.wilson(k, m)
        ax.barh(yi, 100 * p, color=col(n), height=0.64)
        ax.errorbar(100 * p, yi, xerr=[[100 * (p - lo)], [100 * (hi - p)]], color="#333333", capsize=3, lw=1)
        ax.text(100 * hi + 1.0, yi, f"{100 * p:.1f}%（{k}/{m}）", va="center", fontsize=fs)
    ax.set_yticks(y, labels or [lab(n) for n in names], fontsize=fs + 0.5)
    ax.set_xlim(0, xmax or 100)
    ax.grid(axis="x", alpha=0.25)
    return y


def fig02_headline():
    items = [("pi0_fast_libero", "π0-FAST 基线（不检索）"), ("ricl_run1_task", "RICL 复现（π0-FAST）"),
             ("pi05_libero", "π0.5 基线（不检索）"), ("pi05_ricl_mix_run1_task", "v1：π0.5-RICL"),
             ("pi05_ricl_mix_ac_run1_task", "v2：+ 动作上下文"), ("pi05_ricl_mix_ac_pd_run1_task", "v3：+ 指令 dropout（带指令）"),
             ("pi05_ricl_mix_ac_pd_run1_task_noprompt", "v3：只给示范，不给指令"), ("knn_copy_task", "kNN 动作复制（不用模型）")]
    names = [n for n, _ in items]
    fig, ax = plt.subplots(figsize=(11, 4.9))
    y = _hbar(ax, names, [l for _, l in items], xmax=80)
    base, copy = pct("pi05_libero"), pct("knn_copy_task")
    ax.axvline(base, color=COL["pi05"], ls="--", lw=1)
    ax.axvline(copy, color=COL["copy"], ls="--", lw=1)
    ax.text(base, y[0] + 0.75, f"π0.5 基线 {base:.1f}%", color=COL["pi05"], fontsize=9, ha="center")
    ax.text(copy, y[0] + 0.75, f"kNN 复制 {copy:.1f}%", color=COL["copy"], fontsize=9, ha="center")
    v3 = pct("pi05_ricl_mix_ac_pd_run1_task")
    yv3 = y[names.index("pi05_ricl_mix_ac_pd_run1_task")]
    ax.annotate("", xy=(copy - 0.5, yv3 + 0.42), xytext=(v3 + 0.5, yv3 + 0.42),
                arrowprops=dict(arrowstyle="<->", color=COL["copy"], lw=1.2))
    ax.text((v3 + copy) / 2, yv3 + 0.52, f"还差 {round(copy, 1) - round(v3, 1):.1f} 个点", color=COL["copy"], fontsize=9, ha="center")
    for gap in (1.5, 6.5):  # between the π0-FAST rows, the π0.5 rows and kNN copying
        ax.axhline(len(names) - 1 - gap, color="#bbbbbb", lw=0.8)
    ax.set_ylim(-0.6, len(names) - 0.1)
    ax.set_xlabel("成功率（%），LIBERO-90 的 49 个训练没见过的任务，每任务 10 次；误差线：Wilson 95% 区间")
    save(fig, "fig02_headline")
    for n in names:
        note(f"rate/{n}", round(pct(n), 1))


def fig07_ricl():
    names = ["pi0_fast_libero", "ricl_run1_task", "ricl_run1_task_nointerp", "ricl_run1_shared", "ricl_run1_task_random",
             "ricl_run1_shared_random", "ricl_run1_5000_task"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    _hbar(a, names, xmax=40, fs=9)
    a.set_title("(a) 49 个未见任务：RICL 的各种设定都低于不检索的 π0-FAST", fontsize=10.5, loc="left")
    a.set_xlabel("成功率（%）")
    cats = ["RICL-Image\n（共享库，kNN）", "RICL-Random\n（共享库，随机检索）", "π0-FAST 基线\n（不检索）"]
    ours = [pct("ricl_run1_shared", SUB), pct("ricl_run1_shared_random", SUB), pct("pi0_fast_libero", SUB)]
    paper = [40.0, 26.0, None]
    x = np.arange(3)
    b.bar(x - 0.19, ours, 0.36, color=[COL["ricl"], COL["ricl"], COL["pi0fast"]], label=f"本复现（{len(SUB)} 个任务）")
    b.bar(x[:2] + 0.19, paper[:2], 0.36, color="white", edgecolor="#333333", hatch="///", label="arXiv:2610.05492（他们的 25 个任务）")
    for xi, v in zip(x, ours, strict=True):
        b.text(xi - 0.19, v + 1, f"{v:.1f}%", ha="center", fontsize=9.5)
    for xi, v in zip(x[:2], paper[:2], strict=True):
        b.text(xi + 0.19, v + 1, f"{v:.1f}%", ha="center", fontsize=9.5)
    b.text(2 + 0.19, 3, "论文\n没有报告", ha="center", fontsize=8.5, color="#777777")
    b.set_xticks(x, cats, fontsize=9)
    b.set_ylim(0, 75)
    b.set_ylabel("成功率（%）")
    b.legend(fontsize=8.5, loc="upper left", frameon=False)
    b.set_title("(b) 按论文的口径（只算共享库 kNN 至少成功一次的任务）", fontsize=10.5, loc="left")
    fig.tight_layout()
    save(fig, "fig07_ricl")
    note("sub_tasks", len(SUB))
    note("sub/ricl_shared", round(ours[0], 1))
    note("sub/ricl_shared_random", round(ours[1], 1))
    note("sub/pi0fast", round(ours[2], 1))
    for n in ("ricl_run1_task", "ricl_run1_task_nointerp", "ricl_run1_task_random"):
        note(f"sub/{n}", round(pct(n, SUB), 1))
    n10, n01, p = mcnemar("ricl_run1_shared", "ricl_run1_shared_random")
    note("mcnemar/ricl_shared_vs_shared_random", [n10, n01, p])


def fig08_paired():
    rows = [("ricl_run1_task", "pi0_fast_libero"), ("ricl_run1_task_nointerp", "pi0_fast_libero"),
            ("ricl_run1_shared", "pi0_fast_libero"), ("ricl_run1_task_random", "pi0_fast_libero"),
            ("ricl_run1_shared_random", "pi0_fast_libero"), ("ricl_run1_5000_task", "pi0_fast_libero"),
            ("pi05_ricl_mix_run1_task", "pi05_libero"), ("pi05_ricl_mix_run1_task_random", "pi05_libero"),
            ("pi05_ricl_mix_run1_shared", "pi05_libero"), ("pi05_ricl_mix_run1_task_interp", "pi05_libero"),
            ("pi05_ricl_mix_ac_run1_task", "pi05_libero"), ("pi05_ricl_mix_ac_run1_task_random", "pi05_libero"),
            ("pi05_ricl_mix_ac_pd_run1_task", "pi05_libero"), ("pi05_ricl_mix_ac_pd_run1_task_random", "pi05_libero"),
            ("pi05_ricl_mix_ac_pd_run1_task_noprompt", "pi05_libero"), ("knn_copy_task", "pi05_libero")]
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    y = np.arange(len(rows))[::-1]
    for yi, (m, base) in zip(y, rows, strict=True):
        n10, n01, p = mcnemar(m, base)
        ax.barh(yi, -n01, color=col(base), height=0.62)
        ax.barh(yi, n10, color=col(m), height=0.62)
        ax.text(-n01 - 2, yi, str(n01), ha="right", va="center", fontsize=8.5)
        ax.text(n10 + 2, yi, str(n10), ha="left", va="center", fontsize=8.5)
        if p < 0.05:
            better = n10 > n01
            txt, c = f"p = {p:.2g}（显著{'更好' if better else '更差'}）", "#2e7d32" if better else "#c0392b"
        else:
            txt, c = f"p = {p:.2g}（不显著）", "#555555"
        ax.text(222, yi, txt, va="center", fontsize=8.5, color=c)
        note(f"mcnemar/{m}", [n10, n01, p])
    ax.axvline(0, color="#333333", lw=0.8)
    ax.axhline(len(rows) - 6.5, color="#bbbbbb", lw=0.8)
    ax.set_yticks(y, [f"{lab(m)}  vs  {lab(b)}" for m, b in rows], fontsize=9)
    ax.set_xlim(-110, 300)
    ax.set_xticks([-100, -50, 0, 50, 100, 150, 200], ["100", "50", "0", "50", "100", "150", "200"])
    ax.set_xlabel("← 只有基线成功的次数        只有该方法成功的次数 →（同一任务、同一初始状态配对，共 490 对）")
    ax.set_title("配对比较：只数一方成功、另一方失败的 (任务, 初始状态)；p 是 McNemar 精确检验", fontsize=10.5, loc="left")
    save(fig, "fig08_paired")


def fig13_copy_vs_models():
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
    rng = np.random.default_rng(0)
    xs = np.array([succ("pi05_libero", t) for t in TASKS])
    ys = np.array([succ("knn_copy_task", t) for t in TASKS])
    a.scatter(xs + rng.uniform(-0.18, 0.18, len(xs)), ys + rng.uniform(-0.18, 0.18, len(xs)), s=34, color=COL["copy"],
              edgecolor="white", lw=0.5, zorder=3)
    a.plot([-0.5, 10.5], [-0.5, 10.5], "k--", lw=0.8)
    up, down = int((ys > xs).sum()), int((ys < xs).sum())
    a.text(2.6, 8.0, f"复制更好：{up} 个任务", fontsize=10.5, color=COL["copy"])
    a.text(4.6, 0.7, f"π0.5 基线更好：{down} 个任务", fontsize=10.5, color=COL["pi05"])
    a.text(4.6, 0.2, f"一样：{len(TASKS) - up - down} 个任务", fontsize=9, color="#777777")
    for t in (35, 68):  # the two extremes, shown again in fig12 / fig16
        a.annotate(f"任务 {t}", (succ("pi05_libero", t), succ("knn_copy_task", t)), fontsize=8, xytext=(8, -12 if t == 35 else 6),
                   textcoords="offset points", color="#333333", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    a.set_xlim(-0.6, 10.6)
    a.set_ylim(-0.6, 10.6)
    a.set_xlabel("π0.5 基线的成功次数（/10）")
    a.set_ylabel("kNN 动作复制的成功次数（/10）")
    a.set_title("(a) 每个点是一个任务（加了少量抖动）", fontsize=10.5, loc="left")
    a.grid(alpha=0.25)
    note("copy_better_tasks", up)
    note("base_better_tasks", down)

    models = ["pi05_libero", "pi05_ricl_mix_run1_task", "pi05_ricl_mix_ac_run1_task", "pi05_ricl_mix_ac_pd_run1_task"]
    cp = outcomes("knn_copy_task")
    cats = [("两者都成功", "#2e7d32"), ("只有模型成功（颜色同模型）", None), ("只有 kNN 复制成功", COL["copy"]), ("都失败", "#dddddd")]
    yy = np.arange(len(models))[::-1]
    for yi, m in zip(yy, models, strict=True):
        o = outcomes(m)
        counts = [sum(o[k] and cp[k] for k in o), sum(o[k] and not cp[k] for k in o),
                  sum(cp[k] and not o[k] for k in o), sum(not o[k] and not cp[k] for k in o)]
        left = 0
        for (name, c), v in zip(cats, counts, strict=True):
            b.barh(yi, v, left=left, color=c or col(m), height=0.6, edgecolor="white")
            if v >= 18:
                b.text(left + v / 2, yi, str(v), ha="center", va="center", fontsize=9,
                       color="black" if name == "都失败" else "white")
            left += v
        either = 100 * (counts[0] + counts[1] + counts[2]) / 490
        b.text(493, yi, f"任一成功 {either:.1f}%", va="center", fontsize=9)
        note(f"vs_copy/{m}", counts)
    b.set_yticks(yy, [lab(m) for m in models], fontsize=9.5)
    b.set_xlim(0, 560)
    b.set_xlabel("490 个 (任务, 初始状态)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c or COL["v1"]) for _, c in cats]
    b.legend(handles, [n for n, _ in cats], ncol=4, fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.13))
    b.set_title("(b) 和 kNN 动作复制逐次对比：模型多数时候只在复制也成功的地方成功", fontsize=10.5, loc="left")
    fig.tight_layout()
    save(fig, "fig13_copy_vs_models")


def _same_task_fraction(name: str) -> tuple[float, int]:
    same = total = 0
    for t, r in run(name).items():
        for tr in r["trials"]:
            for inf in tr.get("retrieval") or []:
                for tt, _, _ in inf["retrieved"]:
                    same += tt == t
                    total += 1
    return 100 * same / max(total, 1), total


def fig14_retrieval_source():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.3), gridspec_kw=dict(width_ratios=[1.1, 1]))
    names = ["ricl_run1_task_nointerp", "ricl_run1_shared", "ricl_run1_shared_random", "pi05_ricl_mix_run1_shared",
             "knn_copy_shared"]
    labels = ["任务库（所有 *_task 运行）", "RICL，共享库 kNN", "RICL，共享库随机", "v1，共享库 kNN", "kNN 复制，共享库"]
    y = np.arange(len(names))[::-1]
    for yi, n, l in zip(y, names, labels, strict=True):
        f, tot = _same_task_fraction(n)
        a.barh(yi, f, color=col(n) if "shared" in n else "#bbbbbb", height=0.6)
        a.text(f + 1, yi, f"{f:.1f}%", va="center", fontsize=9.5)
        note(f"same_task/{n}", round(f, 1))
    a.set_yticks(y, labels, fontsize=9.5)
    a.set_xlim(0, 112)
    a.set_xlabel("闭环评测中检索到的示范帧里，来自本任务的比例（%）")
    a.set_title("(a) 共享库：同一场景里有多个任务，按画面检索多半找到别的任务", fontsize=10.5, loc="left")
    pairs = [("RICL（不插值）", "ricl_run1_task_nointerp", "ricl_run1_shared"),
             ("v1", "pi05_ricl_mix_run1_task", "pi05_ricl_mix_run1_shared"),
             ("kNN 动作复制", "knn_copy_task", "knn_copy_shared")]
    x = np.arange(len(pairs))
    for i, (name, t, s) in enumerate(pairs):
        for dx, n, hatch in ((-0.19, t, None), (0.19, s, "///")):
            v = pct(n)
            b.bar(i + dx, v, 0.36, color=col(n), hatch=hatch, edgecolor="white")
            b.text(i + dx, v + 1, f"{v:.1f}%", ha="center", fontsize=9.5)
    b.set_xticks(x, [p[0] for p in pairs], fontsize=10)
    b.set_ylim(0, 72)
    b.set_ylabel("成功率（%）")
    b.legend([plt.Rectangle((0, 0), 1, 1, fc="#999999"), plt.Rectangle((0, 0), 1, 1, fc="#999999", hatch="///", ec="white")],
             ["任务库（本任务 20 条示范）", "共享库（49 个任务的全部示范）"], fontsize=8.5, frameon=False, loc="upper left")
    b.set_title("(b) 只有照抄示范的方法会被“检索错任务”拖垮", fontsize=10.5, loc="left")
    fig.tight_layout()
    save(fig, "fig14_retrieval_source")


def fig17_novel():
    names = ["pi0_fast_libero", "ricl_run1_task", "pi05_ricl_mix_run1_task", "pi05_ricl_mix_ac_run1_task",
             "pi05_ricl_mix_ac_pd_run1_task", "pi05_ricl_mix_ac_pd_run1_task_random", "pi05_ricl_mix_ac_pd_run1_task_noprompt",
             "knn_copy_task"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1, 1.5]))
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names, strict=True):
        k, m = totals(n, NOVEL)
        solved = sum(succ(n, t) > 0 for t in NOVEL)
        a.barh(yi, k, color=col(n), height=0.62)
        a.text(k + 3, yi, f"{k}/{m}（{solved} 个任务成功过）", va="center", fontsize=9)
        note(f"novel/{n}", [k, m, solved])
    a.set_yticks(y, [lab(n) for n in names], fontsize=9.5)
    a.set_xlim(0, 260)
    a.set_xlabel(f"成功次数（{len(NOVEL)} 个任务 × 10 次）")
    a.set_title(f"(a) π0.5 基线 0/10 的 {len(NOVEL)} 个任务", fontsize=10.5, loc="left")
    mat = np.array([[succ(n, t) for t in NOVEL] for n in names])
    im = b.imshow(mat, cmap="YlGn", vmin=0, vmax=10, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j]:
                b.text(j, i, mat[i, j], ha="center", va="center", fontsize=7.5, color="white" if mat[i, j] > 6 else "black")
    b.set_xticks(range(len(NOVEL)), NOVEL, fontsize=8)
    b.set_yticks(range(len(names)), [lab(n) for n in names], fontsize=8.5)
    b.set_xlabel("任务号（空白 = 0/10）")
    b.set_title("(b) 每个任务的成功次数：模型几乎都是空白，复制大面积成功", fontsize=10.5, loc="left")
    fig.colorbar(im, ax=b, fraction=0.02, pad=0.01)
    fig.tight_layout()
    save(fig, "fig17_novel")
    note("novel_tasks", NOVEL)


def fig18_heatmap():
    names = ["pi0_fast_libero", "ricl_run1_task", "pi05_libero", "pi05_ricl_mix_run1_task", "pi05_ricl_mix_ac_run1_task",
             "pi05_ricl_mix_ac_pd_run1_task", "pi05_ricl_mix_ac_pd_run1_task_noprompt", "knn_copy_task"]
    order = [t for s in SCENES for t in TASKS if SCENE[t] == s]
    mat = np.array([[succ(n, t) for t in order] for n in names])
    fig, ax = plt.subplots(figsize=(17, 4.6))
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=10, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, mat[i, j], ha="center", va="center", fontsize=7, color="white" if mat[i, j] < 6 else "black")
    ax.set_xticks(range(len(order)), order, fontsize=7.5)
    ax.set_yticks(range(len(names)), [lab(n) for n in names], fontsize=9)
    x = 0
    for s in SCENES:
        n = sum(SCENE[t] == s for t in order)
        if x:
            ax.axvline(x - 0.5, color="white", lw=2.5)
        ax.text(x + n / 2 - 0.5, -0.85, scene_cn(s).replace("场景 ", ""), ha="center", fontsize=7.5)
        x += n
    for yb in (1.5, 2.5, 6.5):
        ax.axhline(yb, color="white", lw=2.5)
    ax.set_ylim(len(names) - 0.5, -1.3)
    fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01, label="成功次数 / 10")
    ax.set_xlabel("评测任务（按场景分组）")
    save(fig, "fig18_heatmap")
