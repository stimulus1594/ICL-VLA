"""Offline context probe, its change over training, v3 with/without the instruction per scene, training curves."""

from __future__ import annotations

import re

import numpy as np

from common import COL, ICL, SCENE, SCENES, TASKS, lab, note, pct, plt, probe, save, scene_cn, sign_test, succ

# model -> (label, color, probe name prefix, no-context baseline probe)
PROBED = [
    ("RICL（π0-FAST）", COL["ricl"], "ricl", "pi0_fast_libero"),
    ("v1", COL["v1"], "pi05_ricl_mix", "pi05_libero"),
    ("v2（最终）", COL["v2"], "pi05_ricl_mix_ac", "pi05_libero"),
    ("v3（最终，带指令）", COL["v3"], "pi05_ricl_mix_ac_pd", "pi05_libero"),
    ("v3（最终，只给示范）", COL["v3np"], "pi05_ricl_mix_ac_pd/_noprompt", "pi05_libero"),
]


def _ctx(prefix: str, ctx: str) -> str:
    base, _, suffix = prefix.partition("/")
    return f"{base}_{ctx}{suffix}"


def fig10_probe():
    fig, (a, b) = plt.subplots(1, 2, figsize=(14.5, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ctxs = [("knn", "kNN（本任务其余示范）", 1.0), ("random", "本任务随机帧", 0.55), ("other_task", "别的任务的示范", 0.25)]
    x = np.arange(len(PROBED))
    for i, (name, c, pre, base) in enumerate(PROBED):
        for j, (ctx, cname, alpha) in enumerate(ctxs):
            _, m = probe(_ctx(pre, ctx))
            a.bar(i + (j - 1) * 0.26, m, 0.25, color=c, alpha=alpha, edgecolor=c, label=cname if i == 0 else None)
        _, bm = probe(base)
        a.plot([i - 0.42, i + 0.42], [bm, bm], color="#333333", lw=1.6, ls=":", label="不检索的基线（π0-FAST / π0.5）" if i == 0 else None)
    a.set_xticks(x, [p[0].replace("（", "\n（") for p in PROBED], fontsize=9)
    a.set_ylim(0.10, 0.152)
    a.set_ylabel("前 5 步动作的平均绝对误差（越低越好）")
    a.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=2)
    a.set_title("(a) 换掉上下文，模型的误差几乎不变", fontsize=10.5, loc="left")

    rows = PROBED + [("kNN 动作复制", COL["copy"], "knn_copy", None)]
    y = np.arange(len(rows))[::-1]
    for yi, (name, c, pre, _) in zip(y, rows, strict=True):
        knn, mk = probe(pre if pre == "knn_copy" else _ctx(pre, "knn"))
        rnd, mr = probe("knn_copy_random" if pre == "knn_copy" else _ctx(pre, "random"))
        gap = mr - mk
        k, n, p = sign_test(knn, rnd)
        b.barh(yi, gap, color=c, height=0.6)
        b.text(max(gap, 0) + 0.003, yi, f"{gap:+.4f}   kNN 更准的任务 {k}/{n}（p={p:.2g}）", va="center", fontsize=8.5)
        note(f"probe_gap/{pre}", [round(gap, 4), k, n, p])
    b.axvline(0, color="#333333", lw=0.8)
    b.set_yticks(y, [r[0] for r in rows], fontsize=9)
    b.set_xlim(-0.01, 0.33)
    b.set_xlabel("上下文的作用 = 随机帧误差 − kNN 误差（同一坐标）")
    gaps = [probe(_ctx(pre, "random"))[1] - probe(_ctx(pre, "knn"))[1] for _, _, pre, _ in PROBED]
    ratio = (probe("knn_copy_random")[1] - probe("knn_copy")[1]) / max(gaps)
    note("probe_copy_over_model_gap", round(ratio, 1))
    b.set_title(f"(b) 同一把尺子下：照抄示范的差距是模型最大值的 {int(ratio // 10 * 10)} 倍以上", fontsize=10.5, loc="left")
    fig.tight_layout()
    save(fig, "fig10_probe")
    for pre in ("ricl", "pi05_ricl_mix", "pi05_ricl_mix_ac", "pi05_ricl_mix_ac_pd", "pi05_ricl_mix_ac_pd/_noprompt", "knn_copy"):
        means = [probe(pre if (pre == "knn_copy" and c == "knn") else ("knn_copy_" + c if pre == "knn_copy" else _ctx(pre, c)))[1]
                 for c in ("knn", "random", "other_task")]
        note(f"probe_mean/{pre}", [round(v, 4) for v in means])
    for base in ("pi0_fast_libero", "pi05_libero"):
        note(f"probe_mean/{base}", round(probe(base)[1], 4))


def fig11_gap_training():
    series = [
        ("v2", COL["v2"], "o", [(1000, "pi05_ricl_mix_ac_1000"), (2000, "pi05_ricl_mix_ac_2000"), (5000, "pi05_ricl_mix_ac_5000"),
                                (10000, "pi05_ricl_mix_ac")], "", (7, 5)),
        ("v3，带指令", COL["v3"], "s", [(5000, "pi05_ricl_mix_ac_pd_5000"), (10000, "pi05_ricl_mix_ac_pd")], "", (7, -14)),
        ("v3，只给示范", COL["v3np"], "D", [(5000, "pi05_ricl_mix_ac_pd_5000"), (10000, "pi05_ricl_mix_ac_pd")], "_noprompt", (-44, 7)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, other, title in ((axes[0], "random", "kNN 对比本任务随机帧"), (axes[1], "other_task", "kNN 对比别的任务的示范")):
        for name, c, mk, pts, suf, off in series:
            xs, gs = [], []
            for step, pre in pts:
                knn, m1 = probe(f"{pre}_knn{suf}")
                oth, m2 = probe(f"{pre}_{other}{suf}")
                k, n, p = sign_test(knn, oth)
                xs.append(step)
                gs.append(m2 - m1)
                ax.annotate(f"{k}/{n}" + ("*" if p < 0.05 else ""), (step, m2 - m1), fontsize=8.5, color=c, xytext=off,
                            textcoords="offset points")
                note(f"gap_training/{name}/{other}/{step}", [round(m2 - m1, 4), k, n, p])
            ax.plot(xs, gs, marker=mk, color=c, lw=2, ms=7, label=name)
        for name, pre, c in (("v1 最终", "pi05_ricl_mix", COL["v1"]), ("RICL 最终", "ricl", COL["ricl"])):
            g = probe(f"{pre}_{other}")[1] - probe(f"{pre}_knn")[1]
            ax.scatter([10000], [g], marker="x", color=c, s=50, zorder=4, label=name)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([1000, 2000, 5000, 10000], ["1000", "2000", "5000", "10000"])
        ax.set_xlabel("训练步数")
        ax.set_ylabel("误差差（越大 = 越依赖上下文）")
        ax.set_ylim(-0.003, 0.0135)
        ax.grid(alpha=0.25)
        ax.set_title(f"{title}；标注：kNN 更准的任务数 / 49（* p<0.05）", fontsize=10, loc="left")
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper right")
    axes[0].text(1050, 0.0123, "kNN 复制在同一坐标下是 0.189（在图外）", fontsize=8.5, color=COL["copy"])
    fig.tight_layout()
    save(fig, "fig11_gap_training")


def fig15_v3_scenes():
    names = [("pi05_libero", "π0.5 基线（带指令）", COL["pi05"]), ("pi05_ricl_mix_ac_pd_run1_task", "v3 带指令", COL["v3"]),
             ("pi05_ricl_mix_ac_pd_run1_task_noprompt", "v3 只给示范（不给指令）", COL["v3np"])]
    order = [t for s in SCENES for t in TASKS if SCENE[t] == s]
    fig, ax = plt.subplots(figsize=(17, 4.6))
    xpos, x, centers = {}, 0.0, []
    for s in SCENES:
        ts = [t for t in order if SCENE[t] == s]
        start = x
        for t in ts:
            xpos[t] = x
            x += 1
        centers.append((s, start, x - 1))
        x += 0.8
    for i, (n, l, c) in enumerate(names):
        ax.bar([xpos[t] + (i - 1) * 0.27 for t in order], [succ(n, t) for t in order], 0.26, color=c, label=l)
    for t in order:
        if succ("pi05_ricl_mix_ac_pd_run1_task_noprompt", t) >= 9:
            ax.text(xpos[t] + 0.27, 10.25, "★", ha="center", fontsize=9, color=COL["v3"])
    for s, a, b in centers:
        ax.axvspan(a - 0.5, b + 0.5, color="#f4f6f7", zorder=0)
        ax.text((a + b) / 2, 11.2, scene_cn(s).replace("场景 ", ""), ha="center", fontsize=8.5)
    ax.set_xticks([xpos[t] for t in order], order, fontsize=8)
    ax.set_ylim(0, 12)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_xlim(-0.8, x - 0.6)
    ax.set_ylabel("成功次数 / 10")
    ax.set_xlabel("评测任务（灰底 = 同一场景；★ = 不给指令也 ≥ 9/10）")
    ax.legend(fontsize=9, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.14))
    save(fig, "fig15_v3_scenes")
    solved = [t for t in TASKS if succ("pi05_ricl_mix_ac_pd_run1_task_noprompt", t) > 0]
    note("v3np_solved_tasks", solved)
    note("v3np_solved_all_known_to_base", all(succ("pi05_libero", t) > 0 for t in solved))
    note("v3np_high", [t for t in TASKS if succ("pi05_ricl_mix_ac_pd_run1_task_noprompt", t) >= 9])
    note("multi_task_scene_tasks", sum(sum(SCENE[u] == SCENE[t] for u in TASKS) > 1 for t in TASKS))


def _losses(log):
    """(steps, losses) of the last training attempt in a log (a restarted run starts again at step 0)."""
    text = (ICL / "logs" / "train" / log).read_text(errors="ignore")
    pts = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"Step (\d+): .*?loss=([0-9.eE+-]+)", text)]
    last0 = max(i for i, (s, _) in enumerate(pts) if s == 0)
    pts = pts[last0:]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def fig19_loss():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw=dict(width_ratios=[1, 1.4]))
    k = 25

    def smooth(v):
        return np.convolve(v, np.ones(k) / k, mode="valid")

    s, l = _losses("ricl_run1.log")
    a.plot(s, l, color=COL["ricl"], alpha=0.3, lw=0.8)
    a.plot(s[k - 1:], smooth(l), color=COL["ricl"], lw=2)
    a.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

    a.yaxis.set_major_locator(FixedLocator([0.8, 1, 1.5, 2, 3, 5, 7]))
    a.yaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_formatter(ScalarFormatter())
    from libero_icl.episodes import list_episodes

    per_epoch = sum(e.length for e in list_episodes(ICL / "data" / "libero90", list(range(20)), max_eps=20)) / 16
    for e in (1, 2):
        a.axvline(e * per_epoch, color="#999999", ls="--", lw=0.9)
        a.text(e * per_epoch + 80, 5.0, f"第 {e + 1} 个 epoch\n开始", fontsize=8, color="#666666")
    note("ricl_steps_per_epoch", round(per_epoch))
    a.set_title(f"RICL-π0-FAST：FAST token 交叉熵（{l[0]:.2f} → {l[-1]:.2f}）", fontsize=10.5, loc="left")
    note("loss/ricl", [round(l[0], 3), round(l[-1], 3)])
    for name, log, c in (("v1", "pi05_libero_ricl_mix_run1.log", COL["v1"]), ("v2", "pi05_libero_ricl_mix_ac_run1.log", COL["v2"]),
                         ("v3", "pi05_libero_ricl_mix_ac_pd_run1.log", COL["v3"])):
        s, l = _losses(log)
        b.plot(s[k - 1:], smooth(l), color=c, lw=2, label=f"{name}：{l[0]:.4f} → {l[-1]:.4f}")
        note(f"loss/{name}", [round(l[0], 4), round(l[-1], 4)])
    b.set_yscale("log")
    b.legend(fontsize=9, frameon=False)
    b.set_title("π0.5 系列：flow matching MSE（25 点滑动平均）", fontsize=10.5, loc="left")
    for ax in (a, b):
        ax.set_xlabel("训练步")
        ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    save(fig, "fig19_loss")
    note("rate/v3_vs_v2", [round(pct("pi05_ricl_mix_ac_pd_run1_task"), 1), round(pct("pi05_ricl_mix_ac_run1_task"), 1)])
    note("label/v3np", lab("pi05_ricl_mix_ac_pd_run1_task_noprompt"))
