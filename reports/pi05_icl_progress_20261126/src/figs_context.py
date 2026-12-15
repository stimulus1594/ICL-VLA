"""Does the model read its context: offline probe, dependence over training, retrieval statistics, losses."""

from __future__ import annotations

import numpy as np

from common import (COLOR, PROBE_BY_LABEL, PROBE_NOCTX, TRAIN_LOGS, parse_loss, probe, same_task_fraction, succ,
                    trials, wilson)
from figs_style import plt, save

CTX_STYLE = {"knn": ("kNN 上下文（本任务其余示范）", "o", "#08306b"),
             "random": ("本任务随机帧", "^", "#e6550d"),
             "other": ("相邻任务号的示范", "s", "#969696")}
PROBE_SHOW = ["RICL（π0-FAST）", "v1", "v2 · 1000 步", "v2 · 最终", "v3 · 最终 · 带指令", "v3 · 最终 · 不带指令",
              "kNN 动作复制（无模型）"]


def _stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def fig_probe() -> str:
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    rows = [(PROBE_NOCTX[0][0], probe(PROBE_NOCTX[0][1])["mean"], None), (PROBE_NOCTX[1][0],
            probe(PROBE_NOCTX[1][1])["mean"], None)] + [(lab, None, PROBE_BY_LABEL[lab]) for lab in PROBE_SHOW]
    for i, (lab, noctx, r) in enumerate(rows):
        if r is None:
            a.scatter(noctx, i, marker="D", s=46, color="#555555", zorder=3)
            a.text(noctx + 0.002, i, f"{noctx:.4f}", va="center", fontsize=8)
            continue
        xs = [r["knn"], r["random"], r["other"]]
        a.plot([min(xs), max(xs)], [i, i], color="#bbbbbb", lw=2, zorder=1)
        for key, v, s in sorted(zip(("knn", "random", "other"), xs, (34, 58, 80)), key=lambda z: -z[2]):
            _, m, c = CTX_STYLE[key]
            a.scatter(v, i, marker=m, s=s, color=c, zorder=3, edgecolor="white", lw=0.6)
    a.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    a.invert_yaxis()
    a.set_xlabel("前 5 步动作的平均绝对误差（越低越好）")
    a.set_title("(a) 三种上下文下的动作误差：模型的三个点几乎重合", loc="left", fontsize=11)
    handles = [plt.Line2D([], [], ls="", marker=m, color=c, label=l, markersize=7) for l, m, c in CTX_STYLE.values()]
    handles.append(plt.Line2D([], [], ls="", marker="D", color="#555555", label="不检索的基线", markersize=6))
    a.legend(handles=handles, fontsize=8.5, loc="upper right", frameon=True)
    a.grid(axis="x", alpha=0.25)
    labs = PROBE_SHOW[:-1]
    y = np.arange(len(labs))
    for off, key, pkey, cnt, name, c in [(-0.19, "gap_random", "p_random", "knn_lt_random", "随机帧 − kNN", "#e6550d"),
                                         (0.19, "gap_other", "p_other", "knn_lt_other", "别的任务 − kNN", "#969696")]:
        vals = [PROBE_BY_LABEL[l][key] for l in labs]
        b.barh(y + off, vals, 0.36, color=c, label=name)
        for yi, l, v in zip(y, labs, vals):
            r = PROBE_BY_LABEL[l]
            b.text(max(v, 0) + 0.0002, yi + off, f"{_stars(r[pkey])}（{r[cnt]}/{r['n']}）", va="center", fontsize=7.8)
    b.axvline(0, color="#333", lw=0.8)
    b.set_yticks(y, labs, fontsize=9)
    b.invert_yaxis()
    b.set_xlim(-0.002, 0.0145)
    b.set_xlabel("误差差值（> 0 表示 kNN 上下文更好）\n括号：kNN 更好的任务数；星号：逐任务符号检验，n.s. = 不显著")
    cp = PROBE_BY_LABEL["kNN 动作复制（无模型）"]
    b.set_title(f"(b) 换掉上下文后误差升高多少（kNN 动作复制是 {cp['gap_random']:.2f} / {cp['gap_other']:.2f}，远超图的范围）",
                loc="left", fontsize=10)
    b.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    return save(fig, "fig06_probe.png")


def fig_context_vs_steps() -> str:
    fig, ax = plt.subplots(figsize=(10, 5))
    xs = {"1000": 0, "2000": 1, "5000": 2, "10000": 3}
    series = [
        ("v2：随机帧 − kNN", ["v2 · 1000 步", "v2 · 2000 步", "v2 · 5000 步", "v2 · 最终"], "gap_random", "p_random",
         COLOR["pi05_ricl_mix_ac_run1_task"], "-"),
        ("v2：别的任务 − kNN", ["v2 · 1000 步", "v2 · 2000 步", "v2 · 5000 步", "v2 · 最终"], "gap_other", "p_other",
         COLOR["pi05_ricl_mix_ac_run1_task"], "--"),
        ("v3 带指令：随机帧 − kNN", ["v3 · 5000 步 · 带指令", "v3 · 最终 · 带指令"], "gap_random", "p_random",
         COLOR["pi05_ricl_mix_ac_pd_run1_task"], "-"),
        ("v3 带指令：别的任务 − kNN", ["v3 · 5000 步 · 带指令", "v3 · 最终 · 带指令"], "gap_other", "p_other",
         COLOR["pi05_ricl_mix_ac_pd_run1_task"], "--"),
        ("v3 不带指令：随机帧 − kNN", ["v3 · 5000 步 · 不带指令", "v3 · 最终 · 不带指令"], "gap_random", "p_random",
         "#d4a6c8", "-"),
        ("v3 不带指令：别的任务 − kNN", ["v3 · 5000 步 · 不带指令", "v3 · 最终 · 不带指令"], "gap_other", "p_other",
         "#d4a6c8", "--"),
    ]
    for name, labs, key, pkey, c, ls in series:
        steps = [("10000" if "最终" in l else l.split(" · ")[1].replace(" 步", "")) for l in labs]
        x = [xs[s] for s in steps]
        v = [PROBE_BY_LABEL[l][key] for l in labs]
        ax.plot(x, v, ls=ls, color=c, lw=2, label=name)
        for xi, vi, l in zip(x, v, labs):
            sig = PROBE_BY_LABEL[l][pkey] < 0.05
            ax.scatter(xi, vi, s=55, zorder=3, facecolor=c if sig else "white", edgecolor=c, lw=1.8)
    for lab, c in [("v1", COLOR["pi05_ricl_mix_run1_task"]), ("RICL（π0-FAST）", COLOR["ricl_run1_task"])]:
        ax.axhline(PROBE_BY_LABEL[lab]["gap_random"], color=c, lw=1, ls=":")
        ax.text(3.12, PROBE_BY_LABEL[lab]["gap_random"] + 0.00008, f"{lab.split('（')[0]} 最终（随机帧 − kNN）",
                va="bottom", fontsize=8, color=c)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(range(4), ["1000 步", "2000 步", "5000 步", "10000 步（最终）"])
    ax.set_xlim(-0.2, 3.9)
    ax.set_ylabel("误差差值（> 0 表示读了上下文）")
    ax.set_xlabel("实心点：逐任务符号检验 p < 0.05；空心点：不显著")
    ax.set_title("上下文依赖随训练的变化：v2 越训越不看示范，v3 的依赖保留到最后但很小", loc="left", fontsize=11)
    ax.legend(fontsize=8.3, ncol=2, loc="upper right", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    return save(fig, "fig07_context_vs_steps.png")


def _smooth(v, k):
    v = np.asarray(v, float)
    if len(v) < k:
        return v
    c = np.cumsum(np.insert(v, 0, 0.0))
    out = (c[k:] - c[:-k]) / k
    return np.concatenate([v[: k - 1] * np.nan, out])


def fig_losses() -> str:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4))
    s, l = parse_loss(TRAIN_LOGS["RICL（π0-FAST）"])
    a.plot(s, l, color="#fdbe85", lw=0.8, alpha=0.7)
    a.plot(s, _smooth(l, 20), color="#a63603", lw=2)
    epoch = 56112 / 16  # RICL priming data: 56112 frames, batch 16
    for e in (1, 2):
        a.axvline(e * epoch, color="#777", ls=":", lw=1)
        a.text(e * epoch + 80, 5.2, f"第 {e + 1} 个 epoch\n开始（{e * epoch:.0f} 步）", fontsize=8, color="#555")
    a.set_ylim(0, 8)
    a.set_xlabel("训练步")
    a.set_ylabel("FAST token 交叉熵")
    a.set_title(f"(a) RICL（π0-FAST）：{l[0]:.2f} → {np.nanmean(l[-20:]):.2f}，每进入新 epoch 台阶式下降", loc="left",
                fontsize=11)
    for name, c in [("v1", COLOR["pi05_ricl_mix_run1_task"]), ("v2", COLOR["pi05_ricl_mix_ac_run1_task"]),
                    ("v3", COLOR["pi05_ricl_mix_ac_pd_run1_task"])]:
        s, l = parse_loss(TRAIN_LOGS[name])
        last = np.mean(l[-200:])
        b.plot(s, _smooth(l, 20), color=c, lw=1.8, label=f"{name}（最后 2000 步平均 {last:.4f}）")
    b.set_yscale("log")
    b.set_xlabel("训练步")
    b.set_ylabel("flow matching 损失（200 步滑动平均）")
    b.set_title("(b) π0.5 系：v2 和 v1 几乎重合；v3 有一半样本没有指令，略高", loc="left", fontsize=11)
    b.legend(fontsize=8.5, frameon=False)
    for ax in (a, b):
        ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    return save(fig, "fig10_train_loss.png")


def fig_retrieval() -> str:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.0, 1.1]})
    rows = [("任务库（所有任务库评测）", 1.0, "#41ab5d"),
            ("共享库 kNN · RICL", same_task_fraction("ricl_run1_shared")[0], "#fd8d3c"),
            ("共享库 kNN · v1", same_task_fraction("pi05_ricl_mix_run1_shared")[0], "#4292c6"),
            ("共享库 kNN · kNN 动作复制", same_task_fraction("knn_copy_shared")[0], "#98df8a"),
            ("共享库随机 · RICL", same_task_fraction("ricl_run1_shared_random")[0], "#fdbe85")]
    for i, (lab, f, c) in enumerate(rows):
        a.barh(i, 100 * f, 0.6, color=c)
        a.text(100 * f + 1, i, f"{100 * f:.1f}%", va="center", fontsize=9)
    a.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    a.invert_yaxis()
    a.set_xlim(0, 112)
    a.set_xlabel("闭环中检索到的帧来自当前任务的比例（%）")
    a.set_title("(a) 共享库里同一场景有多个任务，按画面检索多半取到别的任务", loc="left", fontsize=10.5)
    pairs = [("RICL（不插值）", "ricl_run1_task_nointerp", "ricl_run1_shared"),
             ("v1", "pi05_ricl_mix_run1_task", "pi05_ricl_mix_run1_shared"),
             ("kNN 动作复制", "knn_copy_task", "knn_copy_shared")]
    x = np.arange(len(pairs))
    for i, (lab, t_run, s_run) in enumerate(pairs):
        for off, run, c, h in [(-0.19, t_run, "#41ab5d", None), (0.19, s_run, "#bdbdbd", "...")]:
            k, N = succ(run), trials(run)
            r = 100 * k / N
            lo, hi = wilson(k, N)
            b.bar(i + off, r, 0.36, color=c, hatch=h, edgecolor="white")
            b.errorbar(i + off, r, yerr=[[r - 100 * lo], [100 * hi - r]], fmt="none", ecolor="#333", capsize=3, lw=1)
            b.text(i + off, 100 * hi + 1.2, f"{r:.1f}%", ha="center", fontsize=9)
    b.set_xticks(x, [p[0] for p in pairs])
    b.set_ylim(0, 75)
    b.set_ylabel("闭环成功率（%）")
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#41ab5d", label="任务库"),
                      plt.Rectangle((0, 0), 1, 1, fc="#bdbdbd", hatch="...", ec="white", label="共享库")],
             fontsize=8.5, frameon=False, loc="upper left")
    b.set_title("(b) 检索库换成共享库：只有 kNN 动作复制大幅下降", loc="left", fontsize=10.5)
    fig.tight_layout()
    return save(fig, "fig11_retrieval.png")
