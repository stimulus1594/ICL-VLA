"""Figure 2: results of CF* and CF*+DS (unperturbed, layout perturbations, what happens to the successes, demo part swaps,
offline demo probe, training)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from collect import HELD, SWAPS, totals, wilson

C = {"cf_a2": "#d1495b", "ds": "#2a9d8f"}
NAME = {"cf_a2": "CF*", "ds": "CF*+DS"}
MKEY = {"cf_a2": "cf_a2", "ds": "cf_a2_demo_siglip"}
SWZH = {"all_task": "本任务示范", "img_mm": "只换图像", "state_mm": "只换状态", "act_mm": "只换动作", "state_act_mm": "状态和动作都换",
        "all_mm": "全换"}


def _p(p: float) -> str:
    return f"p = {p:.2g}"


def _held(ax, n):
    lay, own = n["closed_loop"]["layout"]["none"], n["closed_loop"]["own_renderer"]
    x = np.arange(len(HELD))
    for i, s in enumerate(("cf_a2", "ds")):
        ks = np.array([lay[k][s] for k in HELD])
        ci = np.array([wilson(int(k), 50) for k in ks]) * 50
        xs = x + (i - 0.5) * 0.38
        ax.bar(xs, ks, 0.36, color=C[s], label=f"{NAME[s]}：{lay['all'][s]}/200（原始渲染 {own['all'][s]}/200）")
        ax.errorbar(xs, ks, yerr=[ks - ci[:, 0], ci[:, 1] - ks], fmt="none", ecolor="#222222", capsize=3, lw=1)
        for j, k in enumerate(HELD):
            ax.text(xs[j], ci[j, 1] + 0.8, str(ks[j]), ha="center", va="bottom", fontsize=9)
            if own[k][s] != ks[j]:
                ax.plot(xs[j], own[k][s], marker="D", ms=7, mfc="white", mec=C[s], mew=2, zorder=5)
    ax.plot([], [], marker="D", ls="none", mfc="white", mec="#555555", mew=2, label="Spatial 用原始渲染时的值")
    for j, k in enumerate(HELD):
        ax.text(j, 61, f"{lay[k]['only_cf_a2']} / {lay[k]['only_ds']}\n{_p(lay[k]['p'])}", ha="center", va="bottom", fontsize=8.5,
                color="#444444")
    ax.set_xticks(x, list(HELD))
    ax.set_ylim(0, 70)
    ax.set_ylabel("成功次数（/50）")
    ax.set_xlabel("最上面一行：只有 CF* 成功 / 只有 CF*+DS 成功的初始状态数，配对精确 McNemar", fontsize=8.5)
    ax.set_title("(a) 不动，A8 示范（柱子：layout_test，全部颜色修正）")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.85), fontsize=8)


def _perturb(ax, n):
    cl = n["closed_loop"]
    cats = [("留出", "layout", p) for p in ("none", "shift5", "shift10", "swap")] + \
           [("训练 TO1+TO2", "layout_train", p) for p in ("none", "shift5", "shift10", "swap")]
    zh = {"none": "不动", "shift5": "挪 5 cm", "shift10": "挪 10 cm", "swap": "交换"}
    x = np.arange(len(cats))
    for i, s in enumerate(("cf_a2", "ds")):
        for j, (grp, key, p) in enumerate(cats):
            r = cl[key][p]["all"]
            v = 100 * r[s] / r["n"]
            xx = j + (i - 0.5) * 0.38
            ax.bar(xx, v, 0.36, color=C[s], label=NAME[s] if j == 0 else None)
            ax.text(xx, v + 1, f"{r[s]}", ha="center", va="bottom", fontsize=8.5)
    for j, (grp, key, p) in enumerate(cats):
        r = cl[key][p]["all"]
        if p != "none" and r["only_cf_a2"] + r["only_ds"] > 0:
            ax.text(j, 106, f"{r['only_cf_a2']}/{r['only_ds']}\n{_p(r['p'])}", ha="center", va="bottom", fontsize=7.8, color="#444444")
    ax.set_xticks(x, [f"{zh[p]}\n（/{cl[k][p]['all']['n']}）" for _, k, p in cats], fontsize=8.5)
    ax.axvline(3.5, color="#999999", lw=1, ls=":")
    ax.text(1.5, -24, "留出任务（交换只做 O1、O2）", ha="center", fontsize=9)
    ax.text(5.5, -24, "训练任务 TO1、TO2", ha="center", fontsize=9)
    ax.set_ylim(0, 118)
    ax.set_ylabel("成功率（%），柱上是成功次数")
    ax.set_title("(b) 挪动、交换目标物体（layout_test）")
    ax.legend(loc="center right", fontsize=8.5)


def _fate(ax, n):
    fate = n["closed_loop"]["fate"]
    rows = [(s, p) for p in ("shift5", "shift10", "swap") for s in ("cf_a2", "ds")]
    zh = {"shift5": "挪 5 cm", "shift10": "挪 10 cm", "swap": "交换（O1、O2）"}
    parts = [("kept", "仍然成功", "#5aa469"), ("old", "第一次合夹爪离老位置更近，失败", "#e07a5f"),
             ("new_fail", "离新位置更近，但失败", "#f2cc8f"), ("no_close", "没合夹爪", "#bbbbbb")]
    for i, (s, p) in enumerate(rows):
        f = fate[MKEY[s]][p]
        left = 0.0
        for key, lab, col in parts:
            v = 100 * f.get(key, 0) / f["base"]
            ax.barh(i, v, left=left, color=col, edgecolor="white", label=lab if i == 0 else None)
            if v >= 7:
                ax.text(left + v / 2, i, f"{f.get(key, 0)}", ha="center", va="center", fontsize=8.5)
            left += v
    ax.set_yticks(range(len(rows)), [f"{zh[p]} · {NAME[s]}（{fate[MKEY[s]][p]['base']} 次）" for s, p in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("占不动时成功的试验的比例（%），条上是次数")
    ax.set_title("(c) 不动时成功的试验，挪动或交换以后怎样了")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)


def _swap(ax, n):
    sd, pairs = n["closed_loop"]["swap_demo"], n["closed_loop"]["swap_demo_pairs"]
    x = np.arange(len(SWAPS))
    for i, s in enumerate(("cf_a2", "ds")):
        d = sd[MKEY[s]]
        xs = x + (i - 0.5) * 0.38
        succ = [d[c]["success"] for c in SWAPS]
        oth = [d[c]["other"] for c in SWAPS]
        ax.bar(xs, succ, 0.36, color=C[s], label=f"{NAME[s]}：完成本任务")
        ax.bar(xs, oth, 0.36, bottom=succ, color="white", edgecolor=C[s], hatch="///", label=f"{NAME[s]}：完成了配对任务")
        for xx, a, b in zip(xs, succ, oth):
            ax.text(xx, a + b + 2, f"{a}" + (f"+{b}" if b else ""), ha="center", va="bottom", fontsize=8)
    for j, c in enumerate(SWAPS):
        r = pairs[c]
        if r["only_cf_a2"] + r["only_ds"]:
            ax.text(j, 168, f"{r['only_cf_a2']}/{r['only_ds']}\n{_p(r['p'])}", ha="center", va="bottom", fontsize=7.8, color="#444444")
    ax.set_xticks(x, [SWZH[c] for c in SWAPS], fontsize=8.5)
    ax.set_ylim(0, 190)
    ax.set_ylabel("4 个留出任务合计（/200）")
    ax.set_title("(d) 把示范的一部分换成配对任务的（demo_swap）")
    ax.legend(loc="center right", fontsize=7.8)


def _probe(ax, n):
    pr = n["probes"]
    cats = [("images", "示范图像换成\n别的任务的"), ("state_actions", "示范状态和动作\n换成别的任务的"), ("masked", "去掉示范")]
    bars = [("CF*", C["cf_a2"], None), ("CF*+DS O2", "#2a9d8f", "O2"), ("CF*+DS S1", "#57b8ab", "S1"), ("CF*+DS O1", "#8fd1c7", "O1")]
    x = np.arange(len(cats))
    lo, hi = pr["cf_a2"]["images"]
    for j, (lab, col, task) in enumerate(bars):
        xs = x + (j - 1.5) * 0.2
        for i, (key, _) in enumerate(cats):
            if task is None:
                v = hi if key == "images" else pr["cf_a2"]["state_actions_S1"] if key == "state_actions" else None
                if v is None:
                    ax.text(xs[i], 4e-4, "没测", ha="center", va="bottom", fontsize=8, color=col, rotation=90)
                    continue
                ax.bar(xs[i], v, 0.18, color=col, label=lab if i == 0 else None)
                if key == "images":
                    ax.errorbar(xs[i], v, yerr=[[v - lo], [0]], fmt="none", ecolor="#222222", capsize=3, lw=1)
                txt = f"{lo:.4f}–{hi:.4f}" if key == "images" else f"S1 {v:.3f}"
            else:
                v = pr["ds"][task][key]
                ax.bar(xs[i], v, 0.18, color=col, label=lab if i == 0 else None)
                txt = f"{v:.4f}" if v < 0.01 else f"{v:.3f}"
            ax.text(xs[i], v * 1.12, txt, ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax.set_yscale("log")
    ax.set_ylim(3e-4, 3)
    ax.set_xticks(x, [c[1] for c in cats], fontsize=8.5)
    ax.set_ylabel("前 5 个预测动作的平均变化（环境单位）")
    ax.set_title("(e) 离线探针：换掉示范的一部分，预测变多少")
    ax.legend(loc="upper left", fontsize=8)
    ax.text(0.99, 0.98, "CF* 只有 CFA2.md 里的汇总：\n图像是 3 个任务的范围，状态和动作只有 S1", transform=ax.transAxes, ha="right",
            va="top", fontsize=7.8, color="#444444")


def _loss(ax, n):
    for s in ("cf_a2", "ds"):
        t = n["train"][MKEY[s]]
        st, lo = np.array(t["steps"]), np.array(t["loss"])
        sm = np.convolve(lo, np.ones(5) / 5, mode="valid")
        tr, fr = totals(n, MKEY[s])
        ax.plot(st[4:], sm, color=C[s], lw=1.6, label=f"{NAME[s]}：最后 {lo[-1]:.3f}；可训练 {tr / 1e6:.0f}M")
    ax.set_yscale("log")
    ax.set_xlabel("训练步数")
    ax.set_ylabel("训练 loss（5 个记录点滑动平均）")
    ax.set_title("(f) 训练 loss")
    ax.legend(fontsize=8.5)


def fig_results(n: dict, path) -> None:
    fig, axs = plt.subplots(2, 3, figsize=(20, 11.5))
    _held(axs[0, 0], n)
    _perturb(axs[0, 1], n)
    _fate(axs[0, 2], n)
    _swap(axs[1, 0], n)
    _probe(axs[1, 1], n)
    _loss(axs[1, 2], n)
    fig.tight_layout(h_pad=3.5)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
