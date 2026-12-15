"""Figures of the critic pipeline report."""

from __future__ import annotations

import numpy as np

from common import save_jpg, save_png, setup_mpl, upscale

plt = setup_mpl()
from matplotlib.patches import FancyBboxPatch  # noqa: E402

C_G1, C_G2, C_END = "#1f77b4", "#d62728", "#7f7f7f"
C_P, C_LAB, C_V = "#2ca02c", "#9467bd", "#ff7f0e"


def _box(ax, x0, y0, w, h, text, fc="#f4f6fb", ec="#4a5a80", fs=11, weight="normal"):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.4))
    ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=fs, weight=weight, linespacing=1.45)


def _arrow(ax, xy0, xy1, color="#4a5a80", text=None, fs=9.5, dx=0.0, dy=0.12):
    ax.annotate("", xy=xy1, xytext=xy0, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, shrinkA=2, shrinkB=2))
    if text:
        ax.text((xy0[0] + xy1[0]) / 2 + dx, (xy0[1] + xy1[1]) / 2 + dy, text, ha="center", va="bottom", fontsize=fs,
                color=color)


def _img(ax, img, x0, y0, w, h, border=None):
    ax.imshow(img, extent=[x0, x0 + w, y0, y0 + h], zorder=3)
    if border:
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=2.2, zorder=4))


def overview(ref_imgs: list, ref_labels: list, cur_agent, cur_wrist, cur_label: str, name="fig1_overview"):
    fig = plt.figure(figsize=(16, 9.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.4)
    ax.axis("off")
    # inputs: reference demo
    ax.add_patch(FancyBboxPatch((0.2, 5.85), 5.6, 3.3, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#fbfbf6",
                                ec="#8a7a40", lw=1.4))
    ax.text(3.0, 8.85, "参照示范（同任务的 demo 0）", ha="center", va="center", fontsize=12.5, weight="bold")
    cols = [C_G1, C_G2, C_END]
    for i, (im, lab) in enumerate(zip(ref_imgs, ref_labels)):
        x0 = 0.45 + i * 1.8
        _img(ax, upscale(im), x0, 6.75, 1.6, 1.6, border=cols[i])
        ax.text(x0 + 0.8, 6.62, lab, ha="center", va="top", fontsize=9.5, color=cols[i], linespacing=1.3)
    # inputs: current frame
    ax.add_patch(FancyBboxPatch((0.2, 1.75), 5.6, 3.15, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#f6fbf6",
                                ec="#4a8050", lw=1.4))
    ax.text(3.0, 4.62, "当前回合的第 t 帧 o_t", ha="center", va="center", fontsize=12.5, weight="bold")
    _img(ax, upscale(cur_agent), 0.75, 2.55, 1.8, 1.8)
    _img(ax, upscale(cur_wrist), 3.45, 2.55, 1.8, 1.8)
    ax.text(1.65, 2.42, "俯视", ha="center", va="top", fontsize=10)
    ax.text(4.35, 2.42, "腕部", ha="center", va="top", fontsize=10)
    ax.text(3.0, 2.0, cur_label, ha="center", va="center", fontsize=9.5, color="#555")
    # encoders
    _box(ax, 6.5, 6.85, 2.9, 1.45, "SigLIP（冻结）→ ψ\n目标帧编码，3 层 MLP", fs=11)
    _box(ax, 6.5, 2.65, 2.9, 1.75, "SigLIP（冻结）→ φ\n当前帧编码，3 层 MLP\n（动作块可选，读出时不给）", fs=11)
    ax.text(7.95, 8.55, "SigLIP 用 π0.5 自己的图像编码器，\n每帧俯视 + 腕部 = 2 × 1152 维", ha="center", va="center",
            fontsize=9, color="#555")
    _arrow(ax, (5.85, 7.55), (6.45, 7.55))
    _arrow(ax, (5.85, 3.5), (6.45, 3.5))
    # heads
    _box(ax, 10.2, 5.95, 3.0, 1.95, "头 A：目标分数\nf(o_t, g) = s · cos(φ(o_t), ψ(g))\n每帧对 g1、g2、g_end\n各给 1 个分数",
         fc="#eef4fc", ec=C_G1, fs=10.5)
    _box(ax, 10.2, 2.55, 3.0, 1.95, "头 B：成功头\nV(o_t, g2) = tanh(MLP)\n每帧 1 个数，−1 到 1\n只用 g2（最后一个子任务结束帧）",
         fc="#fdf1ea", ec=C_V, fs=10.5)
    _arrow(ax, (9.45, 7.45), (10.15, 7.15))
    _arrow(ax, (9.45, 6.95), (10.25, 4.55), color=C_V)
    ax.text(10.35, 4.62, "只用 g2 的特征", ha="left", va="bottom", fontsize=9.5, color=C_V)
    _arrow(ax, (9.45, 4.35), (10.25, 5.9))
    _arrow(ax, (9.45, 3.4), (10.15, 3.4))
    # readouts
    _box(ax, 13.75, 5.95, 2.1, 1.95, "交接读出\n（按时间往后找）\n→ 子任务边界\n→ 每帧进度 p_t", fc="#eef8ee", ec=C_P, fs=10.5)
    _box(ax, 13.75, 2.55, 2.1, 1.95, "整条回合的\n成败分\n最终进度 p_T\n或最后一帧 V_T", fc="#f7f7f7", ec="#333", fs=10.5)
    _arrow(ax, (13.25, 6.9), (13.7, 6.9))
    _arrow(ax, (14.8, 5.9), (14.8, 4.55), text="p_T", dx=0.3, dy=-0.1, color=C_P)
    _arrow(ax, (13.25, 3.5), (13.7, 3.5), text="V_T", dy=0.08, color=C_V)
    ax.text(14.8, 2.25, "→ 成败 AUC", ha="center", va="top", fontsize=10.5)
    # notes
    notes = ("每一帧都算：头 A 给 M+1 个分数（M 是子任务数，这里 M = 2），头 B 给 1 个数。"
             "子任务边界和进度要用全部帧；判断整条回合成不成功只用最后一帧。")
    ax.text(8.0, 1.05, notes, ha="center", va="center", fontsize=10.5, color="#333")
    ax.text(8.0, 0.55, "测试时参照示范是同任务的 demo 0（被测的正好是 demo 0 时用 demo 1）；训练时随机取同任务的另一条训练示范。",
            ha="center", va="center", fontsize=10, color="#555")
    return save_jpg(fig, name, quality=90)


def reference_frames(agent: list, wrist: list, titles: list, name="fig2_reference"):
    n = len(agent)
    fig, axes = plt.subplots(2, n, figsize=(3.0 * n, 6.5))
    for j in range(n):
        for i, row in enumerate((agent, wrist)):
            ax = axes[i, j]
            ax.imshow(upscale(row[j]))
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0, j].set_title(titles[j], fontsize=11, linespacing=1.35)
    axes[0, 0].set_ylabel("俯视", fontsize=12)
    axes[1, 0].set_ylabel("腕部", fontsize=12)
    fig.tight_layout()
    return save_jpg(fig, name, quality=90)


def value_target(T_s: int, T_f: int, gamma: float, name="fig3_value_target"):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ts, tf = np.arange(T_s), np.arange(T_f)
    ys, yf = gamma ** (T_s - 1 - ts), -gamma ** (T_f - 1 - tf)
    ax.plot(ts, ys, color=C_P, lw=2.2, label=f"成功回合（长 {T_s} 帧，r = +1）")
    ax.plot(tf, yf, color="#d62728", lw=2.2, label=f"失败回合（长 {T_f} 帧，r = −1）")
    ax.axhline(0, color="#999", lw=0.8)
    for y, txt, va in ((ys[0], f"第 0 帧的目标 {ys[0]:+.2f}", "bottom"), (yf[0], f"第 0 帧的目标 {yf[0]:+.2f}", "top")):
        ax.plot([0], [y], "o", color="k", ms=5)
        ax.annotate(txt, (0, y), xytext=(18, 22 if va == "bottom" else -22), textcoords="offset points", fontsize=10.5,
                    va=va, arrowprops=dict(arrowstyle="-", color="#666", lw=0.8))
    ax.set_xlabel("帧 t")
    ax.set_ylabel("成功头的训练目标")
    ax.set_ylim(-1.1, 1.1)
    ax.set_title(f"成功头每一帧的训练目标 = {gamma}^(T−1−t) × r（T 是回合长度）")
    ax.legend(loc="center right", fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return save_png(fig, name)


def walkthrough(thumbs: list, thumb_t: list, thumb_lab: list, S: np.ndarray, V: np.ndarray, p: np.ndarray,
                p_lab: np.ndarray, true_ends: list, det: list, theta: float, gate: float, theta_done: float,
                goal_names: list, name="fig4_walkthrough"):
    T = len(S)
    t = np.arange(T)
    n = len(thumbs)
    fig = plt.figure(figsize=(14, 13.2))
    gs = fig.add_gridspec(5, n, height_ratios=[1.25, 1.35, 1.35, 1.1, 1.1], hspace=0.55, wspace=0.08)
    for j, (im, tt, lab) in enumerate(zip(thumbs, thumb_t, thumb_lab)):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(upscale(im))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(lab, fontsize=10, linespacing=1.3)
    dets = [d for d in det if d is not None]

    def marks(ax):
        for e in true_ends:
            ax.axvline(e, color="#333", lw=1.4)
        for d in dets:
            ax.axvline(d, color="#d62728", lw=1.6, ls="--")
        for tt in thumb_t:
            ax.axvline(tt, color="#bbb", lw=0.6, ls=":")
        ax.set_xlim(0, T - 1)
        ax.grid(alpha=0.2)

    ax = fig.add_subplot(gs[1, :])
    for k, (c, nm) in enumerate(zip((C_G1, C_G2, C_END), goal_names)):
        ax.plot(t, S[:, k], color=c, lw=2, label=nm)
    ax.axhline(gate, color=C_G2, lw=1, ls=":", label=f"最后一个子任务的门槛 {gate:.1f}（g2 分数的历史最大值要到这里）")
    ax.set_ylabel("目标分数 f")
    lo = min(S.min(), gate)
    ax.set_ylim(lo - 0.45 * (S.max() - lo), S.max() + 1.0)
    ax.set_title("① 头 A：当前帧对三个参照帧的目标分数（分数高 = 这个目标还在前面、会到达）")
    ax.legend(fontsize=9, loc="lower left", ncol=2)
    marks(ax)

    ax = fig.add_subplot(gs[2, :])
    d1 = S[:, 1] - S[:, 0]
    d2 = S[:, 2] - S[:, :2].max(1)
    ax.plot(t, d1, color=C_G1, lw=2, label="子任务 1 的交接差：f(g2) − f(g1)")
    ax.plot(t, d2, color=C_G2, lw=2, label="子任务 2 的交接差：f(g_end) − max(f(g1), f(g2))")
    ax.axhline(theta, color="k", lw=1.2, ls="-.", label=f"阈值 θ = {theta:.2f}（在示范 val 上定）")
    ax.set_ylabel("交接差")
    lo = min(d1.min(), d2.min())
    hi = max(d1.max(), d2.max(), theta)
    ax.set_ylim(lo - 0.55 * (hi - lo), hi + 1.0)
    ax.set_title("② 交接读出：按顺序找，下一个目标的分数超过前面所有目标 θ 以上，就判这个子任务完成")
    ax.legend(fontsize=9, loc="lower center", ncol=3)
    marks(ax)

    ax = fig.add_subplot(gs[3, :])
    ax.plot(t, p, color=C_P, lw=2.2, label="critic 读出的进度 p_t")
    ax.plot(t, p_lab, color=C_LAB, lw=1.6, ls="--", label="标签进度（子任务标签换算）")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("进度")
    ax.set_title("③ 进度 = (已完成的子任务数 + 当前子任务做到几成) / 2")
    ax.legend(fontsize=9, loc="upper left")
    marks(ax)

    ax = fig.add_subplot(gs[4, :])
    ax.plot(t, V, color=C_V, lw=2.2, label="成功头 V_t")
    ax.axhline(theta_done, color=C_V, lw=1, ls=":", label=f"判成功的阈值 {theta_done:.2f}（旧测试集的 val 上定）")
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("成功头")
    ax.set_xlabel("帧 t（黑实线 = 真的子任务边界，红虚线 = critic 检出的边界，灰点线 = 上面缩略图的时刻）")
    ax.set_title("④ 头 B：每一帧的成功头（判整条回合只看最后一帧）")
    ax.legend(fontsize=9, loc="lower right")
    marks(ax)
    return save_jpg(fig, name, quality=88)


def five_episodes(rows: list, name="fig5_five_episodes"):
    """rows: dicts with title, thumbs (3 images), thumb_t, p, V, theta_done, note, true_ends, det."""
    n = len(rows)
    fig = plt.figure(figsize=(15, 3.05 * n))
    gs = fig.add_gridspec(n, 6, width_ratios=[1, 1, 1, 0.15, 3.6, 1.55], hspace=0.62, wspace=0.08)
    for i, r in enumerate(rows):
        for j in range(3):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(upscale(r["thumbs"][j]))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"第 {r['thumb_t'][j]} 帧", fontsize=9.5)
            if j == 0:
                ax.set_ylabel(r["title"], fontsize=10.5, rotation=0, ha="right", va="center", labelpad=12,
                              linespacing=1.35)
        ax = fig.add_subplot(gs[i, 4])
        T = len(r["p"])
        t = np.arange(T)
        ax.plot(t, r["p"], color=C_P, lw=2, label="进度 p_t")
        ax.plot(t, r["V"], color=C_V, lw=2, label="成功头 V_t")
        ax.axhline(r["theta_done"], color=C_V, lw=1, ls=":")
        for e in r.get("true_ends", []):
            ax.axvline(e, color="#333", lw=1.2)
        for d in r.get("det", []):
            ax.axvline(d, color="#d62728", lw=1.4, ls="--")
        ax.set_xlim(0, T - 1)
        ax.set_ylim(-1.05, 1.05)
        ax.grid(alpha=0.2)
        if i == 0:
            ax.legend(fontsize=9, loc="lower right", ncol=2)
        if i == n - 1:
            ax.set_xlabel("帧 t（黑实线 = 真边界，红虚线 = 检出，点线 = 判成功的阈值）")
        ax = fig.add_subplot(gs[i, 5])
        ax.axis("off")
        ax.text(0.02, 0.5, r["note"], fontsize=10.5, va="center", ha="left", linespacing=1.55)
    return save_jpg(fig, name, quality=88)


def auc_bars(methods: list, groups: list, values: dict, cis: dict, colors: list, name="fig6_auc"):
    """values[(method, group)] = AUC; cis[(method, group)] = (lo, hi)."""
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    x = np.arange(len(methods))
    w = 0.8 / len(groups)
    for gi, (g, c) in enumerate(zip(groups, colors)):
        xs = x - 0.4 + w / 2 + gi * w
        v = [values[(m, g)] for m in methods]
        lo = [values[(m, g)] - cis[(m, g)][0] for m in methods]
        hi = [cis[(m, g)][1] - values[(m, g)] for m in methods]
        ax.bar(xs, v, w * 0.92, color=c, label=g, yerr=[lo, hi], capsize=2.5, error_kw=dict(lw=1, ecolor="#333"))
        for xx, vv in zip(xs, v):
            ax.text(xx, vv + 0.035, f"{vv:.2f}", ha="center", va="bottom", fontsize=8.2, rotation=90)
    ax.axhline(0.5, color="k", lw=1, ls="--")
    ax.text(-0.48, 0.505, "0.5 = 瞎猜", ha="left", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("成败 AUC（最后一帧的分数）")
    ax.legend(fontsize=10, loc="upper right", ncol=len(groups))
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("成败 AUC：旧测试集（示范对 gxllll）和新回合（同策略、同场景）")
    fig.tight_layout()
    return save_png(fig, name)


def first_frame_bars(methods: list, groups: list, values: dict, cis: dict, colors: list, name="fig7_first_frame"):
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    x = np.arange(len(methods))
    w = 0.8 / len(groups)
    for gi, (g, c) in enumerate(zip(groups, colors)):
        xs = x - 0.4 + w / 2 + gi * w
        v = [values[(m, g)] for m in methods]
        lo = [values[(m, g)] - cis[(m, g)][0] for m in methods]
        hi = [cis[(m, g)][1] - values[(m, g)] for m in methods]
        ax.bar(xs, v, w * 0.92, color=c, label=g, yerr=[lo, hi], capsize=2.5, error_kw=dict(lw=1, ecolor="#333"))
        for xx, vv in zip(xs, v):
            ax.text(xx, vv + 0.03, f"{vv:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(0.5, color="k", lw=1, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("只看第 0 帧的 AUC")
    ax.legend(fontsize=9.5, loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("第 0 帧机器人还没动：AUC 离 0.5 越远，越说明分数里有和成败无关的线索")
    fig.tight_layout()
    return save_png(fig, name)


def head_hist(panels: list, name="fig8_head_hist"):
    """panels: dicts with title, groups [(label, values, color)], theta."""
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 4.4), sharey=False)
    bins = np.linspace(-1, 1, 41)
    for ax, pn in zip(np.atleast_1d(axes), panels):
        for lab, vals, c in pn["groups"]:
            vals = np.asarray(vals)
            ax.hist(vals, bins=bins, histtype="stepfilled", alpha=0.35, color=c, label=f"{lab}（{len(vals)} 条）")
            ax.hist(vals, bins=bins, histtype="step", lw=1.6, color=c)
        ax.axvline(pn["theta"], color="k", lw=1.2, ls="--")
        ax.text(pn["theta"] - 0.02, ax.get_ylim()[1] * 0.97, f"判成功的阈值 {pn['theta']:.2f}", ha="right", va="top",
                fontsize=9.5)
        ax.set_xlabel("最后一帧的成功头 V_T")
        ax.set_ylabel("回合数")
        ax.set_title(pn["title"], fontsize=11.5)
        ax.legend(fontsize=9.5, loc="upper left")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return save_png(fig, name)
