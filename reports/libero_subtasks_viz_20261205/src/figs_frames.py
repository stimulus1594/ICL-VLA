"""Figures that read the raw HDF5: one demo in detail, keyframe atlases, boundaries across demos, end-effector paths."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch

import common as C
import data as D
from figs_data import legend_handles, text_on

HZ = C.HZ
GREY = "#888888"


def wrap_cjk(s: str, n: int) -> str:
    return "\n".join(s[i:i + n] for i in range(0, len(s), n))


def _frame(ax, img, color, lw=2.6):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(color)
        sp.set_linewidth(lw)


def _demo(rec, key):
    return next(d for d in rec["demos"] if d["key"] == key)


# --------------------------------------------------------------------------------------------------------------------


def fig_anatomy(rec: dict, key: str, name: str) -> str:
    d = _demo(rec, key)
    s, t = rec["suite"], rec["task"]
    steps = [0] + [e for _, _, e, _ in d["subs"]]
    agent = D.frames(s, t, key, steps, "agentview_rgb")
    wrist = D.frames(s, t, key, steps, "eye_in_hand_rgb")
    sig = D.signals(s, t, key)
    n = len(steps)
    fig = plt.figure(figsize=(15, 12.2))
    gs = fig.add_gridspec(6, n, height_ratios=[2.25, 2.25, 0.62, 1.15, 1.15, 1.15], hspace=0.42, wspace=0.08,
                          left=0.07, right=0.98, top=0.925, bottom=0.05)
    cols = [GREY] + [D.seg_color(rec, nm) for nm, _, _, _ in d["subs"]]
    waxes = []
    for j, st in enumerate(steps):
        a = fig.add_subplot(gs[0, j])
        _frame(a, agent[j], cols[j])
        cap = "开始（第 0 步）" if j == 0 else f"第 {st} 步（{st / HZ:.2f} s）\n「{C.subtask_zh(d['subs'][j - 1][0])}」结束"
        a.set_title(cap, fontsize=9, fontweight="normal")
        w = fig.add_subplot(gs[1, j])
        _frame(w, wrist[j], cols[j])
        waxes.append(w)
        if j == 0:
            a.set_ylabel("第三人称相机", fontsize=9)
            w.set_ylabel("手腕相机", fontsize=9)
    T = d["T"]
    x = np.arange(T) / HZ
    ax_t = fig.add_subplot(gs[2, :])
    for nm, a0, a1, _ in d["subs"]:
        c = D.seg_color(rec, nm)
        ax_t.barh(0, (a1 - a0) / HZ, left=a0 / HZ, height=0.8, color=c, edgecolor="white")
        ax_t.text((a0 + a1) / 2 / HZ, 0, C.subtask_zh(nm), ha="center", va="center", fontsize=9, color=text_on(c))
    last = d["subs"][-1][2]
    ax_t.barh(0, (T - last) / HZ, left=last / HZ, height=0.8, color=C.C_TAIL, edgecolor="white")
    ax_t.text((last + T) / 2 / HZ, 0, "完成后", ha="center", va="center", fontsize=8)
    ax_t.set_ylim(-0.5, 0.5)
    ax_t.set_yticks([0], ["子任务"])
    ax_t.set_xlim(0, T / HZ)
    ax_t.tick_params(axis="x", labelbottom=False)
    for j, st in enumerate(steps):
        con = ConnectionPatch(xyA=(0.5, 0), coordsA=waxes[j].transAxes, xyB=(st / HZ, 0.42), coordsB=ax_t.transData,
                              color=cols[j], lw=1.0, ls="--")
        fig.add_artist(con)
    ax1 = fig.add_subplot(gs[3, :], sharex=ax_t)
    closed = sig["cmd"] > 0
    ax1.fill_between(x, 0, 1, where=closed, transform=ax1.get_xaxis_transform(), color="#eeeeee", step="mid",
                     label="闭合指令（动作第 7 维 = +1）")
    ax1.plot(x, sig["width"] * 100, color="black", lw=1.3, label="两指间距")
    ax1.set_ylabel("两指间距\n（cm）")
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False, ncol=2)
    ax2 = fig.add_subplot(gs[4, :], sharex=ax_t)
    ax2.plot(x, (sig["ee"][:, 2] - sig["ee"][0, 2]) * 100, color="black", lw=1.3)
    ax2.set_ylabel("末端高度\n（cm，相对开始）")
    ax3 = fig.add_subplot(gs[5, :], sharex=ax_t)
    v = np.linalg.norm(np.diff(sig["ee"], axis=0, prepend=sig["ee"][:1]), axis=1) * HZ * 100
    v = np.convolve(v, np.ones(3) / 3, mode="same")
    ax3.plot(x, v, color="black", lw=1.1)
    ax3.set_ylabel("末端速度\n（cm/s）")
    ax3.set_xlabel(f"时间（秒）。这条示范共 {T} 步（{T / HZ:.1f} s）")
    for ax in (ax1, ax2, ax3):
        for (nm, a0, a1, _) in d["subs"]:
            ax.axvline(a1 / HZ, color=D.seg_color(rec, nm), lw=1.4, ls="--")
        if ax is not ax3:
            ax.tick_params(axis="x", labelbottom=False)
    fig.suptitle(f"{D.tag(rec)}「{rec['language']}」 {key}", fontsize=11.5, fontweight="bold", x=0.07, ha="left",
                 y=0.995)
    return C.save(fig, name, dpi=125, quality=88)


# --------------------------------------------------------------------------------------------------------------------


def fig_keyframes(blocks: list[list[dict]], name: str, key: str = "demo_0", thumb: float = 1.08, dpi: int = 115) -> str:
    """One row per task: frame at step 0 and at the end of every subtask of demo `key` (agentview)."""
    widths = []
    for b in blocks:
        widths.append(1 + max(len(_demo(r, key)["subs"]) for r in b))
    nrow = max(len(b) for b in blocks)
    ratios = []
    for i, w in enumerate(widths):
        ratios += [1] * w
        if i < len(widths) - 1:
            ratios.append(0.28)
    W = thumb * sum(ratios) + 0.3
    hs = 0.62
    H = 0.95 * thumb * (nrow + hs * (nrow - 1)) + 0.6
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(nrow, len(ratios), width_ratios=ratios, hspace=hs, wspace=0.07, left=0.01, right=0.99,
                          top=1 - 0.3 / H, bottom=0.3 / H)
    col0 = 0
    for b, w in zip(blocks, widths):
        for i, r in enumerate(b):
            d = _demo(r, key)
            steps = [0] + [e for _, _, e, _ in d["subs"]]
            imgs = D.frames(r["suite"], r["task"], key, steps)
            for j, (st, img) in enumerate(zip(steps, imgs)):
                ax = fig.add_subplot(gs[i, col0 + j])
                c = GREY if j == 0 else D.seg_color(r, d["subs"][j - 1][0])
                _frame(ax, img, c, lw=2.2)
                if j == 0:
                    cap = "开始"
                else:
                    cap = wrap_cjk(C.subtask_zh(d["subs"][j - 1][0]), 9) + f"\n{st / HZ:.1f} s"
                ax.set_xlabel(cap, fontsize=6.6, labelpad=2, linespacing=1.05)
                if j == 0:
                    notes = (["序列和多数不同"] if d["seq"] != r["mode"] and not r["tie"] else []) + \
                            [D.ISSUE_ZH[k] for k in d["issues"]]
                    note = f"（◆ {key}：{'；'.join(notes)}）" if notes else ""
                    lab = D.tag(r) if r["suite"] != "libero_90" else f"{C.scene_code(r['task'])} · 90-{r['idx']}"
                    desc = D.short_task(r) if r["suite"] in ("libero_spatial", "libero_object") else r["language"]
                    ax.text(0, 1.06, f"{lab}  {desc}", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.2,
                            color=D.role_color(r), fontweight="bold" if r["role"] else "normal", clip_on=False)
                    if note:
                        ax.text(0, 1.06 + 0.13, note, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.8,
                                color="#c0392b", clip_on=False)
        col0 += w + 1
    return C.save(fig, name, dpi=dpi, quality=82)


# --------------------------------------------------------------------------------------------------------------------


def fig_boundaries_across_demos(recs4: list[dict], name: str, keys: list[str]) -> str:
    """For each task: frame at the end of 'grasp X' (agentview and wrist) and at the end of 'place X' for several demos."""
    ncol = len(keys)
    fig = plt.figure(figsize=(1.18 * ncol + 1.7, 4.55 * len(recs4) + 0.2))
    sfs = np.atleast_1d(fig.subfigures(len(recs4), 1, hspace=0.02))
    for sf, r in zip(sfs, recs4):
        g = sf.add_gridspec(3, ncol, hspace=0.42, wspace=0.06, left=0.13, right=0.99, top=0.9, bottom=0.03)
        sf.suptitle(f"{D.tag(r)}「{r['language']}」", fontsize=10, fontweight="bold", x=0.01, ha="left",
                    color=D.role_color(r))
        for j, k in enumerate(keys):
            d = _demo(r, k)
            ge = d["subs"][0][2]
            pe = d["subs"][1][2] if len(d["subs"]) > 1 else d["T"] - 1
            a_g, a_p = D.frames(r["suite"], r["task"], k, [ge, pe])
            w_g, = D.frames(r["suite"], r["task"], k, [ge], "eye_in_hand_rgb")
            for i, (img, c) in enumerate([(a_g, D.seg_color(r, d["subs"][0][0])), (w_g, D.seg_color(r, d["subs"][0][0])),
                                          (a_p, D.seg_color(r, d["subs"][1][0]))]):
                ax = sf.add_subplot(g[i, j])
                _frame(ax, img, c, lw=2.0)
                st = [ge, ge, pe][i]
                ax.set_xlabel(f"{k} · {st / HZ:.1f} s", fontsize=6.8, labelpad=2)
                if j == 0:
                    lab = [f"「{C.subtask_zh(d['subs'][0][0])}」\n结束 · 第三人称", f"「{C.subtask_zh(d['subs'][0][0])}」\n结束 · 手腕",
                           f"「{C.subtask_zh(d['subs'][1][0])}」\n结束 · 第三人称"][i]
                    ax.set_ylabel(lab, fontsize=7.6, rotation=0, ha="right", va="center", labelpad=6)
    return C.save(fig, name, dpi=110, quality=82)


# --------------------------------------------------------------------------------------------------------------------


def fig_paths(recs: list[dict], name: str) -> str:
    fig = plt.figure(figsize=(15, 4.1 * len(recs) + 0.7))
    gs = fig.add_gridspec(len(recs), 2, width_ratios=[1, 1.9], hspace=0.42, wspace=0.18, left=0.06, right=0.98,
                          top=0.97, bottom=0.07)
    for i, r in enumerate(recs):
        axy, az = fig.add_subplot(gs[i, 0]), fig.add_subplot(gs[i, 1])
        for d in r["demos"]:
            sig = D.signals(r["suite"], r["task"], d["key"])
            ee = sig["ee"]
            t = np.arange(d["T"]) / HZ
            pieces = [(nm, a0, a1) for nm, a0, a1, _ in d["subs"]] + [(None, d["subs"][-1][2], d["T"] - 1)]
            for nm, a0, a1 in pieces:
                c = C.C_TAIL if nm is None else D.seg_color(r, nm)
                sl = slice(a0, a1 + 1)
                axy.plot(ee[sl, 0], ee[sl, 1], color=c, lw=0.7, alpha=0.75)
                az.plot(t[sl], (ee[sl, 2] - ee[0, 2]) * 100, color=c, lw=0.7, alpha=0.75)
            ends = [a1 for _, _, a1, _ in d["subs"]]
            axy.scatter(ee[ends, 0], ee[ends, 1], s=6, color="black", zorder=4, lw=0)
            az.scatter(np.array(ends) / HZ, (ee[ends, 2] - ee[0, 2]) * 100, s=6, color="black", zorder=4, lw=0)
            axy.scatter(ee[0, 0], ee[0, 1], s=8, color=GREY, zorder=3, lw=0)
        axy.set_aspect("equal", adjustable="datalim")
        axy.set_xlabel("x（m）")
        axy.set_ylabel("y（m）")
        axy.set_title(f"{D.tag(r)}：末端俯视轨迹", loc="left", fontsize=9.5, color=D.role_color(r))
        az.set_xlabel("时间（秒）")
        az.set_ylabel("末端高度（cm，相对开始）")
        az.set_title(f"「{r['language']}」：末端高度，{r['n']} 条示范；黑点 = 子任务结束", loc="left", fontsize=9.5,
                     color=D.role_color(r))
    fig.legend(handles=legend_handles(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.035),
               fontsize=8.5)
    return C.save(fig, name, dpi=110)
