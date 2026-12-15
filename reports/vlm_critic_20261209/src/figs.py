"""Figures of the VLM-critic report. Every plotted value comes from vlm_critic/{A,B,report} files (see data.py)."""

from __future__ import annotations

import os

import numpy as np

import data as D
from common import FIG, VA, save_jpg, save_png, setup_mpl

plt = setup_mpl()

SHORT = {
    "critic": "critic 最终进度", "critic@head": "critic 成功概率头", "critic_s2k": "critic 2k 步",
    "value_dgac": "DGAC 最终进度", "value_dgac@head": "DGAC 成功概率头", "progress_reg": "进度回归",
    "siglip_cos": "SigLIP 余弦", "time": "t/T", "zs_qwen3vl8b": "Qwen3-VL-8B 只答", "zs_qwen3vl8b_cot": "Qwen3-VL-8B 推理",
    "zs_roboreward": "RoboReward-8B", "zs_sole": "SOLE-R1-8B", "zs_robometer": "Robometer-4B*",
    "zs_robometer@progress": "Robometer-4B 进度*", "zs_qwen35_9b": "Qwen3.5-9B 只答", "sft_demo": "sft_demo",
    "sft_x": "sft_x", "sft_s": "sft_s", "rl_base": "rl_base", "rl_sft": "rl_sft",
}


def _m_list():
    return [m for m, _, _ in D.METHODS]


# ---------------------------------------------------------------------------------------------------------------------
# 1. sources (A's figure, re-encoded as JPEG)

def fig_sources() -> str:
    from PIL import Image

    src = f"{VA}/outputs/report/figures/sources.png"
    im = Image.open(src).convert("RGB")
    w = 640
    im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, "fig1_sources.jpg")
    im.save(path, quality=82, optimize=True)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# 2. a done query and 3. a sub query, as the models see them

def fig_done_queries(rows: list[tuple[str, dict]]) -> str:
    """rows: (row title, done query). Shows the query's 8 top frames and its wrist frame."""
    n = len(rows)
    fig, axes = plt.subplots(n, 9, figsize=(15.5, 2.25 * n))
    axes = np.atleast_2d(axes)
    for r, (title, q) in enumerate(rows):
        eid = q["episode"]
        for i, f in enumerate(q["top"]):
            ax = axes[r, i]
            ax.imshow(D.frame(eid, "top", f))
            ax.set_title(f"俯视 第{i + 1}张（帧 {f}）", fontsize=8)
            ax.axis("off")
        ax = axes[r, 8]
        ax.imshow(D.frame(eid, "wrist", q["wrist"][0]))
        ax.set_title(f"腕部（帧 {q['wrist'][0]}）", fontsize=8)
        ax.axis("off")
        axes[r, 0].text(-0.08, 0.5, title, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9)
    fig.subplots_adjust(wspace=0.04, hspace=0.3, left=0.13)
    return save_jpg(fig, "fig2_done_query")


def fig_sub_queries(rows: list[tuple[str, dict]]) -> str:
    """rows: (row title, sub query). Reference top + wrist at the step's end, then the current t-10, t-5, t top frames and
    the current wrist frame."""
    n = len(rows)
    fig, axes = plt.subplots(n, 6, figsize=(12.5, 2.4 * n))
    axes = np.atleast_2d(axes)
    for r, (title, q) in enumerate(rows):
        eid, ref = q["episode"], q["ref_episode"]
        ims = [(D.frame(ref, "top", q["ref_top"][0]), f"参照示范 俯视（帧 {q['ref_top'][0]}）"),
               (D.frame(ref, "wrist", q["ref_wrist"][0]), f"参照示范 腕部（帧 {q['ref_wrist'][0]}）")]
        for lab, f in zip(("t−10", "t−5", "t"), q["top"]):
            ims.append((D.frame(eid, "top", f), f"当前 俯视 {lab}（帧 {f}）"))
        ims.append((D.frame(eid, "wrist", q["wrist"][0]), f"当前 腕部 t（帧 {q['wrist'][0]}）"))
        for i, (im, t) in enumerate(ims):
            ax = axes[r, i]
            ax.imshow(im)
            ax.set_title(t, fontsize=8)
            ax.axis("off")
        axes[r, 0].text(-0.08, 0.5, title, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9)
    fig.subplots_adjust(wspace=0.04, hspace=0.3, left=0.16)
    return save_jpg(fig, "fig3_sub_query")


# ---------------------------------------------------------------------------------------------------------------------
# 4. main metric

def fig_auc_main() -> str:
    ms = [m for m in _m_list()]
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    y = np.arange(len(ms))[::-1]
    for yi, m in zip(y, ms):
        v = D.nv(f"{m}/rollout/test_unseen/auc_end")
        ci = D.nci(f"{m}/rollout/test_unseen/auc_end")
        c = D.FAMILY_COLOR[D.FAMILY[m]]
        ax.barh(yi, v, color=c, alpha=0.85, height=0.7)
        if ci:
            ax.plot(ci, [yi, yi], color="k", lw=1)
        vv = D.nv(f"{m}/rollout/val/auc_end")
        if vv is not None:
            ax.plot(vv, yi, marker="o", mfc="white", mec="k", ms=5)
        ax.text(1.005, yi, f"{v:.3f}", va="center", fontsize=8)
    ax.axvline(0.5, color="gray", ls=":", lw=1)
    ax.axvline(0.8, color="gray", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[m] for m in ms], fontsize=9)
    ax.set_xlim(0.3, 1.07)
    ax.set_xlabel("AUC_end（rollout，没见过的 4 个任务，2,400 条回合；横线是 95% 区间，空心点是 val）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=f) for f, c in D.FAMILY_COLOR.items()], loc="upper center",
              bbox_to_anchor=(0.5, -0.09), ncol=4, fontsize=8, frameon=False)
    ax.set_title("主指标：同来源回合上最后一帧的成败排序")
    return save_png(fig, "fig4_auc_main")


# ---------------------------------------------------------------------------------------------------------------------
# 5. source confound

def fig_source() -> str:
    ms = [m for m in _m_list() if m != "time"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.6), gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(ms))[::-1]
    for yi, m in zip(y, ms):
        d = D.nv(f"{m}/demo_gx/test_unseen/auc_end")
        r = D.nv(f"{m}/rollout/test_unseen/auc_end")
        c = D.FAMILY_COLOR[D.FAMILY[m]]
        a1.plot([d, r], [yi, yi], color=c, lw=1.5)
        a1.plot(d, yi, marker="s", color=c, ms=6)
        a1.plot(r, yi, marker="o", color=c, mfc="white", ms=6)
        af = D.nv(f"{m}/demo_gx/test_unseen/auc_first")
        ci = D.nci(f"{m}/demo_gx/test_unseen/auc_first")
        cue = D.nv(f"q2/{m}/source_cue") == "有"
        a2.plot(af, yi, marker="o", color=("#d62728" if cue else "#555555"), ms=6)
        if ci:
            a2.plot(ci, [yi, yi], color=("#d62728" if cue else "#555555"), lw=1)
    for a in (a1, a2):
        a.set_yticks(y)
        a.set_yticklabels([SHORT[m] for m in ms], fontsize=9)
    a1.axvline(0.5, color="gray", ls=":", lw=1)
    a1.set_xlim(0.3, 1.02)
    a1.set_xlabel("AUC_end：■ demo_gx（示范对 gxllll，来源不同）  ○ rollout（同策略、同场景）")
    a1.set_title("换成同来源的测试集以后，成败 AUC 掉多少")
    a2.axvspan(0.4, 0.6, color="#eeeeee")
    a2.axvline(0.5, color="gray", ls=":", lw=1)
    a2.set_xlim(-0.02, 1.02)
    a2.set_xlabel("demo_gx 上只看第 0 帧的 AUC（灰带内 = |AUC−0.5| < 0.1）")
    a2.set_title("第 0 帧什么都没发生：离 0.5 远就是认出了来源（红色）")
    fig.subplots_adjust(wspace=0.45)
    return save_png(fig, "fig5_source")


# ---------------------------------------------------------------------------------------------------------------------
# 6. per held-out task

def fig_per_task() -> str:
    ms = [m for m in _m_list() if m != "time"]
    M = np.array([[D.nv(f"{m}/rollout/test_unseen/auc_end/{t}") for t in D.HELD] for m in ms], dtype=float)
    fig, ax = plt.subplots(figsize=(6.4, 7.4))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0.2, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="black" if 0.35 < M[i, j] < 0.9 else "white")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["S1 碗在饼干盒上", "S2 碗在盘子旁", "O1 牛奶", "O2 番茄酱罐"], fontsize=8)
    ax.set_yticks(range(len(ms)))
    ax.set_yticklabels([SHORT[m] for m in ms], fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ax.set_title("每个留出任务的 AUC_end（rollout）")
    return save_png(fig, "fig6_per_task")


# ---------------------------------------------------------------------------------------------------------------------
# 7. ROC

def roc_points(m: str):
    """ROC of the last-frame done score on rollout test_unseen; also the rank AUC (ties count 1/2) for a check."""
    last = D.last_done()
    p = D.preds(m, "rollout_test_unseen_done")
    s, y = [], []
    for eid, q in last.items():
        v = p.get(q["qid"])
        s.append(np.nan if v is None else v)
        y.append(1 if D.episodes()[eid]["success"] else 0)
    s, y = np.array(s, float), np.array(y, int)
    s = np.where(np.isnan(s), 0.5, s)
    order = np.argsort(-s, kind="mergesort")
    s_o, y_o = s[order], y[order]
    tp = np.cumsum(y_o)
    fp = np.cumsum(1 - y_o)
    keep = np.r_[np.diff(s_o) != 0, True]
    tpr = np.r_[0, tp[keep] / y.sum()]
    fpr = np.r_[0, fp[keep] / (1 - y).sum()]
    from scipy.stats import rankdata  # noqa: F401  (scipy is in the openpi env)

    r = rankdata(s)
    n1, n0 = y.sum(), (1 - y).sum()
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return fpr, tpr, auc


def fig_roc(ms: list[str]) -> tuple[str, dict]:
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    aucs = {}
    colors = dict(CURVE_COLORS, siglip_cos="#bcbd22")
    styles = {"critic@head": "-", "siglip_cos": "--", "zs_qwen35_9b": "-", "zs_robometer": ":", "sft_x": "-.", "sft_s": "-",
              "rl_sft": "-"}
    for m in ms:
        fpr, tpr, auc = roc_points(m)
        aucs[m] = auc
        ax.plot(fpr, tpr, ls=styles.get(m, "-"), lw=1.8, color=colors.get(m), label=f"{SHORT[m]}  {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8, ls=":")
    ax.set_xlabel("假阳性率（失败回合里被判成功的比例）")
    ax.set_ylabel("真阳性率（成功回合里被判成功的比例）")
    ax.set_title("rollout 没见过的任务：最后一帧 done 分数的 ROC")
    ax.legend(fontsize=8, loc="lower right", title="方法  AUC_end", title_fontsize=8)
    ax.set_aspect("equal")
    return save_png(fig, "fig7_roc"), aucs


# ---------------------------------------------------------------------------------------------------------------------
# 8. wrong object

def fig_wrong_scatter() -> str:
    ms = [m for m in _m_list() if m != "time"]
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    for m in ms:
        w = D.role_metrics(m).get("wrong_object")
        if not w:
            continue
        x, yv = w["fpr_other"], w["fpr_wrong"]
        cx, cy = w["ci95"]["fpr_other"], w["ci95"]["fpr_wrong"]
        c = D.FAMILY_COLOR[D.FAMILY[m]]
        ax.errorbar(x, yv, xerr=[[x - cx[0]], [cx[1] - x]], yerr=[[yv - cy[0]], [cy[1] - yv]], fmt="o", color=c, ms=5,
                    lw=0.8, capsize=0)
        off = {"value_dgac": (-78, 5), "sft_demo": (5, -11), "critic": (5, 7), "critic_s2k": (6, -11)}.get(m, (4, 3))
        ax.annotate(SHORT[m], (x, yv), xytext=off, textcoords="offset points", fontsize=7.5)
    ax.plot([0, 1], [0, 1], color="gray", ls=":", lw=1)
    ax.plot([0, 0.9], [0.1, 1.0], color="#d62728", ls="--", lw=0.8)
    ax.text(0.62, 0.78, "虚线以上：抓错物体的失败\n比普通失败更常被判成功\n（高 10 个百分点以上）", fontsize=8, color="#d62728")
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("普通失败里最后一帧被判成功的比例")
    ax.set_ylabel("抓错物体的失败里最后一帧被判成功的比例（FPR_wrong）")
    ax.set_title("别的物体进了目标区域，会不会被当成成功（θ_done 在 val 上定）")
    return save_png(fig, "fig8_wrong_scatter")


def fig_wrong_examples(rows: list[tuple[str, str]]) -> str:
    """rows: (title, episode id); shows the last top and wrist frames of each wrong-object failure."""
    n = len(rows)
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 6.4))
    for j, (title, eid) in enumerate(rows):
        last = D.episodes()[eid]["n_frames"] - 1
        axes[0, j].imshow(D.frame(eid, "top", last))
        axes[0, j].set_title(title, fontsize=8.5)
        axes[1, j].imshow(D.frame(eid, "wrist", last))
        axes[1, j].set_title(f"腕部，最后一帧（帧 {last}）", fontsize=8.5)
        for a in (axes[0, j], axes[1, j]):
            a.axis("off")
    fig.subplots_adjust(wspace=0.05, hspace=0.18)
    return save_jpg(fig, "fig9_wrong_examples")


# ---------------------------------------------------------------------------------------------------------------------
# 10. GRPO training

def _smooth(x, k=10):
    x = np.asarray(x, float)
    if len(x) < k:
        return x
    c = np.cumsum(np.r_[0, x])
    out = (c[k:] - c[:-k]) / k
    return np.r_[np.full(k - 1, np.nan), out]


def fig_rl() -> tuple[str, dict]:
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))
    chosen = {}
    for m, c in (("rl_base", "#ff7f0e"), ("rl_sft", "#d62728")):
        h = [r for r in D.log_history(m) if "rewards/accuracy_reward/mean" in r]
        st = np.array([r["step"] for r in h])
        axes[0].plot(st, _smooth([r["rewards/accuracy_reward/mean"] for r in h]), color=c, label=m)
        axes[1].plot(st, _smooth([r["frac_reward_zero_std"] for r in h]), color=c, label=m)
        axes[2].plot(st, _smooth([r["completions/mean_length"] for r in h]), color=c, label=m)
        sw = D.sweep(m)["steps"]
        ks = sorted(sw, key=int)
        xs = [int(k) for k in ks]
        ys = [sw[k]["auc_end"] for k in ks]
        best = max(range(len(ys)), key=lambda i: (ys[i], -xs[i]))
        chosen[m] = (xs[best], ys[best])
        axes[3].plot(xs, ys, marker="o", color=c, label=m)
        axes[3].plot(xs[best], ys[best], marker="*", ms=14, color=c)
    axes[0].set_title("准确率奖励（10 步平均）")
    axes[1].set_title("8 个回答奖励全相同的组的比例（没有梯度）")
    axes[2].set_title("回答平均长度（token，10 步平均）")
    axes[3].set_title("每 50 步的检查点：rollout val AUC_end（★ 选中）")
    for a in axes:
        a.set_xlabel("GRPO 步")
        a.legend(fontsize=8)
    axes[2].set_yscale("log")
    fig.subplots_adjust(wspace=0.28)
    return save_png(fig, "fig10_rl"), chosen


# ---------------------------------------------------------------------------------------------------------------------
# 11. done-score curves of three episodes

CURVE_METHODS = ["critic@head", "zs_qwen3vl8b", "zs_qwen35_9b", "zs_robometer", "sft_x", "sft_s", "rl_sft"]
CURVE_COLORS = {"critic@head": "#7f7f7f", "zs_qwen3vl8b": "#9ecae1", "zs_qwen35_9b": "#1f77b4",
                "zs_robometer": "#17becf", "sft_x": "#98df8a", "sft_s": "#2ca02c", "rl_sft": "#d62728"}


def curve_series(eid: str, m: str):
    qs = [q for q in D.queries("rollout_test_unseen_done") if q["episode"] == eid]
    p = D.preds(m, "rollout_test_unseen_done")
    t = np.array([q["t"] for q in qs])
    s = np.array([np.nan if p.get(q["qid"]) is None else p[q["qid"]] for q in qs], float)
    if m == "critic@head":  # tanh value in [-1, 1] -> [0, 1] for plotting
        s = (s + 1) / 2
    return t, s


def fig_curves(rows: list[tuple[str, str]]) -> str:
    n = len(rows)
    fig = plt.figure(figsize=(15, 3.5 * n))
    gs = fig.add_gridspec(n, 6, width_ratios=[1, 1, 1, 1, 0.42, 3.6], hspace=0.45, wspace=0.08)
    for r, (title, eid) in enumerate(rows):
        e = D.episodes()[eid]
        last = e["n_frames"] - 1
        for j, f in enumerate(np.round(np.linspace(0, last, 4)).astype(int)):
            ax = fig.add_subplot(gs[r, j])
            ax.imshow(D.frame(eid, "top", int(f)))
            ax.set_title(f"帧 {f}", fontsize=8)
            ax.axis("off")
        ax = fig.add_subplot(gs[r, 5])
        for m in CURVE_METHODS:
            t, s = curve_series(eid, m)
            ax.plot(t, s, marker=".", ms=4, lw=1.4, color=CURVE_COLORS[m], label=SHORT[m])
        if e["success"] and e["success_frame"] is not None:
            ax.axvline(e["success_frame"], color="k", ls="--", lw=1)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("帧")
        ax.set_ylabel("done 分数")
        ax.set_title(title, fontsize=9.5)
        if r == 0:
            ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    return save_jpg(fig, "fig11_curves")
