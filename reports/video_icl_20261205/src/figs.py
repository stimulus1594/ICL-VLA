"""Figures of the video_icl visual report."""

from __future__ import annotations

import imageio.v2 as iio
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from data import HCOND, HELD, HUMAN, PROMPT, RCOND, ROBOT, TRAIN, video, wilson

MS = {"vid_a/s42": ("vid_a s42", "#c0392b"), "vid_a/s43": ("vid_a s43", "#e57373"), "vid_b/s42": ("vid_b s42", "#1f4e79"),
      "vid_b/s43": ("vid_b s43", "#5d8fc9"), "vid_a_ds/s42": ("vid_a_ds s42", "#e9a03b"), "vid_b_ds/s42": ("vid_b_ds s42", "#2a9d8f"),
      "vid_a_robot/s42": ("vid_a_robot s42", "#8e2c2c"), "vid_b_robot/s42": ("vid_b_robot s42", "#163a5c")}
CZH = {"h1": "h1 本任务视频+指令", "h2": "h2 无视频+指令", "h3": "h3 配对视频+指令", "h4": "h4 本任务视频", "h5": "h5 配对视频",
       "h6": "h6 什么都不给", "h7_d1": "h7 换第 2 条视频", "h7_d2": "h7 换第 3 条视频", "r1": "r1 本任务视频+指令",
       "r2": "r2 无视频+指令", "r3": "r3 配对视频+指令", "r4": "r4 本任务视频", "r5": "r5 配对视频", "r6": "r6 什么都不给"}


def fig_demos(fr, path):
    keys = list(HELD)
    fig = plt.figure(figsize=(18, 12.5))
    subs = fig.subfigures(len(keys), 1, hspace=0.03)
    for k, sf in zip(keys, subs):
        f = fr[k]
        sf.suptitle(f"{k}：{PROMPT[k]}", x=0.01, ha="left", fontsize=11, weight="bold")
        axs = sf.subplots(2, 8)
        for j in range(8):
            for i, (src, lab, n) in enumerate((("human", "人手视频", f["human_n"]), ("robot", "机器人俯视视频", f["robot_n"]))):
                ax = axs[i, j]
                ax.imshow(f[src][2 * j])
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(f"{lab}\n（共 {n} 帧）", fontsize=9)
                idx = f["human_idx"][2 * j] if src == "human" else int(np.round(np.linspace(0, n - 1, 16))[2 * j])
                ax.set_title(f"第 {idx} 帧", fontsize=7.5)
    fig.savefig(path, dpi=105, bbox_inches="tight")
    plt.close(fig)


def _box(ax, x, y, w, h, title, lines, fc, ec="#555555", lw=1.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
    ax.text(x + 0.8, y + h - 0.8, title, ha="left", va="top", fontsize=11, weight="bold")
    ax.text(x + 0.8, y + h - 3.6, "\n".join(lines), ha="left", va="top", fontsize=9.5, linespacing=1.4)


def _arrow(ax, a, b, lab=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color="#444444", lw=1.3))
    if lab:
        ax.text((a[0] + b[0]) / 2 + 0.5, (a[1] + b[1]) / 2, lab, fontsize=8.5, va="center")


def fig_design(path):
    fig = plt.figure(figsize=(19, 9.5))
    ax = fig.add_axes([0.0, 0.0, 0.56, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(1, 97, "模型（6 个模型共同的结构）", fontsize=13, weight="bold", va="top")
    _box(ax, 1, 72, 30, 18, "示范：只有视频", ["16 帧，一路画面", "人手模型：LIBERO-Ego 头戴视角的人手视频", "诊断模型（机器 C）：机器人俯视视频",
                                               "没有状态、没有动作、没有手部追踪"], "#e8f0fb")
    _box(ax, 34, 72, 30, 18, "当前观测", ["俯视图 + 腕部图", "机器人状态", "指令：训练时每个样本以 0.5 的概率去掉"], "#e8f0fb")
    _box(ax, 67, 72, 30, 18, "带噪动作块", ["50 步 × 7 维", "flow matching，10 步 Euler"], "#e8f0fb")
    _box(ax, 1, 48, 30, 18, "SigLIP（训练）", ["示范这一路也回传梯度", "机器 D 的 _ds 模型：示范帧用单独的 SigLIP"], "#d5ecd7")
    _box(ax, 1, 24, 30, 18, "Perceiver 压缩器", ["4 层，64 个 query", "16 帧 → 64 个示范 token"], "#fff0c2")
    _box(ax, 34, 24, 30, 42, "上下文专家", ["vid_a 型：随机初始化，MLP 4096（同 CF-A'）", "    当前状态是动作专家里的连续 token",
                                              "vid_b 型：pi05_base 的权重，Gemma 2B 原尺寸", "    当前状态离散成文字写进前缀（同 B0）", "",
                                              "前缀：[示范 64][当前图像][文字]", "示范块看不到当前块"], "#fff0c2")
    _box(ax, 67, 24, 30, 42, "动作专家", ["pi05_base 的 gemma_300m，冻结", "加 LoRA rank 32", "和上下文专家每层共享注意力", "", "输出 50 × 7 的动作块，",
                                            "每 5 步重新推理一次"], "#dfe2e6")
    _arrow(ax, (16, 72), (16, 66.5))
    _arrow(ax, (16, 48), (16, 42.5))
    _arrow(ax, (31.5, 33), (33.5, 33))
    _arrow(ax, (49, 72), (49, 66.5))
    _arrow(ax, (82, 72), (82, 66.5))
    ax.add_patch(FancyArrowPatch((64.5, 45), (66.5, 45), arrowstyle="<|-|>", mutation_scale=13, color="#444444", lw=1.3))
    ax.text(1, 18, "训练：36 个训练任务的机器人数据；示范取同一任务的一条视频（人手视频从 50 条里随机抽）。\n"
                   "20k 步，batch 32，4 卡。留出任务 S1、S2、O1、O2 的人手视频和机器人数据都不进训练。", fontsize=10, va="top")
    ax.text(1, 7, "6 个模型：vid_a、vid_b（各两个种子）；vid_a_robot、vid_b_robot（机器人视频，诊断用）；\nvid_a_ds、vid_b_ds（机器 D，示范帧用单独的 SigLIP）",
            fontsize=10, va="top")
    ax2 = fig.add_axes([0.6, 0.08, 0.38, 0.86])
    rows = [("h1", "本任务", "给"), ("h2", "不给", "给"), ("h3", "配对任务", "给"), ("h4", "本任务", "不给"), ("h5", "配对任务", "不给"),
            ("h6", "不给", "不给"), ("h7", "本任务的另一条", "不给"), ("r1–r6", "同 h1–h6，换成机器人俯视视频", "")]
    col = {"本任务": "#5aa469", "配对任务": "#e07a5f", "不给": "#dddddd", "本任务的另一条": "#a5d6a7", "给": "#5d8fc9"}
    ax2.set_xlim(0, 3)
    ax2.set_ylim(0, len(rows))
    ax2.axis("off")
    ax2.text(0.0, len(rows) + 0.35, "评测条件（每个条件 4 个留出任务 × 50 次）", fontsize=13, weight="bold")
    for j, h in enumerate(("条件", "示范视频", "指令")):
        ax2.text(j + 0.5, len(rows) + 0.05, h, ha="center", fontsize=11, weight="bold")
    for i, (c, v, p) in enumerate(rows):
        y = len(rows) - 1 - i
        ax2.add_patch(Rectangle((0, y + 0.05), 1, 0.9, fc="#f7f7f7", ec="white"))
        ax2.text(0.5, y + 0.5, c, ha="center", va="center", fontsize=11, weight="bold")
        if p:
            for j, t in ((1, v), (2, p)):
                ax2.add_patch(Rectangle((j, y + 0.05), 1, 0.9, fc=col.get(t, "#eeeeee"), ec="white"))
                ax2.text(j + 0.5, y + 0.5, t, ha="center", va="center", fontsize=10.5)
        else:
            ax2.add_patch(Rectangle((1, y + 0.05), 2, 0.9, fc="#eeeeee", ec="white"))
            ax2.text(2, y + 0.5, v, ha="center", va="center", fontsize=10)
    ax2.text(0, -0.45, "主结果是 h4：不给指令，只看本任务的视频。要和 h5（配对任务的视频）、h6（什么都不给）比。\n配对关系：S1↔S2，O1↔O2。",
             fontsize=10, va="top")
    fig.savefig(path, dpi=115, bbox_inches="tight")
    plt.close(fig)


def fig_heldout(res, base, path):
    fig, axs = plt.subplots(1, 2, figsize=(19, 6.4), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axs[0]
    x = np.arange(len(HCOND))
    keys = [f"{m}/{s}" for m, s in HUMAN]
    w = 0.85 / len(keys)
    for i, ms in enumerate(keys):
        vals = np.array([res[ms]["held"][c]["total"] for c in HCOND])
        ci = np.array([wilson(int(v), 200) for v in vals]) * 200
        xs = x - 0.425 + w * (i + 0.5)
        ax.bar(xs, vals, w * 0.92, color=MS[ms][1], label=MS[ms][0])
        ax.errorbar(xs, vals, yerr=[vals - ci[:, 0], ci[:, 1] - vals], fmt="none", ecolor="#333333", capsize=1.5, lw=0.7)
    for name, v, ls in (("B0（只给指令）", base["B0"], ":"), ("CF-A'（机器人示范的状态和动作）", base["CF-A'"], "--")):
        ax.axhline(v, color="#555555", ls=ls, lw=1, label=f"{name} {v}/200")
    ax.axvspan(2.5, 5.5, color="#fff3d6", zorder=0)
    ax.text(4, 154, "不给指令：h4 主结果，h5、h6 是对照", ha="center", fontsize=9.5, color="#8a6d3b")
    ax.set_xticks(x, [CZH[c] for c in HCOND], fontsize=8.5, rotation=15)
    ax.set_ylim(0, 160)
    ax.set_ylabel("4 个留出任务合计成功次数（/200）")
    ax.set_title("(a) 人手视频模型（误差线：Wilson 95%）")
    ax.legend(ncol=4, fontsize=8.2, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    ax = axs[1]
    x = np.arange(len(RCOND))
    for i, (m, s) in enumerate(ROBOT):
        ms = f"{m}/{s}"
        vals = np.array([res[ms]["held"][c]["total"] for c in RCOND])
        xs = x + (i - 0.5) * 0.38
        ax.bar(xs, vals, 0.36, color=MS[ms][1], label=MS[ms][0])
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 1.5, str(v), ha="center", va="bottom", fontsize=8.5)
    ax.axhline(base["B0"], color="#555555", ls=":", lw=1, label=f"B0（只给指令）{base['B0']}/200")
    ax.set_xticks(x, [CZH[c] for c in RCOND], fontsize=8.5, rotation=15)
    ax.set_ylim(0, 160)
    ax.set_title("(b) 诊断：示范换成机器人俯视视频")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


def fig_tasks(res, path):
    rows = []
    for m, s in HUMAN:
        for c in ("h1", "h4", "h5", "h6"):
            rows.append((f"{MS[f'{m}/{s}'][0]} · {c}", [res[f"{m}/{s}"]["held"][c][k] for k in HELD]))
    for m, s in ROBOT:
        for c in ("r1", "r4", "r5", "r6"):
            rows.append((f"{MS[f'{m}/{s}'][0]} · {c}", [res[f"{m}/{s}"]["held"][c][k] for k in HELD]))
    mat = np.array([r[1] for r in rows])
    fig, ax = plt.subplots(figsize=(7.5, 13.5))
    ax.imshow(mat, cmap="YlGn", vmin=0, vmax=50, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(4):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=9, color="white" if mat[i, j] > 32 else "black")
    for k in range(4, len(rows), 4):
        ax.axhline(k - 0.5, color="white", lw=3)
    ax.set_xticks(range(4), list(HELD))
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.set_title("每个任务的成功次数（/50）：h1 视频+指令，h4 只给视频，h5 配对视频，h6 什么都不给", fontsize=10, pad=24)
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


def fig_train(res, path):
    fig, ax = plt.subplots(figsize=(15, 5.4))
    keys = [f"{m}/{s}" for m, s in HUMAN + ROBOT]
    x = np.arange(len(keys))
    for i, (cond_h, cond_r, lab, col) in enumerate((("h1", "r1", "视频 + 指令", "#5aa469"), ("h4", "r4", "只给视频", "#3d7ab8"),
                                                   ("h6", "r6", "什么都不给", "#bbbbbb"))):
        vals = [res[ms]["train"].get(cond_r if "robot" in ms else cond_h, {}).get("total", np.nan) for ms in keys]
        xs = x + (i - 1) * 0.27
        ax.bar(xs, vals, 0.25, color=col, label=lab)
        for xx, v in zip(xs, vals):
            if not np.isnan(v):
                ax.text(xx, v + 2, str(int(v)), ha="center", va="bottom", fontsize=8)
    ax.axhline(140, color="#999999", ls="--", lw=1)
    ax.text(len(keys) - 0.5, 142, "70% 门槛", ha="right", fontsize=8.5, color="#777777")
    ax.set_xticks(x, [MS[k][0] for k in keys], fontsize=9)
    ax.set_ylim(0, 245)
    ax.set_ylabel("4 个训练任务合计（/200）")
    ax.set_title("训练任务（TS1、TS2、TO1、TO2）：视频在训练过的任务上起不起作用")
    ax.legend(fontsize=9, loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


def fig_probe(pr, path):
    keys = [f"{m}/{s}" for m, s in HUMAN + ROBOT]
    fig, axs = plt.subplots(1, 2, figsize=(19, 5.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    x = np.arange(len(keys))
    variants = [("other_task", "换成配对任务的视频", "#e07a5f"), ("same_task_other", "换成本任务的另一条视频", "#a5d6a7"),
                ("shuffled", "打乱帧的顺序", "#bbbbbb"), ("masked", "去掉视频", "#555555")]
    for i, (v, lab, col) in enumerate(variants):
        vals = [np.mean([pr[ms][k]["without"][v] for k in HELD]) for ms in keys]
        ax.bar(x + (i - 1.5) * 0.2, vals, 0.19, color=col, label=lab)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1)
    ax.set_xticks(x, [MS[k][0] for k in keys], fontsize=8.5, rotation=15)
    ax.set_ylabel("前 5 个预测动作的平均变化（4 个任务平均）")
    ax.set_title("(a) 离线探针，不给指令：换掉或去掉视频，预测变多少")
    ax.legend(fontsize=8.5, ncol=2)
    ax = axs[1]
    mat = np.array([[pr[ms][k]["without"]["other_task"] for k in HELD] for ms in keys])
    im = ax.imshow(np.log10(mat), cmap="magma_r", vmin=-3.5, vmax=-1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]:.4f}", ha="center", va="center", fontsize=8.5, color="white" if np.log10(mat[i, j]) > -1.8 else "black")
    ax.set_xticks(range(4), list(HELD))
    ax.set_yticks(range(len(keys)), [MS[k][0] for k in keys], fontsize=9)
    ax.set_title("(b) 换成配对任务的视频，分任务（不给指令）")
    fig.colorbar(im, ax=ax, fraction=0.04, label="log10(变化)")
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


def fig_rollouts(res, path):
    rows = [("vid_a_robot", "s42", "r4", "O1", "机器人视频模型，O1 只给本任务的机器人视频"),
            ("vid_a_robot", "s42", "r5", "O1", "同一模型，O1 换成 O2 的机器人视频"),
            ("vid_a", "s42", "h4", "O1", "人手视频模型 vid_a，O1 只给本任务的人手视频"),
            ("vid_b", "s43", "h4", "O2", "人手视频模型 vid_b，O2 只给本任务的人手视频")]
    fig = plt.figure(figsize=(17, 12.5))
    subs = fig.subfigures(len(rows), 1, hspace=0.03)
    for (m, s, c, k, lab), sf in zip(rows, subs):
        ok = res[f"{m}/{s}"]["held"][c]["_t"][k][0]
        tot = res[f"{m}/{s}"]["held"][c][k]
        sf.suptitle(f"{lab}：第 0 次试验{'成功' if ok else '失败'}（这个条件 50 次里成功 {tot} 次）", x=0.01, ha="left", fontsize=10.5,
                    weight="bold")
        frames = [f for f in iio.get_reader(video(m, s, c, k))]
        idx = np.linspace(0, len(frames) - 1, 7).round().astype(int)
        for ax, i in zip(sf.subplots(1, 7), idx):
            ax.imshow(frames[i])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"第 {i} 步", fontsize=8)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
