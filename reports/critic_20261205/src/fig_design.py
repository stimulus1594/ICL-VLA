"""Figure 1: what the critic is, what it is trained on and how it is read out and evaluated."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from data import OUT

C_IN, C_NET, C_FROZ, C_LOSS, C_EVAL = "#e8f0fb", "#fff0c2", "#dfe2e6", "#fde2e2", "#e3f2e1"


def box(ax, x, y, w, h, title, lines, fc, fs=10, tfs=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec="#555555", lw=1.1))
    ax.text(x + 0.8, y + h - 0.8, title, ha="left", va="top", fontsize=tfs, weight="bold")
    if lines:
        ax.text(x + 0.8, y + h - 3.4, "\n".join(lines), ha="left", va="top", fontsize=fs, linespacing=1.4)


def arrow(ax, a, b, lab=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color="#444444", lw=1.3))
    if lab:
        ax.text((a[0] + b[0]) / 2 + 0.4, (a[1] + b[1]) / 2 + 0.6, lab, fontsize=9)


def fig_design(d, path):
    man = d["manifest"]["sources"]
    cfg = json.loads((OUT / "models/critic/config.json").read_text())
    sig = json.loads((OUT / "features/siglip_info.json").read_text())
    scale = d["logs"]["critic"][-1]["scale"]
    fig = plt.figure(figsize=(22, 11.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 200)
    ax.set_ylim(16, 118)
    ax.axis("off")

    ax.text(2, 115, "1. 模型：f(o_t, a_t:t+H, g) = s · ⟨φ(o_t, a), ψ(g)⟩", fontsize=14, weight="bold", va="top")
    box(ax, 2, 92, 34, 18, "当前观测 o_t",
        [f"俯视、腕部两路图像，各一个 {sig['pooled_dim']} 维", "SigLIP 池化特征", "（本体状态不用：use_state = False）"], C_IN)
    box(ax, 38, 92, 34, 18, f"动作块 a（H = {cfg['H']} 步 × 7 维）",
        [f"训练时以 {cfg['p_drop']} 的概率换成「无动作」标记", "进度、边界、AUC 的读出都用「无动作」", "分叉排序要比较动作，带动作读"], C_IN)
    box(ax, 74, 92, 34, 18, "目标帧 g",
        ["参照示范（同任务另一条示范）的", "子任务结束帧，最后再加它的末帧", "也是俯视 + 腕部两路 SigLIP 特征"], C_IN)
    box(ax, 2, 70, 34, 16, "SigLIP So400m/14（冻结）",
        [f"pi05_base 的图像编码器，{sig['n_params'] / 1e6:.1f}M 参数", f"输入 {sig['input_res']}；特征提前算好存盘"], C_FROZ)
    box(ax, 38, 70, 34, 16, f"φ：3 层 MLP（宽 {cfg['dh']}）",
        [f"输入 o_t 特征 + 动作块", f"输出 {cfg['d']} 维单位向量"], C_NET)
    box(ax, 74, 70, 34, 16, f"ψ：3 层 MLP（宽 {cfg['dh']}）", [f"输入目标帧特征", f"输出 {cfg['d']} 维单位向量"], C_NET)
    box(ax, 38, 50, 70, 14, "输出",
        [f"f = s · ⟨φ, ψ⟩：o_t 离目标 g 有多「近」（s 是学出来的尺度，训完是 {scale:.1f}）",
         "成功概率头 V(o_t, g)：预测 γ^(T−1−t) · r_T"], C_NET)
    for a, b in (((19, 92), (19, 86.5)), ((55, 92), (55, 86.5)), ((91, 92), (91, 86.5)), ((36.5, 78), (37.5, 78)),
                 ((55, 70), (60, 64.5)), ((91, 70), (86, 64.5))):
        arrow(ax, a, b)

    ax.text(112, 115, "2. 训练：4 项损失（权重都是 1，30,000 步）", fontsize=14, weight="bold", va="top")
    box(ax, 112, 92, 42, 18, "① InfoNCE（CRL）",
        [f"正样本：同一轨迹 Δ ~ Geom(1 − γ) 步之后的帧", f"γ = {cfg['gamma']}，平均约 10 秒", "负样本：batch 里别的轨迹的帧"], C_LOSS)
    box(ax, 156, 92, 42, 18, "② 子目标正样本",
        ["正样本：下一个子任务的结束帧，", "取自同任务另一条示范的同一个边界", "（最后一段之后用示范的末帧）"], C_LOSS)
    box(ax, 112, 70, 42, 18, "③ 动作对比",
        ["Minhao：同一分叉点的 6 条续写放一组", "按续写成没成功做多正样本 softmax", "只比较动作之间"], C_LOSS)
    box(ax, 156, 70, 42, 18, "④ 成功概率头",
        ["目标 γ^(T−1−t) · r_T（DGAC）", "HDF5 示范 r = +1", "gxllll 失败、失败的续写 r = −1"], C_LOSS)

    ax.text(112, 63, "数据（只用机器人数据；留出任务 S1、S2、O1、O2 的任何数据都不进训练）", fontsize=11.5, weight="bold", va="top")
    rows = [("来源", "条数", "训练（含 val）", "test_seen", "test_unseen")]
    for lab, src, kind in (("LIBERO HDF5 示范（130 任务 × 50）", "hdf5", "episode"), ("gxllll 失败回合（π0）", "gxllll", "episode"),
                           ("Minhao 分叉续写", "minhao", "continuation"), ("Minhao 分叉前的历史", "minhao", "history")):
        v = man[src][kind]
        s = v["episodes_by_split"]
        rows.append((lab, f"{v['episodes']:,}", f"{s['train']:,}", f"{s['test_seen']:,}", f"{s['test_unseen']:,}"))
    xs = (112, 158, 170, 182, 192)
    for i, r in enumerate(rows):
        y = 58.5 - 3.4 * i
        for j, (x, t) in enumerate(zip(xs, r)):
            ax.text(x, y, t, fontsize=10, ha="left" if j == 0 else "center", va="center", weight="bold" if i == 0 else None)
    ax.text(112, 40, "test_seen：126 个训练任务的 demo 45–49（gxllll 每 5 条留 1 条）；val：demo 40–44，只用来标定读出。",
            fontsize=9.5, va="top")

    ax.text(2, 44, "3. 读出（交接读出，参数在 val 上标定）", fontsize=14, weight="bold", va="top")
    box(ax, 2, 18, 106, 23, "一条测试示范怎么切成子目标、算进度", [
        "• 拿参照示范的 M 个子任务结束帧 g_1 … g_M 和它的末帧当目标，逐帧算 f(o_t, g_k)。",
        "• 对比学习的分数表示「g 还在前面」：一整段都高，过了这一段才掉。所以不能用「分数超过阈值就算到达」",
        f"  （任务书原文的读法，见过的任务上 F1 只有 {d['metrics']['methods']['critic_thr']['seen']['boundary_f1@10']['value']:.3f}）。",
        "• 交接：下一个目标的分数比此前所有目标高出 θ，就判当前子目标已到达；",
        "  最后一个子目标另外要求它自己的分数曾经超过阈值，防止失败回合「往后走」也被当成完成。",
        "• 进度 p_t =（已到达的子目标数 + 当前段内的相位）/ M；2 秒内最高进度不升判为卡住。"], C_EVAL, fs=10.5)
    ax.text(112, 36, "4. 评测和验收标准（G1）", fontsize=14, weight="bold", va="top")
    box(ax, 112, 18, 86, 15.5, "三个指标，见过 / 没见过的任务分开算", [
        "• 子目标边界 F1：判出的边界和标签边界 ±10 步内一对一配上。G1：见过 ≥ 0.8，没见过 ≥ 0.7",
        "• 成败 AUC：用最终进度区分 HDF5 成功示范和同任务的 gxllll 失败回合。G1：见过 ≥ 0.85，没见过 ≥ 0.8",
        "• 分叉排序：同一分叉点里，成功续写得分高于失败续写的比例。G1：见过 ≥ 0.8",
        "• 每个指标都给按 episode（或分叉点）重采样的 bootstrap 95% 区间"], C_EVAL, fs=10)
    fig.savefig(path, dpi=110)
    plt.close(fig)
