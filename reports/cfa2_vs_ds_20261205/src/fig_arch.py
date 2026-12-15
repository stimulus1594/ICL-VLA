"""Figure 1: CF* (cf_a2) and CF*+DS (cf_a2_demo_siglip) side by side. The only difference is the demo image encoder."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from collect import HELD, params_of, totals

C_IN, C_PRE, C_RAND, C_FROZ, C_OUT = "#e8f0fb", "#d5ecd7", "#fff0c2", "#dfe2e6", "#efe3f6"
C_CHG, C_ALLOW = "#d62728", "#4a78b5"
GPUS = {"cf_a2": 4, "cf_a2_demo_siglip": 8}  # contextflow_pi05/PROGRESS.md, 11-29 15:50


def M(x: int) -> str:
    return f"{x / 1e6:.1f}M"


def box(ax, x, y, w, h, title, lines=(), fc=C_IN, change=False, dashed=False, fs=10.5, tfs=11.5):
    ec, lw = (C_CHG, 2.8) if change else ("#555555", 1.1)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=lw,
                                ls="--" if dashed else "-", zorder=2))
    ax.text(x + 0.9, y + h - 0.9, title, ha="left", va="top", fontsize=tfs, weight="bold", zorder=3)
    if lines:
        ax.text(x + 0.9, y + h - 3.6, "\n".join(lines), ha="left", va="top", fontsize=fs, linespacing=1.35, zorder=3)
    if change:
        ax.text(x + w - 0.6, y + h - 0.5, "①", ha="right", va="top", fontsize=17, color=C_CHG, weight="bold", zorder=4)


def arrow(ax, x0, y0, x1, y1, label=None, color="#444444", lw=1.4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, zorder=1))
    if label:
        ax.text((x0 + x1) / 2 + 0.6, (y0 + y1) / 2, label, fontsize=9, color=color, ha="left", va="center", zorder=3)


def strip(ax, x, y, w, h, parts):
    tot = sum(p[1] for p in parts)
    cx = x
    for lab, rw, c in parts:
        ww = w * rw / tot
        ax.add_patch(Rectangle((cx, y), ww, h, fc=c, ec="#333333", lw=0.8, zorder=3))
        ax.text(cx + ww / 2, y + h / 2, lab, ha="center", va="center", fontsize=9, zorder=4)
        cx += ww


def mask(ax, x, y, w, h, labels, allowed):
    n = len(labels)
    cw, ch = w / n, h / n
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((x + j * cw, y + h - (i + 1) * ch), cw, ch, fc=C_ALLOW if allowed[i][j] else "white",
                                   ec="#666666", lw=0.8, zorder=3))
        ax.text(x - 0.6, y + h - (i + 0.5) * ch, labels[i], ha="right", va="center", fontsize=9, zorder=3)
        ax.text(x + (i + 0.5) * cw, y + h + 0.5, labels[i], ha="center", va="bottom", fontsize=9, zorder=3)


def panel(ax, n, m, x0):
    ds = m == "cf_a2_demo_siglip"
    g, ae = n["code"]["gemma"]["gemma_2b_mlp4096"], n["code"]["gemma"]["gemma_300m_lora"]
    sig, _ = params_of(n, m, "siglip")
    dsig, _ = params_of(n, m, "demo_siglip")
    layers, emb = params_of(n, m, "ctx_layers")[0], params_of(n, m, "ctx_embedder")[0]
    comp, base, lora, proj = (params_of(n, m, k)[0] for k in ("compressors", "ae_base", "ae_lora", "proj"))
    tr, fr = totals(n, m)
    t, tc = n["train"][m], n["code"]["train"][m]
    cl = n["closed_loop"]
    own = cl["own_renderer"]
    side = "ds" if ds else "cf_a2"

    ax.text(x0 + 48, 123.5, "CF*+DS（配置 cf_a2_demo_siglip）" if ds else "CF*（配置 cf_a2，即 CF-A2）",
            ha="center", va="center", fontsize=17, weight="bold")
    diff = "，".join(f"{k}={v[1]}" for k, v in n["code"]["model_diff"].items())
    ax.text(x0 + 48, 119.6, (f"在 CF* 上只改了：{diff}") if ds else
            "ContextFlowConfig(use_demo=True, ctx_init='random', paligemma_variant='gemma_2b_mlp4096', "
            "continuous_state=True, freeze_siglip=False)", ha="center", va="center", fontsize=10, color="#333333")

    # row A: inputs (same)
    box(ax, x0, 104, 30, 12, "示范（一整条轨迹）", ["训练：同任务的另一条示范", "评测：A8 示范", "8 帧 × 2 个相机", "128 步状态 · 128 步动作"])
    box(ax, x0 + 32, 104, 32, 12, "当前观测", ["俯视图 + 腕部图（224×224）", "指令", "机器人状态（8 维，分位数归一化）"])
    box(ax, x0 + 67, 104, 29, 12, "带噪动作块 x_t", ["50 步 × 7 维（补零到 32 维）", "流匹配时间 t ~ Beta(1.5, 1)"])

    # row B: image encoders (the difference), tokenizer, state and action projections (same)
    if ds:
        box(ax, x0, 90, 24, 11.5, f"示范 SigLIP（demo_img）",
            [f"{M(dsig)}，从 pi05_base 的 SigLIP 复制", "单独训练，梯度从示范这一路回传"], fc=C_PRE, change=True, fs=9.6)
        box(ax, x0 + 25, 90, 24, 11.5, "当前图像 SigLIP", [f"{M(sig)}，来自 pi05_base，训练", "只处理当前图像"], fc=C_PRE, fs=9.6)
    else:
        box(ax, x0, 90, 49, 11.5, f"一个共用的 SigLIP So400m/14 · {M(sig)} · 来自 pi05_base，训练",
            ["示范帧和当前图像都过它", "示范帧这一路加 stop_gradient：SigLIP 只从当前图像这一路得到梯度"], fc=C_PRE, change=True)
    box(ax, x0 + 51, 90, 14, 11.5, "分词器", ["只有指令（π0 格式）", "最长 128 个 token"], fs=9.5)
    box(ax, x0 + 67, 90, 14, 11.5, "state_proj", ["8 维连续状态", "→ 1 个 token", "随机初始化"], fc=C_RAND, fs=9.5)
    box(ax, x0 + 82, 90, 14, 11.5, "动作和时间投影", ["action_in_proj", "time_mlp → adaRMS", f"{M(proj)}，含 state_proj"], fc=C_PRE,
        fs=9.5)
    arrow(ax, x0 + 12, 104, x0 + 12, 101.5, "示范帧（16 张）", color=C_CHG)
    arrow(ax, x0 + 40, 104, x0 + (37 if ds else 40), 101.5, "当前图像")
    arrow(ax, x0 + 57, 104, x0 + 57, 101.5, "指令")
    arrow(ax, x0 + 63, 104, x0 + 71, 101.6)
    ax.text(x0 + 66.2, 103.2, "状态", fontsize=9, ha="left", va="center", zorder=3)
    arrow(ax, x0 + 89, 104, x0 + 89, 101.5)

    # row C
    box(ax, x0, 72, 30, 15, f"Perceiver 压缩器 · {M(comp)}",
        ["随机初始化，训练",
         "图像特征来自示范 SigLIP（有梯度）" if ds else "图像特征来自共用 SigLIP（截断梯度）",
         "图像：4 层，每个相机 32 个 query", "状态、动作：各 2 层、32 个 query", "→ 128 个示范 token"], fc=C_RAND, fs=9.8,
        change=ds)
    box(ax, x0 + 32, 72, 33, 15, "当前 token", ["当前图像：俯视 256 + 腕部 256 个 token", "文字：pick up the milk and place it",
                                              "      in the basket\\n", "（π0 格式，提示词里没有状态）"], fs=9.6)
    box(ax, x0 + 67, 72, 29, 15, "动作专家的输入 token", ["1 个状态 token + 50 个动作 token", "时间 t 用 adaRMS 调制每一层"], fs=9.8)
    strip(ax, x0 + 68, 73.2, 27, 3.2, [("状态", 1.2, "#f4b6b6"), ("动作 × 50", 6, "#cfe0f5")])
    for xa in (15, 40, 58, 74, 89):
        arrow(ax, x0 + xa, 90, x0 + xa, 87.5)

    # row D: the two experts (same)
    box(ax, x0, 44, 62, 25, f"上下文专家：宽 {g['width']}，{g['depth']} 层，{g['heads']} 个 Q 头 / {g['kv_heads']} 个 KV 头，MLP {g['mlp']}",
        [f"层 {M(layers)}（随机初始化）+ 词嵌入 {M(emb)}（来自 pi05_base），全部训练",
         "看的是前缀：[示范 128][俯视 256][腕部 256][文字 ≤128]",
         "示范块只看自己；当前块看示范块和自己（推理时示范的 KV 每个 episode 只算一次）"], fc=C_RAND, fs=10)
    strip(ax, x0 + 2, 46.5, 58, 4, [("示范 128", 128, "#f7d79a"), ("俯视 256", 256, "#cde7cf"), ("腕部 256", 256, "#cde7cf"),
                                     ("文字 ≤128", 128, "#e6d3f0")])
    box(ax, x0 + 68, 44, 28, 25, "动作专家 gemma_300m",
        [f"宽 {ae['width']}，{ae['depth']} 层，MLP {ae['mlp']}", f"底座 {M(base)}：来自 pi05_base，冻结",
         f"LoRA rank {ae['lora_rank'].get('attn')}（注意力和 MLP）：", f"{M(lora)}，训练", "每层和上下文专家拼在一起", "做一次注意力"],
        fc=C_FROZ, fs=10)
    ax.add_patch(FancyArrowPatch((x0 + 62.5, 57), (x0 + 67.5, 57), arrowstyle="<|-|>", mutation_scale=13, color="#444444", lw=1.4))
    ax.text(x0 + 65, 59, "共享\n注意力", ha="center", va="bottom", fontsize=9)
    for xa in (15, 48, 82):
        arrow(ax, x0 + xa, 72, x0 + xa, 69.5)

    # row E: attention and output (same)
    ax.text(x0 + 1, 41.5, "注意力：行是发起的 token，列是被看的 token，蓝 = 能看到（两版相同）", fontsize=9.5, weight="bold", va="top")
    mask(ax, x0 + 9, 20.5, 16, 14, ["示范", "当前", "状态", "动作"], [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]])
    box(ax, x0 + 40, 24, 56, 15, "输出", ["action_out_proj → 速度场 v（50 × 32，loss 只算前 7 维）",
                                         "推理：从噪声出发走 10 步 Euler → 50 × 7 动作块，执行前 5 个",
                                         f"训练数据（{tc['n_tasks']} 个训练任务）、{tc['steps'] // 1000}k 步、batch {tc['batch']}、学习率、seed：两版相同"],
        fc=C_OUT, fs=10)
    arrow(ax, x0 + 82, 44, x0 + 82, 39.5)

    # row F: numbers
    held = "，".join(f"{k} {own[k][side]}" for k in HELD)
    lay = "，".join(f"{p} {cl['layout'][p]['all'][side]}/{cl['layout'][p]['all']['n']}" for p in ("none", "shift5", "shift10", "swap"))
    fate = cl["fate"][m]["shift10"]
    pr = n["probes"]
    img = (f"{min(v['images'] for v in pr['ds'].values()):.4f}–{max(v['images'] for v in pr['ds'].values()):.4f}" if ds
           else f"{pr['cf_a2']['images'][0]:.4f}–{pr['cf_a2']['images'][1]:.4f}")
    sa = pr["ds"]["S1"]["state_actions"] if ds else pr["cf_a2"]["state_actions_S1"]
    box(ax, x0, 1, 96, 16.5, "关键数字", [
        f"参数：可训练 {M(tr)}，冻结 {M(fr)}",
        f"训练：{tc['steps']} 步，batch {tc['batch']}，{GPUS[m]} 张 H20（{t['host'].split('-')[2]}），中位 {t['median_s_per_step']:.1f} s/步，"
        f"{t['wall_h']:.1f} 小时；loss {t['loss'][0]:.3f} → {t['loss'][-1]:.3f}（第 {t['steps'][-1]} 步）",
        f"留出任务（A8 示范，Spatial 原始渲染）：{held}，合计 {own['all'][side]}/200",
        f"layout_test（全部颜色修正）：{lay}",
        f"挪 10 cm 后，不动时成功的：保住 {fate.get('kept', 0)}/{fate['base']}，变成去老位置失败 {fate.get('old', 0)}/{fate['base']}",
        f"示范探针：图像换成别的任务的 {img}，状态和动作换成别的任务的（S1）{sa:.3f}",
    ], fc="white", fs=10.4)


def legend(ax):
    items = [(C_PRE, "来自 pi05_base，训练"), (C_RAND, "随机初始化，训练"), (C_FROZ, "冻结"), (C_IN, "输入 / token")]
    x = 30
    for c, lab in items:
        ax.add_patch(Rectangle((x, 127.2), 3, 2, fc=c, ec="#555555", lw=1))
        ax.text(x + 3.8, 128.2, lab, va="center", fontsize=11)
        x += 27
    ax.add_patch(Rectangle((x, 127.2), 3, 2, fc="white", ec=C_CHG, lw=2.8))
    ax.text(x + 3.8, 128.2, "① 两版不一样的地方：示范帧用哪个 SigLIP、梯度回不回传", va="center", fontsize=11, color=C_CHG)


def fig_architecture(n: dict, path) -> None:
    fig = plt.figure(figsize=(24, 16))
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 131)
    ax.axis("off")
    legend(ax)
    panel(ax, n, "cf_a2", 2)
    panel(ax, n, "cf_a2_demo_siglip", 103)
    ax.plot([100.5, 100.5], [1, 125], color="#999999", lw=1.2, ls=":")
    fig.savefig(path, dpi=120)
    plt.close(fig)
