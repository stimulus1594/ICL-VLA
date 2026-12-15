"""Figure 1: CF-A and CF-A2 side by side (blocks, token layout, attention, what is frozen / trained / changed)."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from collect import HELD, params_of, totals

C_IN, C_PRE, C_RAND, C_FROZ, C_OUT = "#e8f0fb", "#d5ecd7", "#fff0c2", "#dfe2e6", "#efe3f6"
C_CHG, C_ALLOW = "#d62728", "#4a78b5"
TAG = {1: "①", 2: "②", 3: "③"}


def M(x: int) -> str:
    return f"{x / 1e6:.1f}M"


def box(ax, x, y, w, h, title, lines=(), fc=C_IN, change=None, dashed=False, fs=10.5, tfs=11.5):
    ec, lw = (C_CHG, 2.8) if change else ("#555555", 1.1)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=lw,
                                ls="--" if dashed else "-", zorder=2))
    ax.text(x + 0.9, y + h - 0.9, title, ha="left", va="top", fontsize=tfs, weight="bold", zorder=3)
    if lines:
        ax.text(x + 0.9, y + h - 3.6, "\n".join(lines), ha="left", va="top", fontsize=fs, linespacing=1.35, zorder=3)
    if change:
        ax.text(x + w - 0.6, y + h - 0.5, TAG[change], ha="right", va="top", fontsize=17, color=C_CHG, weight="bold", zorder=4)


def arrow(ax, x0, y0, x1, y1, label=None, color="#444444", lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))
    if label:
        ax.text((x0 + x1) / 2 + 0.6, (y0 + y1) / 2, label, fontsize=9, color=color, ha="left", va="center", zorder=3)


def strip(ax, x, y, w, h, parts):
    """parts: [(label, relative width, colour)]"""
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
    a2 = m == "cf_a2"
    g = n["code"]["gemma"]
    ctx = g["gemma_2b_mlp4096" if a2 else "gemma_2b"]
    ae = g["gemma_300m_lora"]
    sig, sig_fr = params_of(n, m, "siglip")
    layers, _ = params_of(n, m, "ctx_layers")
    emb, _ = params_of(n, m, "ctx_embedder")
    comp, _ = params_of(n, m, "compressors")
    base, _ = params_of(n, m, "ae_base")
    lora, _ = params_of(n, m, "ae_lora")
    proj, _ = params_of(n, m, "proj")
    sp, _ = params_of(n, m, "state_proj")
    tr, fr = totals(n, m)
    t = n["train"][m]
    tc = n["code"]["train"][m]
    h = n["closed_loop"]["held"][m]
    ps = n["probes"]["cfa2_md"]["cf_a2"]["state"] if a2 else n["probes"]["state"]["CF-A"]
    b0s = n["probes"]["state"]["B0"]

    ax.text(x0 + 48, 123.5, "CF-A2（配置 cf_a2，也就是别的报告里的 CF*）" if a2 else "CF-A（配置 cf_a，第一版）",
            ha="center", va="center", fontsize=17, weight="bold")
    diff = "，".join(f"{k}={v[1]}" for k, v in n["code"]["model_diff"].items())
    ax.text(x0 + 48, 119.6, ("在 CF-A 上改了：" + diff) if a2 else "ContextFlowConfig(use_demo=True, ctx_init='random')，其余用默认值",
            ha="center", va="center", fontsize=10.5, color="#333333")

    # row A: inputs
    box(ax, x0, 104, 30, 12, "示范（一整条轨迹）", ["训练：同任务的另一条示范", "评测：A8 示范", "8 帧 × 2 个相机", "128 步状态 · 128 步动作"])
    box(ax, x0 + 32, 104, 32, 12, "当前观测", ["俯视图 + 腕部图（224×224）", "指令", "机器人状态（8 维，分位数归一化）"])
    box(ax, x0 + 67, 104, 29, 12, "带噪动作块 x_t", ["50 步 × 7 维（补零到 32 维）", "流匹配时间 t ~ Beta(1.5, 1)"])

    # row B
    box(ax, x0, 90, 49, 11.5, f"SigLIP So400m/14 · {M(sig)} · 来自 pi05_base",
        ["示范帧和当前图像都过它（示范帧这一路加 stop_gradient）",
         "CF-A2：当前图像这一路一起训练" if a2 else "CF-A：整个冻结，不训练"],
        fc=C_FROZ if sig_fr else C_PRE, change=2)
    box(ax, x0 + 51, 90, 14, 11.5, "分词器", ["只有指令（π0 格式）" if a2 else "指令 + 状态", "最长 128 个 token"],
        fc=C_IN, change=1, fs=9.5)
    if a2:
        box(ax, x0 + 67, 90, 14, 11.5, "state_proj", ["8 维连续状态", "→ 1 个 token", f"{sp / 1e3:.1f}K，随机初始化"],
            fc=C_RAND, change=1, fs=9.5)
    else:
        box(ax, x0 + 67, 90, 14, 11.5, "没有状态 token", ["状态只出现在", "提示词里"], fc="white", change=1, dashed=True, fs=9.5)
    box(ax, x0 + 82, 90, 14, 11.5, "动作和时间投影", ["action_in_proj", "time_mlp → adaRMS", f"{M(proj)}，来自 pi05_base"],
        fc=C_PRE, fs=9.5)
    arrow(ax, x0 + 12, 104, x0 + 12, 101.5, "示范帧")
    arrow(ax, x0 + 40, 104, x0 + 40, 101.5, "当前图像")
    arrow(ax, x0 + 57, 104, x0 + 57, 101.5, "指令" if a2 else "指令、状态", color=C_CHG)
    arrow(ax, x0 + 89, 104, x0 + 89, 101.5)
    if a2:
        arrow(ax, x0 + 63, 104, x0 + 71, 101.6, color=C_CHG)
        ax.text(x0 + 66.2, 103.2, "状态", fontsize=9, color=C_CHG, ha="left", va="center", zorder=3)

    # row C
    box(ax, x0, 72, 30, 15, f"Perceiver 压缩器 · {M(comp)}",
        ["随机初始化，训练", "图像：4 层，每个相机 32 个 query", "状态、动作序列直接进来：", "各 2 层，各 32 个 query", "→ 128 个示范 token"],
        fc=C_RAND, fs=9.8)
    if a2:
        prompt = ["当前图像：俯视 256 + 腕部 256 个 token", "文字：pick up the milk and place it", "      in the basket\\n",
                  "（π0 格式，提示词里没有状态）"]
    else:
        prompt = ["当前图像：俯视 256 + 腕部 256 个 token", "文字：Task: pick up the milk and place it",
                  "      in the basket, State: s1 … s8;\\nAction: ", "（π0.5 格式：状态离散成 0–255 的整数写进文字）"]
    box(ax, x0 + 32, 72, 33, 15, "当前 token", prompt, fc=C_IN, change=1, fs=9.6)
    box(ax, x0 + 67, 72, 29, 15, "动作专家的输入 token",
        ["1 个状态 token + 50 个动作 token" if a2 else "50 个动作 token", "时间 t 不进 token，", "用 adaRMS 调制每一层"],
        fc=C_IN, change=1, fs=9.8)
    strip(ax, x0 + 68, 73.2, 27, 3.2, ([("状态", 1.2, "#f4b6b6")] if a2 else []) + [("动作 × 50", 6, "#cfe0f5")])
    arrow(ax, x0 + 15, 90, x0 + 15, 87.5)
    arrow(ax, x0 + 40, 90, x0 + 40, 87.5)
    arrow(ax, x0 + 58, 90, x0 + 58, 87.5)
    arrow(ax, x0 + 74, 90, x0 + 74, 87.5)
    arrow(ax, x0 + 89, 90, x0 + 89, 87.5)

    # row D: the two experts
    box(ax, x0, 44, 62, 25,
        f"上下文专家：Gemma 形状，宽 {ctx['width']}，{ctx['depth']} 层，{ctx['heads']} 个 Q 头 / {ctx['kv_heads']} 个 KV 头",
        [f"MLP {ctx['mlp']}：层 {M(layers)}（随机初始化）+ 词嵌入 {M(emb)}（来自 pi05_base），全部训练",
         "看的是前缀：[示范 128][俯视 256][腕部 256][文字 ≤128]",
         "示范块只看自己；当前块看示范块和自己（推理时示范的 KV 每个 episode 只算一次）"],
        fc=C_RAND, change=3, fs=10)
    strip(ax, x0 + 2, 46.5, 58, 4, [("示范 128", 128, "#f7d79a"), ("俯视 256", 256, "#cde7cf"), ("腕部 256", 256, "#cde7cf"),
                                     ("文字 ≤128", 128, "#e6d3f0")])
    box(ax, x0 + 68, 44, 28, 25, "动作专家 gemma_300m",
        [f"宽 {ae['width']}，{ae['depth']} 层，MLP {ae['mlp']}", f"底座 {M(base)}：来自 pi05_base，冻结",
         f"LoRA rank {ae['lora_rank'].get('attn')}（注意力和 MLP）：", f"{M(lora)}，训练", "每层和上下文专家拼在一起", "做一次注意力"],
        fc=C_FROZ, fs=10)
    ax.add_patch(FancyArrowPatch((x0 + 62.5, 57), (x0 + 67.5, 57), arrowstyle="<|-|>", mutation_scale=13, color="#444444", lw=1.4))
    ax.text(x0 + 65, 59, "共享\n注意力", ha="center", va="bottom", fontsize=9)
    arrow(ax, x0 + 15, 72, x0 + 15, 69.5)
    arrow(ax, x0 + 48, 72, x0 + 48, 69.5)
    arrow(ax, x0 + 82, 72, x0 + 82, 69.5)

    # row E: attention mask and output
    if a2:
        labels = ["示范", "当前", "状态", "动作"]
        allowed = [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]
    else:
        labels = ["示范", "当前", "动作"]
        allowed = [[1, 0, 0], [1, 1, 0], [1, 1, 1]]
    ax.text(x0 + 1, 41.5, "注意力：行是发起的 token，列是被看的 token，蓝 = 能看到", fontsize=9.5, weight="bold", va="top")
    mask(ax, x0 + 9, 20.5, 16, 14, labels, allowed)
    box(ax, x0 + 40, 24, 56, 15, "输出",
        ["action_out_proj → 速度场 v（50 × 32，loss 只算前 7 维）",
         "推理：从噪声出发走 10 步 Euler → 50 × 7 动作块，执行前 5 个",
         f"训练数据（{tc['n_tasks']} 个训练任务）、{tc['steps'] // 1000}k 步、batch {tc['batch']}、学习率、seed：两版相同"],
        fc=C_OUT, fs=10)
    arrow(ax, x0 + 82, 44, x0 + 82, 39.5)

    # row F: numbers
    held = "，".join(f"{k} {h[k]['k']}" for k in HELD)
    trn = n["closed_loop"]["train"][m]
    trs = "，".join(f"{k} {v['k']}" if v else f"{k} 没测" for k, v in trn.items())
    dp = n["probes"]["cfa2_md"]["cf_a2"] if a2 else None
    img = (f"{dp['images'][0]:.4f}–{dp['images'][1]:.4f}" if a2 else f"{n['probes']['demo']['CF-A']['S1']['images']:.4f}")
    sa = dp["state_actions_S1"] if a2 else n["probes"]["demo"]["CF-A"]["S1"]["state_actions"]
    box(ax, x0, 1, 96, 16.5, "关键数字", [
        f"参数：可训练 {M(tr)}，冻结 {M(fr)}",
        f"训练：{tc['steps']} 步，batch {tc['batch']}，4 张 H20（{t['host'].split('-')[2]}），中位 {t['median_s_per_step']:.1f} s/步，"
        f"{t['wall_h']:.1f} 小时；"
        f"loss {t['loss'][0]:.3f} → {t['loss'][-1]:.3f}（第 {t['steps'][-1]} 步）",
        f"留出任务（A8 示范，每个 50 次）：{held}，合计 {h['total']}/200",
        f"状态探针（状态换成 40 步以后的，前 5 个动作平均变化）：S1 {ps['S1']:.3f}，O2 {ps['O2']:.3f}，TO1 {ps['TO1']:.3f}"
        f"（B0：{b0s['S1']:.3f}，{b0s['O2']:.3f}，{b0s['TO1']:.3f}）",
        f"示范探针（S1）：示范图像换成别的任务的 {img}，示范状态和动作换成别的任务的 {sa:.3f}",
        f"训练任务：{trs}（{'颜色修正' if a2 else '原始渲染'}）",
    ], fc="white", fs=10.6)


def legend(ax):
    items = [(C_PRE, "来自 pi05_base，训练"), (C_RAND, "随机初始化，训练"), (C_FROZ, "冻结"), (C_IN, "输入 / token")]
    x = 30
    for c, lab in items:
        ax.add_patch(Rectangle((x, 127.2), 3, 2, fc=c, ec="#555555", lw=1))
        ax.text(x + 3.8, 128.2, lab, va="center", fontsize=11)
        x += 27
    ax.add_patch(Rectangle((x, 127.2), 3, 2, fc="white", ec=C_CHG, lw=2.8))
    ax.text(x + 3.8, 128.2, "①②③ 两版不一样的地方（同一位置的框在两边都标出来）", va="center", fontsize=11, color=C_CHG)


def fig_architecture(n: dict, path) -> None:
    fig = plt.figure(figsize=(24, 16))
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 131)
    ax.axis("off")
    legend(ax)
    panel(ax, n, "cf_a", 2)
    panel(ax, n, "cf_a2", 103)
    ax.plot([100.5, 100.5], [1, 125], color="#999999", lw=1.2, ls=":")
    fig.savefig(path, dpi=120)
    plt.close(fig)
