"""Drawn figures: roadmap, task split, context layouts of the four models, attention masks."""

from __future__ import annotations

import numpy as np

from common import COL, DATA, NOVEL, SUB, add_img, arrow, canvas, cf_status, frame, mp, note, pct, probe, rbox
from common import retrieval_example, save, tint, totals


def fig01_roadmap():
    st = cf_status()
    W, H = 15.6, 7.7
    fig, ax = canvas(W, H)
    bw, bh = 4.8, 3.5
    xs, ys = [0.15, 5.4, 10.65], [4.0, 0.15]
    pos = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[2], ys[0]), (xs[2], ys[1]), (xs[1], ys[1]), (xs[0], ys[1])]
    v1_change = max(abs(probe(f"pi05_ricl_mix_{c}")[1] - probe("pi05_ricl_mix_knn")[1]) for c in ("random", "other_task"))
    g1000 = probe("pi05_ricl_mix_ac_1000_random")[1] - probe("pi05_ricl_mix_ac_1000_knn")[1]
    g10k = probe("pi05_ricl_mix_ac_random")[1] - probe("pi05_ricl_mix_ac_knn")[1]
    k_nov, m_nov = totals("pi05_ricl_mix_ac_pd_run1_task", NOVEL)
    note("v1_probe_max_change", round(v1_change, 4))
    steps = [
        ("① 复现 RICL（π0-FAST）", "检索 4 个最相似的示范帧，\n连同它们的动作放进上下文",
         f"{pct('ricl_run1_task'):.1f}%", f"不检索的 π0-FAST 基线：{pct('pi0_fast_libero'):.1f}%",
         f"按论文的口径是 {pct('ricl_run1_shared', SUB):.1f}%，和论文一致；\n但比基线差，随机检索也差不多",
         "→ 换成 π0.5，priming 混入它原来的任务", COL["ricl"]),
        ("② v1：π0.5-RICL", "同样的上下文搬到 π0.5，\n动作由 action expert 生成",
         f"{pct('pi05_ricl_mix_run1_task'):.1f}%", f"π0.5 基线：{pct('pi05_libero'):.1f}%",
         f"没有遗忘，也没有提升；\n随机检索反而是 {pct('pi05_ricl_mix_run1_task_random'):.1f}%",
         "→ 模型到底看不看上下文？", COL["v1"]),
        ("③ 诊断：上下文用上了吗", "离线探针：把上下文换成随机帧或别的任务\n对照：不用模型，直接照抄示范的动作",
         f"{pct('knn_copy_task'):.1f}%", "kNN 动作复制（不用模型）",
         f"模型的误差几乎不变（最多差 {v1_change:.4f}）；\n示范本身就够完成大部分新任务",
         "→ 把检索到的动作直接交给 action expert", COL["copy"]),
        ("④ v2：动作上下文", "检索动作块编码成 40 个干净的\n动作 token，放在带噪动作前面",
         f"{pct('pi05_ricl_mix_ac_run1_task'):.1f}%", f"随机检索：{pct('pi05_ricl_mix_ac_run1_task_random'):.1f}%",
         f"上下文的作用随训练消失：误差差\n{g1000:.3f}（1000 步）→ {g10k:.3f}（10k 步）",
         "→ 只看指令就够了：训练时去掉指令", COL["v2"]),
        ("⑤ v3：v2 + 指令 dropout", "训练时一半样本去掉所有块的指令，\n逼模型从示范里读出任务",
         f"{pct('pi05_ricl_mix_ac_pd_run1_task'):.1f}%",
         f"只给示范、不给指令：{pct('pi05_ricl_mix_ac_pd_run1_task_noprompt'):.1f}%",
         f"能从示范认出要做哪个任务，\n但学不会新动作（新任务 {k_nov}/{m_nov} 次）",
         "→ 换结构：按论文复现 ContextFlow", COL["v3"]),
        ("⑥ ContextFlow-π0.5（进行中）", "整条示范压缩成 128 个 token，\n由单独的上下文专家编码",
         "B0 训练中", f"第 {st['step']:,} / {st['total']:,} 步（{st['now']:%m-%d %H:%M} UTC）",
         "对照：空示范、错配示范、只给示范、\n用这条示范微调 100 步",
         "→ PROGRESS.md 估计 11-27 出主结果", COL["cf"]),
    ]
    for (title, body, res, sub, find, nxt, c), (x, y) in zip(steps, pos, strict=True):
        rbox(ax, x, y, bw, bh, tint(c, 0.10), c, lw=2.2, r=0.18)
        ax.text(x + 0.22, y + bh - 0.2, title, fontsize=13, va="top", color="#1b2631", weight="bold")
        ax.text(x + 0.22, y + bh - 0.7, body, fontsize=9.8, va="top", linespacing=1.5, color="#333333")
        ax.text(x + 0.22, y + 1.8, res, fontsize=24, va="center", color=c, weight="bold")
        ax.text(x + 0.22, y + 1.36, sub, fontsize=9.5, va="center", color="#444444")
        ax.text(x + 0.22, y + 0.86, find, fontsize=9.5, va="center", linespacing=1.45)
        ax.text(x + 0.22, y + 0.16, nxt, fontsize=9.5, va="bottom", color=c)
    mid0, mid1 = ys[0] + bh / 2, ys[1] + bh / 2
    arrow(ax, (xs[0] + bw + 0.03, mid0), (xs[1] - 0.03, mid0))
    arrow(ax, (xs[1] + bw + 0.03, mid0), (xs[2] - 0.03, mid0))
    arrow(ax, (xs[2] + bw / 2, ys[0] - 0.02), (xs[2] + bw / 2, ys[1] + bh + 0.02))
    arrow(ax, (xs[2] - 0.03, mid1), (xs[1] + bw + 0.03, mid1))
    arrow(ax, (xs[1] - 0.03, mid1), (xs[0] + bw + 0.03, mid1))
    save(fig, "fig01_roadmap")


def fig03_task_split():
    from libero_icl.episodes import list_episodes

    frames = lambda ids: sum(e.length for e in list_episodes(DATA, ids, max_eps=20))  # noqa: E731
    n_prime, n_mix = frames(list(range(20))), frames(list(range(100, 140)))
    note("frames/prime", n_prime)
    note("frames/mix_total", n_prime + n_mix)
    W, H = 13.8, 3.45
    fig, ax = canvas(W, H)
    x0, pitch, sq = 2.3, 0.12, 0.104
    cc = dict(prime="#f0a04b", eval="#5dade2", bad="#bdbdbd", unused="#eeeeee", mix="#f8d49b")

    def role(t):
        return "prime" if t < 20 else "bad" if t == 51 else "eval" if t < 70 else "unused"

    def bracket(t0, t1, y, text, c):
        xa, xb = x0 + t0 * pitch, x0 + t1 * pitch + sq
        ax.plot([xa, xa, xb, xb], [y, y + 0.07, y + 0.07, y], color=c, lw=1.4)
        ax.text((xa + xb) / 2, y + 0.13, text, ha="center", va="bottom", fontsize=8.8, linespacing=1.35)

    y1 = 2.42
    ax.text(0.15, y1 + sq / 2, "LIBERO-90\n任务 0–89", va="center", fontsize=10, linespacing=1.3)
    for t in range(90):
        ax.add_patch(mp.Rectangle((x0 + t * pitch, y1), sq, sq, fc=cc[role(t)], ec="white", lw=0.3))
        if t % 10 == 0 or t == 89:
            ax.text(x0 + t * pitch + sq / 2, y1 - 0.06, str(t), ha="center", va="top", fontsize=7, color="#555555")
    ax.text(x0 + 51 * pitch + sq / 2, y1 + sq / 2, "×", ha="center", va="center", fontsize=8, color="#c0392b")
    bracket(0, 19, y1 + sq + 0.06, f"priming：20 个任务 × 20 条示范\n（{n_prime:,} 帧，RICL 和 π0.5 都用）", cc["prime"])
    bracket(20, 69, y1 + sq + 0.06, "评测：49 个训练没见过的任务，每个 10 次\n（任务 51 的 50 条示范重放全部失败，去掉）", cc["eval"])
    bracket(70, 89, y1 + sq + 0.06, "没有用到", "#bbbbbb")
    y2 = 1.62
    ax.text(0.15, y2 + sq / 2, "LIBERO 四个套件\n编号 100–139", va="center", fontsize=10, linespacing=1.3)
    for t in range(40):
        ax.add_patch(mp.Rectangle((x0 + t * pitch, y2), sq, sq, fc=cc["mix"], ec="white", lw=0.3, hatch="////"))
    ax.text(x0 + 40 * pitch + 0.2, y2 + sq / 2,
            "spatial / object / goal / 10 共 40 个任务，各 20 条示范，只加在 π0.5 的 priming 里\n"
            f"（pi05_libero 本来就在这些任务上训练过；混入后 priming 共 60 个任务、{n_prime + n_mix:,} 帧）",
            va="center", fontsize=8.8, linespacing=1.4)
    ax.text(0.15, 1.12, "评测协议", fontsize=10, weight="bold", va="top")
    ax.text(x0, 1.12, "每个任务用 benchmark 的初始状态 0–9 各跑 1 次，共 490 次；seed 7，先等 10 步，每 5 步重新推理一次，最长 400 步。",
            fontsize=9, va="top")
    ax.text(0.15, 0.68, "检索库", fontsize=10, weight="bold", va="top")
    ax.text(x0, 0.68, "任务库 = 当前任务的 20 条示范（RICL 原设定）；共享库 = 49 个评测任务的全部示范（arXiv:2610.05492 的设定）；\n"
            "随机检索 = 从任务库里均匀随机取 4 帧。", fontsize=9, va="top", linespacing=1.4)
    save(fig, "fig03_task_split")


SEGC = dict(img="#aed6f1", img0="#e8f4fb", txt="#f9e79f", fast="#f5b7b1", gen="#fdf2f1", ctx="#d7bde2", noisy="#a9dfbf")


def _seg(ax, x, y, w, h, kind, text, hatch=None, ls="-", fs=7.3):
    ax.add_patch(mp.Rectangle((x, y), w, h, fc=SEGC[kind], ec="#555555", lw=0.8, hatch=hatch, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.15)


def _context_row(ax, y, kind):
    h, x = 0.62, 2.75
    ricl = kind == "ricl"
    wi, wt, wf = (0.33, 0.5, 0.44) if ricl else (0.36, 0.52, 0.44)
    hatch = "////" if kind == "v3" else None
    for b in range(5):
        cur, x_start = b == 4, x
        for t, k in [("俯视", "img"), ("腕部", "img")] + ([("全零", "img0")] if ricl else []):
            _seg(ax, x, y, wi, h, k, t)
            x += wi
        _seg(ax, x, y, wt, h, "txt", "Task\nState", hatch=hatch)
        x += wt
        if not cur:
            _seg(ax, x, y, wf, h, "fast", "动作\nFAST")
            x += wf
        elif ricl:
            _seg(ax, x, y, wf, h, "gen", "生成\nFAST", ls="--")
            x += wf
        ax.text((x_start + x) / 2, y + h + 0.07, "当前" if cur else f"检索 {b + 1}", ha="center", va="bottom", fontsize=8.5)
        x += 0.1
    if ricl:
        ax.text(x + 0.12, y + h / 2, "自回归解码 FAST token\n→ 10 步动作", fontsize=8.6, va="center")
        return
    x += 0.12
    ax.plot([x, x], [y - 0.1, y + h + 0.3], color="#888888", lw=1, ls=":")
    x += 0.18
    xs = x
    if kind in ("v2", "v3"):
        _seg(ax, x, y, 1.38, h, "ctx", "检索动作（干净）\n4 × 10 个 token")
        x += 1.38
    _seg(ax, x, y, 1.0, h, "noisy", "带噪动作\n10 个 token")
    x += 1.0
    ax.text((xs + x) / 2, y + h + 0.07, "action expert", ha="center", va="bottom", fontsize=8.5)
    ax.text(x + 0.12, y + h / 2, "flow matching\n去噪 10 步\n→ 10 步动作", fontsize=8.6, va="center")


def fig05_architectures():
    ex = retrieval_example()
    W, H = 15.6, 12.5
    fig, ax = canvas(W, H)
    top = H - 0.3
    ax.text(0.2, top, "(a) 检索：用当前画面的 DINOv2 特征，在示范库里找 L2 距离最近的 4 帧", fontsize=11.5, va="top", weight="bold")
    s = 1.75
    yimg = top - 0.55 - s
    add_img(fig, 0.35, yimg, s, s, frame(ex["task"], ex["ep"], ex["step"]), fs=8,
            title=f"查询帧（任务 {ex['task']} 示范 ep{ex['ep']} 第 {ex['step']} 步）", border="#333333")
    arrow(ax, (0.35 + s + 0.1, yimg + s / 2), (0.35 + s + 0.95, yimg + s / 2))
    ax.text(0.35 + s + 0.52, yimg + s / 2 + 0.12, "kNN", ha="center", fontsize=8.5)
    for i, (t, e, st, _) in enumerate(ex["knn"]):
        add_img(fig, 3.2 + i * (s + 0.2), yimg, s, s, frame(t, e, st), title=f"检索 {i + 1}：示范 ep{e} 第 {st} 步", fs=8)
    ax.text(3.2 + 4 * (s + 0.2) + 0.1, yimg + s / 2,
            "每个检索帧带上：\n• 俯视图和腕部图\n• 指令和机器人状态\n• 它之后的动作块\n\n检索库 = 本任务的 20 条示范",
            fontsize=9.3, va="center", linespacing=1.45)
    yb = yimg - 0.55
    ax.text(0.2, yb, "(b) 上下文怎么排：4 个检索块 + 当前块（每段的宽度只是示意）", fontsize=11.5, va="top", weight="bold")
    rows = [
        ("RICL（π0-FAST）", "ricl", COL["ricl"], f"成功率 {pct('ricl_run1_task'):.1f}%",
         "块与块之间因果（后面的块看得到前面的块）；检索块的动作 token 不算 loss；输出分布和第 1 个检索动作按 w = exp(−10·d/d_max) 插值"),
        ("v1：π0.5-RICL", "v1", COL["v1"], f"成功率 {pct('pi05_ricl_mix_run1_task'):.1f}%",
         "参数和 π0.5 完全一样，直接加载 pi05_libero；检索到的动作只以 FAST 文本 token 出现在前缀里，action expert 要自己“读懂”"),
        ("v2：+ 动作上下文", "v2", COL["v2"], f"成功率 {pct('pi05_ricl_mix_ac_run1_task'):.1f}%",
         "检索动作块（归一化后的连续值）用 action expert 自己的 action_in_proj 编码，放在带噪动作前面；不加新参数"),
        ("v3：+ 指令 dropout", "v3", COL["v3"],
         f"带指令 {pct('pi05_ricl_mix_ac_pd_run1_task'):.1f}%\n只给示范 {pct('pi05_ricl_mix_ac_pd_run1_task_noprompt'):.1f}%",
         "结构和 v2 相同；训练时 50% 的样本把所有块的指令清空（Task: , State: ...，斜线）；评测分带指令和只给示范两种"),
    ]
    for r, (name, kind, c, res, cap) in enumerate(rows):
        y = yb - 1.45 - r * 1.98
        ax.text(0.2, y + 0.62 + 0.12, name, fontsize=11.5, color=c, weight="bold", va="bottom")
        ax.text(0.2, y + 0.55, res, fontsize=9.5, color="#333333", va="top", linespacing=1.4)
        _context_row(ax, y, kind)
        ax.text(2.75, y - 0.2, cap, fontsize=8.6, color="#555555", va="top")
    items = [("img", "图像 token（每张 256 个）"), ("img0", "全零图（π0-FAST 的第 3 路相机）"), ("txt", "文本 Task + State（最多 64 个）"),
             ("fast", "检索动作的 FAST token"), ("ctx", "检索动作（连续值，干净）"), ("noisy", "当前动作（带噪，flow matching）")]
    for i, (k, t) in enumerate(items):
        x = 0.3 + (i % 3) * 4.6
        y = 0.62 - (i // 3) * 0.36
        ax.add_patch(mp.Rectangle((x, y), 0.32, 0.22, fc=SEGC[k], ec="#555555", lw=0.8))
        ax.text(x + 0.42, y + 0.11, t, va="center", fontsize=9)
    save(fig, "fig05_architectures")


def _mask(action_context: bool):
    kinds, segs, ar = [], [], []

    def add(kind, n, first_ar, name):
        for i in range(n):
            kinds.append(kind)
            segs.append(name)
            ar.append(first_ar if i == 0 else kind == "fast")

    for b in range(5):
        name = "当前" if b == 4 else f"检索{b + 1}"
        add("img", 4, b > 0, name)
        add("txt", 2, False, name)
        if b < 4:
            add("fast", 2, True, name)
    if action_context:
        add("ctx", 8, True, "检索动作")
    add("noisy", 3, True, "带噪动作")
    cs = np.cumsum(ar)
    return kinds, segs, cs[None, :] <= cs[:, None]  # row (query) sees column (key)


def fig06_attention():
    from common import plt

    kc = dict(img="#5dade2", txt="#f4d03f", fast="#e74c3c", ctx="#8e44ad", noisy="#27ae60")
    import matplotlib.colors as mc

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.6))
    titles = ["v1：检索动作只在前缀里（FAST 文本 token）", "v2 / v3：检索动作也作为干净的动作 token 进入 action expert"]
    for ax, ac, title in zip(axes, (False, True), titles, strict=True):
        kinds, segs, attn = _mask(ac)
        n = len(kinds)
        rgb = np.ones((n, n, 3))
        for j, k in enumerate(kinds):
            rgb[attn[:, j], j] = mc.to_rgb(kc[k])
        ax.imshow(rgb, interpolation="nearest")
        bounds = [i for i in range(1, n) if segs[i] != segs[i - 1]]
        for bnd in bounds:
            ax.axhline(bnd - 0.5, color="#888888", lw=0.6)
            ax.axvline(bnd - 0.5, color="#888888", lw=0.6)
        starts = [0] + bounds
        ends = bounds + [n]
        centers = [(a + b - 1) / 2 for a, b in zip(starts, ends, strict=True)]
        names = [segs[a] for a in starts]
        ax.set_xticks(centers, names, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticks(centers, names, fontsize=8.5)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("被看的 token（key）")
        ax.set_ylabel("正在算的 token（query）")
        for s in ax.spines.values():
            s.set_visible(True)
    handles = [mp.Patch(color=kc[k], label=l) for k, l in
               [("img", "图像"), ("txt", "文本（Task + State）"), ("fast", "检索动作 FAST token"), ("ctx", "检索动作（干净）"),
                ("noisy", "当前动作（带噪）")]]
    fig.legend(handles=handles, ncol=5, fontsize=9, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("注意力 mask：有颜色 = 这一行的 token 能看到这一列的 token（颜色是被看的 token 的类型）\n"
                 "每段只画了几个 token；实际每张图 256 个、文本最多 64 个、检索动作 4×10 个、带噪动作 10 个", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, "fig06_attention")
