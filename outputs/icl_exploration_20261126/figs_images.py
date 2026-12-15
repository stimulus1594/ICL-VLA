"""Figures built from real frames: evaluation scenes, the probe contexts, kNN copying and v3 rollouts."""

from __future__ import annotations

import textwrap

import numpy as np

from common import COL, PROMPT, SCENE, SCENES, TASKS, add_img, arrow, canvas, frame, note, probe, rbox, retrieval_example
from common import run, save, scene_cn, succ, tint, video


def fig04_eval_scenes():
    groups = {s: [t for t in TASKS if SCENE[t] == s] for s in SCENES}
    cap, rows = 8, []
    for s in sorted(SCENES, key=lambda s: -len(groups[s])):  # first-fit decreasing into rows of 8 thumbnails
        for r in rows:
            if sum(len(groups[x]) for x in r) + len(groups[s]) <= cap:
                r.append(s)
                break
        else:
            rows.append([s])
    tw, th, txt_h, gap = 1.32, 1.22, 0.46, 0.22
    W = 0.25 + cap * tw + 2 * gap + 0.25
    row_h = th + txt_h + 0.4
    H = 0.6 + len(rows) * row_h
    fig, ax = canvas(W, H)
    ax.text(0.25, H - 0.15, "49 个评测任务的第一帧（按场景分组）：同一场景里初始画面几乎一样，只看画面分不出要做哪个任务",
            fontsize=10.5, va="top", weight="bold")
    for ri, r in enumerate(rows):
        y = H - 0.6 - (ri + 1) * row_h + 0.12
        x = 0.25
        for s in r:
            ts = groups[s]
            wblk = len(ts) * tw
            rbox(ax, x - 0.07, y - 0.07, wblk + 0.06, th + txt_h + 0.34, tint("#5d6d7e", 0.07), "#aab7b8", lw=0.8, r=0.06)
            count = f"（{len(ts)} 个评测任务）" if len(ts) > 1 else "（1 个）"
            ax.text(x, y + th + txt_h + 0.13, f"{scene_cn(s)}{count}", fontsize=8.5, weight="bold", va="center")
            for i, t in enumerate(ts):
                xi = x + i * tw
                add_img(fig, xi, y, tw - 0.08, th, frame(t, 0, 0))
                ax.text(xi, y + th + 0.04, f"{t}：" + textwrap.fill(PROMPT[t], 24), fontsize=6.0, va="bottom", linespacing=1.15)
            x += wblk + gap
    save(fig, "fig04_eval_scenes")


def fig09_probe_example():
    ex = retrieval_example()
    task, other = ex["task"], ex["other_task"]
    W, H = 15.4, 7.1
    fig, ax = canvas(W, H)
    ax.text(0.25, H - 0.1, "离线探针：同一个查询帧，换三种上下文，看模型预测的动作变不变（示例帧之一，右侧是 49 个任务的平均）",
            fontsize=11.5, va="top", weight="bold")
    qs = 2.2
    qy = H / 2 - 1.25
    add_img(fig, 0.3, qy, qs, qs, frame(task, ex["ep"], ex["step"]), border="#333333",
            title=f"查询帧：任务 {task} 示范 ep{ex['ep']} 第 {ex['step']} 步", fs=8.5)
    ax.text(0.3, qy - 0.12, textwrap.fill(f"指令：{PROMPT[task]}", 34), fontsize=8.2, va="top", linespacing=1.3)
    ctx_mean = lambda pre, c: probe(f"{pre}_{c}")[1]  # noqa: E731
    rows = [("knn", "kNN 上下文", "本任务其余 19 条示范里\n离查询帧最近的 4 帧", COL["v1"]),
            ("random", "随机帧上下文", "本任务其余 19 条示范里\n均匀随机取 4 帧", "#7f8c8d"),
            ("other", "别的任务的上下文", f"任务 {other}（同一场景）的\n示范里最近的 4 帧", COL["ricl"])]
    files = {"knn": "knn", "random": "random", "other": "other_task"}
    s = 1.55
    for i, (key, name, desc, c) in enumerate(rows):
        y = (4.6, 2.45, 0.42)[i]
        ax.text(3.05, y + s / 2 + 0.28, name, fontsize=11, color=c, weight="bold", va="center")
        ax.text(3.05, y + s / 2 - 0.28, desc, fontsize=8.5, va="center", linespacing=1.35)
        arrow(ax, (0.3 + qs + 0.05, qy + qs / 2), (2.98, y + s / 2), color=tint(c, 0.7), lw=1.4, ms=12)
        for j, (t, e, st, mae) in enumerate(ex[key]):
            head = f"任务 {t} " if t != task else ""
            add_img(fig, 5.25 + j * (s + 0.16), y, s, s, frame(t, e, st), fs=7.4,
                    title=f"{head}示范 ep{e} 第 {st} 步\n动作误差 {mae:.3f}", border=c if j == 0 else None, lw=1.8)
        cm = probe("knn_copy" if key == "knn" else f"knn_copy_{files[key]}")[1]
        ax.text(5.25 + 4 * (s + 0.16) + 0.12, y + s / 2,
                f"49 个任务的平均动作误差：\n• kNN 复制（照抄第 1 帧）：{cm:.3f}\n"
                f"• v1（看全部 4 帧）：{ctx_mean('pi05_ricl_mix', files[key]):.3f}\n"
                f"• v3（看全部 4 帧）：{ctx_mean('pi05_ricl_mix_ac_pd', files[key]):.3f}",
                fontsize=8.6, va="center", linespacing=1.5)
    ax.text(0.3, 0.1, f"动作误差 = 这一帧之后 5 步动作和查询帧之后 5 步动作的平均绝对误差；框出的第 1 帧就是 kNN 复制会照抄的那一帧。"
            f"任务 {other}：{PROMPT[other]}", fontsize=8.2, color="#555555")
    save(fig, "fig09_probe_example")
    note("probe_example", {k: ex[k] for k in ("task", "ep", "step", "other_task", "knn", "random", "other")})


def _row_frames(frames, n):
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return idx, [frames[i] for i in idx]


def fig12_copy_rollout(task: int = 35):
    fc, okc = video("knn_copy_task", task)
    rows = [("knn_copy_task", "kNN 动作复制", fc, okc)]
    recs = run("knn_copy_task")[task]["trials"][0]["retrieval"]
    others = [("pi05_libero", "π0.5 基线"), ("pi05_ricl_mix_ac_pd_run1_task", "v3（带指令）")]
    for n, l in others:
        f, ok = video(n, task)
        rows.append((n, l, f, ok))
    ncol, s = 6, 1.62
    W, H = 2.55 + (ncol + 1) * (s + 0.1) + 0.2, 0.75 + 4 * (s + 0.42)
    fig, ax = canvas(W, H)
    ax.text(0.2, H - 0.12, f"kNN 动作复制在做什么：任务 {task}（{PROMPT[task]}），初始状态 0", fontsize=11.5, va="top", weight="bold")
    idx, _ = _row_frames(fc, ncol)

    def y_of(r):
        return H - 0.75 - (r + 1) * (s + 0.42) + 0.3

    for r, (n, l, f, ok) in enumerate(rows):
        rr = 0 if r == 0 else r + 1
        y = y_of(rr)
        k = succ(n, task)
        ax.text(0.2, y + s / 2, f"{l}\n本任务 {k}/10 次成功", fontsize=10, va="center", color=COL["copy"] if r == 0 else "#333333",
                linespacing=1.5)
        for j, i in enumerate(idx):
            i2 = min(i, len(f) - 1)
            add_img(fig, 2.55 + j * (s + 0.1), y, s, s, f[i2], title=f"第 {i2} 步", fs=7.5)
        add_img(fig, 2.55 + ncol * (s + 0.1) + 0.1, y, s, s, f[-1], title=f"结束（{len(f) - 1} 步）：{'成功' if ok else '失败'}", fs=7.5,
                border=COL["copy"] if ok else "#c0392b", tc=COL["copy"] if ok else "#c0392b")
    y = y_of(1)
    ax.text(0.2, y + s / 2, "此刻照抄的示范帧\n（任务库里最近的 1 帧）", fontsize=10, va="center", color=COL["copy"], linespacing=1.5)
    for j, i in enumerate(idx):
        rec = [x for x in recs if x["t"] <= i][-1]
        t, e, st = rec["retrieved"][0]
        add_img(fig, 2.55 + j * (s + 0.1), y, s, s, frame(t, e, st), title=f"示范 ep{e} 第 {st} 步", fs=7.5, border=COL["copy"], lw=1.2)
    save(fig, "fig12_copy_rollout")
    note("copy_rollout_task", task)


def fig16_v3_rollouts():
    rows = [(46, "pi05_ricl_mix_ac_pd_run1_task_noprompt"), (47, "pi05_ricl_mix_ac_pd_run1_task_noprompt"),
            (22, "pi05_ricl_mix_ac_pd_run1_task_noprompt"), (24, "pi05_ricl_mix_ac_pd_run1_task_noprompt"),
            (30, "pi05_ricl_mix_ac_pd_run1_task"), (30, "pi05_ricl_mix_ac_pd_run1_task_noprompt")]
    ncol, s = 6, 1.5
    W = 0.25 + (ncol + 1) * (s + 0.1) + 0.35
    rh = s + 0.62
    H = 0.6 + len(rows) * rh
    fig, ax = canvas(W, H)
    ax.text(0.25, H - 0.12, "v3：不给指令、只给示范时，模型按示范在同一场景里做不同的事（每行是初始状态 0 的执行过程）",
            fontsize=11, va="top", weight="bold")
    for r, (t, n) in enumerate(rows):
        y = H - 0.6 - (r + 1) * rh + 0.12
        noprompt = n.endswith("noprompt")
        f, ok = video(n, t)
        cond = "只给示范，不给指令" if noprompt else "带指令"
        c = COL["v3np"] if noprompt else COL["v3"]
        ax.text(0.25, y + s + 0.3, f"{scene_cn(SCENE[t])} · 任务 {t}：{PROMPT[t]}", fontsize=9.2, va="center", weight="bold")
        ax.text(W - 0.35, y + s + 0.3, f"v3 {cond}：{succ(n, t)}/10", fontsize=9.2, va="center", ha="right", color=c)
        demo = frame(t, 0, -1)
        add_img(fig, 0.25, y, s, s, demo, title="本任务示范的最后一帧", fs=7.2, border="#7f8c8d", lw=1.2)
        idx, fr = _row_frames(f, ncol)
        for j, (i, img) in enumerate(zip(idx, fr, strict=True)):
            last = j == ncol - 1
            title = f"第 {i} 步" + (f"：{'成功' if ok else '失败'}" if last else "")
            add_img(fig, 0.25 + (j + 1) * (s + 0.1) + 0.15, y, s, s, img, title=title, fs=7.2,
                    border=(COL["copy"] if ok else "#c0392b") if last else None, tc=(COL["copy"] if ok else "#c0392b") if last else "black")
    save(fig, "fig16_v3_rollouts")
