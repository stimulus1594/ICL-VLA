"""v3 (prompt dropout): what happens when only the demonstrations are given."""

from __future__ import annotations

import textwrap

import numpy as np

from common import COLOR, EVAL, PROMPT, R, SCENE, SHORT, TASKS, succ, trials
from figs_style import plt, save

V3, V3NP, V3R = "pi05_ricl_mix_ac_pd_run1_task", "pi05_ricl_mix_ac_pd_run1_task_noprompt", \
    "pi05_ricl_mix_ac_pd_run1_task_random"
ZERO_RUNS = ["pi05_ricl_mix_run1_task", "pi05_ricl_mix_ac_run1_task", V3, V3R, V3NP, "knn_copy_task"]
SCENES_SHOWN = ["KITCHEN_SCENE4", "KITCHEN_SCENE5", "LIVING_ROOM_SCENE1", "LIVING_ROOM_SCENE3", "LIVING_ROOM_SCENE5"]


def zero_tasks():
    return [t for t in TASKS if R["pi05_libero"][t]["num_success"] == 0]


def fig_noprompt() -> str:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.15]})
    rng = np.random.default_rng(0)
    base = np.array([R["pi05_libero"][t]["num_success"] for t in TASKS])
    npr = np.array([R[V3NP][t]["num_success"] for t in TASKS])
    wp = np.array([R[V3][t]["num_success"] for t in TASKS])
    jx, jy = rng.uniform(-0.25, 0.25, len(TASKS)), rng.uniform(-0.25, 0.25, len(TASKS))
    sc = a.scatter(base + jx, npr + jy, c=wp, cmap="Purples", vmin=-2, vmax=10, s=48, edgecolor="#444", lw=0.6)
    a.plot([0, 10], [0, 10], ls="--", color="#999", lw=1)
    nz = len(zero_tasks())
    a.annotate(f"pi05_libero 0/10 的 {nz} 个任务：\nv3 只给示范全部 0/10", xy=(0.2, 0.3), xytext=(1.6, 4.2), fontsize=9,
               arrowprops=dict(arrowstyle="->", color="#555"))
    for t in (30, 55, 60):
        a.annotate(f"{t}", xy=(R["pi05_libero"][t]["num_success"], R[V3NP][t]["num_success"]),
                   xytext=(R["pi05_libero"][t]["num_success"] - 1.3, 1.6), fontsize=8.5, color="#b2182b",
                   arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.8))
    a.set_xlim(-0.8, 10.8)
    a.set_ylim(-0.8, 10.8)
    a.set_xlabel("π0.5 基线（带指令、不检索）成功次数 / 10")
    a.set_ylabel("v3 只给示范（不带指令）成功次数 / 10")
    a.set_title("(a) 每个点是一个任务：只给示范时，只在 π0.5 基线成功过的任务上成功", loc="left", fontsize=10.5)
    cb = fig.colorbar(sc, ax=a, fraction=0.04)
    cb.set_label("v3 带指令成功次数")
    zs = zero_tasks()
    for i, n in enumerate(ZERO_RUNS):
        k, N = succ(n, zs), trials(n, zs)
        b.bar(i, k, 0.65, color=COLOR[n], edgecolor="white", hatch="//" if n == V3NP else None)
        b.text(i, k + 3, f"{k}/{N}", ha="center", fontsize=9.5, weight="bold" if n == "knn_copy_task" else "normal")
    b.set_xticks(range(len(ZERO_RUNS)), ["\n".join(textwrap.wrap(SHORT[n], 7)) for n in ZERO_RUNS], fontsize=9)
    b.set_ylim(0, 175)
    b.set_ylabel(f"成功次数（{nz} 个任务 × 10 次）")
    best_model = max(succ(n, zs) for n in ZERO_RUNS if n != "knn_copy_task")
    b.set_title(f"(b) π0.5 基线 0/10 的 {nz} 个任务：模型最多 {best_model}/{10 * nz}，kNN 动作复制 "
                f"{succ('knn_copy_task', zs)}/{10 * nz}", loc="left", fontsize=10.5)
    fig.tight_layout()
    return save(fig, "fig08_v3_noprompt.png")


def fig_scenes() -> str:
    groups = [[t for t in TASKS if SCENE[t] == s] for s in SCENES_SHOWN]
    fig, axes = plt.subplots(len(groups), 1, figsize=(11, 13), gridspec_kw={"height_ratios": [len(g) for g in groups]})
    for ax, s, ts in zip(axes, SCENES_SHOWN, groups):
        y = np.arange(len(ts))
        a = [R[V3][t]["num_success"] for t in ts]
        n = [R[V3NP][t]["num_success"] for t in ts]
        base = [R["pi05_libero"][t]["num_success"] for t in ts]
        ax.barh(y - 0.19, a, 0.36, color=COLOR[V3], label="v3 带指令")
        ax.barh(y + 0.19, n, 0.36, color=COLOR[V3NP], hatch="//", edgecolor="white", label="v3 只给示范（不带指令）")
        ax.scatter(base, y, marker="|", s=260, color="#111", lw=2.2, zorder=3, label="π0.5 基线（带指令）")
        for yi, ai, ni in zip(y, a, n):
            ax.text(ai + 0.12, yi - 0.19, str(ai), va="center", fontsize=8)
            ax.text(ni + 0.12, yi + 0.19, str(ni), va="center", fontsize=8)
        ax.set_yticks(y, [f"{t}  {textwrap.shorten(PROMPT[t], 62, placeholder='…')}" for t in ts], fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlim(0, 11.5)
        ax.set_title(f"{s}（{len(ts)} 个评测任务共用这个场景）", loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="lower right", frameon=True)
    axes[-1].set_xlabel("成功次数 / 10")
    fig.suptitle("同一场景里的不同任务：只靠示范，v3 能分清要拿哪个物体、做哪个任务", x=0.01, ha="left",
                 fontsize=12, weight="bold")
    fig.tight_layout()
    return save(fig, "fig09_v3_scenes.png")


def _frames(run: str, task: int, k: int = 6):
    import imageio.v2 as iio

    files = sorted((EVAL / run / "videos").glob(f"task_{task:02d}_trial_0_*.mp4"))
    if not files:
        return None, None
    rd = iio.get_reader(str(files[0]))
    frames = [np.asarray(f) for f in rd]
    rd.close()
    idx = np.linspace(0, len(frames) - 1, k).astype(int)
    return [frames[i] for i in idx], files[0].stem.endswith("success")


def fig_rollouts() -> str:
    rows = [(V3NP, 46, "v3 只给示范"), (V3NP, 47, "v3 只给示范"), (V3, 30, "v3 带指令"), (V3NP, 30, "v3 只给示范")]
    fig, axes = plt.subplots(len(rows), 1, figsize=(12.5, 10.4))
    for ax, (run, task, who) in zip(axes, rows):
        frames, ok = _frames(run, task)
        steps = R[run][task]["trials"][0]["steps"]
        ax.axis("off")
        if frames is not None:
            gap = np.full((frames[0].shape[0], 6, 3), 255, dtype=np.uint8)
            strip = np.concatenate(sum([[f, gap] for f in frames], [])[:-1], axis=1)
            ax.imshow(strip)
        ax.set_title(f"{who} · 任务 {task}：{PROMPT[task]} · {'成功' if ok else '失败'}（{steps} 步）", loc="left",
                     fontsize=10.5, color="#1a7f37" if ok else "#b2182b")
    fig.suptitle("v3 闭环第 0 次试验（初始状态 0，各行起始摆放相同），每行从视频里均匀取 6 帧", x=0.01, ha="left",
                 fontsize=12, weight="bold")
    fig.tight_layout()
    return save(fig, "fig12_v3_rollouts.png")
