"""Figures for PROGRESS.md. Every number is read from its source file, or copied from the cited report.

Usage:
  source embodied_icl/env.sh
  $PY -m eicl.progress_figures --out $EICL_ROOT/figures
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import pathlib

import numpy as np

ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
EICL = ZW / "embodied_icl"
PROBE = ZW / "outputs/dpt_probe/run1"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"

C_OURS, C_ALT, C_REF, C_GOOD, C_BAD, C_MID = "#3366aa", "#88aadd", "#bbbbbb", "#2e8b57", "#cc4444", "#e0a030"


def plt_setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont(CJK_FONT)
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", font_manager.FontProperties(fname=CJK_FONT).get_name()],
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 8.5, "figure.dpi": 150, "savefig.bbox": "tight",
    })
    return plt


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ---------------------------------------------------------------- A1: existing ICL models ignore the context
def fig_a1(out, plt):
    nums = json.load(open(ZW / "outputs/icl_exploration_20261126/numbers.json"))
    r = nums["rate"] if "rate" in nums else {k.split("/", 1)[1]: v for k, v in nums.items() if k.startswith("rate/")}
    # Random-retrieval rates are in the report tables (icl-exploration.md: v1 38.2, v2 36.1, v3 38.0).
    knn = [r["pi05_ricl_mix_run1_task"], r["pi05_ricl_mix_ac_run1_task"], r["pi05_ricl_mix_ac_pd_run1_task"]]
    rnd = [38.2, 36.1, 38.0]
    n = 490  # 49 tasks x 10 trials
    novel = {k.split("/", 1)[1]: v for k, v in nums.items() if k.startswith("novel/")} if "novel" not in nums else nums["novel"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2.3, 1]})
    ax = axes[0]
    labels = ["π0.5 基线\n(不给示范)", "v1", "v2", "v3", "v3\n只给示范", "照抄最相似\n示范的动作"]
    x = np.arange(len(labels))
    base = r["pi05_libero"]

    def bar(xpos, val, color, w=0.38, label=None, hatch=None):
        k = round(val / 100 * n)
        lo, hi = wilson(k, n)
        ax.bar(xpos, val, w, color=color, label=label, hatch=hatch, edgecolor="white")
        ax.errorbar(xpos, val, yerr=[[val - lo * 100], [hi * 100 - val]], color="k", lw=0.8, capsize=2)
        ax.text(xpos, hi * 100 + 1.2, f"{val:.1f}", ha="center", fontsize=8)

    bar(0, base, C_REF, w=0.6)
    for i in range(3):
        bar(1 + i - 0.2, knn[i], C_OURS, label="检索相似示范" if i == 0 else None)
        bar(1 + i + 0.2, rnd[i], C_ALT, label="换成随机示范" if i == 0 else None)
    bar(4, r["pi05_ricl_mix_ac_pd_run1_task_noprompt"], C_MID, w=0.6)
    bar(5, r["knn_copy_task"], C_GOOD, w=0.6)
    ax.axhline(base, color="#888", ls="--", lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("成功率 (%)")
    ax.set_ylim(0, 75)
    ax.set_title("LIBERO-90 中训练没见过的 49 个任务，每个 10 次（π0.5-RICL v1–v3）")
    ax.legend(loc="upper left", frameon=False)

    ax = axes[1]
    items = [("π0.5 基线", 0), ("v3", novel["pi05_ricl_mix_ac_pd_run1_task"][0]),
             ("v3 只给示范", novel["pi05_ricl_mix_ac_pd_run1_task_noprompt"][0]), ("照抄示范", novel["knn_copy_task"][0])]
    cols = [C_REF, C_OURS, C_MID, C_GOOD]
    for i, (name, k) in enumerate(items):
        ax.bar(i, k / 250 * 100, 0.6, color=cols[i])
        ax.text(i, k / 250 * 100 + 1.5, f"{k}/250", ha="center", fontsize=8)
    ax.set_xticks(range(len(items)), [n_ for n_, _ in items], rotation=20)
    ax.set_ylim(0, 75)
    ax.set_title("其中 25 个需要新动作的任务\n（π0.5 基线 0/10）")
    fig.savefig(out / "a1_icl_ignores_context.png")
    plt.close(fig)


# ---------------------------------------------------------------- A2: ContextFlow replication
def fig_a2(out, plt):
    tasks = ["S1", "S2", "O1", "O2"]
    # contextflow_pi05/PROGRESS.md (2026-11-26 15:05) and GOAL.md section 1.3 (paper table).
    rows = [
        ("B0：只给指令（我们）", [9, 9, 0, 2], C_REF, None, True),
        ("B1：B0 + 这条示范微调 100 步（我们）", [37, 32, 14, 34], C_OURS, None, True),
        ("论文 π0（只给指令）", [52, 0, 46, 80], "#dddddd", "///", False),
        ("论文 π0 FT（示范微调 100 步）", [94, 32, 80, 84], "#aac4e8", "///", False),
        ("论文 ContextFlow（不更新参数）", [86, 42, 76, 90], "#9fd3b0", "///", False),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.16
    for j, (name, vals, color, hatch, ours) in enumerate(rows):
        xs = np.arange(4) + (j - 2) * w
        pct = [v * 2 if ours else v for v in vals]  # ours are counts out of 50
        ax.bar(xs, pct, w, color=color, hatch=hatch, edgecolor="#666" if hatch else "white", lw=0.4, label=name)
        if ours:
            for xx, v in zip(xs, vals):
                lo, hi = wilson(v, 50)
                ax.errorbar(xx, v * 2, yerr=[[v * 2 - lo * 100], [hi * 100 - v * 2]], color="k", lw=0.7, capsize=1.5)
    means = {"B0": 10.0, "B1": 58.5}
    ax.set_xticks(range(4), ["S1\nspatial 3", "S2\nspatial 8", "O1\nobject 7", "O2\nobject 5"])
    ax.set_ylabel("成功率 (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"LIBERO 4 个留出任务，每个 50 次（我们的结果带 95% 置信区间）\n"
                 f"平均：B0 {means['B0']}%，B1 {means['B1']}%；论文 π0 44.5%，π0 FT 72.5%，ContextFlow 73.5%。"
                 "我们的 CF-A/CF-B 还在训练", fontsize=10)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
    fig.savefig(out / "a2_contextflow_replication.png")
    plt.close(fig)


# ---------------------------------------------------------------- A3: human demo vs robot demo, aligned by subtask
def _ego_frames(ego_root, rec, idxs):
    import cv2

    cap = cv2.VideoCapture(str(ego_root / rec["file"].replace(".hdf5", ".mp4")))
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else np.zeros((480, 640, 3), np.uint8))
    return frames


def fig_a3(out, plt):
    import h5py

    from eicl.libero_ego_segment import pinch_distance

    suite = "libero_10"
    task = "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate"
    ego_root = EICL / "data/LIBERO-Ego"
    seg = json.load(open(EICL / f"outputs/subtasks/libero_ego/{suite}/{task}.json"))
    rec = seg["demos"]["demo_00"]
    f = h5py.File(ego_root / rec["file"], "r")
    hand = 1 if f.attrs["acting_hand"] == "right" else 0
    d = pinch_distance(f["frames/hand_pos"][()], f["frames/hand_valid"][()], hand) * 100
    fps = rec["fps"]
    robot = json.load(open(EICL / f"outputs/subtasks/libero_raw/{suite}/{task}.json"))["demos"]["demo_0"]
    raw = h5py.File(pathlib.Path(os.environ.get("LIBERO_RAW_HDF5", "/high_perf_store3/users/fuhu/shared/datasets/libero_original_hdf5"))
                    / suite / f"{task}_demo.hdf5", "r")
    names_zh = ["抓杯子", "杯子放到盘子上", "抓布丁", "布丁放到盘子右边"]

    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 1, 1], hspace=0.42, wspace=0.03)
    ax = fig.add_subplot(gs[0, :])
    t = np.arange(len(d)) / fps
    ax.plot(t, d, color="#444", lw=1)
    for c in rec["cycles"]:
        ax.axvspan(c[0] / fps, c[1] / fps, color=C_ALT, alpha=0.35, lw=0)
    for k, s in enumerate(rec["subtasks"]):
        ax.axvline(s["end"] / fps, color=C_BAD, lw=1, ls="--")
        ax.text(s["end"] / fps, d.max() * 1.02, f"{k + 1} {names_zh[k]}", color=C_BAD, fontsize=8, ha="center", va="bottom")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("拇指-食指距离 (cm)")
    ax.set_ylim(0, d.max() * 1.18)
    ax.set_title("人手示范（LIBERO-Ego）：蓝色区段是检测到的捏合（抓住物体），红线是子任务结束点", loc="left")

    ego_idx = [s["end"] for s in rec["subtasks"]]
    for k, img in enumerate(_ego_frames(ego_root, rec, ego_idx)):
        a = fig.add_subplot(gs[1, k])
        a.imshow(img)
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f"人手 {k + 1} {names_zh[k]}  (t={ego_idx[k] / fps:.1f}s)", fontsize=8.5)
    frames = raw["data/demo_0/obs/agentview_rgb"]
    for k, s in enumerate(robot["subtasks"]):
        a = fig.add_subplot(gs[2, k])
        a.imshow(np.ascontiguousarray(frames[min(s["end"], robot["T"] - 1)][::-1, ::-1]))
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f"机器人 {k + 1} {names_zh[k]}  (t={s['end'] / 20:.1f}s)", fontsize=8.5)
    fig.suptitle("同一任务的人手示范和机器人示范，按同一串子任务对齐（libero_10：杯子放盘子上、布丁放盘子右边）", y=0.995, fontsize=11)
    fig.savefig(out / "a3_human_robot_alignment.png")
    plt.close(fig)


# ---------------------------------------------------------------- B: probe data
def probe_outcomes():
    res = collections.defaultdict(dict)
    for m in glob.glob(str(PROBE / "*/seed_*/attempt_*/meta.json")):
        p = pathlib.Path(m)
        task, seed, att = p.parts[-4], p.parts[-3], int(p.parts[-2].split("_")[1])
        meta = json.load(open(m))
        res[(task, seed)][att] = (bool(meta["success"]), p.parent)
    return res


def beta_fit(k, n=4):
    from scipy.optimize import minimize
    from scipy.special import betaln, gammaln

    def nll(x):
        a, b = np.exp(x)
        return -np.sum(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + betaln(k + a, n - k + b) - betaln(a, b))

    a, b = np.exp(minimize(nll, [0.0, 0.0]).x)
    return a, b


def fig_b1(out, plt):
    from scipy.special import betaln

    res = probe_outcomes()
    S = np.array([[v[a][0] for a in range(4)] for v in res.values()], bool)
    N = len(S)
    a, b = beta_fit(S.sum(1))
    pbar = S.mean()
    ks = np.arange(1, 5)
    cum_obs = [S[:, :k].any(1).sum() for k in ks]
    cum_beta = [1 - np.exp(betaln(a, b + k) - betaln(a, b)) for k in ks]
    cum_same = [1 - (1 - pbar) ** k for k in ks]
    cond_n = [N - S[:, :k - 1].any(1).sum() for k in ks[1:]]
    cond_k = [((~S[:, :k - 1].any(1)) & S[:, k - 1]).sum() for k in ks[1:]]
    cond_beta = [np.exp(betaln(a + 1, b + j) - betaln(a, b + j)) for j in (1, 2, 3)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    lo_hi = [wilson(c, N) for c in cum_obs]
    ax.errorbar(ks, [c / N * 100 for c in cum_obs], yerr=[[c / N * 100 - l * 100 for c, (l, h) in zip(cum_obs, lo_hi)],
                                                          [h * 100 - c / N * 100 for c, (l, h) in zip(cum_obs, lo_hi)]],
                color=C_OURS, marker="o", capsize=3, label="实测：独立重试（不带历史）")
    ax.plot(ks, np.array(cum_beta) * 100, color=C_GOOD, ls="--", marker="s", ms=4, label=f"模型：每个场景难度不同 Beta({a:.2f}, {b:.2f})")
    ax.plot(ks, np.array(cum_same) * 100, color="#999", ls=":", marker="^", ms=4, label=f"模型：所有场景难度相同 p={pbar:.2f}")
    for k, c in zip(ks, cum_obs):
        ax.text(k + 0.06, c / N * 100 - 4, f"{c}/{N}", fontsize=8, color=C_OURS)
    ax.annotate("B 的目标：同样试 4 次，\n明显高于这个 60%", xy=(4, cum_obs[-1] / N * 100), xytext=(2.55, 88),
                fontsize=8.5, color=C_GOOD, arrowprops=dict(arrowstyle="->", color=C_GOOD))
    ax.set_xticks(ks)
    ax.set_xlabel("允许尝试的次数 k")
    ax.set_ylabel("至少成功一次的场景 (%)")
    ax.set_ylim(20, 100)
    ax.set_title("累计成功率：不带历史也会上升")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1]
    obs = [k_ / n_ * 100 for k_, n_ in zip(cond_k, cond_n)]
    lh = [wilson(k_, n_) for k_, n_ in zip(cond_k, cond_n)]
    ax.errorbar(ks[1:], obs, yerr=[[o - l * 100 for o, (l, h) in zip(obs, lh)], [h * 100 - o for o, (l, h) in zip(obs, lh)]],
                color=C_OURS, marker="o", capsize=3, label="实测")
    ax.plot(ks[1:], np.array(cond_beta) * 100, color=C_GOOD, ls="--", marker="s", ms=4, label="模型：场景难度不同")
    ax.plot(ks[1:], [pbar * 100] * 3, color="#999", ls=":", marker="^", ms=4, label="模型：场景难度相同")
    for k, k_, n_ in zip(ks[1:], cond_k, cond_n):
        ax.text(k + 0.06, k_ / n_ * 100 + 2, f"{k_}/{n_}", fontsize=8, color=C_OURS)
    ax.set_xticks(ks[1:])
    ax.set_xlabel("第 k 次尝试（前面都失败）")
    ax.set_ylabel("这一次成功的概率 (%)")
    ax.set_ylim(0, 50)
    ax.set_title("前面都失败后：越来越难成功，是因为剩下的是难场景")
    ax.legend(frameon=False)
    fig.suptitle("Zero-WAM 官方模型，RoboTwin 8 个任务 × 10 个场景，每个场景独立试 4 次", y=1.02, fontsize=11)
    fig.savefig(out / "b1_retry_baseline.png")
    plt.close(fig)


def fig_b2(out, plt):
    summ = json.load(open(PROBE / "summary.json"))
    tasks = sorted(summ, key=lambda t: (summ[t]["scene_outcomes"]["always_fail"], -summ[t]["scene_outcomes"]["always_success"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.55})
    ax = axes[0]
    y = np.arange(len(tasks))
    s = np.array([summ[t]["scene_outcomes"]["always_success"] for t in tasks])
    m = np.array([summ[t]["scene_outcomes"]["mixed"] for t in tasks])
    f = np.array([summ[t]["scene_outcomes"]["always_fail"] for t in tasks])
    ax.barh(y, s, color=C_GOOD, label=f"每次都成功（{s.sum()}）")
    ax.barh(y, m, left=s, color=C_MID, label=f"时成时败（{m.sum()}）：重试就能救一部分")
    ax.barh(y, f, left=s + m, color=C_BAD, label=f"每次都失败（{f.sum()}）：重试救不了，B 的主要空间")
    ax.set_yticks(y, tasks)
    ax.set_xlabel("场景数（每个任务 10 个）")
    ax.set_title("每个场景 4 次尝试的结果")
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.45, -0.42), ncol=1)

    ax = axes[1]
    order = sorted(summ, key=lambda t: summ[t]["failure_consistency_ratio"])
    within = [summ[t]["failure_path_dist_same_scene_m"] * 100 for t in order]
    across = [summ[t]["failure_path_dist_other_scene_m"] * 100 for t in order]
    yy = np.arange(len(order))
    ax.barh(yy + 0.2, across, 0.38, color=C_REF, label="不同场景的失败轨迹之间")
    ax.barh(yy - 0.2, within, 0.38, color=C_OURS, label="同一场景的失败轨迹之间")
    for i, t in enumerate(order):
        ax.text(max(within[i], across[i]) + 0.4, yy[i], f"×{summ[t]['failure_consistency_ratio']:.2f}", va="center", fontsize=8)
    ax.set_yticks(yy, order)
    ax.set_xlabel("末端轨迹平均距离 (cm)")
    ax.set_title("同一场景的失败彼此更像：历史里有可学的信息")
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.4, -0.42))
    fig.savefig(out / "b2_scenes_and_repeated_failures.png")
    plt.close(fig)


def _path_distance():
    """The metric of the probe summary: Zero-WAM/evaluation/robotwin/attempt_record.path_distance."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("attempt_record", ZW / "Zero-WAM/evaluation/robotwin/attempt_record.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.path_distance


def repeated_failures():
    """Mean pairwise path distance (cm) of the 4 failed attempts in every always-failing scene."""
    import itertools

    dist = _path_distance()
    res = probe_outcomes()
    rows = []
    for (task, seed), v in res.items():
        if any(v[a][0] for a in range(4)):
            continue
        st = [np.load(v[a][1] / "trajectory.npz")["states"] for a in range(4)]
        rows.append((float(np.mean([dist(a, b) for a, b in itertools.combinations(st, 2)])) * 100, task, seed, st))
    return sorted(rows, key=lambda r: r[0]), res


def fig_b3(out, plt):
    """End-effector paths (top view) of the 4 failed attempts in the two always-failing scenes whose failures
    repeat most, against one failed attempt of every other scene of the same task (same arm)."""
    rows, res = repeated_failures()
    summ = json.load(open(PROBE / "summary.json"))

    def moving_arm(st):  # states = [left pose 7, left gripper, right pose 7, right gripper]
        return 0 if np.ptp(st[:, 0:3], 0).sum() > np.ptp(st[:, 8:11], 0).sum() else 8

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.15], "wspace": 0.3})
    for ax, (d, task, seed, st) in zip(axes[:2], rows[:2]):
        arm = moving_arm(st[0])
        for (t, s), v in res.items():
            if t != task or s == seed:
                continue
            for a in range(4):
                if not v[a][0]:
                    o = np.load(v[a][1] / "trajectory.npz")["states"]
                    if moving_arm(o) == arm:
                        ax.plot(o[:, arm] * 100, o[:, arm + 1] * 100, color="#cccccc", lw=0.8)
                    break
        for i, x in enumerate(st):
            ax.plot(x[:, arm] * 100, x[:, arm + 1] * 100, lw=1.6, label=f"第 {i + 1} 次（失败）")
            ax.scatter(x[-1, arm] * 100, x[-1, arm + 1] * 100, s=14)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("y (cm)")
        other = summ[task]["failure_path_dist_other_scene_m"] * 100
        ax.set_title(f"{task}，{seed}\n4 次失败平均相距 {d:.1f} cm（不同场景之间 {other:.1f} cm）", fontsize=9)
        ax.legend(frameon=False, fontsize=7.5)
    ax = axes[2]
    ds = np.array([r[0] for r in rows])
    ax.hist(ds, bins=np.arange(0, 21, 2), color=C_OURS, edgecolor="white")
    other_all = np.mean([v["failure_path_dist_other_scene_m"] for v in summ.values()]) * 100
    ax.axvline(other_all, color=C_BAD, ls="--", lw=1)
    ymax = ax.get_ylim()[1]
    ax.annotate(f"不同场景之间的失败\n平均相距 {other_all:.1f} cm", xy=(other_all, ymax * 0.55), xytext=(0.3, ymax * 0.82),
                color=C_BAD, fontsize=8, arrowprops=dict(arrowstyle="->", color=C_BAD))
    ax.set_xlabel("同一场景 4 次失败之间的平均距离 (cm)")
    ax.set_ylabel("场景数")
    ax.set_title(f"32 个每次都失败的场景：{int((ds <= 10.5).sum())} 个在 10 cm 以内", fontsize=9.5)
    fig.suptitle("每次都失败的场景里，失败往往走同一条路（彩色）；灰线是同任务其他场景的失败轨迹", y=1.03, fontsize=11)
    fig.savefig(out / "b3_failure_paths.png")
    plt.close(fig)


# ---------------------------------------------------------------- B4: progress labels on robot demos
def fig_b4(out, plt):
    from eicl.libero_subtasks import progress_from_subtasks

    lab = json.load(open(EICL / "outputs/subtasks/libero_raw/libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.json"))
    rows = json.load(open(EICL / "outputs/subtasks/libero_raw_summary.json"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    ends = collections.defaultdict(list)
    for d in lab["demos"].values():
        if not d["success_any"]:
            continue
        p = progress_from_subtasks(d["T"], d["subtasks"])
        ax.plot(np.arange(d["T"]) / 20, p, color=C_OURS, alpha=0.18, lw=0.8)
        for k, s in enumerate(d["subtasks"]):
            ends[k].append(s["end"] / 20)
    names = ["开炉子", "抓摩卡壶", "摩卡壶放到炉子上"]
    for k, v in ends.items():
        ax.axvline(np.median(v), color=C_BAD, ls="--", lw=0.8)
        ax.text(np.median(v), 1.03 + 0.11 * (k % 2), f"{names[k]}（中位 {np.median(v):.1f}s）", color=C_BAD, fontsize=8,
                ha="center", va="bottom")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("进度")
    ax.set_ylim(0, 1.3)
    ax.set_title("进度标签：同一任务 50 条机器人示范（libero_10：开炉子再放摩卡壶）", loc="left")

    ax = axes[1]
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]
    maxm = max(r["m"] for r in rows)
    bottom = np.zeros(len(suites))
    cols = ["#c7d7ee", "#88aadd", "#3366aa", "#1b3b6f"]
    for m in range(1, maxm + 1):
        vals = np.array([sum(1 for r in rows if r["suite"] == s and r["m"] == m) for s in suites])
        ax.bar(range(len(suites)), vals, bottom=bottom, color=cols[m - 1], label=f"{m} 个子任务")
        bottom += vals
    ax.set_xticks(range(len(suites)), [s.replace("libero_", "") for s in suites])
    ax.set_ylabel("任务数")
    ax.set_title("130 个任务各切成几个子任务")
    ax.legend(frameon=False)
    fig.savefig(out / "b4_progress_labels.png")
    plt.close(fig)


# ---------------------------------------------------------------- B5: failure types of the always-failing scenes
FAIL_LABELS = [  # (key, colour), in task-stage order; names come from the label file
    ("wrong_object", "#8e44ad"), ("grasp_empty", C_MID), ("grasp_knock", C_BAD),
    ("place_off", C_OURS), ("multi_step", "#8c564b"), ("unclear", C_REF),
]


def fig_b5(out, plt):
    """Manual per-attempt labels (outputs/failure_videos/always_fail_labels.json): counts per task, and the
    label of every attempt of every always-failing scene."""
    from matplotlib.patches import Patch, Rectangle

    lab = json.load(open(EICL / "outputs/failure_videos/always_fail_labels.json"))
    scenes, short = lab["scenes"], lab["label_short"]
    by_task = collections.defaultdict(list)
    for s in scenes:
        by_task[s["task"]].append(s)
    tasks = sorted(by_task, key=lambda t: -len(by_task[t]))
    color = dict(FAIL_LABELS)
    total = collections.Counter(a["label"] for s in scenes for a in s["attempts"])
    same = [collections.Counter(a["label"] for a in s["attempts"]).most_common(1)[0][1] for s in scenes]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.18})
    ax = axes[0]
    y = np.arange(len(tasks))[::-1]
    left = np.zeros(len(tasks))
    for key, c in FAIL_LABELS:
        n = np.array([sum(a["label"] == key for s in by_task[t] for a in s["attempts"]) for t in tasks])
        ax.barh(y, n, left=left, color=c, edgecolor="white", lw=0.5)
        for yi, li, ni in zip(y, left, n):
            if ni >= 2:
                ax.text(li + ni / 2, yi, str(ni), ha="center", va="center", color="white", fontsize=8)
        left += n
    ax.set_yticks(y, [f"{t}（{len(by_task[t])} 个场景）" for t in tasks])
    ax.set_xlabel("失败的尝试数（每个场景 4 次）")
    ax.set_title(f"每个任务卡在哪一步（{len(scenes)} 个场景、{sum(total.values())} 次尝试，人工逐次标注）")
    ax.legend(handles=[Patch(color=c, label=f"{short[k]}  {total[k]}") for k, c in FAIL_LABELS],
              frameon=False, loc="lower right", fontsize=8.5)

    ax = axes[1]
    row = 0
    ticks, labels = [], []
    for t in tasks:
        top = row
        for s in by_task[t]:
            for a in s["attempts"]:
                ax.add_patch(Rectangle((a["attempt"] - 1, -row - 0.9), 0.94, 0.8, color=color[a["label"]]))
            ticks.append(-row - 0.55)
            labels.append(s["seed"].replace("seed_", ""))
            row += 1
        ax.text(4.08, -(top + row) / 2, t, ha="left", va="center", fontsize=8)
        ax.axhline(-row - 0.05, color="#888888", lw=0.6)
        row += 0.4
    ax.set_xlim(-0.1, 4)
    ax.set_ylim(-row, 0.2)
    ax.set_yticks(ticks, labels, fontsize=7)
    ax.set_xticks(np.arange(4) + 0.47, [f"第 {k} 次" for k in range(1, 5)])
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"每个场景 4 次尝试的失败类型：{same.count(4)} 个场景 4 次相同，\n"
                 f"{sum(v >= 3 for v in same)} 个至少 3 次相同", fontsize=9.5)
    fig.suptitle("Zero-WAM 官方模型在 RoboTwin 探针里每次都失败的场景：按视频逐次标注第一个没能挽回的错误", y=0.995, fontsize=11)
    fig.savefig(out / "b5_failure_types.png")
    plt.close(fig)


# ---------------------------------------------------------------- roadmap
def fig_roadmap(out, plt):
    import datetime as dt

    import matplotlib.dates as mdates

    D = lambda s: dt.date(*map(int, s.split("-")))  # noqa: E731
    items = [  # (lane, label, start, end, status) from ICML2027_PLAN.md sections 7.1, 8 and 10
        ("共用", "子任务标签、LIBERO-Ego 切分", "2026-11-25", "2026-11-27", "done"),
        ("共用", "下载失败/分叉/LIBERO-Gen 数据（等确认）", "2026-11-28", "2026-12-01", "wait"),
        ("共用", "E1.1 critic 第一版和验收", "2026-12-01", "2026-12-06", "plan"),
        ("共用", "E1.2/E1.3 critic 跨形态、新任务", "2026-12-06", "2026-12-08", "plan"),
        ("A", "等 ContextFlow 正式结果", "2026-11-27", "2026-11-28", "run"),
        ("A", "D2/D3 头戴相机重渲染、LIBERO-Ego 预处理", "2026-11-28", "2026-12-03", "plan"),
        ("A", "E2.1 机器人示范、E3.1 人手示范", "2026-12-04", "2026-12-20", "plan"),
        ("A", "E3.2 示范编码、E2.2 消融", "2026-12-20", "2027-01-03", "plan"),
        ("B", "E0.4 提升空间、E5.0 搭 LIBERO-Latent", "2026-11-28", "2026-12-05", "plan"),
        ("B", "E5.1 隐变量任务", "2026-12-06", "2026-12-13", "plan"),
        ("B", "E5.2 历史表示、E7.1 普通任务", "2026-12-14", "2027-01-03", "plan"),
        ("写作", "初稿", "2026-12-07", "2027-01-10", "plan"),
        ("写作", "内审、定稿、提交", "2027-01-10", "2027-01-22", "plan"),
    ]
    lane_color = {"共用": C_MID, "A": C_OURS, "B": C_GOOD, "写作": "#999999"}
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for i, (lane, label, a, b, status) in enumerate(items):
        y = len(items) - 1 - i
        c = lane_color[lane]
        kw = dict(color=c) if status in ("done", "run") else dict(color=c, alpha=0.45)
        if status == "wait":
            kw = dict(color="white", edgecolor=c, hatch="///")
        ax.barh(y, max((D(b) - D(a)).days, 0.7), left=D(a), height=0.6, **kw)
        ax.text(D(b) + dt.timedelta(days=0.6), y, label + ("（已完成）" if status == "done" else ""), va="center", fontsize=8)
    for g, d in [("G0", "2026-11-28"), ("G1", "2026-12-06"), ("G2", "2026-12-13"), ("G3", "2026-12-20"), ("G4", "2027-01-03")]:
        ax.axvline(D(d), color=C_BAD, lw=0.8, ls="--")
        ax.text(D(d), len(items) - 0.2, g, color=C_BAD, ha="center", fontsize=8.5, fontweight="bold")
    for name, d in [("摘要截止", "2027-01-14"), ("全文截止", "2027-01-22")]:
        ax.axvline(D(d), color="k", lw=1.2)
        ax.text(D(d), -1.1, name, ha="center", fontsize=8)
    ax.axvline(D("2026-11-27"), color="#2e8b57", lw=1.5)
    ax.text(D("2026-11-27"), -1.1, "今天", color="#2e8b57", ha="center", fontsize=8)
    ax.set_yticks(range(len(items)), [f"{it[0]}" for it in items][::-1])
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_xlim(D("2026-11-24"), D("2027-01-30"))
    ax.set_ylim(-1.5, len(items) + 0.3)
    ax.set_title("路线图（来自 ICML2027_PLAN.md）：实色是已完成或进行中，浅色是计划，斜线是等你确认；红虚线是决策点", loc="left", fontsize=10)
    fig.savefig(out / "roadmap.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EICL / "figures"))
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = plt_setup()
    figs = {"a1": fig_a1, "a2": fig_a2, "a3": fig_a3, "b1": fig_b1, "b2": fig_b2, "b3": fig_b3, "b4": fig_b4, "b5": fig_b5,
            "roadmap": fig_roadmap}
    for name, fn in figs.items():
        if args.only and name not in args.only:
            continue
        fn(out, plt)
        print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
