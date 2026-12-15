"""Figures for the results and validation sections. Inputs: stats.compute(), cache/gripper_check.json,
the label files, the LIBERO-Ego summary and the raw HDF5 frames."""

from __future__ import annotations

import collections

import h5py
import numpy as np
from matplotlib.patches import Patch

import common as C
from style import FAMILY_COLOR, FAMILY_ZH, box, frame, plt, save, subtask_zh

SUITE_LABEL = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "LIBERO-10",
               "libero_90": "LIBERO-90"}


# ------------------------------------------------------------------------------------------------ fig00 key numbers
def fig_key_numbers(st: dict, gc: dict, ego: dict, rr: dict, issues: dict) -> str:
    m = st["m_tasks"]
    tiles = [
        (f"{st['tasks']} 个任务\n{st['demos']:,} 条示范", f"LIBERO 五个 suite 的全部原始示范，\n共 {st['states']:,} 个仿真状态", "#3366aa"),
        (f"{st['success_any']:,} / {st['demos']:,}", f"都在某一步满足 BDDL 目标；\n{st['success_last']:,} 条（{100 * st['success_last'] / st['demos']:.1f}%）最后一步仍满足",
         "#2e8b57"),
        ("1–4 个子任务", f"按任务数：1 个 {m.get(1, 0)}，2 个 {m.get(2, 0)}，\n3 个 {m.get(3, 0)}，4 个 {m.get(4, 0)}", "#e0a030"),
        (f"{st['share_1_tasks']} / {st['tasks']} 个任务", "同一任务 50 条示范的子任务序列\n完全相同", "#8e44ad"),
        (f"{rr['same']} / {rr['n']} 条", "本报告在 CPU 上重跑标注器，\n事件和子任务与存档逐项相同", "#555555"),
        (f"{100 * gc['norm_vs_stop']['share_below_tol']:.1f}%", f"{gc['norm_vs_stop']['n']:,} 个可比的“抓 X”边界里，离手指停止\n"
         f"合拢不到示范长度 5% 的比例（中位差 {gc['steps_stop_to_label']['median']:.0f} 步）", "#e0a030"),
        (f"{ego['matched']:,} / {ego['demos']:,}", f"LIBERO-Ego 人手示范的捏合事件\n能对上机器人的子任务序列（{100 * ego['matched'] / ego['demos']:.1f}%）",
         "#3366aa"),
        (f"{issues['demos']} 条（{100 * issues['demos'] / st['demos']:.1f}%）", "有已知标签问题的示范：顺序不同、抓取段\n拆开、漏抓取、误判抓取、漏隐含步骤",
         "#cc4444"),
    ]
    fig, ax = plt.subplots(figsize=(15, 5.2))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, (big, small, col) in enumerate(tiles):
        r, c = divmod(i, 4)
        x, y = c + 0.04, 1 - r + 0.06
        box(ax, x, y, 0.92, 0.86, "", fc="#f7f7f7", ec=col, lw=2.2, r=0.04)
        ax.text(x + 0.46, y + 0.58, big, ha="center", va="center", fontsize=17, weight="bold", color=col, linespacing=1.15)
        ax.text(x + 0.46, y + 0.2, small, ha="center", va="center", fontsize=9.2, color="#333333", linespacing=1.4)
    ax.set_title("一页看懂：LIBERO 机器人示范的子任务标签", loc="left", fontsize=13)
    return save(fig, "fig00_key_numbers.png")


# ------------------------------------------------------------------------------------------------ fig04 dataset overview
def fig_dataset(st: dict) -> str:
    fig, axs = plt.subplots(2, 2, figsize=(14, 9.0), gridspec_kw={"hspace": 0.75, "wspace": 0.32})
    suites = C.SUITES
    y = np.arange(len(suites))[::-1]
    ylab = [f"{SUITE_LABEL[s]}（{st['suites'][s]['tasks']} 个任务）" for s in suites]
    # (a) tasks by number of subtasks, as a share of the suite's tasks
    ax = axs[0, 0]
    left = np.zeros(len(suites))
    cols = {1: "#c7d7ee", 2: "#88aadd", 3: "#3366aa", 4: "#1b3b6f"}
    ntask = np.array([st["suites"][s]["tasks"] for s in suites])
    for k in (1, 2, 3, 4):
        v = np.array([st["suites"][s]["m"].get(str(k), st["suites"][s]["m"].get(k, 0)) for s in suites])
        w = v / ntask * 100
        ax.barh(y, w, left=left, color=cols[k], label=f"{k} 个子任务（共 {st['m_tasks'].get(k, 0)} 个任务）", edgecolor="white")
        for yi, li, vi, wi in zip(y, left, v, w):
            if vi and wi >= 6:
                ax.text(li + wi / 2, yi, str(vi), ha="center", va="center", fontsize=8.5, color="white" if k > 1 else "#333")
        left += w
    ax.set_yticks(y, ylab)
    ax.set_xlim(0, 100)
    ax.set_xlabel("占本 suite 任务的比例 (%)；格子里是任务数")
    ax.set_title("(a) 每个任务切成几个子任务（按最常见的序列）", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    # (b) demos whose goal still holds at the last step
    ax = axs[0, 1]
    fin = np.array([st["suites"][s]["success_last"] for s in suites])
    n = np.array([st["suites"][s]["demos"] for s in suites])
    ax.barh(y, fin / n * 100, color=C.C_GOOD, label="最后一步仍满足目标")
    ax.barh(y, (n - fin) / n * 100, left=fin / n * 100, color="#a8d5b9", label="某一步满足过、最后一步不满足")
    for yi, f_, n_ in zip(y, fin, n):
        ax.text(95.08, yi, f"{f_:,}/{n_:,}", va="center", fontsize=8.5, color="white")
    ax.set_xlim(95, 100)
    ax.set_yticks(y, [SUITE_LABEL[s] for s in suites])
    ax.set_xlabel("示范占比 (%)（横轴从 95% 开始）")
    ax.set_title(f"(b) 全部示范都在某一步达成目标；{st['success_any'] - st['success_last']} 条最后一步不满足", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    # (c) subtask families, as a share of the suite's subtasks
    ax = axs[1, 0]
    left = np.zeros(len(suites))
    tot = np.array([sum(st["suites"][s]["families"].values()) for s in suites])
    for fam in ("grasp", "place", "articulation", "implicit"):
        v = np.array([st["suites"][s]["families"].get(fam, 0) for s in suites])
        w = v / tot * 100
        ax.barh(y, w, left=left, color=FAMILY_COLOR[fam], label=f"{FAMILY_ZH[fam]}：{st['families'].get(fam, 0):,}",
                edgecolor="white")
        for yi, li, vi, wi in zip(y, left, v, w):
            if wi >= 9:
                ax.text(li + wi / 2, yi, f"{vi:,}", ha="center", va="center", fontsize=8, color="white")
        left += w
    ax.set_yticks(y, [f"{SUITE_LABEL[s]}（{t:,} 个）" for s, t in zip(suites, tot)])
    ax.set_xlim(0, 100)
    ax.set_xlabel("占本 suite 子任务的比例 (%)；格子里是个数")
    ax.set_title(f"(c) {st['subtasks_total']:,} 个子任务按类型（全部示范合计）", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    # (d) goal predicate types
    ax = axs[1, 1]
    order = ["in", "on", "close", "turnon", "open", "turnoff"]
    v = [st["pred_types"].get(p, 0) for p in order]
    colors = [C.C_PLACE, C.C_PLACE, C.C_ART, C.C_ART, C.C_ART, C.C_ART]
    ax.bar(range(len(order)), v, color=colors)
    for i, vi in enumerate(v):
        ax.text(i, vi + 1, str(vi), ha="center", fontsize=8.5)
    ax.set_xticks(range(len(order)), ["In", "On", "Close", "TurnOn", "Open", "TurnOff"])
    ax.set_ylabel("谓词个数")
    zero = st["pred_true_at_start"]
    ax.set_title(f"(d) {st['tasks']} 个任务的 BDDL 目标里共 {st['pred_total']} 个谓词", loc="left")
    ax.text(0.98, 0.95, f"开始时就已成立、不算子任务的：\n{len(zero)} 个任务里的 TurnOn(炉子)\n（KITCHEN_SCENE8，炉子一开始就是开的）",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.2, color="#555555")
    return save(fig, "fig04_dataset.png")


# ------------------------------------------------------------------------------------------------ fig05 sequence consistency
CAUSE = [("top", "和本任务多数示范相同", "#88aadd"),
         ("order_temporary_loss", "顺序翻转：谓词达成后中途断了，稳定时刻变晚", C.C_BAD),
         ("order_first_true", "顺序不同：谓词第一次成立就在后面", "#f0a0a0"),
         ("grasp_missing", "漏了“抓 X”（指垫没同时接触、抬高 < 2 cm）", C.C_GRASP),
         ("implicit_missing", "漏了隐含步骤", C.C_IMPL)]

SHORT_TASK = {
    "KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf": "LIBERO-90 K9 平底锅放到架子下层（2 段，一半漏了抓取）",
    "LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray": "LIBERO-90 L4 右碗叠左碗再放托盘（4 段）",
    "LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray": "LIBERO-90 L4 左碗叠右碗再放托盘（4 段）",
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate":
        "LIBERO-10 L6 白杯放盘子、布丁放盘子右边（4 段）",
    "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it": "LIBERO-90 K1 开上层抽屉放碗（3 段）",
    "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove": "LIBERO-10 K8 两个摩卡壶放炉子上（4 段）",
    "LIVING_ROOM_SCENE3_pick_up_the_ketchup_and_put_it_in_the_tray": "LIBERO-90 L3 番茄酱放托盘（2 段）",
    "open_the_top_drawer_and_put_the_bowl_inside": "Goal 开上层抽屉放碗（3 段，含隐含步骤）",
}


def fig_consistency(st: dict) -> str:
    # The frying-pan task is a 25:25 tie; the tie-break made the sequence without the grasp the "most common" one.
    # For the figure the demos with the grasp count as the task's structure and the others as missed grasps.
    vt = {}
    for t, v in st["variant_by_task"].items():
        v = dict(v)
        if "grasp_extra" in v:
            v["top"], v["grasp_missing"] = v.pop("grasp_extra"), v.get("top", 0) + v.get("grasp_missing", 0)
        vt[t] = v
    tasks = sorted(vt, key=lambda t: vt[t].get("top", 0))
    fig, ax = plt.subplots(figsize=(13, 4.8))
    y = np.arange(len(tasks))
    left = np.zeros(len(tasks))
    for key, lab, col in CAUSE:
        v = np.array([vt[t].get(key, 0) for t in tasks])
        tot = int(v.sum())
        ax.barh(y, v, left=left, color=col, edgecolor="white", label=f"{lab}（{tot}）" if key != "top" else lab)
        for yi, li, vi in zip(y, left, v):
            if vi:
                ax.text(li + vi / 2, yi, str(vi), ha="center", va="center", fontsize=8, color="white" if key != "top" else "#222")
        left += v
    ax.set_yticks(y, [SHORT_TASK.get(t, t) for t in tasks], fontsize=8.5)
    ax.set_xlabel("示范条数（每个任务 50 条）")
    ax.set_xlim(0, 50)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title(f"子任务序列的一致性：{st['share_1_tasks']}/{st['tasks']} 个任务 50 条示范完全一致；"
                 f"下面是其余 {len(tasks)} 个任务，不一致的示范按原因着色", loc="left")
    return save(fig, "fig05_consistency.png")


# ------------------------------------------------------------------------------------------------ fig06 timing
def fig_timing(st: dict) -> str:
    dur = collections.defaultdict(list)
    grasp_frac, last_frac, tail = [], [], []
    for suite, task in C.tasks():
        lab = C.label(suite, task)
        seqs = C.sequences(suite, task)
        top = seqs.most_common(1)[0][0]
        for d in lab["demos"].values():
            for s in d["subtasks"]:
                fam = "implicit" if s["source"] == "implicit" else C.kind(s["name"])
                dur[fam].append((s["end"] - s["start"]) / C.HZ)
            if d["subtasks"]:
                last_frac.append(d["subtasks"][-1]["end"] / d["T"])
                tail.append(d["T"] - d["subtasks"][-1]["end"])
            if len(top) == 2 and C.kind(top[0]) == "grasp" and C.seq(d) == top:
                grasp_frac.append(d["subtasks"][0]["end"] / d["T"])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"wspace": 0.32, "width_ratios": [1.25, 1.2, 1]})
    ax = axs[0]
    fams = ["grasp", "place", "articulation", "implicit"]
    bp = ax.boxplot([dur[f] for f in fams], vert=False, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(color="black"))
    for patch, f in zip(bp["boxes"], fams):
        patch.set_facecolor(FAMILY_COLOR[f])
        patch.set_alpha(0.75)
    for i, f in enumerate(fams):
        ax.text(np.percentile(dur[f], 95) + 0.3, i + 1, f"中位 {np.median(dur[f]):.1f} s（n={len(dur[f]):,}）", va="center",
                fontsize=8.2)
    ax.set_yticks(range(1, 5), ["抓 X\n（伸手 + 抓住）", "放 X 到 Y\n（搬运 + 放下）", "开关类", "隐含步骤"])
    ax.invert_yaxis()
    ax.set_xlabel("子任务时长 (s)；箱体 25–75%，须 5–95%")
    ax.set_xlim(0, 13)
    ax.set_title("(a) 各类子任务多长", loc="left")
    ax = axs[1]
    bins = np.linspace(0, 1, 41)
    ax.hist(grasp_frac, bins=bins, color=C.C_GRASP, alpha=0.85, label=f"“抓 X”的结束点（{len(grasp_frac):,} 条两段式示范）")
    ax.hist(last_frac, bins=bins, color=C.C_PLACE, alpha=0.7, label=f"最后一个子任务的结束点（全部 {len(last_frac):,} 条）")
    ax.axvline(np.median(grasp_frac), color="#8a5a00", ls="--", lw=1)
    ax.axvline(np.median(last_frac), color="#1b3b6f", ls="--", lw=1)
    ax.text(np.median(grasp_frac), ax.get_ylim()[1] * 0.92, f" 中位 {np.median(grasp_frac):.2f}", fontsize=8, color="#8a5a00")
    ax.text(np.median(last_frac), ax.get_ylim()[1] * 0.92, f"中位 {np.median(last_frac):.2f} ", fontsize=8, color="#1b3b6f",
            ha="right")
    ax.set_xlabel("边界位置 / 示范长度")
    ax.set_ylabel("示范数")
    ax.set_title("(b) 边界落在示范的哪里", loc="left")
    ax.legend(frameon=False, fontsize=7.8, loc="center left", bbox_to_anchor=(0.0, 0.6))
    ax = axs[2]
    tail = np.array(tail)
    b = np.arange(0, 31)
    ax.hist(np.clip(tail, 0, 30), bins=b, color="#999999", edgecolor="white")
    ax.set_xlabel("目标完成后还录了几步（≥ 30 的并到最后一格）")
    ax.set_ylabel("示范数")
    ax.set_title(f"(c) 完成后的尾巴：中位 {np.median(tail):.0f} 步，5–95% 在 "
                 f"{np.percentile(tail, 5):.0f}–{np.percentile(tail, 95):.0f} 步", loc="left")
    return save(fig, "fig06_timing.png")


# ------------------------------------------------------------------------------------------------ fig07 progress labels
PROGRESS_TASKS = [
    ("libero_goal", "turn_on_the_stove"),
    ("libero_spatial", "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"),
    ("libero_10", "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it"),
    ("libero_10", "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket"),
]


def progress(T: int, subtasks: list[dict]) -> np.ndarray:
    """Same definition as embodied_icl/eicl/libero_subtasks.progress_from_subtasks (re-implemented here so the
    report does not import the labeler for plotting)."""
    p = np.zeros(T, dtype=np.float32)
    M = len(subtasks)
    for k, s in enumerate(subtasks):
        a, b = s["start"], s["end"]
        if b > a:
            p[a:b] = (k + (np.arange(a, b) - a) / (b - a)) / M
    if subtasks:
        p[subtasks[-1]["end"]:] = 1.0
    return p


def fig_progress() -> str:
    import textwrap

    from style import subtask_short

    fig, axs = plt.subplots(1, 4, figsize=(16, 4.3), sharey=True, gridspec_kw={"wspace": 0.2})
    for ax, (suite, task) in zip(axs, PROGRESS_TASKS):
        lab = C.label(suite, task)
        top = C.sequences(suite, task).most_common(1)[0][0]
        ends = collections.defaultdict(list)
        for d in lab["demos"].values():
            p = progress(d["T"], d["subtasks"])
            ax.plot(np.arange(d["T"]) / C.HZ, p, color=C.C_PLACE, alpha=0.2, lw=0.8)
            if C.seq(d) == top:
                for k, s in enumerate(d["subtasks"]):
                    ends[k].append(s["end"] / C.HZ)
        for k, name in enumerate(top):
            med = np.median(ends[k])
            ax.axvline(med, color=C.C_BAD, ls="--", lw=0.8)
            ax.text(med, 1.03 + 0.09 * (k % 2), subtask_short(name), color=C.C_BAD, fontsize=8, ha="center", va="bottom")
        wrapped = "\n".join(textwrap.wrap(f"{SUITE_LABEL[suite]}：{lab['language']}", 34))
        ax.set_title(f"{wrapped}\n（{len(top)} 个子任务，50 条示范）", fontsize=8.8,
                     fontweight="normal", pad=34, loc="left")
        ax.set_xlabel("时间 (s)")
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axs[0].set_ylabel("进度标签 p_t")
    fig.suptitle("进度标签：p_t = (已完成的子任务数 + 当前子任务内的时间比例) / 子任务总数；红线是各子任务结束时间的中位数",
                 x=0.06, ha="left", y=1.16, fontsize=11, fontweight="bold")
    return save(fig, "fig07_progress.png")


# ------------------------------------------------------------------------------------------------ fig08 gallery
GALLERY = [
    ("libero_spatial", "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"),
    ("libero_object", "pick_up_the_alphabet_soup_and_place_it_in_the_basket"),
    ("libero_goal", "push_the_plate_to_the_front_of_the_stove"),
    ("libero_goal", "put_the_wine_bottle_on_the_rack"),
    ("libero_10", "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it"),
    ("libero_10", "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket"),
    ("libero_90", "KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it"),
    ("libero_90", "LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray"),
]


GALLERY_NOTE = {("libero_goal", "put_the_wine_bottle_on_the_rack"): "（这一条的“抓酒瓶”结束点是误判，见图 11 g）"}


def fig_gallery() -> str:
    ncol = 5
    fig, axs = plt.subplots(len(GALLERY), ncol, figsize=(13, 2.95 * len(GALLERY)),
                            gridspec_kw={"hspace": 0.62, "wspace": 0.04})
    for r, (suite, task) in enumerate(GALLERY):
        lab = C.label(suite, task)
        d = lab["demos"]["demo_0"]
        marks = [(0, "开始", None)] + [(min(s["end"], d["T"] - 1), subtask_zh(s["name"]), s) for s in d["subtasks"]]
        with h5py.File(C.h5_path(suite, task), "r") as h5:
            for c in range(ncol):
                ax = axs[r, c]
                ax.set_xticks([])
                ax.set_yticks([])
                if c >= len(marks):
                    ax.axis("off")
                    continue
                t, name, s = marks[c]
                ax.imshow(frame(h5, "demo_0", t))
                col = "#555555" if s is None else FAMILY_COLOR["implicit" if s["source"] == "implicit" else C.kind(s["name"])]
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color(col)
                    sp.set_linewidth(2.5)
                ax.set_title(("" if s is None else f"{c}. ") + f"{name}\nt = {t}（{t / C.HZ:.1f} s）", fontsize=8.6,
                             color=col, fontweight="normal")
        axs[r, 0].text(0, 1.38, f"{SUITE_LABEL[suite]}：{lab['language']}" + ("" if lab["xml_reset"] else "（没用示范自己的 XML 重置）")
                       + GALLERY_NOTE.get((suite, task), ""),
                       transform=axs[r, 0].transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom",
                       color=C.C_BAD if (suite, task) in GALLERY_NOTE else "black")
    fig.legend(handles=[Patch(color=FAMILY_COLOR[f], label=FAMILY_ZH[f]) for f in ("grasp", "place", "articulation")],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.925), fontsize=9.5)
    fig.suptitle("关键帧画廊：每个任务 demo_0 在开始和每个子任务结束时的画面（边框颜色 = 子任务类型）",
                 x=0.06, ha="left", y=0.94, fontsize=12, fontweight="bold")
    return save(fig, "fig08_gallery.png")


# ------------------------------------------------------------------------------------------------ fig10 gripper check
CAT = [("within", "离手指停止合拢 < 5% 示范长度", C.C_GOOD),
       ("late_contact", "手指停在物体上，\n标签判定（双指垫接触或抬起）更晚", C.C_GRASP),
       ("regrasp", "子任务里闭合不止一次\n（多数是第一次没抓住，见 4.3）", C.C_BAD),
       ("closed_empty", "手指在标签之前已合到 < 1 cm", "#8c564b"),
       ("other", "子任务开始后没有新的闭合指令", "#bbbbbb")]


def fig_gripper(gc: dict) -> str:
    F = gc["row_fields"]
    rows = [dict(zip(F, r)) for r in gc["rows"]]
    fig = plt.figure(figsize=(15, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.45, wspace=0.55, width_ratios=[1.35, 1])
    ax = fig.add_subplot(gs[0, :])
    a = np.array([r["end_fixed"] - r["close_first"] for r in rows if r["close_first"] is not None])
    b = np.array([r["end_fixed"] - r["stop"] for r in rows if r["stop"] is not None])
    bins = np.arange(-10, 62, 1)
    ax.hist(np.clip(a, -10, 60), bins=bins, color="#bbbbbb", label=f"标签 − 闭合指令（中位 {np.median(a):.0f} 步）")
    ax.hist(np.clip(b, -10, 60), bins=bins, color=C.C_GRASP, alpha=0.8, label=f"标签 − 手指停止合拢（中位 {np.median(b):.0f} 步）")
    ax.axvline(0, color="#333333", lw=0.8)
    ax.set_xlabel("“抓 X”结束点减去夹爪事件（原始步，20 Hz；≥ 60 的并到最后一格）")
    ax.set_ylabel("抓取子任务数")
    ax.set_title(f"(a) {gc['grasp_subtasks']:,} 个“抓 X”边界和夹爪的时间差", loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax = fig.add_subplot(gs[1, 0])
    cats = gc["categories_all"]
    tot = sum(cats.values())
    y = np.arange(len(CAT))[::-1]
    for yi, (k, lab, col) in zip(y, CAT):
        v = cats.get(k, 0)
        ax.barh(yi, v, color=col)
        ax.text(v + 60, yi, f"{v:,}（{100 * v / tot:.1f}%）", va="center", fontsize=8.5)
    ax.set_yticks(y, [lab for _, lab, _ in CAT], fontsize=8.5)
    ax.set_xlim(0, tot * 1.1)
    ax.set_xlabel("抓取子任务数")
    ax.set_title("(b) 按 CapPro M2 的口径分类（全部 130 个任务）", loc="left")
    ax = fig.add_subplot(gs[1, 1])
    sh = gc["split_hold"]
    shifts = [r["end"] - r["end_fixed"] for r in rows if r["end"] != r["end_fixed"]]
    ax.hist(shifts, bins=np.arange(0, 110, 10), color=C.C_BAD, edgecolor="white")
    ax.set_xlabel("边界晚了多少步")
    ax.set_ylabel("示范数")
    ax.set_xlim(0, 105)
    ax.set_ylim(0, max(np.histogram(shifts, bins=np.arange(0, 110, 10))[0]) * 1.9)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_title(f"(c) 抓取段被拆开：{sh['demos']} 条示范", loc="left")
    ax.text(0.02, 0.97, f"{sh['tasks']} 个任务；中位晚 {sh['shift_steps']['median']:.0f} 步。其中 {sh['in_cappro_episodes']} 条在 "
            f"CapPro 训练集，\nCapPro 已修正（{sh['cappro_corrections_found_here']}/{sh['cappro_corrections']} 对上）；"
            f"其余 {sh['demos'] - sh['in_cappro_episodes']} 条在存档标签里未修正",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5)
    return save(fig, "fig09_gripper_check.png")
