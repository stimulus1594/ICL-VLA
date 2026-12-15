"""Figures that explain the method: pipeline, worked examples from re-run signals, edge cases."""

from __future__ import annotations

import functools
import json

import h5py
import numpy as np

import common as C
from style import (FAMILY_COLOR, arrow, box, frame, lanes, obj_zh, plt, runs, save, seconds_axis, segbar,
                   subtask_zh)


@functools.lru_cache(maxsize=None)
def sig(suite: str, task: str, demo: str) -> dict:
    p = C.CACHE / "signals" / f"{suite}__{task}__{demo}.npz"
    if not p.exists():
        p = C.CACHE / "signals_audit" / f"{suite}__{task}__{demo}.npz"
    z = np.load(p)
    out = {k: z[k] for k in z.files if k != "meta"}
    out["meta"] = json.loads(str(z["meta"]))
    return out


def close_cmd(s) -> np.ndarray:
    return s["actions"][:, 6] > 0


def vmark(axes, ts, color="#444444"):
    for ax in axes:
        for t in ts:
            ax.axvline(t, color=color, ls="--", lw=0.9, zorder=5)


# ------------------------------------------------------------------------------------------------ fig01 pipeline
def fig_pipeline(st: dict) -> str:
    fig, ax = plt.subplots(figsize=(16, 7.4))
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    hd = dict(fs=10.5, weight="bold", color="white")
    # column A: input
    box(ax, 0.1, 6.6, 3.5, 0.7, "① 输入：一条原始示范", fc="#555555", **hd)
    items_a = [("states  [T × D]\n每一步的完整仿真状态（qpos、qvel 等）", "#eeeeee"),
               ("model_file\n录制时的 MuJoCo 模型；柜子、架子这类\n固定家具的位姿只存在这里", "#eeeeee"),
               ("BDDL 目标（任务定义文件）\n例：(In akita_black_bowl_1\n      wooden_cabinet_1_top_region)", "#eeeeee"),
               ("actions、obs 图像\n不参与打标签，只用于核对和画图", "#f6f6f6")]
    for i, (t, c) in enumerate(items_a):
        box(ax, 0.1, 5.25 - i * 1.45, 3.5, 1.25, t, fc=c, fs=8.6)
    # column B: per-step reading
    box(ax, 4.1, 6.6, 4.3, 0.7, "② 逐步读仿真（不重放动作）", fc="#555555", **hd)
    box(ax, 4.1, 5.55, 4.3, 0.9, "先用这条示范自己的 model_file 重置环境\nreset_from_xml_string(model_file)", fc="#eeeeee",
        fs=8.6)
    box(ax, 4.1, 4.5, 4.3, 0.9, "对 t = 0 … T−1：set_state_from_flattened(states[t])\n+ forward()，然后 StepLabeler 读三类布尔信号",
        fc="#eeeeee", fs=8.6)
    sig_items = [("目标谓词：BDDL 里的 In / On / Open / Close /\nTurnOn / TurnOff，调用 LIBERO 自己的判定", C.C_PLACE),
                 ("抓取标志（每个被 On/In 移动的物体）：两个指垫\n都接触；或抬高 > 2 cm 且（离末端 < 12 cm，或\n夹爪闭合且 < 25 cm，或碰到任一夹爪部件）", C.C_GRASP),
                 ("隐含状态：目标没提到的每个抽屉、门、开关\n的 Open / TurnOn 取值", C.C_IMPL)]
    for i, (t, c) in enumerate(sig_items):
        h = 1.15 if i == 1 else 0.95
        y = [3.35, 2.05, 0.95][i]
        box(ax, 4.1, y, 4.3, h, t, fc="white", ec=c, lw=2.0, fs=8.4)
    # column C: rules
    box(ax, 8.9, 6.6, 4.4, 0.7, "③ 从信号到子任务（每条示范）", fc="#555555", **hd)
    rules = [("目标谓词的完成时刻 = 从这一步起一直为真到结束\n（开始时就为真的谓词不算子任务）", C.C_PLACE),
             ("On/In(X, Y) 拆成两段：“抓 X”结束于放置完成前\n最后一段抓取的开始（抓取段 ≥ 3 步，间隙 ≤ 10 步\n合并）；“放 X”结束于谓词完成", C.C_GRASP),
             ("隐含步骤：首末两步取值不同，在最后一个目标完成\n之前稳定下来，且同一任务 ≥ 60% 的示范都有", C.C_IMPL),
             (f"目标达成后又失去（{st['success_any'] - st['success_last']} 条）：完成时刻取第一次\n全部为真的那一段的开头", "#888888"),
             ("按结束时刻排序、首尾相接 → 子任务 [start, end)", "#333333")]
    ys = [5.5, 4.05, 2.85, 1.75, 0.95]
    hs = [0.95, 1.25, 1.0, 0.9, 0.6]
    for (t, c), y, h in zip(rules, ys, hs):
        box(ax, 8.9, y, 4.4, h, t, fc="white", ec=c, lw=2.0, fs=8.4)
    # column D: output
    box(ax, 13.8, 6.6, 2.5, 0.7, "④ 输出", fc="#555555", **hd)
    outs = ["每条示范的子任务\n{name, start, end, source}\n例：grasp akita_black_bowl_1",
            "进度标签\np_t = (k + 段内比例) / M", "关键帧联系表\n（每个任务 demo_0）",
            "下游：CapPro 阶段和描述、\ncritic 的真值进度、\nLIBERO-Ego 人手对齐、\n论文附录 B"]
    for i, t in enumerate(outs):
        h = 1.3 if i in (0, 3) else 1.0
        y = [5.2, 4.0, 2.8, 1.25][i]
        box(ax, 13.8, y, 2.5, h, t, fc="#eef3fa" if i < 3 else "#f4f4f4", fs=8.4)
    for x0, x1 in [(3.65, 4.05), (8.45, 8.85), (13.35, 13.75)]:
        arrow(ax, x0, 3.9, x1, 3.9, lw=2.2)
    run = st["labeler_run"]
    ax.text(0.1, 0.35, f"整条流程只读仿真状态，动作不重放，所以 MuJoCo 重放会漂移的问题不影响标签。{st['tasks']} 个任务、"
            f"{st['demos']:,} 条示范、{st['states']:,} 个状态，{run['workers']} 个进程 {run['seconds']} 秒跑完"
            "（embodied_icl/logs/libero_subtasks_full.log）。", fontsize=9, color="#333333")
    ax.set_title("子任务标签怎么来的：读回每一步的仿真状态，计算 BDDL 目标谓词和抓取标志，再按规则切段",
                 loc="left", fontsize=12)
    return save(fig, "fig01_pipeline.png")


# ------------------------------------------------------------------------------------------------ fig02 worked example
MAIN = ("libero_goal", "open_the_top_drawer_and_put_the_bowl_inside", "demo_0")


def fig_main_example() -> str:
    suite, task, demo = MAIN
    s = sig(*MAIN)
    m = s["meta"]
    T = len(s["width"])
    subs = m["subtasks"]
    ends = [x["end"] for x in subs]
    cc = close_cmd(s)
    t_close = next(t for t in range(1, T) if cc[t] and not cc[t - 1])
    j = m["moved"].index("akita_black_bowl_1")
    a_open = m["aux"].index(["open", "wooden_cabinet_1_top_region"])
    drawer = -s["qpos__wooden_cabinet_1_top_region"][:, 0] * 100  # pulled-out distance in cm
    thr = -max(m["art_joints"]["wooden_cabinet_1_top_region"]["default_open_ranges"]) * 100

    fig = plt.figure(figsize=(14, 13.4))
    gs = fig.add_gridspec(7, 6, height_ratios=[2.15, 0.95, 0.95, 1.05, 1.75, 0.55, 0.62], hspace=0.42, wspace=0.05)
    keys = [(0, "开始"), (ends[0], "抽屉拉开 ≥ 14 cm\n= 隐含步骤结束"), (t_close, "发出夹爪闭合指令"),
            (ends[1], "两个指垫碰到碗\n= “抓碗”结束"), (ends[2], "碗在抽屉里，In 成立\n= “放进”结束"), (T - 1, "示范最后一帧")]
    with h5py.File(C.h5_path(suite, task), "r") as h5:
        for i, (t, lab) in enumerate(keys):
            a = fig.add_subplot(gs[0, i])
            a.imshow(frame(h5, demo, t))
            a.set_xticks([])
            a.set_yticks([])
            a.set_title(f"t = {t}（{t / C.HZ:.1f} s）\n{lab}", fontsize=9, fontweight="normal")
    axes = [fig.add_subplot(gs[r, :]) for r in range(1, 6)]
    for a in axes[1:]:
        a.sharex(axes[0])
    for a in axes[:-1]:
        a.tick_params(axis="x", labelbottom=False)
    x = np.arange(T)
    # drawer
    ax = axes[0]
    ax.plot(x, drawer, color=C.C_IMPL, lw=1.6)
    ax.axhline(thr, color=C.C_IMPL, ls=":", lw=1)
    ax.text(T * 0.62, thr - 1.2, f"Open 判定线：拉出 {thr:.0f} cm（LIBERO 的阈值）", ha="center", va="top", fontsize=8,
            color=C.C_IMPL)
    ax.set_ylabel("上层抽屉\n拉出 (cm)")
    ax.set_ylim(-1, 18)
    seconds_axis(ax, T)
    ax.set_title("逐步信号（横轴是示范里的第几步；虚线是三个子任务的结束点）", loc="left")
    # gripper
    ax = axes[1]
    ax.plot(x, s["width"] * 100, color="#444444", lw=1.4, label="两指张开宽度")
    for a_, b_ in runs(cc):
        ax.axvspan(a_, b_, color=C.C_GRASP, alpha=0.15, lw=0)
    ax.axhline(7.0, color="#888888", ls=":", lw=0.9)
    ax.text(3, 6.6, "两指宽度 < 7 cm 算“夹爪闭合”", fontsize=7.5, color="#666666", va="top")
    ax.text(t_close + 22, 3.0, "浅橙色区间：动作里的闭合指令", fontsize=7.8, color="#a06a00")
    ax.set_ylabel("夹爪 (cm)")
    ax.set_ylim(0, 9.5)
    # bowl
    ax = axes[2]
    ax.plot(x, s["dz"][:, j] * 100, color=C.C_GRASP, lw=1.5, label="碗比初始高度抬高")
    ax.plot(x, s["dist"][:, j] * 100, color="#3a7f9f", lw=1.3, label="碗到末端的距离")
    ax.axhline(2, color=C.C_GRASP, ls=":", lw=0.9)
    ax.axhline(12, color="#3a7f9f", ls=":", lw=0.9)
    ax.text(3, 3.0, "2 cm", fontsize=7.5, color=C.C_GRASP)
    ax.text(3, 13.0, "12 cm", fontsize=7.5, color="#3a7f9f")
    ax.set_ylabel("碗 (cm)")
    ax.set_ylim(-2, 45)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=8)
    # boolean lanes
    ax = axes[3]
    g_runs = [tuple(r) for r in m["grasp_runs"]["akita_black_bowl_1"]]
    lanes(ax, T, [
        ("两个指垫都接触碗", s["pad"][:, j], "#c98a1a"),
        ("夹爪任一部件接触碗", s["contact"][:, j], "#e8c27a"),
        ("碗抬高 > 2 cm", s["lifted"][:, j], "#e8c27a"),
        ("抓取标志（规则合成）", s["grasps"][:, j], C.C_GRASP),
        ("抓取段（≥3 步，间隙 ≤10 步合并）", [tuple(r) for r in g_runs], C.C_GRASP),
        ("目标 In(碗, 上层抽屉)", s["preds"][:, 0], C.C_PLACE),
        ("隐含 Open(上层抽屉)", s["aux"][:, a_open], C.C_IMPL),
    ])
    # subtask bar
    ax = axes[4]
    segbar(ax, subs, T, fs=9.5)
    ax.set_yticks([0], ["子任务"])
    ax.set_ylim(-0.5, 0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("步（t）")
    ax.text(subs[-1]["end"] + (T - subs[-1]["end"]) / 2, 0, "完成后", ha="center", va="center", fontsize=8.5,
            color="#555555")
    vmark(axes, ends)
    lab_all = C.label(suite, task)
    n_impl = sum(any(x["source"] == "implicit" for x in d["subtasks"]) for d in lab_all["demos"].values())
    for k, t in enumerate(ends):
        ax.text(t, 0.62, "①②③"[k], ha="center", va="bottom", fontsize=11, color="#222222", clip_on=False)
    notes = fig.add_subplot(gs[6, :])
    notes.axis("off")
    txt = [f"① 隐含步骤的结束：抽屉取值首末两步不同，在目标完成之前稳定下来；本任务 {n_impl}/{len(lab_all['demos'])} 条"
           f"示范都有（门槛 60%）。BDDL 目标里只有 In(碗, 上层抽屉)，没有“打开抽屉”",
           "② “抓碗”的结束：放置完成之前最后一段抓取的开始，也就是两个指垫刚碰到碗的那一步，比闭合指令晚 "
           f"{ends[1] - t_close} 步（手指合拢的时间）",
           "③ “放进抽屉”的结束：目标谓词 In(碗, 上层抽屉) 从这一步起一直为真到示范结束；之后的 "
           f"{T - ends[2]} 步是“完成后”，进度记为 1"]
    for k, t_ in enumerate(txt):
        notes.text(0.0, 0.9 - k * 0.36, t_, fontsize=9, va="top", ha="left", transform=notes.transAxes)
    fig.suptitle(f"一条示范怎么切：libero_goal「{m['task'].replace('_', ' ')}」{demo}，共 {T} 步（{T / C.HZ:.1f} s）",
                 x=0.06, ha="left", y=0.93, fontsize=12.5, fontweight="bold")
    return save(fig, "fig02_worked_example.png")


# ------------------------------------------------------------------------------------------------ fig03 two more examples
MORE = [("libero_10", "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it", "demo_0"),
        ("libero_10", "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
         "demo_0")]


def _example_block(fig, gs_rows, spec, ncols=5, title=""):
    suite, task, demo = spec
    s = sig(*spec)
    m = s["meta"]
    T = len(s["width"])
    subs = m["subtasks"]
    marks = [(0, "开始")] + [(x["end"], subtask_zh(x["name"])) for x in subs]
    with h5py.File(C.h5_path(suite, task), "r") as h5:
        for i, (t, lab) in enumerate(marks[:ncols]):
            a = fig.add_subplot(gs_rows[0][i])
            a.imshow(frame(h5, demo, min(t, T - 1)))
            a.set_xticks([])
            a.set_yticks([])
            a.set_title(f"t = {t}  {lab}" + ("（结束）" if i else ""), fontsize=8.8, fontweight="normal")
            if i == 0:
                a.text(0, 1.2, title, transform=a.transAxes, fontsize=10.5, fontweight="bold", ha="left", va="bottom")
    ax = fig.add_subplot(gs_rows[1])
    items = []
    for i, g in enumerate(m["goal"]):
        items.append((f"目标 {g[0]}({', '.join(obj_zh(v) for v in g[1:])})", s["preds"][:, i],
                      C.C_ART if g[0] in ("turnon", "open", "close", "turnoff") else C.C_PLACE))
    for j, o in enumerate(m["moved"]):
        items.append((f"抓取标志：{obj_zh(o)}", s["grasps"][:, j], C.C_GRASP))
    items.append(("动作里的夹爪闭合指令", close_cmd(s), "#bbbbbb"))
    lanes(ax, T, items)
    vmark([ax], [x["end"] for x in subs])
    seconds_axis(ax, T)
    ax2 = fig.add_subplot(gs_rows[2], sharex=ax)
    ax.tick_params(axis="x", labelbottom=False)
    segbar(ax2, subs, T, fs=8.5)
    ax2.set_yticks([0], ["子任务"])
    ax2.set_ylim(-0.5, 0.5)
    ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax2.set_xlabel("步（t）")
    vmark([ax2], [x["end"] for x in subs])
    return s


def fig_more_examples() -> str:
    fig = plt.figure(figsize=(14, 13.6))
    outer = fig.add_gridspec(2, 1, hspace=0.36)
    titles = ["A. 开关类目标 + 抓放：libero_10「turn on the stove and put the moka pot on it」demo_0\n"
              "    TurnOn(炉子) 自己是一个子任务，结束于旋钮转过 0.5 rad（LIBERO 的阈值）的那一步",
              "B. 两个物体、四个子任务：libero_10「put the white mug on the plate and put the chocolate pudding "
              "to the right of the plate」demo_0\n    每个 On 目标各拆成“抓”和“放”两段，按结束时刻排成一串"]
    for b, (spec, title) in enumerate(zip(MORE, titles)):
        inner = outer[b].subgridspec(3, 5, height_ratios=[1.9, 1.25, 0.42], hspace=0.42, wspace=0.05)
        _example_block(fig, ([inner[0, i] for i in range(5)], inner[1, :], inner[2, :]), spec, title=title)
    return save(fig, "fig03_more_examples.png")


# ------------------------------------------------------------------------------------------------ fig09 edge cases
def _panel(ax, spec, items, bars, title, marks=(), xlim=None):
    s = sig(*spec)
    T = len(s["width"])
    n_it = len(items)
    allitems = items + [(lab, [], "white") for lab, _ in bars]
    lanes(ax, T, allitems, fs=8)
    for i, (lab, subs) in enumerate(bars):
        segbar(ax, subs, T, y=len(bars) - 1 - i, h=0.7, fs=7.6, label=True, short=True, min_label_frac=0.06)
    for t, col in marks:
        ax.axvline(t, color=col, ls="--", lw=0.9)
    ax.set_title(title, loc="left", fontsize=9.2, fontweight="normal", linespacing=1.35)
    ax.set_xlabel("步（t）", fontsize=8.5)
    if xlim:
        ax.set_xlim(*xlim)
    return s, n_it


def _relabel_first_true(spec) -> list[dict]:
    """Subtasks with every goal predicate timed at its first true step (what the demo did, for the comparison bar)."""
    s = sig(*spec)
    m = s["meta"]
    G, T = m["goal"], len(s["width"])
    first = m["pred_first_true"]
    ev = []
    for i, g in enumerate(G):
        if m["pred_done"][i] in (None, 0):
            continue
        d = first[i]
        if g[0] in ("on", "in") and g[1] in m["grasp_runs"]:
            rr = [r for r in m["grasp_runs"][g[1]] if r[0] < d]
            if rr:
                ev.append((rr[-1][0], f"grasp {g[1]}", "grasp"))
        ev.append((d, " ".join(g), "goal"))
    ev += [(e[0], e[1], e[2]) for e in m["events"] if e[2] == "implicit" and e[1] in m["canonical_implicit"]]
    ev.sort(key=lambda e: e[0])
    out, st = [], 0
    for e, name, src in ev:
        out.append({"name": name, "start": st, "end": max(e, st), "source": src})
        st = max(e, st)
    return out


def fig_edge_cases(st: dict, gc: dict, audit: dict) -> str:
    fig, axs = plt.subplots(4, 2, figsize=(15, 17.0), gridspec_kw={"hspace": 0.72, "wspace": 0.3})
    vc, vt = st["variant_causes"], st["variant_by_task"]
    # (a) a short dropout of a goal predicate flips the order
    spec = ("libero_10", "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
            "demo_2")
    s = sig(*spec)
    m = s["meta"]
    mi, pi_ = m["moved"].index("porcelain_mug_1"), m["moved"].index("chocolate_pudding_1")
    rr = runs(s["preds"][:, 0])
    gaps = [(a[1], b[0] - a[1]) for a, b in zip(rr, rr[1:])]
    _panel(axs[0, 0], spec,
           [("On(白杯, 盘子)", s["preds"][:, 0], C.C_PLACE), ("On(布丁, 盘子右边)", s["preds"][:, 1], C.C_PLACE),
            ("抓取标志：白杯", s["grasps"][:, mi], C.C_GRASP), ("抓取标志：布丁", s["grasps"][:, pi_], C.C_GRASP)],
           [("现在的标签", m["subtasks"]), ("按首次为真排", _relabel_first_true(spec))],
           f"(a) 谓词中途断了 {gaps[-1][1]} 步 → 顺序翻转（libero_10 白杯 + 布丁，demo_2）\n"
           f"白杯第 {m['pred_first_true'][0]} 步就放好了；第 {gaps[-1][0]} 步 On 断了 {gaps[-1][1]} 步，"
           f"“稳定时刻”变成第 {m['pred_done'][0]} 步，\n排到了布丁后面。全数据 {vc['order_temporary_loss']} 条示范是这种情况",
           marks=[(m["pred_first_true"][0], C.C_BAD), (m["pred_done"][0], "#444444")])
    # (b) the drawer slides back inside the Open threshold
    spec = ("libero_90", "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it", "demo_6")
    s = sig(*spec)
    m = s["meta"]
    ro = runs(s["preds"][:, 0])
    op = next(x for x in m["subtasks"] if x["name"].startswith("open"))
    _panel(axs[0, 1], spec,
           [("Open(上层抽屉)", s["preds"][:, 0], C.C_ART), ("In(黑碗, 上层抽屉)", s["preds"][:, 1], C.C_PLACE),
            ("抓取标志：黑碗", s["grasps"][:, 0], C.C_GRASP)],
           [("现在的标签", m["subtasks"]), ("按首次为真排", _relabel_first_true(spec))],
           f"(b) 抽屉退回 14 cm 以内 → “打开抽屉”被排到最后（LIBERO-90 KITCHEN_SCENE1，demo_6）\n"
           f"第 {ro[0][0]} 步拉开超过 14 cm，第 {ro[0][1]} 步退回去，第 {ro[1][0]} 步才又超过；\n"
           f"标签里“打开抽屉”排在放碗之后，只有 {op['end'] - op['start']} 步",
           marks=[(ro[0][0], C.C_BAD), (ro[1][0], "#444444")])
    # (c) a held grasp split into two runs
    spec = ("libero_90", "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate", "demo_44")
    s = sig(*spec)
    m = s["meta"]
    row = next(r for r in gc["split_hold"]["examples"] if r["task"] == spec[1] and r["demo"] == spec[2])
    gr = m["grasp_runs"]["red_coffee_mug_1"]
    used = next(i for i, r in enumerate(gr) if r[0] == row["end"])
    fixed = [dict(x) for x in m["subtasks"]]
    fixed[0]["end"] = fixed[1]["start"] = row["end_fixed"]
    _panel(axs[1, 0], spec,
           [("两个指垫都接触红杯", s["pad"][:, 0], "#c98a1a"), ("抓取段（合并后）", [tuple(r) for r in gr], C.C_GRASP),
            ("动作里的夹爪闭合指令", close_cmd(s), "#bbbbbb"), ("On(红杯, 盘子)", s["preds"][:, 0], C.C_PLACE)],
           [("现在的标签", m["subtasks"]), ("CapPro 的合并修正", fixed)],
           f"(c) 抓取段被拆开（LIBERO-90 红杯放左盘，demo_44）：拿着杯子时指垫接触断了 {gr[used][0] - gr[used - 1][1]} 步"
           f"（> 10 步不合并），\n“抓红杯”的结束点晚了 {row['end'] - row['end_fixed']} 步。夹爪指令一直闭合，其实是同一次抓取。"
           f"\n全数据 {gc['split_hold']['demos']} 条示范有这种拆段",
           marks=[(row["end_fixed"], C.C_BAD), (row["end"], "#444444")])
    # (d) a grasp that is never detected
    spec = ("libero_90", "KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf", "demo_0")
    s = sig(*spec)
    m = s["meta"]
    first_contact = runs(s["contact"][:, 0])[0][0]
    pan = vt["KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf"]
    _panel(axs[1, 1], spec,
           [("两个指垫都接触锅", s["pad"][:, 0], "#c98a1a"), ("夹爪任一部件接触锅", s["contact"][:, 0], "#e8c27a"),
            ("锅抬高 > 2 cm", s["lifted"][:, 0], "#e8c27a"), ("动作里的夹爪闭合指令", close_cmd(s), "#bbbbbb"),
            ("In(锅, 架子下层)", s["preds"][:, 0], C.C_PLACE)],
           [("现在的标签", m["subtasks"])],
           f"(d) 没检测到抓取（LIBERO-90 平底锅放到架子下层，demo_0）：夹爪从第 {first_contact} 步起一直碰着锅，\n"
           f"但两个指垫没有同时接触，锅最多抬高 {100 * s['dz'][:, 0].max():.1f} cm（< 2 cm），离末端至少 "
           f"{100 * s['dist'][:, 0].min():.0f} cm。\n这个任务 {sum(pan.values()) - pan['grasp_extra']}/{sum(pan.values())} "
           f"条没有“抓锅”；番茄酱任务另有 {vc['grasp_missing']} 条同理")
    # (e) the implicit step is lost because the drawer is back inside 14 cm at the very last step
    spec = ("libero_goal", "open_the_top_drawer_and_put_the_bowl_inside", "demo_32")
    s = sig(*spec)
    m = s["meta"]
    ai = m["aux"].index(["open", "wooden_cabinet_1_top_region"])
    T = len(s["width"])
    ra = runs(s["aux"][:, ai])
    _panel(axs[2, 0], spec,
           [("隐含 Open(上层抽屉)", s["aux"][:, ai], C.C_IMPL), ("In(黑碗, 上层抽屉)", s["preds"][:, 0], C.C_PLACE),
            ("抓取标志：黑碗", s["grasps"][:, 0], C.C_GRASP)],
           [("现在的标签", m["subtasks"])],
           f"(e) 隐含步骤丢了（libero_goal 开抽屉放碗，demo_32）：抽屉第 {ra[0][0]} 步拉开，"
           f"第 {ra[0][1]} 步（最后一步）\n又退回 14 cm 以内。首末两步取值相同，规则认为抽屉“没变”，"
           f"\n“抓碗”这一段把开抽屉也包进去了。全数据只有这 {vc['implicit_missing']} 条", xlim=(0, T),
           marks=[(ra[0][0], C.C_BAD)])
    # (f) the goal is reached and then lost
    spec = ("libero_90", "KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate", "demo_42")
    s = sig(*spec)
    m = s["meta"]
    T = len(s["width"])
    rr = runs(s["preds"][:, 0])
    _panel(axs[2, 1], spec,
           [("On(黑碗, 盘子)", s["preds"][:, 0], C.C_PLACE), ("抓取标志：黑碗", s["grasps"][:, 0], C.C_GRASP)],
           [("现在的标签", m["subtasks"])],
           f"(f) 达成后又失去（LIBERO-90 前面的碗放盘子，demo_42）：On 从第 {rr[0][0]} 步起断断续续为真，\n"
           f"最后 {T - rr[-1][1]} 步不成立。规则取第一次为真那一段的开头（第 {m['pred_done'][0]} 步）。"
           f"\n全数据 {st['success_any'] - st['success_last']} 条这样处理，属于按设计",
           marks=[(m["pred_done"][0], "#444444")])
    # (g) the fallback rule fires on an empty close after the object was put down on the rack
    spec = ("libero_goal", "put_the_wine_bottle_on_the_rack", "demo_0")
    s = sig(*spec)
    m = s["meta"]
    T = len(s["width"])
    gr = m["grasp_runs"]["wine_bottle_1"]
    cc = close_cmd(s)
    opens = [t for t in range(1, T) if cc[t - 1] and not cc[t]]
    closes = [t for t in range(1, T) if cc[t] and not cc[t - 1]]
    e = gr[-1][0]
    w_min = 100 * s["width"][e: e + 15].min()
    _panel(axs[3, 0], spec,
           [("两个指垫都接触酒瓶", s["pad"][:, 0], "#c98a1a"), ("酒瓶抬高 > 2 cm", s["lifted"][:, 0], "#e8c27a"),
            ("抓取段（合并后）", [tuple(r) for r in gr], C.C_GRASP), ("动作里的夹爪闭合指令", cc, "#bbbbbb"),
            ("On(酒瓶, 酒架)", s["preds"][:, 0], C.C_PLACE)],
           [("现在的标签", m["subtasks"])],
           f"(g) 放下后被误判为又抓住（Goal 酒瓶放上酒架，demo_0）：第 {gr[0][0]} 步抓住，第 {opens[0]} 步松手，\n"
           f"瓶子停在酒架上（比开始高 {100 * s['dz'][opens[0]:, 0].mean():.0f} cm），On 第 {m['pred_first_true'][0]} 步短暂成立过、"
           f"第 {m['pred_done'][0]} 步才稳定。\n第 {closes[1]} 步夹爪空合（合到 {w_min:.1f} cm），瓶子高、离末端 < 25 cm，"
           f"备用规则判成“抓住”，\n“抓酒瓶”的结束点落在第 {e} 步（图 8 第 4 行）",
           marks=[(gr[0][0], C.C_BAD), (e, "#444444")])
    # (h) the same rule with the gripper open
    spec = ("libero_goal", "put_the_cream_cheese_in_the_bowl", "demo_21")
    s = sig(*spec)
    m = s["meta"]
    gr = m["grasp_runs"]["cream_cheese_1"]
    e = gr[-1][0]
    cc = close_cmd(s)
    release = next(t for t in range(gr[0][0], len(cc)) if not cc[t])
    oa = audit["open_at_boundary"]
    _panel(axs[3, 1], spec,
           [("两个指垫都接触奶酪", s["pad"][:, 0], "#c98a1a"), ("奶酪抬高 > 2 cm", s["lifted"][:, 0], "#e8c27a"),
            ("抓取段（合并后）", [tuple(r) for r in gr], C.C_GRASP), ("动作里的夹爪闭合指令", cc, "#bbbbbb"),
            ("On(奶酪, 碗)", s["preds"][:, 0], C.C_PLACE)],
           [("现在的标签", m["subtasks"])],
           f"(h) 夹爪张开也被判成抓住（Goal 奶酪放进碗里，demo_21）：第 {gr[0][0]} 步抓住，\n"
           f"第 {release} 步松手，奶酪停在比开始高 {100 * s['dz'][e, 0]:.1f} cm 的地方；第 {e} 步张开的夹爪\n"
           f"离它 {100 * s['dist'][e, 0]:.1f} cm（< 12 cm），又被判成“抓住”。全数据 {oa['subtasks']} 个这样的边界\n"
           f"（夹爪张开），比真正抓住晚 {min(oa['label_late_by_steps'])}–{max(oa['label_late_by_steps'])} 步",
           marks=[(gr[0][0], C.C_BAD), (e, "#444444")])
    for ax in axs.flat:
        ax.tick_params(axis="x", labelsize=8)
    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(color=c, label=l) for l, c in
                        [("抓取 X", C.C_GRASP), ("放置（On/In）", C.C_PLACE), ("开关类", C.C_ART), ("隐含步骤", C.C_IMPL),
                         ("目标完成后", "#dddddd")]] +
               [plt.Line2D([], [], color=C.C_BAD, ls="--", label="实际发生的时刻"),
                plt.Line2D([], [], color="#444444", ls="--", label="标签用的时刻")],
               loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.045), fontsize=9)
    fig.suptitle("边界情况：(a)–(e)、(g)、(h) 是标签和实际不一致的几类，(f) 是规则按设计处理的情况", x=0.06, ha="left", y=0.94,
                 fontsize=12.5, fontweight="bold")
    return save(fig, "fig11_edge_cases.png")
