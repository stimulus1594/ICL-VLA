"""Figures of the retrieval report. Every function returns (figure path relative to ROOT, info dict for the text)."""

from __future__ import annotations

import os
import textwrap

import numpy as np

import data as D
from common import ROOT, save_jpg, save_png, setup_mpl

plt = setup_mpl()

C = {"r1": "#4c72b0", "r3_vlm": "#dd8452", "r3_gt": "#55a868", "r3_gt8": "#8172b3", "train": "#7f7f7f",
     "now": "#2ca02c", "reuse": "#ff7f0e"}
GRIP_OPEN, GRIP_CLOSE = "#f2f2f2", "#303030"


def _relp(p: str) -> str:
    return os.path.relpath(p, ROOT)


def _img(ax, im, border=None, lw=3):
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(border is not None)
        if border is not None:
            s.set_edgecolor(border)
            s.set_linewidth(lw)


def _grip_strip(ax, g, label):
    """g: [K] gripper bins (0 open, 1000 close) as a row of cells."""
    for i, v in enumerate(g):
        ax.add_patch(plt.Rectangle((i, 0), 1, 1, facecolor=GRIP_CLOSE if v >= 500 else GRIP_OPEN,
                                   edgecolor="#999999", lw=0.4))
    ax.set_xlim(0, len(g))
    ax.set_ylim(0, 1)
    ax.set_xticks([0.5, 4.5, 9.5, 14.5, 19.5, 24.5])
    ax.set_xticklabels(["1", "5", "10", "15", "20", "25"], fontsize=7)
    ax.set_yticks([])
    ax.set_title(label, fontsize=8, pad=2)


def first_closed(g) -> int | None:
    k = np.flatnonzero(np.asarray(g) >= 500)
    return int(k[0]) + 1 if len(k) else None


# ---------------------------------------------------------------------------------------------------------------------
# 1. one training sample: per-frame retrieval

def train_example() -> dict:
    """Rule: TO2 (task_index 21, libero_object 4), its first policy-split episode, the frame 10 frames before the
    episode's first gripper close."""
    ep = D.splits()["tasks"]["21"]["policy"][0]
    f = D.first_close(ep) - 10
    tr = D.train_retrieval()
    q = tr["q"]
    row = int(np.flatnonzero((q[:, 0] == ep) & (q[:, 1] == f))[0])
    ids = [int(i) for i in tr["top"][row]]
    sims = [float(s) for s in tr["sims"][row]]
    cols = [{"kind": "query", "ep": ep, "f": f, "t_sub": D.t_sub(ep, f), "grip": D.action_bins(ep, f)[:, 6],
             "state": D.state_bins(ep, f)}]
    for i, s in zip(ids, sims):
        m = D.demos()[i]
        cols.append({"kind": "demo", "id": i, "sim": s, "ep": m["episode_index"], "f": m["start"],
                     "t_sub": D.t_sub(m["episode_index"], m["start"]),
                     "grip": D.action_bins(m["episode_index"], m["start"])[:, 6],
                     "state": D.state_bins(m["episode_index"], m["start"]), "lag": f - m["start"]})
    for c in cols:
        c["close_at"] = first_closed(c["grip"])
        c["actions_head"] = " ".join(str(int(v)) for v in D.action_bins(c["ep"], c["f"])[:2].reshape(-1))
    return {"ep": ep, "f": f, "row": row, "task": D.eps()[ep]["task"], "cols": cols,
            "first_close_ep": D.first_close(ep)}


def fig_train_sample(ex: dict) -> str:
    cols = ex["cols"]
    fig = plt.figure(figsize=(12.6, 7.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.16], hspace=0.32, wspace=0.08)
    for j, c in enumerate(cols):
        if c["kind"] == "query":
            head = f"当前查询：回合 {c['ep']} 第 {c['f']} 帧\nSubtask: {c['t_sub']}"
        else:
            head = (f"示范 {j}：回合 {c['ep']} 第 {c['f']} 帧起，cos {c['sim']:.3f}\n"
                    f"Subtask: {c['t_sub']}\n比当前帧晚 {-c['lag']} 帧开始")
        ax = fig.add_subplot(gs[0, j])
        _img(ax, D.frame(c["ep"], c["f"], "top"), border="#1f77b4" if c["kind"] == "query" else None)
        ax.set_title(head, fontsize=8.5)
        if j == 0:
            ax.set_ylabel("顶部相机", fontsize=9)
        ax = fig.add_subplot(gs[1, j])
        _img(ax, D.frame(c["ep"], c["f"], "wrist"), border="#1f77b4" if c["kind"] == "query" else None)
        if j == 0:
            ax.set_ylabel("腕部相机", fontsize=9)
        ax = fig.add_subplot(gs[2, j])
        who = "目标（要预测的 25 步）" if c["kind"] == "query" else "示范里接下来 25 步"
        _grip_strip(ax, c["grip"], f"{who}的夹爪：第 {c['close_at']} 步合上" if c["close_at"] else f"{who}的夹爪：一直开")
    fig.suptitle(f"训练样本（R3）：任务 “{ex['task']}”，每一帧单独检索 3 段示范；"
                 "夹爪格子白 = 开，黑 = 合", fontsize=10.5, y=0.99)
    return _relp(save_jpg(fig, "fig2_train_sample"))


# ---------------------------------------------------------------------------------------------------------------------
# 2. mining example of the RD-Encoder

def mining_example() -> dict:
    """Rule: the first anchor of TO2 (task 21) in mined_round_1.json; the positive and the first two negatives (the
    same-key negatives are listed by descending DTW)."""
    mi = D.mined(1)
    a = next(x for x in mi if D.demos()[x["anchor"]]["task_index"] == 21)
    ta = D.demo_traj(a["anchor"])
    items = [("锚点（retriever 划分）", a["anchor"])]
    items.append(("正例：同子任务里 DTW 最小", a["pos"]))
    items += [(f"难负例 {k + 1}：同子任务里 DTW 大", n) for k, n in enumerate(a["negs"][:2])]
    rows = []
    for name, i in items:
        m = D.demos()[i]
        rows.append({"name": name, "id": i, "ep": m["episode_index"], "start": m["start"], "subtask": m["subtask"],
                     "split": m["split"], "traj": D.demo_traj(i), "dtw": D.dtw(ta, D.demo_traj(i)),
                     "t_sub": D.t_sub(m["episode_index"], m["start"])})
    assert abs(rows[1]["dtw"] - a["pos_dtw"]) < 1e-9
    return {"anchor": a, "rows": rows}


def fig_mining(ex: dict) -> str:
    rows = ex["rows"]
    fig = plt.figure(figsize=(12.6, 6.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.95], hspace=0.38, wspace=0.12)
    cols = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]
    for j, r in enumerate(rows):
        ax = fig.add_subplot(gs[0, j])
        _img(ax, D.frame(r["ep"], r["start"], "top"), border=cols[j])
        dt = "" if j == 0 else f"\nDTW {r['dtw']:.3f}"
        ax.set_title(f"{r['name']}\n回合 {r['ep']} 第 {r['start']} 帧起（子任务 {r['subtask']}）{dt}", fontsize=8.5)
    ax = fig.add_subplot(gs[1, 0:2])
    for j, r in enumerate(rows):
        t = r["traj"]
        ax.plot(t[:, 1], t[:, 0], "-", color=cols[j], lw=2, label=r["name"].split("：")[0])
        ax.plot(t[0, 1], t[0, 0], "o", color=cols[j], ms=6)
        ax.plot(t[-1, 1], t[-1, 0], "s", color=cols[j], ms=5)
    ax.set_xlabel("末端 y（按训练数据范围归一化）")
    ax.set_ylabel("末端 x（归一化）")
    ax.set_title("25 步末端轨迹的俯视（圆点 = 起点，方块 = 终点）", fontsize=9)
    ax.legend(fontsize=7.5, loc="best")
    ax = fig.add_subplot(gs[1, 2:4])
    for j, r in enumerate(rows):
        ax.plot(np.arange(1, 26), r["traj"][:, 2], "-", color=cols[j], lw=2)
    ax.set_xlabel("微示范里的第几步")
    ax.set_ylabel("末端 z（归一化）")
    ax.set_title("高度随时间（同一子任务，阶段不同 → 轨迹不同）", fontsize=9)
    fig.suptitle("RD-Encoder 的挖掘例子（第 1 轮）：正例和难负例都来自同一任务、同一子任务，"
                 "按 25 步末端位置轨迹的 DTW 区分", fontsize=10.5, y=0.995)
    return _relp(save_jpg(fig, "fig4_mining"))


# ---------------------------------------------------------------------------------------------------------------------
# 3. Recall@K

PAPER_RECALL = {"raw": (0.278, 0.524), "final": (0.708, 0.901)}  # GOAL.md 4.1 (paper, RoboTwin)


def fig_recall() -> tuple[str, dict]:
    rd = D.rounds()["rounds"]
    ours = {"raw": (rd[0]["val"]["recall@1"], rd[0]["val"]["recall@5"]),
            "r1": (rd[1]["val"]["recall@1"], rd[1]["val"]["recall@5"])}
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    groups = [("我们：原始编码器", ours["raw"], "#c7c7c7"), ("我们：第 1 轮后（最终）", ours["r1"], "#1f77b4"),
              ("论文 RoboTwin：原始", PAPER_RECALL["raw"], "#f7c6a3"), ("论文 RoboTwin：5 轮后", PAPER_RECALL["final"], "#dd8452")]
    w = 0.2
    for k, (name, v, col) in enumerate(groups):
        xs = np.arange(2) + (k - 1.5) * w
        b = ax.bar(xs, [100 * v[0], 100 * v[1]], w, color=col, label=name, edgecolor="white")
        for x_, y_ in zip(xs, v):
            ax.text(x_, 100 * y_ + 1, f"{100 * y_:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Recall@1", "Recall@5"])
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.set_title("离线 val 的 523 段微示范，检索范围 = 训练任务的整个库（2,640 段）", fontsize=9)
    return _relp(save_png(fig, "fig3_recall")), ours


# ---------------------------------------------------------------------------------------------------------------------
# 4. training retrieval statistics

def fig_train_stats() -> tuple[str, dict]:
    tr = D.train_retrieval()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    bins = np.linspace(0.5, 1.0, 51)
    for r, col in zip(range(3), ["#1f77b4", "#ff7f0e", "#2ca02c"]):
        h, _ = np.histogram(tr["sims"][:, r], bins)
        ax.step(bins[:-1], h / h.sum() * 100, where="post", color=col, lw=1.6,
                label=f"第 {r + 1} 名（平均 {tr['sims'][:, r].mean():.3f}）")
    ax.set_xlabel("余弦相似度")
    ax.set_ylabel("查询占比 %")
    ax.legend(fontsize=8)
    ax.set_title("146,036 个训练查询的前 3 名余弦", fontsize=9)
    ax = axs[1]
    st = tr["same_task"].mean(0)
    sk = tr["same_key"].mean(0)
    xs = np.arange(3)
    ax.bar(xs - 0.18, 100 * st, 0.36, color="#9ecae1", label="同一任务")
    ax.bar(xs + 0.18, 100 * sk, 0.36, color="#3182bd", label="同一任务、同一子任务")
    for x_, a_, b_ in zip(xs, st, sk):
        ax.text(x_ - 0.18, 100 * a_ + 0.6, f"{100 * a_:.2f}", ha="center", fontsize=7.5)
        ax.text(x_ + 0.18, 100 * b_ + 0.6, f"{100 * b_:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(["第 1 名", "第 2 名", "第 3 名"])
    ax.set_ylim(80, 102)
    ax.set_ylabel("%")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("检索到的示范和查询是否同任务 / 同子任务", fontsize=9)
    return _relp(save_png(fig, "fig5_train_stats")), {"same_task": st, "same_key": sk,
                                                      "cos_mean": tr["sims"].mean(0)}


# ---------------------------------------------------------------------------------------------------------------------
# 5. lag histograms and reuse

def _lag_hist(x, edges):
    x = np.clip(np.asarray(x, float), edges[0] + 1e-6, edges[-1] - 1e-6)
    h, _ = np.histogram(x, edges)
    return 100 * h / h.sum()


def fig_lag() -> str:
    tr = D.train_retrieval()
    edges = np.arange(-162.5, 525, 25)
    ctr = (edges[:-1] + edges[1:]) / 2
    Q = {r: D.run_queries(r) for r in ("r3_vlm", "r3_gt", "r3_gt8")}
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    ax = axs[0]
    w = 9
    ax.bar(ctr - w / 2, _lag_hist(tr["lag"].ravel(), edges), w, color=C["train"], label="训练（每帧检索）")
    now = [l for q in Q["r3_vlm"] if q["now"] for l in q["lag"]]
    ax.bar(ctr + w / 2, _lag_hist(now, edges), w, color=C["now"], label="R3 val：检索的那一刻")
    ax.set_title("检索的那一刻：落后的中位数都是 0", fontsize=9.5)
    ax = axs[1]
    w = 7
    ax.bar(ctr - w, _lag_hist(tr["lag"].ravel(), edges), w, color=C["train"], label="训练（每帧检索）")
    ax.bar(ctr, _lag_hist([l for q in Q["r3_vlm"] for l in q["lag"]], edges), w, color=C["r3_vlm"],
           label="R3 val（VLM 规划器）：全部查询")
    ax.bar(ctr + w, _lag_hist([l for q in Q["r3_gt"] for l in q["lag"]], edges), w, color=C["r3_gt"],
           label="R3 真值规划器：全部查询")
    ax.set_title("全部查询：测试时大多落后", fontsize=9.5)
    for ax in axs[:2]:
        ax.axvline(0, color="#2f2f2f", lw=0.8, ls=":")
        ax.set_xlabel("落后的帧数（当前步数 − 示范起始帧），25 帧一格")
        ax.set_ylabel("示范占比 %")
        ax.legend(fontsize=7.5)
        ax.set_xlim(-170, 520)
    ax = axs[2]
    for r, lab in (("r3_vlm", "R3，VLM 规划器（每次执行 25 步）"), ("r3_gt", "R3，真值规划器（25 步）"),
                   ("r3_gt8", "R3，真值规划器（8 步）")):
        ages = np.asarray([q["age"] for q in Q[r]])
        e = np.arange(-0.5, 25.5, 1)
        h, _ = np.histogram(np.clip(ages, 0, 24), e)
        ax.step(np.arange(25), 100 * h / h.sum(), where="mid", color=C[r], lw=1.6, label=lab)
    ax.set_xlabel("距上次检索的查询次数（≥ 24 归入最后一格）")
    ax.set_ylabel("查询占比 %")
    ax.legend(fontsize=7.5)
    ax.set_title("示范沿用了多久", fontsize=9.5)
    fig.suptitle("示范和当前阶段差多少（一段微示范是 25 帧；落后超过 500 帧的归入最后一格）",
                 fontsize=10.5, y=1.02)
    return _relp(save_png(fig, "fig6_lag"))


def fig_staircase(example: tuple) -> str:
    """All queries of the two 25-step R3 runs: demo start frame vs current step; the example trial highlighted."""
    suite, tid, init = example
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, run in zip(axs, ("r3_vlm", "r3_gt")):
        Q = D.run_queries(run)
        xs, ys, cs = [], [], []
        for q in Q:
            for i in q["ids"]:
                xs.append(q["step"] + rng.uniform(-6, 6))
                ys.append(D.demos()[i]["start"] + rng.uniform(-4, 4))
                cs.append(C["now"] if q["now"] else C["reuse"])
        ax.scatter(xs, ys, s=7, c=cs, alpha=0.45, lw=0)
        mx = 525
        ax.plot([0, mx], [0, mx], "-", color="#2f2f2f", lw=1)
        ax.fill_between([0, mx], [-25, mx - 25], [25, mx + 25], color="#cfe8cf", alpha=0.6, zorder=0)
        ex = [q for q in Q if (q["suite"], q["task_id"], q["init_state"]) == (suite, tid, init)]
        ax.plot([q["step"] for q in ex], [D.demos()[q["ids"][0]]["start"] for q in ex], "-o", color="black", ms=4,
                lw=1.4, label=f"例子：{D.task_label(suite, tid)}，初始状态 {init}，示范 1")
        ax.scatter([], [], s=20, c=C["now"], label="这次查询检索了")
        ax.scatter([], [], s=20, c=C["reuse"], label="沿用上一次的示范")
        ax.plot([], [], "-", color="#2f2f2f", label="对齐线：示范起始帧 = 当前步数")
        ax.set_xlim(-10, mx)
        ax.set_ylim(-10, mx)
        ax.set_xlabel("当前步数（每 25 步查询一次）")
        ax.set_title(D.RUNS[run][0], fontsize=10)
        ax.legend(fontsize=7.5, loc="upper left")
    axs[0].set_ylabel("示范在它自己回合里的起始帧")
    ov = float(np.mean(np.abs(D.train_retrieval()["lag"]) < 25))
    fig.suptitle("每次查询用到的 3 段示范从哪一帧开始（8 个训练任务 × 5 次，点有轻微抖动）；"
                 f"绿色带 = 和当前步数相差不到 25 帧，训练时 {100 * ov:.0f}% 的示范在带内", fontsize=10.5, y=1.0)
    return _relp(save_png(fig, "fig7_staircase"))


# ---------------------------------------------------------------------------------------------------------------------
# 7. filmstrip of one trial

def demo_desc(demo_id: int) -> dict:
    """Phase of the segment that contains the micro-demo's start frame and the gripper of its 25 actions."""
    m = D.demos()[demo_id]
    phase = D.segments()[str(m["episode_index"])]["segments"][m["subtask"]]["phase"]
    g = D.action_bins(m["episode_index"], m["start"])[:, 6]
    return {"phase": phase, "closed_first": bool(g[0] >= 500), "close_at": first_closed(g), "start": m["start"],
            "ep": m["episode_index"]}


def _demo_cell(ax, q, k, small=False):
    d0 = q["ids"][k]
    dd = demo_desc(d0)
    _img(ax, D.frame(dd["ep"], dd["start"], "top"), border=C["now"] if q["now"] else C["reuse"])
    if dd["closed_first"]:
        grip = "夹爪一直合" if dd["close_at"] == 1 and dd["phase"] == "closed" else "第 1 步夹爪合"
    elif dd["close_at"]:
        grip = f"第 {dd['close_at']} 步合夹爪"
    else:
        grip = "夹爪一直开"
    ax.set_xlabel(f"第 {dd['start']} 帧起，落后 {q['lag'][k]}\n{grip}", fontsize=6.8, labelpad=1)
    return dd


WHY = {"first": "检索：第一次", "t_sub": "检索：T_sub 变了", "confidence": "检索：置信度低"}


def fig_filmstrip(example: tuple) -> tuple[str, dict]:
    suite, tid, init = example
    assert init == 40  # videos exist for trial 0 only (init state 40)
    steps = list(range(0, 201, 25))
    trials = {r: next(t for t in D.trial_summary(r) if (t["suite"], t["task_id"], t["init_state"]) == example)
              for r in ("r1", "r3_vlm", "r3_gt")}
    qs = {r: {q["step"]: q for q in D.run_queries(r) if (q["suite"], q["task_id"], q["init_state"]) == example}
          for r in ("r3_vlm", "r3_gt")}
    vids = {r: D.video(r, suite, tid) for r in ("r1", "r3_vlm", "r3_gt")}
    rows = [("r1", "roll"), ("r3_vlm", "roll"), ("r3_vlm", "demo"), ("r3_gt", "roll"), ("r3_gt", "demo")]
    labels = {("r1", "roll"): f"R1\n（{'成功' if trials['r1']['success'] else '失败'}，"
                              f"第 {trials['r1']['first_close']} 步合夹爪）",
              ("r3_vlm", "roll"): f"R3 + VLM 规划器\n（失败，第 {trials['r3_vlm']['first_close']} 步合夹爪）",
              ("r3_vlm", "demo"): "它这次用的示范 1\n（起始帧）",
              ("r3_gt", "roll"): f"R3 + 真值规划器\n（失败，第 {trials['r3_gt']['first_close']} 步合夹爪）",
              ("r3_gt", "demo"): "它这次用的示范 1\n（起始帧）"}
    fig, axs = plt.subplots(len(rows), len(steps), figsize=(1.72 * len(steps) + 1.6, 2.25 * len(rows)))
    fig.subplots_adjust(wspace=0.05, hspace=0.78, left=0.1, top=0.9)
    info = {"steps": steps, "trials": trials, "qs": qs}
    for i, (run, kind) in enumerate(rows):
        for j, s in enumerate(steps):
            ax = axs[i, j]
            if kind == "roll":
                v = vids[run]
                if s < len(v):
                    _img(ax, v[s])
                else:
                    _img(ax, np.full_like(v[0], 255))
                    ax.text(112, 112, f"第 {len(v) - 1} 步\n已成功", ha="center", va="center", fontsize=8)
                fc = trials[run]["first_close"]
                if fc is not None and s <= fc < s + 25:
                    ax.set_xlabel(f"本段第 {fc - s + 1} 步合夹爪", fontsize=7.2, color="#c00000", labelpad=1)
                if i == 0:
                    ax.set_title(f"第 {s} 步", fontsize=9.5)
                elif run in qs and s in qs[run]:
                    q = qs[run][s]
                    ph = "开" if D.plan_phase(q["task_index"], q["pointer"]) == "open" else "合"
                    ax.set_title(f"子任务 {q['pointer']}（夹爪{ph}的段）", fontsize=7.2, pad=2)
            else:
                q = qs[run][s]
                _demo_cell(ax, q, 0)
                head = WHY[q["reasons"][0]] if q["now"] else f"沿用第 {q['age']} 次"
                ax.set_title(head, fontsize=7.4, color=C["now"] if q["now"] else "#b35900", pad=2)
            if j == 0:
                ax.set_ylabel(labels[(run, kind)], fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
    prompt = next(t["prompt"] for t in D.run_tasks("r1") if (t["suite"], t["task_id"]) == (suite, tid))
    info["prompt"] = prompt
    fig.suptitle(f"{D.task_label(suite, tid)} “{prompt}”，初始状态 {init}：每 25 步查询一次；"
                 "示范框绿色 = 这次检索，橙色 = 沿用", fontsize=10.5, y=0.97)
    return _relp(save_jpg(fig, "fig8_filmstrip", quality=88)), info


def pick_switch_example() -> tuple:
    """Rule: in TASK_ORDER, the first task whose R3 + VLM planner trial 0 (init state 40, the trial with a video)
    closes the gripper for the first time at the step of its first T_sub change."""
    T = {(t["suite"], t["task_id"]): t for t in D.trial_summary("r3_vlm") if t["init_state"] == 40}
    for st in D.TASK_ORDER:
        t = T[st]
        if t["first_close"] is not None and t["first_close"] == t["first_tsub_change"]:
            return (st[0], st[1], 40)
    raise RuntimeError("no switch example")


def fig_switch(example: tuple) -> tuple[str, dict]:
    """One R3 + VLM trial around its first T_sub change: the rollout frame, the planner answer, the 3 demos."""
    suite, tid, init = example
    run = "r3_vlm"
    tr = next(t for t in D.trial_summary(run) if (t["suite"], t["task_id"], t["init_state"]) == example)
    qs = [q for q in D.run_queries(run) if (q["suite"], q["task_id"], q["init_state"]) == example]
    sw = tr["first_tsub_change"]
    cols = [q for q in qs if q["step"] <= sw + 50][:6]
    v = D.video(run, suite, tid)
    fig, axs = plt.subplots(4, len(cols), figsize=(2.45 * len(cols) + 1.6, 11.2))
    fig.subplots_adjust(wspace=0.08, hspace=0.62, left=0.13, top=0.86)
    descs = []
    for j, q in enumerate(cols):
        ax = axs[0, j]
        _img(ax, v[q["step"]])
        if q["planner_answer"] is None:
            ans = "第一次查询，不问" if q["query"] == 0 else "最后一个子任务，不再问"
        else:
            ans = {"yes": "完成了", "no": "没完成"}.get(q["planner_answer"], q["planner_answer"])
        ax.set_title(f"第 {q['step']} 步\n规划器：{ans}\nT_sub：" + textwrap.fill(q["t_sub"], 24), fontsize=7.4)
        fc = tr["first_close"]
        if fc is not None and q["step"] <= fc < q["step"] + 25:
            ax.set_xlabel(f"本段第 {fc - q['step'] + 1} 步合夹爪", fontsize=7.4, color="#c00000", labelpad=1)
        for k in range(3):
            ax = axs[k + 1, j]
            dd = _demo_cell(ax, q, k)
            descs.append((q["step"], k, dd))
            if k == 0:
                head = WHY[q["reasons"][0]] if q["now"] else f"沿用第 {q['age']} 次"
                ax.set_title(head, fontsize=7.4, color=C["now"] if q["now"] else "#b35900", pad=2)
        if j == 0:
            axs[0, 0].set_ylabel("R3 + VLM 规划器\n（顶部相机）", fontsize=8, rotation=0, ha="right", va="center",
                                 labelpad=6)
            for k in range(3):
                axs[k + 1, 0].set_ylabel(f"示范 {k + 1}\n（起始帧）", fontsize=8, rotation=0, ha="right",
                                         va="center", labelpad=6)
    prompt = next(t["prompt"] for t in D.run_tasks(run) if (t["suite"], t["task_id"]) == (suite, tid))
    fig.suptitle(f"换段的例子：{D.task_label(suite, tid)} “{prompt}”，初始状态 {init}\n"
                 f"第 {sw} 步规划器判断第一个子任务完成，T_sub 变了，换成新示范；同一步夹爪合上", fontsize=10.5, y=0.955)
    return _relp(save_jpg(fig, "fig9_switch", quality=88)), {"trial": tr, "cols": cols, "descs": descs,
                                                             "prompt": prompt}


# ---------------------------------------------------------------------------------------------------------------------
# 8. T_sub switch and gripper close

def fig_close() -> tuple[str, dict]:
    T = {r: D.trial_summary(r) for r in ("r1", "r3_vlm", "r3_gt")}
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    d = [t["first_close"] - t["first_tsub_change"] for t in T["r3_vlm"]
         if t["first_close"] is not None and t["first_tsub_change"] is not None]
    e = np.arange(-30.5, 76.5, 1)
    h, _ = np.histogram(np.clip(d, -30, 75), e)
    ax.bar(np.arange(-30, 76), h, 0.9, color=C["r3_vlm"])
    ax.axvline(0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("第一次合夹爪的步数 − 第一次换段的步数")
    ax.set_ylabel("试验次数")
    ax.set_title("R3 + VLM 规划器：换段那一步就合夹爪", fontsize=9.5)
    ax = axs[1]
    e = np.arange(0, 205, 5)
    w = 1.5
    for k, (r, lab) in enumerate((("r1", "R1"), ("r3_vlm", "R3，VLM 规划器"), ("r3_gt", "R3，真值规划器"))):
        x = [t["first_close"] for t in T[r] if t["first_close"] is not None]
        h, _ = np.histogram(np.clip(x, 0, 199), e)
        ax.bar(e[:-1] + 2.5 + (k - 1) * w, h, w, color=C[r], label=f"{lab}（{len(x)} 次合过）")
    for s in (25, 50, 75, 100, 125, 150, 175):
        ax.axvline(s, color="#999999", lw=0.6, ls=":")
    ax.set_xlabel("第一次合夹爪的步数（5 步一格；虚线 = 每次查询的开始）")
    ax.set_ylabel("试验次数")
    ax.legend(fontsize=8)
    ax.set_title("第一次合夹爪的时间", fontsize=9.5)
    return _relp(save_png(fig, "fig10_close")), {"diff": d}


# ---------------------------------------------------------------------------------------------------------------------
# 9. confidence

def fig_conf(thr_paper: float, thr_rule: float) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    e = np.linspace(0.6, 1.0, 81)
    for r in ("r3_vlm", "r3_gt"):
        x = [q["confidence"] for q in D.run_queries(r)]
        h, _ = np.histogram(x, e)
        ax.step(e[:-1], 100 * h / h.sum(), where="post", color=C[r], lw=1.6, label=D.RUNS[r][0])
    ax.axvline(thr_paper, color="#c00000", lw=1.2, ls="--", label=f"论文的阈值 {thr_paper}")
    ax.axvline(thr_rule, color="black", lw=1.2, ls="--", label=f"按任务书 §4.3 的规则改成 {thr_rule:.3f}")
    ax.set_xlabel("每次查询的置信度（生成的数字 token 概率的平均）")
    ax.set_ylabel("查询占比 %")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("置信度从没低于 0.65，所以 val 里没有一次因为置信度重新检索", fontsize=9.5)
    return _relp(save_png(fig, "fig11_conf"))


# ---------------------------------------------------------------------------------------------------------------------
# 10. per-task success

def fig_success() -> str:
    runs = ("r1", "r3_vlm", "r3_gt", "r3_gt8")
    per = {r: {(t["suite"], t["task_id"]): t["num_success"] for t in D.run_tasks(r)} for r in runs}
    fig, ax = plt.subplots(figsize=(12, 3.4))
    w = 0.2
    xs = np.arange(len(D.TASK_ORDER))
    for k, r in enumerate(runs):
        tot = sum(per[r].values())
        ax.bar(xs + (k - 1.5) * w, [per[r][t] for t in D.TASK_ORDER], w, color=C[r],
               label=f"{D.RUNS[r][0]}：{tot}/40")
    ax.set_xticks(xs)
    ax.set_xticklabels([D.task_label(*t) for t in D.TASK_ORDER], fontsize=8.5)
    ax.set_ylabel("成功次数（每格 5 次）")
    ax.set_ylim(0, 5.6)
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    ax.set_title("闭环 val：8 个训练任务 × 初始状态 40–44", fontsize=9.5)
    return _relp(save_png(fig, "fig1_success"))
