"""Label-only figures: the task atlas, per-demo Gantt charts, the LIBERO-90 wall, statistics and the name list."""

from __future__ import annotations

import collections
import textwrap

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common as C
import data as D

HZ = C.HZ
RED = "#c0392b"


def text_on(color) -> str:
    r, g, b = mcolors.to_rgb(color)
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.62 else "white"


def legend_handles(second_object: bool = True, deviating: bool = False, whisker: bool = False) -> list:
    h = [Patch(color=C.FAMILY_COLOR[f], label=C.FAMILY_ZH[f]) for f in ("grasp", "place", "articulation", "implicit")]
    h.append(Patch(color=C.C_TAIL, label="目标完成以后（不属于任何子任务）"))
    if second_object:
        h.append(Patch(color=C.tint(C.FAMILY_COLOR["grasp"], 0.45), label="浅色：同一任务里的第二个物体"))
    if whisker:
        h.append(Line2D([], [], color="black", lw=1.0, marker="|", ms=5, label="细线：这个边界在示范之间的 10%–90% 范围（颜色同结束的那段）"))
    if deviating:
        h.append(Line2D([], [], color=RED, lw=0, marker=">", ms=5, label="红箭头：这条示范的子任务序列和多数不同"))
        h.append(Line2D([], [], color="black", lw=0, marker="D", ms=3.5,
                        label="黑菱形：12-03 报告列出的标签有问题的示范（顺序、抓取段拆开、误判抓取、漏抓取、漏隐含步骤）"))
    return h


def l90_order(recs: list[dict]) -> list[dict]:
    """LIBERO-90 by room (kitchen, living room, study), scene number, then official index."""
    room = {"K": 0, "L": 1, "St": 2}

    def key(r):
        sc = C.scene_code(r["task"])
        letters = sc.rstrip("0123456789")
        return room[letters], int(sc[len(letters):]), r["idx"]

    return sorted([r for r in recs if r["suite"] == "libero_90"], key=key)


# --------------------------------------------------------------------------------------------------------------------
# Atlas: one row per task; bars are the mean segment durations of the demos that follow the most common sequence.

ROW_IN = 0.25  # inches per row


def _atlas(rows: list, x_max: float, tag_in: float, desc_in: float, right_in: float = 1.45, axis_in: float = 7.6,
           fs: float = 7.4) -> tuple:
    n = len(rows)
    W = tag_in + desc_in + axis_in + right_in
    H = ROW_IN * n + 1.45
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([(tag_in + desc_in) / W, 0.95 / H, axis_in / W, (H - 1.45) / H])
    in_per_s = axis_in / x_max
    y = 0
    for kind, item in rows:
        if kind == "header":
            ax.annotate(item, xy=(0, y), xycoords=("figure fraction", "data"), xytext=(0.08 * 72, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=9.6, fontweight="bold")
            y += 1
            continue
        if kind == "sep":
            ax.axhline(y - 0.5, color="#cccccc", lw=0.5, xmin=-(tag_in + desc_in) / axis_in, xmax=1 + right_in / axis_in,
                       clip_on=False)
            continue
        r = item
        tag = D.tag(r) if r["suite"] != "libero_90" else f"{C.scene_code(r['task'])} · 90-{r['idx']}"
        desc = D.short_task(r) if r["suite"] in ("libero_spatial", "libero_object") else r["language"]
        col, bold = D.role_color(r), ("bold" if r["role"] else "normal")
        ax.annotate(tag, xy=(0, y), xycoords=("figure fraction", "data"), xytext=(0.1 * 72, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=fs, color=col, fontweight=bold)
        ax.annotate(desc, xy=(0, y), xycoords=("figure fraction", "data"), xytext=(tag_in * 72, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=fs, color=col, fontweight=bold)
        cum = 0.0
        md = r["durs"].mean(0) / HZ
        for k, name in enumerate(r["mode"]):
            w, c = md[k], D.seg_color(r, name)
            ax.barh(y, w, left=cum, height=0.64, color=c, edgecolor="white", lw=0.6)
            txt = C.subtask_short(name)
            if w * in_per_s > len(txt) * (fs - 0.6) / 72 * 1.02 + 0.06:
                ax.text(cum + w / 2, y, txt, ha="center", va="center", fontsize=fs - 0.6, color=text_on(c))
            cum += w
        ax.barh(y, r["tail"].mean() / HZ, left=cum, height=0.64, color=C.C_TAIL, edgecolor="white", lw=0.6)
        for k, name in enumerate(r["mode"]):
            lo, hi = np.percentile(r["ends"][:, k] / HZ, [10, 90])
            yy = y + (0.40 if k % 2 == 0 else 0.53)
            wc = C.shade(D.seg_color(r, name), 0.35)
            ax.plot([lo, hi], [yy, yy], color=wc, lw=0.9, solid_capstyle="butt")
            for xx in (lo, hi):
                ax.plot([xx, xx], [yy - 0.07, yy + 0.07], color=wc, lw=0.9)
        cons = f"{r['n_mode']}/{r['n']}" + ("（打平）" if r["tie"] else "")
        ax.annotate(f"{cons} · {np.median(r['T_all']) / HZ:.1f} s", xy=(1, y), xycoords=("axes fraction", "data"),
                    xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=fs - 0.2,
                    color=RED if r["n_mode"] < r["n"] else "#333333")
        y += 1
    ax.set_ylim(y - 0.35, -0.75)
    ax.set_xlim(0, x_max)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", labeltop=True, top=True, labelsize=8)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.annotate("序列一致 · 中位时长", xy=(1, 1), xycoords="axes fraction", xytext=(6, 14), textcoords="offset points",
                ha="left", va="bottom", fontsize=fs, fontweight="bold")
    return fig, ax


def atlas_xmax(rs: list[dict]) -> float:
    """Right end of the atlas: the largest 90th percentile of a final boundary or mean length, rounded up to 2 s."""
    top = max(max(np.percentile(r["ends"][:, -1], 90), r["T_mode"].mean()) for r in rs) / HZ
    return float(2 * np.ceil(top / 2 + 0.05))


def fig_atlas_main(recs: list[dict], name: str) -> str:
    rows = []
    for s in C.SUITES[:4]:
        rows.append(("header", C.SUITE_ZH[s]))
        rows += [("task", r) for r in recs if r["suite"] == s]
    fig, ax = _atlas(rows, atlas_xmax([r for k, r in rows if k == "task"]), tag_in=1.75, desc_in=4.75)
    ax.set_xlabel("时间（秒，20 步 = 1 秒）。条长是按最常见序列的示范算出的每段平均时长")
    fig.legend(handles=legend_handles(whisker=True), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.45 / fig.get_figheight()), fontsize=8.2)
    return C.save(fig, name, dpi=150)


def fig_atlas_l90(recs: list[dict], name: str) -> str:
    rows, prev = [], None
    for r in l90_order(recs):
        sc = C.scene_code(r["task"])
        if prev is not None and sc != prev:
            rows.append(("sep", None))
        rows.append(("task", r))
        prev = sc
    fig, ax = _atlas(rows, atlas_xmax([r for k, r in rows if k == "task"]), tag_in=1.05, desc_in=4.1, fs=7.2)
    ax.set_xlabel("时间（秒）。场景代号：K = 厨房，L = 客厅，St = 书房；90-i 是官方任务顺序里的编号")
    fig.legend(handles=legend_handles(whisker=True), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.42 / fig.get_figheight()), fontsize=8.2)
    return C.save(fig, name, dpi=130)


# --------------------------------------------------------------------------------------------------------------------
# Gantt: every demo of a task, sorted by length.


def _gantt(ax, r, x_max, mark=True):
    demos = sorted(r["demos"], key=lambda d: (d["T"], int(d["key"].split("_")[1])))
    for i, d in enumerate(demos):
        for name, s, e, _ in d["subs"]:
            ax.barh(i, (e - s) / HZ, left=s / HZ, height=1.0, color=D.seg_color(r, name), lw=0, antialiased=False)
        last = d["subs"][-1][2] if d["subs"] else 0
        ax.barh(i, (d["T"] - last) / HZ, left=last / HZ, height=1.0, color=C.C_TAIL, lw=0, antialiased=False)
        for name, s, e, _ in d["subs"][:-1]:
            ax.plot([e / HZ, e / HZ], [i - 0.5, i + 0.5], color="white", lw=0.35)
        if mark and d["seq"] != r["mode"] and not r["tie"]:
            ax.plot(-0.015 * x_max, i, marker=">", color=RED, ms=3.4, clip_on=False, zorder=5)
        if mark and d["issues"]:
            ax.plot(-0.045 * x_max, i, marker="D", color="black", ms=2.4, clip_on=False, zorder=5)
    ax.set_xlim(0, x_max)
    ax.set_ylim(len(demos) - 0.5, -0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def cons_text(r) -> str:
    k = sum(bool(d["issues"]) for d in r["demos"])
    return f"一致 {r['n_mode']}/{r['n']}" + ("（打平）" if r["tie"] else "") + (f" · ◆{k}" if k else "")


def fig_gantt_suites(recs: list[dict], suites: list[str], name: str) -> str:
    fig = plt.figure(figsize=(15.5, 4.3 * len(suites) + 0.5))
    sfigs = np.atleast_1d(fig.subfigures(len(suites), 1, hspace=0.03))
    for sf, s in zip(sfigs, suites):
        rs = [r for r in recs if r["suite"] == s]
        x_max = float(np.ceil(max(r["T_all"].max() for r in rs) / HZ))
        axes = sf.subplots(2, 5, sharex=True, gridspec_kw=dict(hspace=0.62, wspace=0.08, top=0.84, bottom=0.1,
                                                              left=0.02, right=0.99))
        sf.suptitle(f"{C.SUITE_ZH[s]}：每个面板是一个任务的 {rs[0]['n']} 条示范，一行一条，从上到下由短到长",
                    fontsize=11, fontweight="bold", x=0.02, ha="left")
        for ax, r in zip(axes.flat, rs):
            _gantt(ax, r, x_max)
            ax.set_title(f"{D.tag(r)} · {cons_text(r)}\n{textwrap.shorten(D.short_task(r), 46, placeholder='…')}",
                         fontsize=7.6, color=D.role_color(r), loc="left", fontweight="bold" if r["role"] else "normal")
            ax.tick_params(axis="x", labelsize=7.5)
        for ax in axes[-1]:
            ax.set_xlabel("秒", fontsize=8)
    fig.legend(handles=legend_handles(deviating=True), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), fontsize=8.2)
    return C.save(fig, name)


def fig_wall_l90(recs: list[dict], name: str) -> str:
    l90 = l90_order(recs)
    ncol = 6
    nrow = int(np.ceil(len(l90) / ncol))
    x_max = float(np.ceil(max(r["T_all"].max() for r in l90) / HZ))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15.5, 1.72 * nrow + 0.6), sharex=True,
                             gridspec_kw=dict(hspace=1.25, wspace=0.07, left=0.02, right=0.99, top=0.975, bottom=0.03))
    for ax in axes.flat[len(l90):]:
        ax.axis("off")
    for ax, r in zip(axes.flat, l90):
        _gantt(ax, r, x_max)
        lines = textwrap.wrap(r["language"], 40)
        if len(lines) > 2:
            lines = [lines[0], textwrap.shorten(" ".join(lines[1:]), 40, placeholder="…")]
        ax.set_title(f"{C.scene_code(r['task'])} · 90-{r['idx']} · {cons_text(r)}\n" + "\n".join(lines), fontsize=6.7,
                     loc="left", fontweight="normal", color=RED if r["n_mode"] < r["n"] else "#222222")
        ax.set_xticks([0, 5, 10, 15, 20, 25][: int(x_max // 5) + 1])
        ax.tick_params(axis="x", labelsize=7, labelbottom=True)
    fig.legend(handles=legend_handles(deviating=True), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), fontsize=8.5)
    return C.save(fig, name, dpi=130)


# --------------------------------------------------------------------------------------------------------------------
# Statistics.


def q(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {"n": int(len(x)), "median": round(float(np.median(x)), 3), "p5": round(float(np.percentile(x, 5)), 3),
            "p95": round(float(np.percentile(x, 95)), 3)}


def stats(recs: list[dict]) -> dict:
    by_suite_nseg = {s: collections.Counter(len(r["mode"]) for r in recs if r["suite"] == s) for s in C.SUITES}
    demos_nseg = collections.Counter(len(d["subs"]) for r in recs for d in r["demos"])
    dur = collections.defaultdict(list)  # family -> seconds, every segment of every demo
    for r in recs:
        for d in r["demos"]:
            for name, s, e, src in d["subs"]:
                dur[C.family(name, src)].append((e - s) / HZ)
    cv = collections.defaultdict(list)  # family -> CV of one segment position within one task (mode demos only)
    for r in recs:
        if r["n_mode"] >= 10:
            for k, name in enumerate(r["mode"]):
                x = r["durs"][:, k]
                cv[C.family(name, r["sources"].get(name))].append(float(x.std() / x.mean()))
    cv_T = [float(r["T_all"].std() / r["T_all"].mean()) for r in recs]
    uniq = sorted({n for r in recs for d in r["demos"] for n in d["seq"]})
    verbs = collections.Counter(n.split()[0] for n in uniq)
    shared = collections.defaultdict(collections.Counter)
    for r in recs:
        for n in set(r["mode"]):
            shared[n][r["suite"]] += 1
    T_suite = {s: np.array([t for r in recs if r["suite"] == s for t in r["T_all"]]) / HZ for s in C.SUITES}
    return {
        "tasks": len(recs), "demos": sum(r["n"] for r in recs),
        "tasks_by_nseg": {s: {k: by_suite_nseg[s].get(k, 0) for k in (1, 2, 3, 4)} for s in C.SUITES},
        "tasks_by_nseg_total": {k: sum(by_suite_nseg[s].get(k, 0) for s in C.SUITES) for k in (1, 2, 3, 4)},
        "demos_by_nseg": {k: demos_nseg.get(k, 0) for k in sorted(demos_nseg)},
        "subtasks_total": sum(len(d["subs"]) for r in recs for d in r["demos"]),
        "consistent_tasks": sum(r["n_mode"] == r["n"] for r in recs),
        "consistent_by_suite": {s: sum(r["n_mode"] == r["n"] for r in recs if r["suite"] == s) for s in C.SUITES},
        "deviating_demos": sum(r["n"] - r["n_mode"] for r in recs),
        "T_seconds_by_suite": {s: q(T_suite[s]) for s in C.SUITES},
        "T_seconds_all": q(np.concatenate(list(T_suite.values()))),
        "duration_seconds_by_family": {f: q(v) for f, v in dur.items()},
        "cv_within_task_by_family": {f: q(v) for f, v in cv.items()},
        "cv_within_task_total_length": q(cv_T),
        "unique_names": len(uniq), "unique_names_by_verb": dict(verbs.most_common()),
        "shared_names_top": [{"name": n, "zh": C.subtask_zh(n), "tasks": sum(c.values()), "by_suite": dict(c)}
                             for n, c in sorted(shared.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))[:20]],
        "shared_names_in_2plus_tasks": sum(sum(c.values()) >= 2 for c in shared.values()),
        "names_in_mode_sequences": len(shared),
        "_dur": dur, "_cv": cv, "_cv_T": cv_T, "_T_suite": T_suite, "_by_suite_nseg": by_suite_nseg,
    }


def _hbox(ax, data, labels, colors, fmt="{:.1f} s"):
    bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, flierprops=dict(marker=".", ms=2.5, alpha=0.4),
                    medianprops=dict(color="black"))
    for p, c in zip(bp["boxes"], colors):
        p.set_facecolor(C.tint(c, 0.3))
    for i, x in enumerate(data):
        m = float(np.median(x))
        ax.text(m, i + 1 - 0.31, "中位 " + fmt.format(m), ha="center", va="bottom", fontsize=7.6)
    ax.set_yticks(range(1, len(data) + 1), labels)
    ax.invert_yaxis()


def fig_stats(recs: list[dict], st: dict, name: str) -> str:
    fig = plt.figure(figsize=(15, 8.8))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    cols = {1: "#c6dbef", 2: "#6baed6", 3: "#2171b5", 4: "#08306b"}
    for i, s in enumerate(C.SUITES):
        left = 0
        for k in (1, 2, 3, 4):
            v = st["_by_suite_nseg"][s].get(k, 0)
            if v:
                ax.barh(i, v, left=left, color=cols[k], edgecolor="white")
                if v >= 3:
                    ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=8, color=text_on(cols[k]))
            left += v
        ax.text(left + 1, i, " / ".join(str(st["_by_suite_nseg"][s].get(k, 0)) for k in (1, 2, 3, 4)), va="center",
                fontsize=7.8, color="#444444")
    ax.set_yticks(range(5), [C.SUITE_ZH[s] for s in C.SUITES])
    ax.invert_yaxis()
    ax.set_xlabel("任务数")
    ax.set_title("(a) 每个任务切成几段（按最常见序列；右边是 1 / 2 / 3 / 4 段的任务数）", loc="left")
    ax.set_xlim(0, 104)
    ax.legend(handles=[Patch(color=cols[k], label=f"{k} 段") for k in (1, 2, 3, 4)], ncol=4, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax = fig.add_subplot(gs[0, 1])
    _hbox(ax, [st["_T_suite"][s] for s in C.SUITES], [f"{C.SUITE_ZH[s]}（{len(st['_T_suite'][s]):,} 条）" for s in C.SUITES],
          [C.SUITE_COLOR[s] for s in C.SUITES])
    ax.set_xlabel("一条示范的长度（秒）")
    ax.set_title("(b) 示范长度", loc="left")
    fams = ["grasp", "place", "articulation", "implicit"]
    ax = fig.add_subplot(gs[1, 0])
    _hbox(ax, [st["_dur"][f] for f in fams], [f"{C.FAMILY_ZH[f].split('（')[0]}（{len(st['_dur'][f]):,} 段）" for f in fams],
          [C.FAMILY_COLOR[f] for f in fams])
    ax.set_xlabel("一段的时长（秒）。抓取段从上一段结束算起，包含伸手；放置段包含搬运")
    ax.set_title(f"(c) 各类子任务的时长（{st['demos']:,} 条示范里的全部 {st['subtasks_total']:,} 段）", loc="left")
    ax = fig.add_subplot(gs[1, 1])
    fk = [f for f in fams if st["_cv"].get(f)]
    _hbox(ax, [st["_cv"][f] for f in fk] + [st["_cv_T"]],
          [f"{C.FAMILY_ZH[f].split('（')[0]}（{len(st['_cv'][f])} 个）" for f in fk] + [f"整条示范（{len(st['_cv_T'])} 个任务）"],
          [C.FAMILY_COLOR[f] for f in fk] + ["#777777"], fmt="{:.2f}")
    ax.set_xlabel("变异系数（标准差 / 平均值）：同一任务里同一位置的一段，在示范之间算")
    ax.set_title("(d) 同一任务里，各段时长在示范之间变化多大", loc="left")
    return C.save(fig, name)


def fig_names(recs: list[dict], st: dict, name: str) -> str:
    fig = plt.figure(figsize=(15.5, 6.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.2], wspace=0.62)
    ax = fig.add_subplot(gs[0, 0])
    verbs = ["in", "on", "grasp", "open", "close", "turnon", "turnoff"]
    vzh = {"in": "in X Y（放进）", "on": "on X Y（放到上面）", "grasp": "grasp X（抓）", "open": "open X（打开）",
           "close": "close X（关上）", "turnon": "turnon X（打开开关）", "turnoff": "turnoff X（关掉开关）"}
    vals = [st["unique_names_by_verb"].get(v, 0) for v in verbs]
    vcol = {"in": C.FAMILY_COLOR["place"], "on": C.FAMILY_COLOR["place"], "grasp": C.FAMILY_COLOR["grasp"]}
    ax.barh(range(len(verbs)), vals, color=[vcol.get(v, C.FAMILY_COLOR["articulation"]) for v in verbs])
    for i, v in enumerate(vals):
        ax.text(v + 0.4, i, str(v), va="center", fontsize=8.5)
    ax.set_yticks(range(len(verbs)), [vzh[v] for v in verbs])
    ax.invert_yaxis()
    ax.set_xlabel("不同的子任务名个数")
    ax.set_title(f"(a) {st['demos']:,} 条示范里共 {st['unique_names']} 个不同的子任务名", loc="left")
    ax = fig.add_subplot(gs[0, 1])
    top = st["shared_names_top"]
    for i, row in enumerate(top):
        left = 0
        for s in C.SUITES:
            v = row["by_suite"].get(s, 0)
            if v:
                ax.barh(i, v, left=left, color=C.SUITE_COLOR[s], edgecolor="white", lw=0.5)
                if v >= 2:
                    ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=7, color="white")
                left += v
        ax.text(left + 0.3, i, str(left), va="center", fontsize=8)
    ax.set_yticks(range(len(top)), [f"{row['zh']}  ·  {row['name']}" for row in top], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("出现在多少个任务的最常见序列里")
    ax.set_title("(b) 被最多任务共用的 20 个子任务名", loc="left")
    ax.legend(handles=[Patch(color=C.SUITE_COLOR[s], label=C.SUITE_ZH[s]) for s in C.SUITES], ncol=5, frameon=False,
              loc="lower right")
    return C.save(fig, name)
