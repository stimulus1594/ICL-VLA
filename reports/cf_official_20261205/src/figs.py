"""Figures of the cf_official visual report."""

from __future__ import annotations

import imageio.v2 as iio
import matplotlib.pyplot as plt
import numpy as np

from data import HELD, M2A, PERT, RUNS, wilson

C_RUN = {"official": "#1f4e79", "official_run2": "#3d7ab8", "official_run3": "#7fb0dd"}
C = {"paper": "#9e9e9e", "cf_a2": "#d1495b", "cf_a2_demo_siglip": "#2a9d8f", "b1": "#e9a03b", "replay_open": "#6d6d6d",
     "b0": "#8e6bb3"}
NAME = {"official": "官方 run 1", "official_run2": "官方 run 2", "official_run3": "官方 run 3", "cf_a2": "CF*", "cf_a2_demo_siglip": "CF*+DS",
        "b1": "B1（示范微调 100 步）", "replay_open": "开环照抄示范", "b0": "B0（只给指令）"}
PZH = {"none": "不动", "shift5": "挪 5 cm", "shift10": "挪 10 cm", "swap": "交换"}


def _agg(n, m, p, part):
    return n["agg"].get(f"{m}/{p}/{part}")


def fig_reproduce(d, path):
    n, pap = d["n"], d["paper"]
    fig, axs = plt.subplots(1, 2, figsize=(17, 5.6), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axs[0]
    series = [("论文", C["paper"], [pap[k] for k in HELD], "//")]
    for r, lab in M2A.items():
        series.append((f"官方客户端 {lab}", C_RUN[{'run 1': 'official', 'run 2': 'official_run2', 'run 3': 'official_run3'}[lab]],
                       [n["m2a"]["runs"][r]["tasks"][k]["success"] for k in HELD], ".."))
    for m in RUNS:
        series.append((f"我们的客户端 {RUNS[m]}", C_RUN[m], [_agg(n, m, "none", k)["success"] for k in HELD], None))
    series.append(("CF*（我们复现的）", C["cf_a2"], [_agg(n, "cf_a2", "none", k)["success"] for k in HELD], None))
    w = 0.85 / len(series)
    x = np.arange(len(HELD))
    for i, (lab, col, vals, hatch) in enumerate(series):
        xs = x - 0.425 + w * (i + 0.5)
        ax.bar(xs, vals, w * 0.95, color="white" if hatch else col, edgecolor=col, hatch=hatch, lw=1.2, label=lab)
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.6, str(v), ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x, ["S1（饼干盒上的碗）", "S2（盘子旁边的碗）", "O1（牛奶）", "O2（番茄酱罐）"])
    ax.set_ylim(0, 60)
    ax.set_ylabel("成功次数（/50）")
    ax.set_title("(a) 4 个留出任务：论文、官方权重的两种客户端、CF*")
    ax.legend(ncol=3, fontsize=8, loc="upper center")
    ax = axs[1]
    rows = [("论文", pap and sum(pap.values()), C["paper"])]
    for r, lab in M2A.items():
        rows.append((f"官方客户端 {lab}", n["m2a"]["runs"][r]["total"], C_RUN[{'run 1': 'official', 'run 2': 'official_run2', 'run 3': 'official_run3'}[lab]]))
    for m in RUNS:
        rows.append((f"我们的客户端 {RUNS[m]}", _agg(n, m, "none", "held")["success"], C_RUN[m]))
    rows.append(("CF*", _agg(n, "cf_a2", "none", "held")["success"], C["cf_a2"]))
    rows.append(("开环照抄示范", _agg(n, "replay_open", "none", "held")["success"], C["replay_open"]))
    for i, (lab, v, col) in enumerate(rows):
        ax.barh(i, v, color=col)
        top = v
        if lab != "论文":
            lo, hi = wilson(v, 200)
            ax.errorbar(v, i, xerr=[[v - 200 * lo], [200 * hi - v]], fmt="none", ecolor="#222222", capsize=3)
            top = 200 * hi
        ax.text(top + 3, i, str(v), va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 215)
    ax.set_xlabel("4 个任务合计（/200），误差线：Wilson 95%")
    ax.set_title("(b) 合计")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_perturb(d, path):
    n = d["n"]
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.6))
    for ax, part, models, title in (
            (axs[0], "held", list(RUNS) + ["cf_a2", "cf_a2_demo_siglip", "b1", "replay_open"], "(a) 留出任务（不动、挪动是 4 个任务 /200；交换只做 O1、O2，/100）"),
            (axs[1], "train", list(RUNS) + ["cf_a2", "cf_a2_demo_siglip", "b0", "replay_open"], "(b) 训练任务 TO1、TO2（/100）")):
        x = np.arange(len(PERT))
        for m in models:
            ys, labs = [], []
            for p in PERT:
                a = _agg(n, m, p, "held_object" if (part == "held" and p == "swap") else part)
                ys.append(100 * a["success"] / a["n"] if a else np.nan)
                labs.append(a["success"] if a else None)
            off = m in RUNS
            ax.plot(x, ys, marker="o", lw=2.4 if off else 1.6, ms=7 if off else 5, color=C_RUN.get(m, C.get(m)),
                    ls="-" if off else "--", label=NAME[m])
            for xx, y, lb in zip(x, ys, labs):
                if lb is not None and (off and m == "official" or m in ("cf_a2", "replay_open")):
                    ax.annotate(str(lb), (xx, y), textcoords="offset points", xytext=(6, 4), fontsize=8, color=C_RUN.get(m, C.get(m)))
        ax.set_xticks(x, [PZH[p] for p in PERT])
        ax.set_ylim(-3, 105)
        ax.set_ylabel("成功率（%）")
        ax.set_title(title, fontsize=10.5)
        ax.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_fate(d, path):
    n, sc = d["n"], d["scatter"]
    fig = plt.figure(figsize=(19, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1])
    ax = fig.add_subplot(gs[0])
    models = list(RUNS) + ["cf_a2", "b1", "replay_open"]
    parts = [("success", "仍然成功", "#5aa469"), ("fail_old", "第一次合夹爪离老位置更近，失败", "#e07a5f"),
             ("fail_new", "离新位置更近，但失败", "#f2cc8f"), ("fail_none", "没合夹爪", "#bbbbbb")]
    rows = [(p, m) for p in ("shift5", "shift10", "swap") for m in models]
    for i, (p, m) in enumerate(rows):
        a = _agg(n, m, p, "held_object" if p == "swap" else "held")
        f = a["none_success_fate"]
        base = a["none_success"]
        left = 0.0
        for key, lab, col in parts:
            v = 100 * f.get(key, 0) / base
            ax.barh(i, v, left=left, color=col, edgecolor="white", label=lab if i == 0 else None)
            if v >= 8:
                ax.text(left + v / 2, i, str(f.get(key, 0)), ha="center", va="center", fontsize=7.5)
            left += v
    ax.set_yticks(range(len(rows)), [f"{PZH[p]} · {NAME[m]}（{_agg(n, m, p, 'held_object' if p == 'swap' else 'held')['none_success']}）"
                                     for p, m in rows], fontsize=8)
    for k in (len(models) - 0.5, 2 * len(models) - 0.5):
        ax.axhline(k, color="#888888", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("占不动时成功的试验的比例（%），条上是次数；括号里是不动时成功的次数")
    ax.set_title("(a) 不动时成功的试验，挪动或交换以后怎样了")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
    for j, p in enumerate(("shift10", "swap")):
        ax = fig.add_subplot(gs[j + 1])
        for m, col, ms, lab in (("cf_a2", "#d1495b", 14, "CF*"), ("official", "#1f4e79", 18, "官方 run 1")):
            pts = sc[m][p]
            ok = np.array([q["success"] for q in pts])
            xo = np.array([q["old"] for q in pts])
            yn = np.array([q["new"] for q in pts])
            ax.scatter(xo[~ok], yn[~ok], s=ms, c=col, alpha=0.45, marker="x", label=f"{lab}：失败")
            ax.scatter(xo[ok], yn[ok], s=ms, facecolors="none", edgecolors=col, alpha=0.8, label=f"{lab}：成功")
        lim = 35 if p == "swap" else 25
        ax.plot([0, lim], [0, lim], color="#999999", ls=":", lw=1)
        ax.text(lim * 0.95, lim * 0.08, "离新位置更近", ha="right", fontsize=8.5, color="#555555")
        ax.text(lim * 0.05, lim * 0.92, "离老位置更近", ha="left", fontsize=8.5, color="#555555")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("第一次合夹爪时离老位置的距离（cm）")
        ax.set_ylabel("离新位置（物体现在的位置）的距离（cm）")
        ax.set_title(f"({'bc'[j]}) {PZH[p]}：第一次合夹爪的位置（每个点一次试验）" + ("" if p == "shift10" else "，O1+O2"), fontsize=10)
        ax.legend(fontsize=7.5, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_parts(d, path):
    n = d["n"]
    conds = [("task", "本任务示范"), ("images", "只换图像"), ("states", "只换状态"), ("actions", "只换动作"), ("states_actions", "状态和动作都换"),
             ("all", "全换")]
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.4), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax = axs[0]
    x = np.arange(len(conds))
    for i, (who, col) in enumerate((("official", C_RUN["official"]), ("cf", C["cf_a2"]))):
        succ = [n["parts"][f"{c}/held"][who] for c, _ in conds]
        oth = [n["parts"][f"{c}/held"][f"{who}_other"] for c, _ in conds]
        xs = x + (i - 0.5) * 0.38
        lab = "官方 run 1" if who == "official" else "CF*"
        ax.bar(xs, succ, 0.36, color=col, label=f"{lab}：完成本任务")
        ax.bar(xs, oth, 0.36, bottom=succ, color="white", edgecolor=col, hatch="///", label=f"{lab}：完成了配对任务")
        for xx, a, b in zip(xs, succ, oth):
            ax.text(xx, a + b + 2, f"{a}" + (f"+{b}" if b else ""), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [c[1] for c in conds], fontsize=9)
    ax.set_ylim(0, 190)
    ax.set_ylabel("4 个留出任务合计（/200）")
    ax.set_title("(a) 把示范的一部分换成配对任务的（S1↔S2，O1↔O2）")
    ax.legend(fontsize=8, loc="upper right")
    for ax, who, title in ((axs[1], "official", "(b) 官方 run 1，分任务"), (axs[2], "cf", "(c) CF*，分任务")):
        mat = np.array([[n["parts"][f"{c}/{k}"][who] for k in HELD] for c, _ in conds])
        ax.imshow(mat, cmap="Blues" if who == "official" else "Reds", vmin=0, vmax=50, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=10, color="white" if mat[i, j] > 30 else "black")
        ax.set_xticks(range(4), list(HELD))
        ax.set_yticks(range(len(conds)), [c[1] for c in conds], fontsize=9)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_ext(d, path):
    e = d["e"]
    fig, axs = plt.subplots(1, 2, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    x = np.arange(len(PERT))
    bars = [("official_success", "官方，原示范", C_RUN["official"], None), ("success", "官方，示范平移到物体的新位置", C_RUN["official"], "///"),
            ("cf_a2_success", "CF*，原示范", C["cf_a2"], None), ("cf_a2_rt_success", "CF*，示范平移", C["cf_a2"], "///")]
    cf_none = {p: d["n"]["agg"][f"cf_a2/{p}/{'held_object' if p == 'swap' else 'held'}"]["success"] for p in PERT}
    for i, (key, lab, col, hatch) in enumerate(bars):
        vals = []
        for p in PERT:
            r = e["rt"][f"rt_{p}/{'held_object' if p == 'swap' else 'held'}"]
            v = cf_none[p] if key == "cf_a2_success" else r[key]
            vals.append(100 * v / r["n"])
        xs = x + (i - 1.5) * 0.2
        ax.bar(xs, vals, 0.19, color="white" if hatch else col, edgecolor=col, hatch=hatch, lw=1.3, label=lab)
        for xx, v, p in zip(xs, vals, PERT):
            nn = e["rt"][f"rt_{p}/{'held_object' if p == 'swap' else 'held'}"]["n"]
            ax.text(xx, v + 1, f"{round(v * nn / 100)}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, [f"{PZH[p]}（/{200 if p != 'swap' else 100}）" for p in PERT])
    ax.set_ylim(0, 100)
    ax.set_ylabel("成功率（%），柱上是次数")
    ax.set_title("(a) 把示范按物体的实际位移平移过去，模型会不会跟着走")
    ax.legend(fontsize=8.5)
    ax = axs[1]
    oth, side = e["other"], e["cf_side"]
    rows = [("官方：示范 + 指令", oth["no_prompt/held"]["none"], C_RUN["official"]),
            ("官方：只给示范（不给指令）", oth["no_prompt/held"]["success"], C_RUN["official"]),
            ("官方：只给指令（去掉示范）", oth["no_demo/held"]["success"], C_RUN["official"]),
            ("官方：换成同任务第 2 条示范", oth["demo_ep2/held"]["success"], C_RUN["official"]),
            ("官方：换成同任务第 3 条示范", oth["demo_ep3/held"]["success"], C_RUN["official"]),
            ("CF-A：去掉示范", side["CF-R/no_demo"]["total"], "#999999"), ("CF-A：不给指令", side["CF-R/no_prompt"]["total"], "#999999"),
            ("CF-B：去掉示范", side["CF-P/no_demo"]["total"], "#bbbbbb"), ("CF-B：不给指令", side["CF-P/no_prompt"]["total"], "#bbbbbb"),
            ("CF*+DS：去掉示范", side["CF*+DS/no_demo"]["total"], C["cf_a2_demo_siglip"])]
    for i, (lab, v, col) in enumerate(rows):
        ax.barh(i, v, color=col)
        ax.text(v + 2, i, str(v), va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 200)
    ax.set_xlabel("4 个留出任务合计（/200）")
    ax.set_title("(b) 指令和示范各起多大作用")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_probe(d, path):
    pr = d["e"]["probe"]
    rows = [("images", "img_mm", "只换图像"), ("states", "state_mm", "只换状态"), ("actions", "act_mm", "只换动作"),
            ("states_actions", "state_act_mm", "状态和动作都换"), ("all", "all_mm", "全换"), ("no_demo", "no_demo", "去掉示范"),
            ("no_prompt", None, "去掉指令")]
    models = [("official", 0, "官方 run 1", C_RUN["official"]), ("cf_a2", 1, "CF*", C["cf_a2"]),
              ("cf_a2_demo_siglip", 1, "CF*+DS", C["cf_a2_demo_siglip"])]
    fig, ax = plt.subplots(figsize=(15, 5.6))
    x = np.arange(len(rows))
    for i, (m, idx, lab, col) in enumerate(models):
        for j, r in enumerate(rows):
            key = r[idx]
            if key is None:
                continue
            vals = np.array([pr[m][k][key]["change"] for k in HELD])
            xx = j + (i - 1) * 0.27
            ax.bar(xx, vals.mean(), 0.25, color=col, label=lab if j == 0 else None)
            ax.errorbar(xx, vals.mean(), yerr=[[vals.mean() - vals.min()], [vals.max() - vals.mean()]], fmt="none", ecolor="#222222",
                        capsize=3, lw=1)
            ax.text(xx, vals.max() * 1.15, f"{vals.min():.4f}–\n{vals.max():.4f}" if vals.max() < 0.01 else f"{vals.min():.3f}–\n{vals.max():.3f}",
                    ha="center", va="bottom", fontsize=6.8)
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 2)
    ax.set_xticks(x, [r[2] for r in rows])
    ax.set_ylabel("前 5 个预测动作的平均变化（环境单位）")
    ax.set_title("离线探针：换掉示范的一部分（换成配对任务的）、去掉示范或去掉指令，预测变多少（柱子是 4 个任务的平均，误差线是范围）")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_frames(d, path):
    zh = {"tomato_sauce_1": "番茄酱罐", "milk_1": "牛奶"}
    rows = [("official/none", "不动"), ("official/swap", "番茄酱罐和牛奶交换位置，原示范"),
            ("ext/rt_swap", "交换位置，示范平移到番茄酱罐的新位置")]
    fig = plt.figure(figsize=(17, 9.2))
    subs = fig.subfigures(len(rows), 1, hspace=0.04)
    for (key, lab), sf in zip(rows, subs):
        info = d["frames_info"][key]
        res = "成功" if "tomato_sauce_1" in info["in_basket"] else "失败"
        lifted = "、".join(zh.get(o, o) for o in info["lifted"]) or "无"
        sf.suptitle(f"{lab}（{res}）：第一次合夹爪离番茄酱罐原来的位置 {info['old_cm']:.1f} cm、离它现在的位置 {info['new_cm']:.1f} cm；"
                    f"抓起了{lifted}，最后放进篮子的是" + ("、".join(zh.get(o, o) for o in info["in_basket"]) or "无"), fontsize=10.5,
                    x=0.01, ha="left", weight="bold")
        frames = [f for f in iio.get_reader(d["videos"][key])]
        idx = np.linspace(0, len(frames) - 1, 7).round().astype(int)
        axs = sf.subplots(1, 7)
        for ax, k in zip(axs, idx):
            ax.imshow(frames[k])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"第 {k} 步", fontsize=8)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
