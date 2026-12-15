"""All result numbers of the report (GOAL.md 0, 9, 10, 11) -> a nested dict (numbers.json "results") + result figures.

  from results import compute; R = compute(rows, fig_dir)
"""
from __future__ import annotations

import collections
import json
import os

import matplotlib

matplotlib.use("Agg")
import style  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analysis as A  # noqa: E402

MCOL = {"B": "#9D9D9D", "G": "#54A24B", "R": "#F58518", "K": "#4C78A8"}
MAIN_LIB = {"B": "L0", "G": "L1", "R": "L1", "K": "L1"}
PLAB = {"none": "原布局", "shift5": "移动5cm", "shift10": "移动10cm", "swap": "物体交换"}


def main_rows(rows, model, seed=None):
    kw = {"model": model, "library": MAIN_LIB[model], "filter": True, "demo": True, "task": A.HELD_TASKS}
    if seed is not None:
        kw["seed"] = seed
    return A.select(rows, **kw)


def compute(rows, fig_dir, val_rows=()):
    os.makedirs(fig_dir, exist_ok=True)
    R = {"counts": {}, "main": {}, "train_check": {}, "compare": {}, "library": {}, "diag": {}, "outcomes": {},
         "retrieval": {}, "latency": {}, "per_task": {}, "first_close": {}, "val": {}}
    final = [r for r in rows if r.get("step") is None]
    R["counts"]["trials_total"] = len(final)
    R["counts"]["by_group"] = collections.Counter(f"{r['model']}_s{r['seed']}_{r['library']}{'' if r['filter'] else '_nofilter'}"
                                                  f"{'' if r['demo'] else '_nodemo'}" for r in final)
    # main table
    for m in "BGRK":
        for s in (42, 43):
            for p in A.PERTURBS:
                rr = A.select(main_rows(final, m, s), perturb=p)
                if rr:
                    R["main"][f"{m}_s{s}_{p}"] = A.rate(rr)
                    for t in A.HELD_TASKS:
                        R["per_task"][f"{m}_s{s}_{p}_{t}"] = A.rate(A.select(rr, task=t))
        for p in A.PERTURBS:
            rr = A.select(main_rows(final, m), perturb=p)
            if rr:
                R["main"][f"{m}_pooled_{p}"] = A.rate(rr)
        for s in (42, 43):
            rr = A.select(final, model=m, seed=s, library="train", task=A.TRAIN_TASKS)
            if rr:
                R["train_check"][f"{m}_s{s}"] = A.rate(rr)
                for t in A.TRAIN_TASKS:
                    R["train_check"][f"{m}_s{s}_{t}"] = A.rate(A.select(rr, task=t))
    # paired comparisons (section 11 order: K-R, K-G, K-B)
    for other in "RGB":
        for p in A.PERTURBS:
            c = A.compare(final, {"model": "K", "library": "L1"}, {"model": other, "library": MAIN_LIB[other]},
                          filter=True, demo=True, task=A.HELD_TASKS, perturb=p)
            if c:
                R["compare"][f"K_vs_{other}_{p}"] = c
        c = A.compare(final, {"model": "K", "library": "train"}, {"model": other, "library": "train"}, task=A.TRAIN_TASKS,
                      perturb="none")
        if c:
            R["compare"][f"K_vs_{other}_train"] = c
    for a, b in (("R", "B"), ("G", "B"), ("R", "G")):
        for p in ("none", "shift10"):
            c = A.compare(final, {"model": a, "library": MAIN_LIB[a]}, {"model": b, "library": MAIN_LIB[b]}, filter=True,
                          demo=True, task=A.HELD_TASKS, perturb=p)
            if c:
                R["compare"][f"{a}_vs_{b}_{p}"] = c
    # library size (seed 42): L0 / L1 / L10 / support_only
    for m in "GRK":
        for lib in ("L0", "L1", "L10", "support_only"):
            for p in ("none", "shift10"):
                rr = A.select(final, model=m, seed=42, library=lib, filter=True, demo=True, perturb=p, task=A.HELD_TASKS)
                if rr:
                    R["library"][f"{m}_{lib}_{p}"] = A.rate(rr)
                    for t in A.HELD_TASKS:
                        R["library"][f"{m}_{lib}_{p}_{t}"] = A.rate(A.select(rr, task=t))
    for m in "GRK":
        for lib in ("L0", "L10", "support_only"):
            for p in ("none", "shift10"):
                c = A.compare(final, {"model": m, "library": lib}, {"model": m, "library": "L1"}, filter=True, demo=True,
                              task=A.HELD_TASKS, perturb=p)
                if c.get("seed42"):
                    R["library"][f"{m}_{lib}_vs_L1_{p}"] = c["seed42"]
    for p in ("none", "shift10"):
        c = A.compare(final, {"model": "K", "library": "L1", "filter": False}, {"model": "K", "library": "L1", "filter": True},
                      demo=True, task=A.HELD_TASKS, perturb=p)
        if c.get("seed42"):
            R["diag"][f"K_nofilter_vs_K_{p}"] = c["seed42"]
            R["diag"][f"K_nofilter_{p}"] = A.rate(A.select(final, model="K", seed=42, library="L1", filter=False, perturb=p, task=A.HELD_TASKS))
    c = A.compare(final, {"model": "K", "library": "L1", "demo": False}, {"model": "B", "library": "L0"}, filter=True,
                  task=A.HELD_TASKS, perturb="none")
    if c.get("seed42"):
        R["diag"]["K_nodemo_vs_B_none"] = c["seed42"]
        R["diag"]["K_nodemo_none"] = A.rate(A.select(final, model="K", seed=42, library="L1", demo=False, perturb="none", task=A.HELD_TASKS))
    c = A.compare(final, {"model": "K", "library": "L1", "demo": False}, {"model": "K", "library": "L1", "demo": True},
                  filter=True, task=A.HELD_TASKS, perturb="none")
    if c.get("seed42"):
        R["diag"]["K_nodemo_vs_K_none"] = c["seed42"]
    # outcomes, first close, retrieval, latency
    for m in "BGRK":
        for p in A.PERTURBS:
            rr = A.select(main_rows(final, m), perturb=p)
            if rr:
                R["outcomes"][f"{m}_{p}"] = A.outcome_table(rr)
                if p.startswith("shift"):
                    R["first_close"][f"{m}_{p}"] = A.first_close_place(rr)
    for m in "RK":
        for lib in ("L0", "L1", "L10", "support_only", "train"):
            rr = A.select(final, model=m, library=lib, filter=True, demo=True)
            if rr:
                R["retrieval"][f"{m}_{lib}"] = A.retrieval_summary(rr)
        rr = A.select(final, model="K", library="L1", filter=False)
        if m == "K" and rr:
            R["retrieval"]["K_L1_nofilter"] = A.retrieval_summary(rr)
    for m in "BGRK":
        rr = A.select(final, model=m, filter=True, demo=True)
        if rr:
            R["latency"][m] = A.latency(rr)
    # engineering val (init states 40-44; outputs/val, separate from the spot checks that share the cell names)
    val = [r for r in val_rows if r["library"] == "train" and 40 <= r["init_state"] <= 44]
    for m in "BGRK":
        for s in (42, 43):
            rr = A.select(val, model=m, seed=s)
            if rr:
                R["val"][f"{m}_s{s}"] = A.rate(rr)
    figures(R, final, fig_dir)
    return R


def _bar_main(ax, R, p):
    xs, hs, lo, hi, cs = [], [], [], [], []
    for i, m in enumerate("BGRK"):
        for j, s in enumerate((42, 43)):
            v = R["main"].get(f"{m}_s{s}_{p}")
            if v is None:
                continue
            xs.append(i * 2.6 + j)
            hs.append(v["pct"])
            lo.append(v["pct"] - v["wilson_pct"][0])
            hi.append(v["wilson_pct"][1] - v["pct"])
            cs.append(MCOL[m])
    ax.bar(xs, hs, color=cs, yerr=[lo, hi], capsize=2, width=0.9)
    for x, h in zip(xs, hs):
        ax.text(x, h + 1, f"{h:.0f}", ha="center", fontsize=7)
    ax.set_xticks([i * 2.6 + 0.5 for i in range(4)], [f"{m}\n42 | 43" for m in "BGRK"], fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_title(PLAB[p], fontsize=9)


def figures(R, final, d):
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for a, p in zip(axs, A.PERTURBS):
        _bar_main(a, R, p)
    axs[0].set_ylabel("成功率 % (Wilson 95%)")
    fig.suptitle("留出任务 S1/S2/O1/O2（G/R/K: L1；B: 无示范），两个训练种子；交换只有 O1/O2", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{d}/main.png", dpi=120)
    plt.close(fig)
    # paired effects
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for a, other in zip(axs, "RGB"):
        labels, ys, los, his, cols = [], [], [], [], []
        for p in ("none", "shift10", "swap", "train"):
            c = R["compare"].get(f"K_vs_{other}_{p}")
            if not c:
                continue
            for s in ("seed42", "seed43", "pooled"):
                if s in c and "diff_pp" in c[s]:
                    labels.append(f"{PLAB.get(p, '训练抽查')}\n{s.replace('seed', '')}")
                    ys.append(c[s]["diff_pp"])
                    los.append(c[s]["diff_pp"] - c[s]["ci_pp"][0])
                    his.append(c[s]["ci_pp"][1] - c[s]["diff_pp"])
                    cols.append("#222" if s == "pooled" else "#888")
        x = np.arange(len(ys))
        for xi, yi, l, h, c in zip(x, ys, los, his, cols):
            a.errorbar([xi], [yi], yerr=[[l], [h]], fmt="o", ecolor=c, color=c, capsize=3, ms=4)
        a.axhline(0, color="k", lw=0.6)
        for t in (-10, 10):
            a.axhline(t, color="r", lw=0.5, ls=":")
        a.set_xticks(x, labels, fontsize=6.5)
        a.set_title(f"K − {other}（百分点，配对 95% 区间）", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{d}/effects.png", dpi=120)
    plt.close(fig)
    # library size
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for a, p in zip(axs, ("none", "shift10")):
        for i, m in enumerate("GRK"):
            for j, lib in enumerate(("L0", "L1", "L10", "support_only")):
                v = R["library"].get(f"{m}_{lib}_{p}")
                if v is None:
                    continue
                x = i * 5 + j
                a.bar(x, v["pct"], color=MCOL[m], alpha=0.35 + 0.2 * j, yerr=[[v["pct"] - v["wilson_pct"][0]], [v["wilson_pct"][1] - v["pct"]]],
                      capsize=2)
                a.text(x, v["pct"] + 1, lib.replace("support_only", "sup"), ha="center", fontsize=6.5)
        a.set_xticks([1.5, 6.5, 11.5], list("GRK"))
        a.set_title(f"种子42，{PLAB[p]}：库规模（L0/L1/L10/support_only）", fontsize=9)
    axs[0].set_ylabel("成功率 %")
    fig.tight_layout()
    fig.savefig(f"{d}/library.png", dpi=120)
    plt.close(fig)
    # outcomes
    cats = ["success", "place_failure", "grasp_failure", "wrong_object", "no_close"]
    ccol = {"success": "#54A24B", "place_failure": "#F58518", "grasp_failure": "#E45756", "wrong_object": "#B279A2", "no_close": "#BAB0AC"}
    fig, ax = plt.subplots(figsize=(14, 3.8))
    x = 0
    ticks = []
    labelled = set()
    for p in A.PERTURBS:
        for m in "BGRK":
            o = R["outcomes"].get(f"{m}_{p}")
            if not o:
                continue
            b = 0
            for c in cats:
                v = o.get(c, {"pct": 0})["pct"]
                ax.bar(x, v, bottom=b, color=ccol[c], label=None if c in labelled else c, width=0.85)
                labelled.add(c)
                b += v
            ticks.append((x, f"{m}\n{PLAB[p]}"))
            x += 1
        x += 0.8
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=6.5)
    ax.set_ylabel("% of trials (two seeds)")
    ax.legend(fontsize=7, ncol=5, loc="upper right")
    ax.set_title("失败发生在哪里：成功 / 抬起目标后未放置 / 未抬起目标 / 选错物体（抬起或合在其他物体旁）/ 从未合夹爪", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{d}/outcomes.png", dpi=120)
    plt.close(fig)
    # latency
    fig, ax = plt.subplots(figsize=(8, 3.4))
    parts = ["encode_ms", "build_ms", "kv_ms", "sample_ms"]
    pc = {"encode_ms": "#4C78A8", "build_ms": "#72B7B2", "kv_ms": "#F58518", "sample_ms": "#9D9D9D"}
    for i, m in enumerate("BGRK"):
        lat = R["latency"].get(m, {})
        b = 0
        for k in parts:
            v = lat.get(k, {}).get("median_of_trial_medians", 0)
            ax.bar(i, v, bottom=b, color=pc[k], label=k if i == 0 else None)
            b += v
        tot = lat.get("total_ms", {}).get("median_of_trial_medians")
        if tot:
            ax.text(i, b + 5, f"total {tot:.0f} ms", ha="center", fontsize=8)
    ax.set_xticks(range(4), list("BGRK"))
    ax.set_ylabel("ms per query (median of trial medians)")
    ax.legend(fontsize=7)
    ax.set_title("每次查询耗时（评测时每卡 3 个进程）", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{d}/latency.png", dpi=120)
    plt.close(fig)


def refresh_figure(rows_q, d, out_name="refresh.png"):
    """rows_q: load.load(..., with_queries=True) records of ONE fixed trial (rule in the report)."""
    if not rows_q:
        return None
    r = rows_q[0]
    q = [x for x in r["queries"] if x.get("refreshed")]
    fig, axs = plt.subplots(3, 1, figsize=(12, 6.5), sharex=True)
    t = [x["frame"] for x in q]
    st = [x["stage_type"] for x in q]
    colors = {"GRASP": "#4C78A8", "PLACE": "#F58518", "DONE": "#BAB0AC"}
    axs[0].scatter(t, [0] * len(t), c=[colors.get(s, "k") for s in st], s=25)
    axs[0].set_yticks([])
    axs[0].set_title(f"{r['cell']} {r['perturb']} {r['task']} init {r['init_state']}: stage at each query (colour)", fontsize=9)
    for k in range(3):
        axs[1].scatter(t, [x["src"][k]["start"] if x["src"][k] else np.nan for x in q], s=12, label=f"slot {k + 1}")
        axs[2].scatter(t, [x["sims"][k] if x["sims"][k] is not None else np.nan for x in q], s=12)
    axs[1].plot(t, t, color="k", lw=0.5, ls=":")
    axs[1].set_ylabel("start frame of\nretrieved entry")
    axs[1].legend(fontsize=7)
    axs[2].set_ylabel("cosine")
    axs[2].set_xlabel("policy step of the query")
    fig.tight_layout()
    fig.savefig(f"{d}/{out_name}", dpi=120)
    plt.close(fig)
    return {"queries": len(q), "refreshed": sum(1 for x in r["queries"] if x.get("refreshed")),
            "distinct_id_sets": len({tuple(x["ids"]) for x in q}),
            "episodes": sorted({x["src"][k]["ep"] for x in q for k in range(3) if x["src"][k]}),
            "first": {k: q[0][k] for k in ("frame", "stage_type", "ids", "sims")} if q else None}
