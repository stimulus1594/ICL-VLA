"""Export static scientific figures from validated paired experiment tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(out):
    diag = json.loads((out / "diagnostics.json").read_text())
    metrics = json.loads((out / "metrics.json").read_text())
    assert diag["verified"]
    rows = list(csv.DictReader((out / "queries.csv").open()))
    pairs = list(csv.DictReader((out / "pairs.csv").open()))
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Droid Sans Fallback"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    arms = ["empty", "own", "same", "opposite", "fit"]
    labels = ["空历史", "完整首败", "同向短历史", "反向短历史", "显式校正"]
    colors = ["#737373", "#2b8cbe", "#238b45", "#d94801", "#756bb1"]
    n = diag["first_failures"]
    fig, ax = plt.subplots(figsize=(8.4, 4.4), constrained_layout=True)
    counts = [metrics["successes"][a] for a in arms]
    bars = ax.bar(labels, np.array(counts) * 100 / n, color=colors, width=.65)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+1.2, f"{count}/{n}", ha="center")
    ax.set(ylim=(0, 100), ylabel="第二次尝试成功率（%）", title=f"固定首败后的五组配对比较（F={n}）")
    ax.text(.02, .96, f"首试成功 {diag['first_success']}/90；复核样本不计入主表", transform=ax.transAxes, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(figs/f"success_rates.{ext}", dpi=180)
    plt.close(fig)

    tasks = list(diag["by_task"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    selected = [next(p for p in pairs if p["task"]==key and p["A"]=="same" and p["B"]=="opposite")
                for key in tasks]
    y = np.arange(len(tasks))
    delta = [float(p["delta_pp"]) for p in selected]
    axs[0].barh(y, delta, color=["#238b45" if d >= 0 else "#d94801" for d in delta])
    axs[0].set(yticks=y, yticklabels=tasks, xlabel="same − opposite（百分点）", title="按固定任务分解主比较")
    axs[0].axvline(0, color="black", lw=.8)
    axs[0].set_xlim(min(-25,min(delta)-15), max(25,max(delta)+15))
    for yy, p, d in zip(y, selected, delta):
        axs[0].text(d + (1 if d>=0 else -1), yy,
                    f"{p['A_wins']} : {p['B_wins']} / {p['n']}", va="center", ha="left" if d>=0 else "right", fontsize=9)
    turns = [(float(r["same_turn5"]),float(r["opposite_turn5"]),r["task"]) for r in rows
             if r["same_turn5"] not in ("", "None") and r["opposite_turn5"] not in ("", "None")]
    for i,key in enumerate(tasks):
        rr = [(a,b) for a,b,k in turns if k==key]
        if rr:
            axs[1].scatter(*zip(*rr), s=24, label=key, alpha=.8)
    axs[1].axhline(0, color="grey", lw=.8)
    axs[1].axvline(0, color="grey", lw=.8)
    axs[1].set(xlim=(-185,185),ylim=(-185,185),xlabel="same 相对 empty 的有向纠偏（°）",
               ylabel="opposite 相对 empty 的有向纠偏（°）",title=f"前五步命令方向：目标象限为右下（{metrics['turn_flips']}/{metrics['turn_eligible']}）")
    axs[1].legend(fontsize=7, loc="upper left", ncol=2)
    for ext in ("png", "pdf"):
        fig.savefig(figs/f"paired_mechanism.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    main(p.parse_args().out.resolve())
