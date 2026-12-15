"""Static, reproducible figures from the completed raw paired experiment."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from protocol import ANGLES, MASKS, PRIMARY, TASKS, load, require, save_json


def rate_intervals(rows, arms):
    """Pointwise percentile intervals; paired resampling within each fixed task."""
    groups = [[r for r in rows if r["task"]==key] for key in TASKS]
    rng = random.Random(4512)
    draws = {a:[] for a in arms}
    for _ in range(5000):
        sample = [r for group in groups if group for r in rng.choices(group,k=len(group))]
        for a in arms:
            vals = [r[a] for r in sample if a in r]
            if vals:
                draws[a].append(100*sum(vals)/len(vals))
    result = []
    for a in arms:
        vals = [r[a] for r in rows if a in r]
        if not vals:
            continue
        d = sorted(draws[a])
        lo,hi = (d[int(q*(len(d)-1))] for q in (.025,.975))
        result.append(dict(arm=a,n=len(vals),success=sum(vals),pct=100*sum(vals)/len(vals),lo=lo,hi=hi))
    return result


def main(out):
    diag = load(out/"diagnostics.json")
    require(diag["verified"],"run details.py first")
    dest = out/"figures"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":["DejaVu Sans","Droid Sans Fallback"],"font.size":10,
        "axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42,"svg.fonttype":"none"})
    rows = []
    for key in TASKS:
        for r in load(out/"test"/f"{key}_45.json")["trials"]:
            if r["arms"]:
                rows.append(dict(task=key,init=r["init"],**{k:int(a["success"]) for k,a in r["arms"].items()}))
    figure_data = dict(source="test/*.json, test/pairs.csv, val/*.json; details.py diagnostics.json",
                       source_commit=diag["source_commit"],rate_bootstrap_draws=5000,rate_bootstrap_seed=4512)

    def save(fig,name,description):
        for ext in ("png","pdf","svg"):
            metadata = {"Description":description} if ext=="svg" else {"Subject":description} if ext=="pdf" else {"Description":description}
            fig.savefig(dest/f"{name}.{ext}",dpi=180,metadata=metadata)
        plt.close(fig)

    def rate_plot(stats,labels,title,name,description,baseline=None):
        fig,ax = plt.subplots(figsize=(9.5,5),layout="constrained")
        x = np.arange(len(stats));y = [s["pct"] for s in stats]
        err = [[max(0,s["pct"]-s["lo"]) for s in stats],[max(0,s["hi"]-s["pct"]) for s in stats]]
        ax.errorbar(x,y,yerr=err,fmt="o-",capsize=4,color="#2878a5",lw=1.8)
        for i,s in enumerate(stats):
            ax.annotate(f"{s['success']}/{s['n']}",(i,s["pct"]),xytext=(0,8),textcoords="offset points",ha="center")
        if baseline is not None:
            ax.axhline(baseline["pct"],color="grey",ls="--",label=f"empty {baseline['success']}/{baseline['n']}")
            ax.legend(loc="upper left")
        ax.set(xticks=x,xticklabels=labels,ylim=(-3,108),ylabel="第二次尝试成功率（%）",title=title)
        ax.text(.01,-.16,"误差线：5,000 次任务内配对重采样的逐项 95% 区间；仅描述固定任务的首败样本。",transform=ax.transAxes,fontsize=9)
        save(fig,name,description)

    stats = rate_intervals(rows,["empty",*[f"A{i}" for i in range(1,7)]])
    figure_data["length_rates"] = stats
    rate_plot(stats[1:],["25\nA1","50\nA2","75\nA3","100\nA4","150\nA5","完整\nA6"],
        f"历史前缀长度与成功率（共同首败 F={len(rows)}）","length_success",
        "Source: test/*.json and test/by_task.csv. A6 uses each task's full 220/280/300-step failure. "+json.dumps(stats),stats[0])

    fig,axs = plt.subplots(1,3,figsize=(15,5.2),layout="constrained",sharey=True)
    titles = ["延长前缀 A4 − A1","闭爪附近 B2 − B4","全程稀疏 B3 − A1"]
    names = [*TASKS,"all"]
    for ax,(a,b),title in zip(axs,PRIMARY,titles):
        for i,key in enumerate(names):
            r = next(z for z in diag["primary"] if (z["task"],z["A"],z["B"])==(key,a,b))
            color = "#222222" if key=="all" else "#2878a5"
            y = len(names)-1-i
            ax.plot([r["lo"],r["hi"]],[y,y],color=color,lw=2)
            ax.scatter([r["delta_pp"]],[y],color=color,marker="D" if key=="all" else "o",s=38)
            ax.annotate(f"n={r['n']}, {r['A_wins']}:{r['B_wins']}",(r["delta_pp"],y),
                        xytext=(4,7),textcoords="offset points",fontsize=8)
        ax.axvline(0,color="grey",lw=.8)
        overall = next(z for z in diag["primary"] if (z["task"],z["A"],z["B"])==("all",a,b))
        ax.set(xlim=(-105,105),ylim=(-.6,7),xlabel="配对成功率差（百分点）",title=title+f"\n总体 Holm p={overall['holm']:.3g}")
    axs[0].set(yticks=list(range(7)),yticklabels=["合计",*reversed(list(TASKS))])
    fig.suptitle("三项固定主比较：共同可用首败内配对，区间未作多重校正；标注为 n、仅左:仅右",fontsize=11)
    save(fig,"primary_by_task","Source: test/pairs.csv, raw test/*.json; task-specific paired bootstrap: 5000 draws, seed4512. "+json.dumps(diag["primary"]))

    fig,ax = plt.subplots(figsize=(10,5.3),layout="constrained")
    colors = {25:"#2878a5",28:"#e28728",31:"#428b55","all":"#222222"}
    offsets = {25:-.18,28:-.06,31:.06,"all":.19}
    for theta in (*ANGLES,"all"):
        label = "总体（同初态的三角度成组）" if theta=="all" else f"|θ|={theta}°"
        first = True
        for i,mask in enumerate(MASKS):
            r = next(x for x in diag["validation_contrasts"] if x["theta_abs"]==theta and x["mask"]==mask)
            if not r["n"]:
                continue
            y = i+offsets[theta]
            ax.plot([r["lo"],r["hi"]],[y,y],color=colors[theta],alpha=.7,lw=1.5)
            ax.scatter([r["delta_pp"]],[y],color=colors[theta],s=35,marker="D" if theta=="all" else "o",label=label if first else None)
            if theta=="all":
                ax.annotate(f"{r['success_mask']}/{r['n']} vs {r['success_original']}/{r['n']}",
                            (r["delta_pp"],y),xytext=(5,5),textcoords="offset points",fontsize=8)
            first = False
    ax.axvline(0,color="grey",lw=.8)
    ax.set(yticks=range(4),yticklabels=["25：M25 − A1","50：M50 − A2","75：M75 − A3","100：M100 − A4"],
           xlabel="去重掩码 − 原始重复输入（百分点）",title="验证集输入格式诊断（初态30–34；未测试掩码在±45°上的效果）")
    ax.legend(fontsize=9,loc="best")
    save(fig,"validation_mask","Source: val/*.json, val/pairs.csv and val/by_angle.csv. CIs: task-initial cluster bootstrap, 5000 draws. "+json.dumps(diag["validation_contrasts"]))

    closed = [r for r in rows if "B2" in r]
    if closed:
        position = rate_intervals(closed,["empty","A1","B1","B2","B3","B4","A6"])
        figure_data["positions_common_close_cohort"] = position
        rate_plot(position[1:],["早期25\nA1","末尾25\nB1","闭爪附近25\nB2","全程稀疏25\nB3","随机连续25\nB4","完整\nA6"],
            f"历史位置与时间覆盖（共同可构造 B2 的首败 C={len(closed)}）","temporal_positions",
            "Source: raw test/*.json; all conditions restricted to identical close-eligible first failures. "+json.dumps(position),position[0])
    save_json(out/"figure_data.json",figure_data)
    print("Exported PNG/PDF/SVG figures with embedded data source descriptions.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    main(p.parse_args().out.resolve())
