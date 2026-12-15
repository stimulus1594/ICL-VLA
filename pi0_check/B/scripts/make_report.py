"""Merged report of pi0_check (GOAL.md 7): pi0_check/report/REPORT.md, numbers.json, figures/*.png and REPORT_inline.md
(the same report with the figures embedded as base64), from A's cells (pi0_check/A/outputs/DONE_A.json and the files it
lists), B's cells (pi0_check/B/outputs/), relayout's b0h cells, contextflow_pi05's B0 training-task cells and the paper's
numbers (contextflow_pi05/GOAL.md line 49). The answers to the seven questions of GOAL.md 0 follow the rules of GOAL.md 6,
fixed before the evaluation; every number is computed here from those files.

  source pi0_check/B/env.sh; python pi0_check/B/scripts/make_report.py [--done <DONE_A.json>] [--out <dir>]
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import re
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_report_b as RB  # noqa: E402
import pcstats as P  # noqa: E402

STEPS = (10000, 20000, 29999)
INSTR = ("true", "butter", "empty")
OBJ, SPA = ("O1", "O2"), ("S1", "S2")
PI0 = ("A32", "A40", "B36", "B32")
ALL = ("B0", "A32", "A40", "B36", "B32")
COLORS = {"paper": "#999999", "B0": "#8c564b", "A32": "#1f77b4", "A40": "#aec7e8", "B36": "#d62728", "B32": "#ff9896"}


def load_a(done_path: pathlib.Path) -> tuple[dict, dict]:
    done = json.loads(done_path.read_text())
    cells = {}
    for c in done["cells"]:
        m = {"a32": "A32", "a40": "A40"}[c["model"]]
        p = pathlib.Path(c["path"])
        p = p if p.is_absolute() else P.PA / p
        cell = P.Cell(p, c["task"])
        assert cell.k == c["num_success"] and cell.n == c["num_trials"] == 50, (p, cell.k, c["num_success"])
        cells[(m, int(c["step"]), c["instruction"], c["task"])] = cell
    return cells, done


def table_row(cells, m, step=29999):
    g = {k: cells.get((m, step, "true", k)) for k in P.HELD}
    t = {k: cells.get((m, step, "true", k)) for k in P.TRAIN}
    if not all(g.values()):
        return None
    out = {k: g[k].k for k in P.HELD}
    out["Spatial"] = out["S1"] + out["S2"]
    out["Object"] = out["O1"] + out["O2"]
    out["total"] = out["Spatial"] + out["Object"]
    out["gate"] = sum(c.k for c in t.values()) if all(t.values()) else None
    out["files"] = {k: str(c.path) for k, c in {**g, **t}.items() if c}
    return out


def figures(cells, pap, fig_dir: pathlib.Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    # 1. Object / Spatial with Wilson intervals
    names = ["paper"] + list(ALL)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (title, keys) in zip(axes, (("Object (O1+O2), step 29999", OBJ), ("Spatial (S1+S2), step 29999", SPA))):
        for j, m in enumerate(names):
            if m == "paper":
                k = sum(pap["per_task"][x] for x in keys)
                ax.bar(j, k, color=COLORS[m])
                top = k
            else:
                g = RB.get(cells, m, 29999, "true", keys)
                if not g:
                    continue
                k = sum(c.k for c in g.values())
                lo, hi = P.wilson(k, 100)
                ax.bar(j, k, color=COLORS[m], yerr=[[k - 100 * lo], [100 * hi - k]], capsize=4)
                top = 100 * hi
            ax.text(j, top + 1.5, str(k), ha="center", fontsize=8)
        ax.set_xticks(range(len(names)), ["paper pi0" if n == "paper" else n for n in names])
        ax.set_title(title); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("successes / 100 (Wilson 95%)")
    fig.tight_layout(); fig.savefig(fig_dir / "success.png", dpi=120); plt.close(fig)
    out["success"] = "figures/success.png"
    # 2. held-out success vs checkpoint
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (title, keys) in zip(axes, (("Object (O1+O2)", OBJ), ("Spatial (S1+S2)", SPA))):
        for m in ALL:
            xs, ys, el, eh = [], [], [], []
            for s in STEPS:
                g = RB.get(cells, m, s, "true", keys)
                if g:
                    k = sum(c.k for c in g.values())
                    lo, hi = P.wilson(k, 100)
                    xs.append(s); ys.append(k); el.append(k - 100 * lo); eh.append(100 * hi - k)
            if xs:
                ax.errorbar(xs, ys, yerr=[el, eh], marker="o", capsize=3, color=COLORS[m], label=m)
        ax.axhline(sum(pap["per_task"][x] for x in keys), color=COLORS["paper"], ls="--", label="paper pi0")
        ax.set_title(title); ax.set_xticks(STEPS); ax.set_xlabel("checkpoint step"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("successes / 100 (Wilson 95%)")
    h, lab = axes[0].get_legend_handles_labels()
    axes[1].legend(h, lab, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.84))  # room between A40 and the rest
    fig.tight_layout(); fig.savefig(fig_dir / "checkpoints.png", dpi=120); plt.close(fig)
    out["checkpoints"] = "figures/checkpoints.png"
    # 3. nearest object at the first close, O1 / O2 x three instructions, stacked
    objs = set()
    fates = {}
    for m in ALL:
        for k in OBJ:
            for i in INSTR:
                c = cells.get((m, 29999, i, k))
                if c is not None and c.layout is not None:
                    fates[(m, k, i)] = P.fate(c)["nearest_at_first_close"]
                    objs |= set(fates[(m, k, i)])
    order = sorted(objs, key=lambda o: (o == P.NO_CLOSE, o))
    # one fixed colour per LIBERO-Object object (the ten objects of the suite), grey for no close
    known = ["alphabet_soup_1", "bbq_sauce_1", "butter_1", "chocolate_pudding_1", "cream_cheese_1", "ketchup_1", "milk_1",
             "orange_juice_1", "salad_dressing_1", "tomato_sauce_1"]
    cmap = plt.get_cmap("tab10")
    ocol = {o: ("#dddddd" if o == P.NO_CLOSE else cmap(known.index(o) if o in known else 9)) for o in order}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, k in zip(axes, OBJ):
        labels, x = [], 0
        for m in ALL:
            for i in INSTR:
                f = fates.get((m, k, i))
                if f is None:
                    continue
                bottom = 0
                for o in order:
                    v = f.get(o, 0)
                    if v:
                        ax.bar(x, v, bottom=bottom, color=ocol[o], width=0.8)
                        bottom += v
                labels.append(f"{m}\n{i}")
                x += 1
            x += 0.5
        pos, xx = [], 0
        for m in ALL:
            n_i = sum((m, k, i) in fates for i in INSTR)
            pos += [xx + j for j in range(n_i)]
            xx += n_i + 0.5 if n_i else 0
        ax.set_xticks(pos, labels, fontsize=7)
        ax.set_title(f"{k} ({P.TARGET[k].replace('_1', '')}): nearest object at the first gripper close")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("trials / 50")
    handles = [plt.Rectangle((0, 0), 1, 1, color=ocol[o]) for o in order]
    fig.legend(handles, [o.replace("_1", "") for o in order], loc="upper center", ncol=min(len(order), 10), fontsize=8,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(fig_dir / "nearest.png", dpi=120); plt.close(fig)
    out["nearest"] = "figures/nearest.png"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--done", default=str(P.PA / "outputs" / "DONE_A.json"))
    ap.add_argument("--out", default=str(P.ZW / "pi0_check" / "report"))
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out)
    a_cells, done = load_a(pathlib.Path(args.done))
    cells = {**RB.collect(), **a_cells}
    pap = P.paper()
    num: dict = {"generated_utc": time.strftime("%F %T", time.gmtime()), "done_a": args.done,
                 "done_a_time_utc": done.get("time_utc"), "done_a_checks_all_ok": done.get("checks_all_ok"),
                 "paper": pap, "summary": {}, "comparisons": {}, "paper_comparisons": {}, "fate": {}, "answers": {}}
    for m in ALL:
        num["summary"][m] = table_row(cells, m)
    for (m, s, i, k), c in sorted(cells.items(), key=lambda x: str(x[0])):
        num.setdefault("cells", {})[f"{m}/{s}/{i}/{k}"] = {"k": c.k, "n": c.n, "file": str(c.path)}
    missing = [m for m in ALL if num["summary"][m] is None or num["summary"][m]["gate"] is None]
    assert not missing, f"missing cells for {missing}"

    # gate
    gate = {m: num["summary"][m]["gate"] for m in ALL}
    num["gate"] = {m: {"total": g, "pass": g >= P.GATE} for m, g in gate.items()}
    failed_gate = [m for m in ALL if gate[m] < P.GATE]

    # pairwise comparisons (GOAL.md 6)
    comps = {"Q2": ("B36", "B0"), "Q3": ("A32", "B32"), "Q4": ("B32", "B36"), "Q5": ("A40", "A32")}
    for q, (a, b) in comps.items():
        for scope, keys in (("Object", OBJ), ("Spatial", SPA), ("all4", tuple(P.HELD))):
            num["comparisons"][f"{q}/{scope}"] = {"model_a": a, "model_b": b, **P.paired(
                RB.get(cells, a, 29999, "true", keys), RB.get(cells, b, 29999, "true", keys), keys)}
    # against the paper (Wilson interval of the model)
    for m in ALL:
        r = {}
        for scope, keys, n in (("Object", OBJ, 100), ("Spatial", SPA, 100), ("O1", ("O1",), 50), ("O2", ("O2",), 50),
                               ("S1", ("S1",), 50), ("S2", ("S2",), 50)):
            k = sum(num["summary"][m][x] for x in keys)
            kp = sum(pap["per_task"][x] for x in keys)
            lo, hi = P.wilson(k, n)
            r[scope] = {"k": k, "n": n, "paper": kp, "wilson": [lo, hi], "verdict": P.paper_side(kp, n, lo, hi)}
        num["paper_comparisons"][m] = r
    # fate
    for m in ALL:
        for k in OBJ:
            fs = {i: P.fate(cells[(m, 29999, i, k)]) for i in INSTR}
            num["fate"][f"{m}/{k}"] = {"per_instruction": fs, "rule": P.fate_rule(fs, k)}

    C = num["comparisons"]
    v = {q: C[f"{q}/Object"]["verdict"] for q in comps}
    a32_paper = num["paper_comparisons"]["A32"]["Object"]["verdict"]
    a40_paper = num["paper_comparisons"]["A40"]["Object"]["verdict"]
    # question 7 (GOAL.md 6): rows 1-4 in order, the first that holds; row 5 on its own
    q7_rows = [
        (v["Q2"] == "高于" and v["Q3"] == "没有明显差别", "差距主要来自底座（π0 对 π0.5）"),
        (v["Q2"] == "高于" and v["Q3"] == "高于", "底座和代码管线都有影响"),
        (v["Q2"] == "没有明显差别" and v["Q3"] == "高于", "差距主要来自代码和数据管线（第 1.4 节表里的差别），不在底座"),
        (v["Q2"] == "没有明显差别" and v["Q3"] == "没有明显差别" and a32_paper == "低于论文",
         "只用训练任务时，论文 π0 的数复现不了，底座和代码也都不是原因"
         + ("。A40 和论文一致，只能说“训练里见过留出任务的 π0 能到论文那样的数”，不能证明论文是这样训的" if a40_paper == "和论文一致" else "")),
    ]
    q7_first = next((i for i, (cond, _) in enumerate(q7_rows) if cond), None)
    q7_row5 = v["Q4"] in ("高于", "低于")
    num["answers"]["Q7"] = {"verdicts": v, "A32_vs_paper": a32_paper, "A40_vs_paper": a40_paper,
                            "row_matched": None if q7_first is None else q7_first + 1,
                            "conclusion": "不确定" if q7_first is None else q7_rows[q7_first][1],
                            "row5_training_tasks_matter": q7_row5, "gate_failed": failed_gate}

    figs = figures(cells, pap, out_dir / "figures")
    md: list[str] = []
    w = md.append
    s = num["summary"]
    w("# pi0_check 合并报告：只给指令时，论文的 π0 为什么在留出的 Object 任务上远高于 B0")
    w("")
    w(f"本报告由 `python pi0_check/B/scripts/make_report.py` 在 {num['generated_utc']} UTC 生成。数字都由脚本从结果文件算出："
      f"A 的格子读自 `pi0_check/A/outputs/DONE_A.json`（{done.get('time_utc')} UTC，{done.get('host')}，A 的核对 all_ok = {done.get('checks_all_ok')}）列出的文件，"
      "B 的格子读自 `pi0_check/B/outputs/eval/`，B0 第 29999 步读自 relayout 的 b0h 格子和 contextflow_pi05 的 B0 训练任务格子，"
      f"论文的数读自 `{pap['source']}`。全部数字和对应文件在 `numbers.json`。任务书 `pi0_check/GOAL.md`，分报告 "
      "`pi0_check/A/outputs/report/REPORT_A.md`、`pi0_check/B/outputs/report/REPORT_B.md`。")
    w("")
    w("## 1. 总表（第 29999 步，`true` 指令，成功次数 / 50；Spatial、Object / 100，合计 / 200）")
    w("")
    w("| 模型 | 底座 | 代码 | 训练任务 | S1 | S2 | O1 | O2 | Spatial | Object | 合计 | 训练门槛（/200） |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    pt = pap["per_task"]
    w(f"| 论文 π0 | π0 | 官方 | 训练任务（论文） | {pt['S1']} | {pt['S2']} | {pt['O1']} | {pt['O2']} | {pap['Spatial']} | {pap['Object']} | {pap['total']} | — |")
    desc = {"B0": ("π0.5", "我们", "36"), "A32": ("π0", "官方", "32"), "A40": ("π0", "官方", "40（含留出任务）"),
            "B36": ("π0", "我们", "36"), "B32": ("π0", "我们", "32")}
    for m in ALL:
        r = s[m]
        w(f"| {m} | {desc[m][0]} | {desc[m][1]} | {desc[m][2]} | {r['S1']} | {r['S2']} | {r['O1']} | {r['O2']} | "
          f"{P.fmt_ci(r['Spatial'], 100)} | **{P.fmt_ci(r['Object'], 100)}** | {P.fmt_ci(r['total'], 200)} | "
          f"{r['gate']}{'' if r['gate'] >= P.GATE else '（**未过门槛**）'} |")
    w("")
    w("- [ ] 是 Wilson 95% 区间（%）。论文的数是项目页百分比乘 50（论文没有逐次结果）。B0 第 29999 步是 relayout 的 b0h 格子；"
      "B0 的训练门槛来自 contextflow_pi05 的格子（没有颜色修正）。训练门槛 = TS1 + TS2 + TO1 + TO2，要求 ≥ 140。")
    w(f"- 训练门槛：{'所有模型都过了' if not failed_gate else '没过的模型：' + '、'.join(failed_gate) + '（按第 6 节不进结论）'}。")
    w("")
    w(f"![各模型 Object 和 Spatial 的成功次数]({figs['success']})")
    w("")
    w("## 2. 比较（第 6 节的规则，评测前定好）")
    w("")
    w("两个模型比：按（任务，初始状态）配对，Object 的 100 对，双侧精确 McNemar。差 ≥ 20 次且 p < 0.01 为高于 / 低于；差 < 10 次且 p ≥ 0.05 为没有明显差别；其他为不确定。")
    w("")
    w("| 问题 | 比较 | 范围 | 前者 | 后者 | 差 | 不一致的对数（只有前者成功 / 只有后者成功） | p | 结论 |")
    w("|---|---|---|---|---|---|---|---|---|")
    qname = {"Q2": "2 底座", "Q3": "3 代码", "Q4": "4 训练任务", "Q5": "5 参照"}
    for q in comps:
        for scope in ("Object", "Spatial", "all4"):
            r = C[f"{q}/{scope}"]
            label = {"Object": "Object", "Spatial": "Spatial（补充）", "all4": "4 个任务（补充）"}[scope]
            w(f"| {qname[q]} | {r['model_a']} 对 {r['model_b']} | {label} | {r['a']}/{r['n']} | {r['b']}/{r['n']} | {r['diff']:+d} | "
              f"{r['discordant']}（{r['a_only']} / {r['b_only']}） | {P.fmt_p(r['p'])} | {say(r['model_a'], r['model_b'], r['verdict'])}"
              f"{'' if scope == 'Object' else '（补充）'} |")
    w("")
    w("和论文比：论文没有逐次结果，不能配对。论文的数落在模型的 Wilson 95% 区间里算“和论文一致”，否则按区间在论文值的哪一侧写“低于论文”或“高于论文”。")
    w("")
    w("| 模型 | 范围 | 模型 | Wilson 95% | 论文 | 结论 |")
    w("|---|---|---|---|---|---|")
    for m in ("A32", "A40", "B36", "B32", "B0"):
        for scope in ("Object", "O1", "O2", "Spatial", "S1", "S2"):
            r = num["paper_comparisons"][m][scope]
            w(f"| {m} | {scope} | {r['k']}/{r['n']} | [{100 * r['wilson'][0]:.0f}%, {100 * r['wilson'][1]:.0f}%] | {r['paper']}/{r['n']} | {r['verdict']} |")
    w("")
    w(f"![成功次数随检查点的变化]({figs['checkpoints']})")
    w("")
    w("中间检查点（第 10000、20000 步）只作补充，不进结论：")
    w("")
    w("| 模型 | 第 10000 步 Object / Spatial | 第 20000 步 Object / Spatial | 第 29999 步 Object / Spatial |")
    w("|---|---|---|---|")
    for m in ALL:
        row = []
        for st in STEPS:
            go, gs = RB.get(cells, m, st, "true", OBJ), RB.get(cells, m, st, "true", SPA)
            row.append(f"{sum(c.k for c in go.values()) if go else '—'} / {sum(c.k for c in gs.values()) if gs else '—'}")
        w(f"| {m} | {' | '.join(row)} |")
    w("")
    # A32 with the official client (A's job, GOAL.md 3.6): supplementary, not part of the rules
    oc_rows = []
    for e in done.get("official_client") or []:
        pth = pathlib.Path(e["path"])
        pth = pth if pth.is_absolute() else P.PA / pth
        if not pth.exists():
            continue
        res = json.loads(pth.read_text())
        per = {int(t["task_id"]): t for t in res.get("per_task_results", [])}
        oc_rows.append((e.get("model"), e.get("suite"), per, res.get("summary", {}), str(pth)))
    if oc_rows:
        num["official_client"] = {}
        w("A32 第 29999 步用官方客户端（`code_official/examples/libero/main.py`，A 做的，补充，不进结论）和用我们的客户端的对照（每个任务 50 次）：")
        w("")
        w("| 任务 | 官方客户端 | 我们的客户端 |")
        w("|---|---|---|")
        for key, (suite, tid) in {**P.HELD, **P.TRAIN}.items():
            for m_, su, per, summ, pth in oc_rows:
                if su == suite and tid in per:
                    ours = cells.get(("A32", 29999, "true", key))
                    num["official_client"][key] = {"official": per[tid]["successes"], "episodes": per[tid]["episodes"],
                                                   "ours": ours.k if ours else None, "file": pth}
                    w(f"| {key}（{suite} {tid}） | {per[tid]['successes']}/{per[tid]['episodes']} | {ours.k if ours else '—'}/50 |")
        for m_, su, per, summ, pth in oc_rows:
            num["official_client"][f"{su}_total"] = summ
            w(f"| {su} 全部 {summ.get('num_tasks_evaluated')} 个任务 | {summ.get('total_successes')}/{summ.get('total_episodes')} | — |")
        w("")
        w("按任务书第 3.6 节，官方客户端是在我们的环境里用 runpy 跑的，先打颜色修正补丁，细节见 REPORT_A.md；结果文件路径见 `numbers.json` 的 `official_client`。")
        w("")
    w("## 3. 去向（第 29999 步，O1、O2，三种指令）")
    w("")
    w("第一次合夹爪时离哪个物体最近（`first_close.dist_objects_now` 里最小的，不算篮子；没合上单独算一类）、抓起了什么（`lifted`）、什么进了篮子（`goal_predicates`）。每格 50 次。"
      "`butter` 是 `pick up the butter and place it in the basket`（libero_object 6，所有划分里都是训练任务）；`empty` 是空指令。")
    w("")
    w(f"![第一次合夹爪时最近的物体]({figs['nearest']})")
    w("")
    w("| 模型 | 任务 | 指令 | 合夹爪时最近的物体 | 抓起 | 进篮子 | 原任务成功 |")
    w("|---|---|---|---|---|---|---|")
    show = lambda d: "，".join(f"{P.cn(o)} {x}" for o, x in d.items()) or "—"  # noqa: E731
    for m in ALL:
        for k in OBJ:
            for i in INSTR:
                f = num["fate"][f"{m}/{k}"]["per_instruction"][i]
                w(f"| {m} | {k} | {i} | {show(f['nearest_at_first_close'])} | {show(f['lifted'])} | {show(f['in_basket'])} | {cells[(m, 29999, i, k)].k} |")
    w("")
    w("| 模型 | 任务 | `true` 离目标最近 | `butter` 离黄油最近 | 最常去的物体（true / butter / empty） | 它的比例 | 判定 |")
    w("|---|---|---|---|---|---|---|")
    for m in ALL:
        for k in OBJ:
            r = num["fate"][f"{m}/{k}"]["rule"]
            modes = " / ".join(P.cn(r["modes"][i]) for i in INSTR)
            sh = " / ".join(f"{100 * r['mode_shares'][i]:.0f}%" for i in INSTR)
            w(f"| {m} | {k} | {100 * r['target_share_true']:.0f}% | {100 * r['butter_share_butter']:.0f}% | {modes} | {sh} | {r['rule']} |")
    w("")
    w("判定规则（第 6 节）：“按物体名找目标”= `true` 时离目标最近的 ≥ 50%，并且 `butter` 时离黄油最近的 ≥ 50%；"
      "“不看物体名”= 三种指令下最常去的是同一个物体，而且它的比例两两相差都不到 20 个百分点；其他照实写。“它的比例”是 `true` 时最常去的那个物体在三种指令下的比例。")
    w("")

    # --- answers
    w("## 4. 回答第 0 节的 7 个问题")
    w("")
    pc = num["paper_comparisons"]
    w(f"**1. A32 能复现论文 π0 的数吗？** A32 的 Object {pc['A32']['Object']['k']}/100（Wilson 95% "
      f"[{100 * pc['A32']['Object']['wilson'][0]:.0f}%, {100 * pc['A32']['Object']['wilson'][1]:.0f}%]），论文 {pap['Object']}/100：{pc['A32']['Object']['verdict']}。"
      f"逐个任务：O1 {pc['A32']['O1']['k']}/50 对论文 {pap['per_task']['O1']}/50，{pc['A32']['O1']['verdict']}；O2 {pc['A32']['O2']['k']}/50 对 {pap['per_task']['O2']}/50，{pc['A32']['O2']['verdict']}；"
      f"S1 {pc['A32']['S1']['k']}/50 对 {pap['per_task']['S1']}/50，{pc['A32']['S1']['verdict']}；S2 {pc['A32']['S2']['k']}/50 对 {pap['per_task']['S2']}/50，{pc['A32']['S2']['verdict']}。"
      + (lambda oc: "" if not oc or "O1" not in oc or "O2" not in oc else
         f"补充：A32 用官方客户端时 O1 {oc['O1']['official']}/50、O2 {oc['O2']['official']}/50，Object {oc['O1']['official'] + oc['O2']['official']}/100"
         f"（Wilson 95% [{100 * P.wilson(oc['O1']['official'] + oc['O2']['official'], 100)[0]:.0f}%, {100 * P.wilson(oc['O1']['official'] + oc['O2']['official'], 100)[1]:.0f}%]），"
         f"{P.paper_side(pap['Object'], 100, *P.wilson(oc['O1']['official'] + oc['O2']['official'], 100))}。")(num.get("official_client")))
    w("")
    for q, title in (("Q2", "2. 底座：B36 比 B0 高吗？（两者只差底座）"), ("Q3", "3. 代码：A32 和 B32 一样吗？（同一批示范）"),
                     ("Q4", "4. 训练任务：B32 和 B36 一样吗？")):
        r = C[f"{q}/Object"]
        a, b = comps[q]
        w(f"**{title}** Object：{a} {r['a']}/100，{b} {r['b']}/100，差 {r['diff']:+d}，不一致的 {r['discordant']} 对里只有 {a} 成功 {r['a_only']} 对、只有 {b} 成功 {r['b_only']} 对，"
          f"p = {P.fmt_p(r['p'])}：**{say(a, b, r['verdict'])}**。")
        w("")
    r = C["Q5/Object"]
    w(f"**5. 参照：训练里见过留出任务的 A40 有多少？** A40 的 Object {s['A40']['Object']}/100（O1 {s['A40']['O1']}/50，O2 {s['A40']['O2']}/50），"
      f"Wilson 95% [{100 * pc['A40']['Object']['wilson'][0]:.0f}%, {100 * pc['A40']['Object']['wilson'][1]:.0f}%]，对论文 {pap['Object']}/100：**{pc['A40']['Object']['verdict']}**；"
      f"对 A32（{s['A32']['Object']}/100）：差 {r['diff']:+d}，不一致 {r['discordant']} 对（{r['a_only']} / {r['b_only']}），p = {P.fmt_p(r['p'])}，**{say('A40', 'A32', r['verdict'])}**。")
    w("")
    w("**6. 去向**（第 3 节的表）：")
    w("")
    for m in ALL:
        parts = []
        for k in OBJ:
            fr = num["fate"][f"{m}/{k}"]["rule"]
            modes_k = fr["modes"]
            change = "三种指令下最常去的是同一个物体" if fr["same_mode"] else "最常去的物体随指令变了"
            parts.append(f"{k}：{fr['rule']}。`true` 时离{P.cn(P.TARGET[k])}最近 {100 * fr['target_share_true']:.0f}%，`butter` 时离黄油最近 "
                         f"{100 * fr['butter_share_butter']:.0f}%；最常去的物体 true / butter / empty 是 "
                         f"{' / '.join(P.cn(modes_k[i]) for i in INSTR)}（{change}）")
        w(f"- {m}　" + "；".join(parts) + "。")
    w("")
    # what the three instructions do, per model: the most frequent nearest object and its count (from the table above)
    def mode_txt(m, k, i):
        f = num["fate"][f"{m}/{k}"]["per_instruction"][i]["nearest_at_first_close"]
        o = max(f, key=lambda x: (f[x], x))
        return f"{P.cn(o)} {f[o]}"
    for i, label in (("butter", "指令换成“拿黄油”（`butter`）"), ("empty", "不给指令（`empty`）")):
        w(f"{label}时，第一次合夹爪最常离得最近的物体（O1 / O2，次数 / 50）：" + "；".join(
            f"{m} {mode_txt(m, 'O1', i)} / {mode_txt(m, 'O2', i)}" for m in ALL) + "。"
          + ("离黄油最近的次数（O1 + O2）：" + "，".join(
              f"{m} {sum(num['fate'][f'{m}/{k}']['per_instruction'][i]['nearest_at_first_close'].get(P.BUTTER_OBJ, 0) for k in OBJ)}/100" for m in ALL) + "。"
             if i == "butter" else ""))
        w("")
    q7 = num["answers"]["Q7"]
    w(f"**7. 结论：B0 和论文 π0 的差距主要来自哪一样？** 按第 6 节的表：问题 2 {say('B36', 'B0', v['Q2'])}，问题 3 {say('A32', 'B32', v['Q3'])}，"
      f"A32 对论文：{a32_paper}，A40 对论文：{a40_paper}。"
      + (f"前四行里第 {q7['row_matched']} 行成立：**{q7['conclusion']}**。" if q7["row_matched"] else "前四行都不成立：**不确定**。")
      + f"第五行（B32 高于或低于 B36）单独判断：问题 4 {say('B32', 'B36', v['Q4'])}，" + ("成立，**训练任务的选择有影响**。" if q7_row5 else "不成立。"))
    if failed_gate:
        w("")
        w(f"注意：{'、'.join(failed_gate)} 没过训练门槛（< 140/200），按第 6 节不进结论，需要先确认。")
    w("")
    w("## 5. 局限")
    w("")
    w("- 每个模型只训了一次。同配置的两次 CF-B 训练在留出任务上差过 17 对 31/200（`embodied_icl/outputs/cf_check/REPORT.md` 结论第 6 条）。")
    w("- 评测用 MuJoCo 3.8.1 加纹理颜色修正（`eicl.cf_colorspace_eval`），不是官方客户端原本要求的 MuJoCo 3.2.3 环境；A32 在同一环境下用官方客户端的结果见第 2 节末尾和 REPORT_A.md。")
    w("- 两套代码的已知差别（任务书第 1.4 节）：官方用 LeRobot 的 256×256 图像再缩到 224，我们用预先转换的 224×224；官方 z-score 归一化（统计量按 delta 动作算，训练用绝对动作），我们用分位数归一化；"
      "官方 loss 算 32 维，我们算前 7 维。A32 对 B32 的差别就是这些加上代码本身；B36、B32 都用 36 个任务的统计量。")
    w("- 论文没有逐次结果，和论文只能比区间；论文的数是用哪个配置训出来的，代码里看不出来（任务书第 0 节第 4 条）。")
    w("- B0 的训练门槛（191/200）用的是 contextflow_pi05 的评测（没有颜色修正）。")
    w("")
    w("## 6. 文件")
    w("")
    w("- A：`pi0_check/A/outputs/DONE_A.json` 列出的格子（`pi0_check/A/outputs/eval/<a32|a40>/<步数>/<指令>/<suite>/task_XX.json` 和 `.layout.json`），报告 `pi0_check/A/outputs/report/REPORT_A.md`。")
    w("- B：`pi0_check/B/outputs/eval/<b36|b32|b0>/<步数>/<指令>/<suite>/task_XX.json` 和 `.layout.json`，报告 `pi0_check/B/outputs/report/REPORT_B.md`。")
    w("- B0 第 29999 步：`relayout/outputs/eval/b0h/none/<suite>/task_XX.json`（留出任务）、`contextflow_pi05/outputs/eval/b0/<suite>/task_XX.json`（训练任务）。论文：`contextflow_pi05/GOAL.md` 第 49 行。")
    w("- 本报告的全部数字：`pi0_check/report/numbers.json`；图：`pi0_check/report/figures/`。")
    text = "\n".join(md) + "\n"
    for h in ("## 1. 总表", "## 2. 比较", "## 3. 去向", "## 4. 回答", "## 5. 局限", "## 6. 文件",
              *(f"**{i}. " for i in range(1, 8))):
        assert h in text, f"report section missing: {h}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REPORT.md").write_text(text)
    (out_dir / "numbers.json").write_text(json.dumps(num, indent=1, ensure_ascii=False, default=str))

    def inline(m):
        p = out_dir / m.group(2)
        return f"![{m.group(1)}](data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()})"

    (out_dir / "REPORT_inline.md").write_text(re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.png)\)", inline, text))
    print(f"wrote {out_dir / 'REPORT.md'}, REPORT_inline.md, numbers.json; Q7: {q7['conclusion']}")


def say(a: str, b: str, verdict: str) -> str:
    return {"高于": f"{a} 高于 {b}", "低于": f"{a} 低于 {b}", "没有明显差别": f"{a} 和 {b} 没有明显差别"}.get(verdict, f"{a} 对 {b} 不确定")


if __name__ == "__main__":
    main()
