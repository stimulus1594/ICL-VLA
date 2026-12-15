"""REPORT_A.md and REPORT_A_inline.md (vlm_critic/GOAL.md 7, A): generated from vlm_critic/A files only.

  python scripts/make_report_a.py [--methods ...]
Reads: outputs/metrics/<method>.json, outputs/m2/repro_check.json, outputs/m2/grasp_rule_check.json,
outputs/m2/rollout_counts.json, data/episodes.jsonl, data/queries/summary.json, outputs/predictions/<method>/*.jsonl
(status counts), outputs/m3/critic_render_check.json, DONE_DATA.json; writes outputs/report/REPORT_A.md, the inline
copy with base64 figures, outputs/report/numbers_a.json and outputs/report/figures/*.png.
"""

from __future__ import annotations

import argparse
import base64
import collections
import glob
import json
import os
import re
import time

import numpy as np

from vc import episodes as E
from vc import labels as L
from vc import paths as P
from vc import queries as Q
from vc import tasks as T

R = f"{P.OUTPUTS}/report"
FIG = f"{R}/figures"
BASELINES = ["critic", "critic@head", "critic_s2k", "value_dgac", "value_dgac@head", "progress_reg", "siglip_cos",
             "time"]
ZERO_SHOT = ["zs_qwen3vl8b", "zs_qwen3vl8b_cot", "zs_gvl", "zs_roboreward", "zs_sole", "zs_robometer",
             "zs_robometer@progress", "zs_qwen35_9b"]
NAMES = {"critic": "critic（最终进度）", "critic@head": "critic（成功概率头）", "critic_s2k": "critic_s2k",
         "value_dgac": "DGAC 价值（最终进度读出）", "value_dgac@head": "DGAC 价值（成功概率头）", "progress_reg": "进度回归",
         "siglip_cos": "SigLIP 余弦", "time": "t/T", "zs_qwen3vl8b": "Qwen3-VL-8B 只答", "zs_qwen3vl8b_cot": "Qwen3-VL-8B 推理",
         "zs_gvl": "GVL（Qwen3-VL-8B）", "zs_roboreward": "RoboReward-8B", "zs_sole": "SOLE-R1-8B", "zs_robometer": "Robometer-4B",
         "zs_robometer@progress": "Robometer-4B 进度头", "zs_qwen35_9b": "Qwen3.5-9B 只答"}
SEEN_LIBERO = {"zs_robometer": "可能见过", "zs_robometer@progress": "可能见过"}
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"  # system font, read only


def mpl():
    """matplotlib with the Agg backend; Chinese labels fall back to the system's Droid Sans Fallback per glyph."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager

    if os.path.exists(CJK_FONT):
        font_manager.fontManager.addfont(CJK_FONT)
        matplotlib.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
    import matplotlib.pyplot as plt

    return plt


def jl(path):
    with open(path) as f:
        return json.load(f)


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and v != v):
        return "无"
    return f"{v:.{nd}f}"


def fmt_ci(d, nd=3):
    if not d or d.get("value") is None:
        return "无"
    s = fmt(d["value"], nd)
    ci = d.get("ci95")
    if ci and ci[0] is not None:
        s += f" [{fmt(ci[0], nd)}, {fmt(ci[1], nd)}]"
    return s


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def load_metrics(methods):
    out = {}
    for m in methods:
        p = f"{P.METRICS}/{m}.json"
        if os.path.exists(p):
            out[m] = jl(p)
    return out


def role_metrics(mx, m, s, role):
    return (((mx.get(m) or {}).get("sets") or {}).get(s) or {}).get("roles", {}).get(role)


# ---------------------------------------------------------------------------------------------------------------------
# figures

def fig_sources(path):
    """Frame 0 and the last frame of one held-out task (O2) in every source, after vc.frames."""
    plt = mpl()

    from vc import sources as S

    eps = E.load()
    task = T.task_name("libero_object", 5)
    pick = [next(e for e in eps if e["source"] == "hdf5" and e["task"] == task and e["demo"] == 0),
            next(e for e in eps if e["source"] == "gxllll" and e["task"] == task)]
    ro = [e for e in eps if e["source"] == "rollout" and e["task"] == task]
    if ro:
        pick += [next(e for e in ro if e["success"]), next(e for e in ro if not e["success"])]
    mh = next(e for e in eps if e["source"] == "minhao" and e["held"] == "S1")
    s1 = next(e for e in eps if e["source"] == "hdf5" and e["held"] == "S1" and e["demo"] == 0)
    rows = [(e, f"{e['source']} {e['task'][:28]}… {'success' if e['success'] else 'failure'}") for e in pick]
    rows += [(s1, "hdf5 S1 demo 0"), (mh, f"minhao S1 demo {mh['demo']} b{mh['branch_index']} {mh['rung']}")]
    fig, ax = plt.subplots(len(rows), 4, figsize=(10, 2.6 * len(rows)))
    for i, (e, title) in enumerate(rows):
        fr = [0, e["n_frames"] - 1]
        tops = S.read_frames(e["id"], "top", fr)
        wr = S.read_frames(e["id"], "wrist", fr)
        for j, (img, lab) in enumerate(zip(tops + wr, ["top f0", "top last", "wrist f0", "wrist last"])):
            ax[i, j].imshow(img)
            ax[i, j].set_axis_off()
            ax[i, j].set_title(f"{lab}" if j else f"{title}\n{lab}", fontsize=7, loc="left")
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close()


def fig_roc(mx, methods, path):
    plt = mpl()

    from vc import score as SC

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    cmap = plt.get_cmap("tab20")
    for i, m in enumerate(methods):
        root = P.PREDICTIONS
        preds = SC.load_predictions(m, "rollout", "test_unseen", "done", root)
        if not preds:
            continue
        d = SC.episode_done("rollout", "test_unseen", preds)
        s = np.array([v["end"] for v in d.values() if "end" in v and v["end"] == v["end"]])
        y = np.array([v["label_end"] for v in d.values() if "end" in v and v["end"] == v["end"]])
        if len(set(y)) < 2:
            continue
        order = np.argsort(-s)
        tp = np.cumsum(y[order]) / y.sum()
        fp = np.cumsum(1 - y[order]) / (1 - y).sum()
        ax.plot(np.r_[0, fp], np.r_[0, tp], color=cmap(i % 20), lw=1.2, ls="--" if m in BASELINES else "-",
                label=f"{NAMES.get(m, m)} {SC.auc(s[y == 1], s[y == 0]):.3f}")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("rollout test_unseen: AUC_end", fontsize=9)
    ax.legend(fontsize=6, loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


# ---------------------------------------------------------------------------------------------------------------------

def section_rollouts(numbers):
    out = ["## 1 新回合（第 3.2 节）", ""]
    rc = f"{P.OUTPUTS}/m2/rollout_counts.json"
    eps = [e for e in E.load() if e["source"] == "rollout"]
    if not eps:
        return out + ["（新回合还没有建索引。）", ""]
    # cell table
    cells = collections.defaultdict(lambda: [0, 0])
    for e in eps:
        key = (e["model"], e["step"], e["instruction_condition"], e["held"] or "训练任务")
        cells[key][0] += int(e["success"])
        cells[key][1] += 1
    rows = []
    for m in ("b32", "b36", "b0"):
        for st in (10000, 20000, 29999):
            for ins in ("true", "butter", "empty"):
                r = [m, st, ins]
                any_ = False
                for k in ("S1", "S2", "O1", "O2", "训练任务"):
                    v = cells.get((m, st, ins, k))
                    r.append(f"{v[0]}/{v[1]}" if v else "—")
                    any_ |= v is not None
                if any_:
                    rows.append(r)
    out += ["### 1.1 格子和成功次数", "",
            "每格 50 次，初始状态 0–49，seed 7，replan 5，`layout_eval --perturb none`（`layout_m1`），策略代码 `pc_b_m1`，"
            "录制代码 `vc_rec_v1`。训练任务一列是 36 个任务合计（1,800 次）。", "",
            md_table(["模型", "检查点", "指令", "S1", "S2", "O1", "O2", "36 个训练任务"], rows), ""]
    numbers["cells"] = {f"{k[0]}/{k[1]}/{k[2]}/{k[3]}": v for k, v in cells.items()}
    # reproduction
    rp = f"{P.OUTPUTS}/m2/repro_check.json"
    if os.path.exists(rp):
        r = jl(rp)
        t, g = r["summary"]["test"], r["summary"]["gate"]
        out += ["### 1.2 复现核对", "",
                f"和已有结果逐次比成败和步数（`outputs/m2/repro_check.json`）：48 个留出格子 {t['trials']} 次里不一致 "
                f"{t['mismatching_trials']} 次（{t['cells_with_mismatch']} 个格子有差异，单格成功次数最多差 "
                f"{t['max_cell_success_diff']}）；成功 {t['success_new']} 次，原来 {t['success_ref']} 次。8 个门槛格子 "
                f"{g['trials']} 次里不一致 {g['mismatching_trials']} 次。结束时别的物体在目标区域的失败：重跑 "
                f"{t['wrong_object_failures_new']} 次，原来 {t['wrong_object_failures_ref']} 次（失败共 {t['failures_new']} 次）。", ""]
        mism = [(x["cell"], x["trial_diffs"]) for k in ("test", "gate") for x in r[k] if x.get("n_diff")]
        if mism:
            out += ["不一致的试验：", ""] + [f"- {c}: {d}" for c, d in mism] + [""]
        numbers["repro"] = r["summary"]
    # per set / role counts
    rows = []
    summ = jl(f"{P.QUERIES}/summary.json")
    by = collections.defaultdict(lambda: collections.Counter())
    for e in E.load():
        if e["source"] == "rollout":
            s = "rollout"
        elif e["source"] in ("hdf5", "gxllll"):
            s = "demo_gx"
        else:
            s = "branch"
        by[(s, e["role"])]["episodes"] += 1
        by[(s, e["role"])]["success"] += int(bool(e["success"]))
    for s in ("demo_gx", "rollout", "branch"):
        for role in ("train", "val", "test_seen", "test_unseen"):
            c = by.get((s, role))
            if not c:
                continue
            qn = {k.split("_")[-1][:-6]: v["queries"] for k, v in summ.items() if k.startswith(f"{s}_{role}_")}
            qe = {k.split("_")[-1][:-6]: v["episodes"] for k, v in summ.items() if k.startswith(f"{s}_{role}_")}
            rows.append([s, role, c["episodes"], c["success"], c["episodes"] - c["success"],
                         qe.get("done", "—"), qn.get("done", "—"), qe.get("sub", "—"), qn.get("sub", "—")])
    out += ["### 1.3 每个集合、每个角色的回合", "",
            "回合数是索引里这个来源和角色的全部回合（`demo_gx` 是 HDF5 示范加 gxllll 失败）；查询数是查询文件里的。"
            "`demo_gx` 的 val、test_seen 的 `done` 只做 36 个有 gxllll 失败的任务（AUC 用），`sub` 做全部示范。", "",
            md_table(["集合", "角色", "回合", "成功", "失败", "done 回合", "done 查询", "sub 回合", "sub 查询"], rows), ""]
    # wrong object
    un = [e for e in eps if e["role"] == "test_unseen" and not e["success"]]
    w = collections.Counter((e["held"], bool(e["wrong_object"])) for e in un)
    rows = [[k, w[(k, True)], w[(k, False)] + w.get((k, None), 0)] for k in ("S1", "S2", "O1", "O2")]
    rows.append(["合计", sum(w[(k, True)] for k in ("S1", "S2", "O1", "O2")),
                 sum(w[(k, False)] for k in ("S1", "S2", "O1", "O2"))])
    out += ["### 1.4 抓错物体", "", "留出任务失败回合里，结束时别的物体在目标区域（`.layout.json` 里目标以外物体的 "
            "`goal_predicates.at_end`）的次数：", "", md_table(["任务", "别的物体在目标区域", "其余失败"], rows), ""]
    numbers["wrong_object_failures"] = {r[0]: r[1:] for r in rows}
    gp = f"{P.OUTPUTS}/m2/grasp_rule_check.json"
    if os.path.exists(gp):
        g = jl(gp)
        out += ["### 1.5 抓取规则的核对", "",
                f"train 角色的成功回合里只抓了一段的 {g['single_run_grasps']} 个抓取子任务："
                f"第一段抓取规则和 eicl 原规则相差不超过 5 帧的有 {g['within_5_frames']} 个（{100 * g['fraction_within_5']:.1f}%，"
                f"要求 ≥ 95%）。抓了不止一段的 {g['multi_run_grasps']} 个：差的中位数 {fmt(g['multi_diff_frames']['median'], 1)} 帧，"
                f"平均 {fmt(g['multi_diff_frames']['mean'], 1)} 帧，90% 分位 {fmt(g['multi_diff_frames']['p90'], 1)} 帧，"
                f"不超过 5 帧的 {g['multi_diff_frames']['within_5']} 个（`outputs/m2/grasp_rule_check.json`）。", ""]
        numbers["grasp_rule"] = {k: v for k, v in g.items() if k not in ("single_failures", "multi_examples")}
    return out


def section_frames(numbers, inline_imgs):
    out = ["## 2 画面统一和子任务", "", "### 2.1 画面统一（`vc.frames`）", "",
           "所有来源、所有方法都走 `vc.frames.unify_bytes`：HDF5、Minhao 转 180°（原始 robosuite 方向），gxllll 和新回合"
           "本来是正的；128×128 的来源用 PIL 双三次放大到 256×256；JPEG 质量 95（4:2:0）编码一次，读出时只解码。新回合存的就是"
           "这一步的输出（`vcrec.record_eval`），已有来源的统一 JPEG 缓存在 `data/frames/`。下图是同一个任务（O2）不同来源"
           "第 0 帧和最后一帧、以及 S1 的示范和 Minhao 续写（Minhao 的渲染器不同，机械臂颜色不一样）：", ""]
    path = f"{FIG}/sources.png"
    try:
        fig_sources(path)
        out += ["![sources](figures/sources.png)", ""]
        inline_imgs["figures/sources.png"] = path
    except Exception as e:  # noqa: BLE001
        out += [f"（样例图失败：{e}）", ""]
    rows = L.text_table()
    out += ["### 2.2 子任务名字和文字的对照表", "",
            f"{len({r['name'] for r in rows})} 个名字（`vc.labels.subtask_text`）。同一个名字在同一任务里有同类物体时文字带编号，"
            f"所以有的名字对应两种文字，共 {len(rows)} 行：", "",
            md_table(["名字", "文字", "任务数"], [[r["name"], r["text"], len(r["tasks"])] for r in rows]), ""]
    diff = []
    for suite, task in T.all_tasks():
        seqs = collections.Counter(tuple(s["name"] for s in d["subtasks"]) for d in L.task_labels(suite, task)["demos"].values())
        if len(seqs) > 1:
            diff.append([suite, task, "; ".join(f"{' → '.join(k)} ×{v}" for k, v in seqs.most_common())])
    out += ["### 2.3 示范之间子任务顺序不一致的任务", "", f"{len(diff)} 个：", "", md_table(["suite", "任务", "顺序 × 示范数"], diff), ""]
    numbers["subtask_names"] = len({r["name"] for r in rows})
    numbers["subtask_name_text_rows"] = len(rows)
    numbers["tasks_with_order_differences"] = len(diff)
    return out


METRIC_COLS = [("auc_end", "AUC_end"), ("auc_first", "AUC_first"), ("f1@10", "F1@10"), ("f1@5", "F1@5"), ("rho", "ρ")]


def section_metrics(mx, methods, numbers):
    out = ["## 3 指标", "", "区间是 1000 次按簇重采样的 95% 区间（第 3.6 节）。没有的指标写“无”。阈值和读出都只在同一集合的 val 上选。", ""]
    out += section_methods(mx, methods)
    numbers["metrics"] = {}
    for s in ("rollout", "demo_gx", "branch"):
        for role in ("test_unseen", "test_seen", "val"):
            rows = []
            for m in methods:
                r = role_metrics(mx, m, s, role)
                if not r or m == "zs_gvl":
                    continue
                row = [NAMES.get(m, m) + (f"（{SEEN_LIBERO[m]}）" if m in SEEN_LIBERO and role == "test_unseen" else "")]
                for k, _ in METRIC_COLS:
                    row.append(fmt_ci(r.get(k)) if role != "val" else fmt((r.get(k) or {}).get("value")))
                if s == "rollout":
                    row.append(fmt_ci(r.get("init_prior_auc")) if role != "val" else fmt((r.get("init_prior_auc") or {}).get("value")))
                    wo = r.get("wrong_object")
                    row.append("无" if not wo else f"{fmt(wo['fpr_wrong'])} / {fmt(wo['fpr_other'])}")
                if s == "branch":
                    row.append(fmt_ci(r.get("fork_rank")) if role != "val" else fmt((r.get("fork_rank") or {}).get("value")))
                    row.append(fmt_ci(r.get("auc_end_any")) if role != "val" else fmt((r.get("auc_end_any") or {}).get("value")))
                row.append(fmt((r.get("false_alarm") or {}).get("value")))
                row.append(fmt((r.get("early") or {}).get("value")))
                rows.append(row)
                numbers["metrics"].setdefault(m, {}).setdefault(s, {})[role] = {
                    k: (r.get(k) or {}).get("value") for k, _ in METRIC_COLS}
            if not rows:
                continue
            head = ["方法"] + [h for _, h in METRIC_COLS]
            if s == "rollout":
                head += ["初始状态先验 AUC", "FPR_wrong / 其余失败"]
            if s == "branch":
                head += ["分叉排序", "AUC_end（success_any）"]
            head += ["误报", "提前"]
            out += [f"### {s} · {role}", "", md_table(head, rows), ""]
        # per held-out task
        rows = []
        for m in methods:
            r = role_metrics(mx, m, s, "test_unseen")
            if not r or "per_task" not in r:
                continue
            for k in ("S1", "S2", "O1", "O2"):
                q = r["per_task"].get(k)
                if not q:
                    continue
                row = [NAMES.get(m, m), k] + [fmt_ci(q.get(c)) for c, _ in METRIC_COLS[:3]]
                if s == "rollout":
                    wo = q.get("wrong_object")
                    row.append("无" if not wo else f"{fmt(wo['fpr_wrong'])} / {fmt(wo['fpr_other'])}")
                rows.append(row)
        if rows:
            head = ["方法", "任务", "AUC_end", "AUC_first", "F1@10"] + (["FPR_wrong / 其余失败"] if s == "rollout" else [])
            out += [f"### {s} · test_unseen 每个留出任务", "", md_table(head, rows), ""]
        if s == "branch":
            out += section_branch_critic()
    out += section_gvl(mx, numbers)
    return out


def section_gvl(mx, numbers):
    """zs_gvl (GOAL.md 4.4): only rho on the demo_gx test_unseen demos and the AUC of the final progress on rollout
    test_unseen; description only, not in the section 6 selection."""
    if "zs_gvl" not in mx:
        return []
    rows = []
    for s, k, lab in (("demo_gx", "rho", "ρ（成功示范，逐回合 Spearman 的平均）"),
                      ("rollout", "auc_final_progress", "最终进度的 AUC（成功对失败）"),
                      ("rollout", "rho", "ρ（成功回合）")):
        r = role_metrics(mx, "zs_gvl", s, "test_unseen") or {}
        x = r.get(k) or {}
        rows.append([s, lab, fmt_ci(x), x.get("n_episodes", "—"), r.get("n_queries", "—"), r.get("missing_last_frame", "—")])
        numbers.setdefault("gvl", {})[f"{s}/{k}"] = x.get("value")
    return ["### 3.y GVL（Qwen3-VL-8B，16 帧打乱顺序，逐帧进度）", "",
            "只有 test_unseen 的 `gvl` 查询（第 3.4 节），没有 val，只作描述，不进第 6 节的选择。", "",
            md_table(["集合", "指标", "值 [95% 区间]", "回合", "查询", "最后一帧缺失"], rows), ""]


def section_format(methods, numbers):
    rows = []
    for m in methods:
        d = f"{P.PREDICTIONS}/{m}"
        if not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(f"{d}/*_*_*.jsonl")):
            name = os.path.basename(p)
            if ".shard" in name or name.endswith("_episodes.jsonl"):
                continue
            st = collections.Counter()
            for line in open(p):
                st[json.loads(line).get("status", "ok")] += 1
            n = sum(st.values())
            if n == 0:
                continue
            bad = n - st.get("ok", 0)
            if m.endswith("_cot") or bad:
                rows.append([NAMES.get(m, m), name[:-6], n, bad, f"{100 * bad / n:.2f}%",
                             ", ".join(f"{k} {v}" for k, v in st.items() if k != "ok")])
    numbers["format_errors"] = rows
    return ["### 3.x 读不出分数的比例", "",
            "推理模式没有 `<answer>` 或回答被截断的记 0.5；SOLE-R1 没有可解析的 `<answer>`、GVL 缺帧的记为缺失。", "",
            md_table(["方法", "查询文件", "查询", "出错", "比例", "类型"], rows) if rows else "（没有出错。）", ""]


def section_reward_models():
    """Numbers from outputs/m3/reward_model_data.json (scripts/reward_model_data.py: hf-mirror dataset API, local model
    cards, Robometer's DATASET_MAP and config, SOLE-R1's code repositories)."""
    p = f"{P.OUTPUTS}/m3/reward_model_data.json"
    if not os.path.exists(p):
        return ["## 4 奖励模型的训练数据里有没有 LIBERO", "", "（`outputs/m3/reward_model_data.json` 还没有生成。）", ""]
    d = jl(p)["models"]
    rr, so, rb = d["zs_roboreward"], d["zs_sole"], d["zs_robometer"]
    rrd, sod, rbt = rr["dataset"], so["dataset"], rb["training"]
    code = so["code"]
    return ["## 4 奖励模型的训练数据里有没有 LIBERO", "",
            "证据都记在 `outputs/m3/reward_model_data.json`（`code/scripts/reward_model_data.py`：hf-mirror 的数据集 API、本地的模型卡、"
            "Robometer 代码里的训练集列表、SOLE-R1 的代码仓库）。", "",
            f"- **RoboReward-8B**（`{rr['model']}` {rr['revision'][:7]}）：数据集 `{rrd['repo']}`（{rrd['sha'][:7]}）的说明写明来自真实机器人数据 "
            f"Open X-Embodiment 和 RoboArena，另外造了负例和差一点成功的回合；{rrd['files']:,} 个文件"
            f"（mp4 {rrd['files_by_extension'].get('mp4', 0):,} 个）的文件名里含 LIBERO 的有 {len(rrd['file_names_with_libero'])} 个；"
            f"模型卡{'提到' if rr['model_card_mentions_libero'] else '没有提到'} LIBERO。判断：没有 LIBERO。",
            f"- **SOLE-R1-8B**（`{so['model']}` {so['revision'][:7]}）：模型卡说训练数据是机器人任务进度样本，加上 SSR-CoT、SpatialVLM、"
            f"Spot-the-diff、Embodied CoT、RoboVQA、Robo2VLM-Reasoning 等通用空间和时序推理数据；数据集 `{sod['repo']}`（{sod['sha'][:7]}）"
            f"约 {sod['used_storage_bytes'] / 1e12:.1f} TB、{sod['files_by_extension'].get('arrow', 0):,} 个 arrow 分片，文件名里含 LIBERO 的有 "
            f"{len(sod['file_names_with_libero'])} 个；代码仓库 `sole-r1-model`（{code['sole-r1-model']['commit'][:7]}，"
            f"{code['sole-r1-model']['files']} 个文件）和 `rewardgen`（{code['rewardgen']['commit'][:7]}，{code['rewardgen']['files']} 个文件）"
            f"里提到 LIBERO 的文件分别有 {len(code['sole-r1-model']['files_mentioning_libero'])} 个和 "
            f"{len(code['rewardgen']['files_mentioning_libero'])} 个，示例视频（{code['rewardgen']['example_videos']} 段）都是 "
            f"{', '.join(code['rewardgen']['example_video_prefixes'])}。arrow 分片的内容没有逐条检查。判断：说明里没有 LIBERO，不能完全排除。",
            f"- **Robometer-4B**（`{rb['model']}` {rb['revision'][:7]}）：检查点的 `config.yaml` 写的训练集是 "
            f"{', '.join('`' + x + '`' for x in rbt['config_train_datasets'])}；robometer 代码（{rbt['robometer_commit'][:7]}，"
            f"`robometer/data/dataset_category.py` 的 `DATASET_MAP`）里它的 {rbt['train_sources']} 个来源中有 "
            f"{len(rbt['libero_train_sources'])} 个是 LIBERO：{', '.join('`' + x + '`' for x in rbt['libero_train_sources'])}，"
            "包括 S1、S2、O1、O2 所在套件（Spatial、Object）的示范和失败回合。判断：有 LIBERO，没见过的任务上的数标“可能见过”。", ""]


def section_comparisons(mx, methods, numbers):
    """The section 6 comparisons that only need A's methods (questions 1, 2, 5, 6); B's merged report has all."""
    from vc import score as SC

    out = ["## 5 第 6 节里只用到 A 的方法的比较", "",
           "差 = 前者 − 后者，成对 bootstrap（同一组簇重采样）；“高于 / 低于”：|差| ≥ 0.05 且区间不含 0；“没有明显差别”：|差| < 0.02 且区间含 0；"
           "其他“不确定”。没有某项指标写“无”。合并报告（B）用同样的规则覆盖全部方法。", ""]
    comp = {}

    def theta(m, s):
        x = ((mx.get(m) or {}).get("sets") or {}).get(s) or {}
        return {"theta_sub": x.get("theta_sub"), "theta_done": x.get("theta_done")}

    def val_of(m, s, k):
        r = role_metrics(mx, m, s, "val")
        return None if not r or not r.get(k) else r[k].get("value")

    # the critic entering section 6: final progress or success head, by rollout val AUC_end
    cv = {m: val_of(m, "rollout", "auc_end") for m in ("critic", "critic@head") if m in mx}
    crit = max(cv, key=lambda m: -1 if cv[m] is None else cv[m]) if cv else None
    zs = [m for m in methods if m.startswith("zs_") and m not in ("zs_gvl", "zs_robometer@progress")]
    zv = {m: val_of(m, "rollout", "auc_end") for m in zs}
    best = max((m for m in zv if zv[m] is not None), key=lambda m: zv[m], default=None)
    zsub = [m for m in zs if val_of(m, "demo_gx", "f1@10") is not None]
    best_f1 = max(zsub, key=lambda m: val_of(m, "demo_gx", "f1@10"), default=None)
    f1_list = ", ".join(NAMES.get(m, m) + " " + fmt(val_of(m, "demo_gx", "f1@10")) for m in zsub)
    out += [f"- critic 的读法按 `rollout` val 的 AUC_end 选：{', '.join(f'{NAMES[m]} {fmt(v)}' for m, v in cv.items())} → "
            f"**{NAMES.get(crit, crit)}**。",
            f"- 零样本方法 `rollout` val 的 AUC_end：{', '.join(f'{NAMES.get(m, m)} {fmt(v)}' for m, v in zv.items())} → 最高 "
            f"**{NAMES.get(best, best)}**" + ("（训练数据含 LIBERO，没见过的任务上的数标“可能见过”，第 4 节）"
                                              if best in SEEN_LIBERO else "") + "。",
            f"- 有 `sub` 的零样本方法 `demo_gx` val 的 F1@10：{f1_list} → 最高 **{NAMES.get(best_f1, best_f1)}**。", ""]
    rows = []
    if crit and best:
        for s in ("rollout", "demo_gx"):
            c = SC.paired(best, crit, s, "test_unseen", "auc_end", theta_a=theta(best, s), theta_b=theta(crit, s))
            rows.append(["问题 1", f"{NAMES.get(best, best)} − {NAMES[crit]}", f"{s} unseen AUC_end", fmt(c.get("diff")),
                         f"[{fmt(c['ci95'][0])}, {fmt(c['ci95'][1])}]" if "ci95" in c else "无", c["verdict"]])
            comp[f"q1/{s}/auc_end"] = c
    # supplementary, outside the section 6 rule: when the selected method's training data contains LIBERO, the same
    # selection (rollout val AUC_end) among the zero-shot methods without LIBERO in their training data
    clean = max((m for m in zv if zv[m] is not None and m not in SEEN_LIBERO), key=lambda m: zv[m], default=None)
    if crit and best in SEEN_LIBERO and clean:
        for s in ("rollout", "demo_gx"):
            c = SC.paired(clean, crit, s, "test_unseen", "auc_end", theta_a=theta(clean, s), theta_b=theta(crit, s))
            rows.append(["问题 1（补充，不属于第 6 节的规则）", f"{NAMES.get(clean, clean)} − {NAMES[crit]}", f"{s} unseen AUC_end",
                         fmt(c.get("diff")), f"[{fmt(c['ci95'][0])}, {fmt(c['ci95'][1])}]" if "ci95" in c else "无",
                         c["verdict"]])
            comp[f"q1_supplementary_no_libero/{s}/auc_end"] = c
    if "critic" in mx and best_f1:  # boundaries: critic's own boundary readout (the head gives no boundaries)
        for s in ("demo_gx", "rollout"):
            c = SC.paired(best_f1, "critic", s, "test_unseen", "f1@10", theta_a=theta(best_f1, s), theta_b=theta("critic", s))
            rows.append(["问题 1", f"{NAMES.get(best_f1, best_f1)} − critic（边界读出）", f"{s} unseen F1@10", fmt(c.get("diff")),
                         f"[{fmt(c['ci95'][0])}, {fmt(c['ci95'][1])}]" if "ci95" in c else "无", c["verdict"]])
            comp[f"q1/{s}/f1@10"] = c
    if rows:
        out += [md_table(["问题", "比较", "指标", "差", "95% 区间", "结论"], rows), ""]
    # question 2: source cues
    rows = []
    for m in methods:
        if m == "zs_gvl":  # its AUC is of the GVL final progress (section 3.y), not a done score
            continue
        a = role_metrics(mx, m, "demo_gx", "test_unseen")
        b = role_metrics(mx, m, "rollout", "test_unseen")
        if not a and not b:
            continue
        af = (a or {}).get("auc_first") or {}
        cue = "无"
        if af.get("value") is not None and af.get("ci95") and af["ci95"][0] is not None:
            lo, hi = af["ci95"]
            cue = "有" if abs(af["value"] - 0.5) >= 0.1 and not (lo <= 0.5 <= hi) else "没有"
        rows.append([NAMES.get(m, m), fmt_ci((a or {}).get("auc_end")), fmt_ci((b or {}).get("auc_end")), fmt_ci(af),
                     cue, fmt_ci((b or {}).get("auc_first")), fmt_ci((b or {}).get("init_prior_auc"))])
    out += ["问题 2（来源）：`demo_gx` 和 `rollout` 的 unseen AUC_end 并排；来源线索 = `demo_gx` unseen |AUC_first − 0.5| ≥ 0.1 且区间不含 0.5。"
            "`rollout` 的 AUC_first 反映初始状态难不难，和“初始状态先验”的 AUC 对照。", "",
            md_table(["方法", "demo_gx AUC_end", "rollout AUC_end", "demo_gx AUC_first", "来源线索", "rollout AUC_first",
                      "初始状态先验 AUC"], rows), ""]
    # question 5
    rows = []
    for m in methods:
        b = role_metrics(mx, m, "rollout", "test_unseen")
        wo = (b or {}).get("wrong_object")
        if not wo:
            continue
        ci = (wo.get("ci95") or {}).get("diff") or [None, None]
        fooled = wo["diff"] is not None and wo["diff"] >= 0.10 and ci[0] is not None and (ci[0] > 0 or ci[1] < 0)
        rows.append([NAMES.get(m, m), fmt(wo["fpr_wrong"]), fmt(wo["fpr_other"]), fmt(wo["diff"]),
                     f"[{fmt(ci[0])}, {fmt(ci[1])}]", "会被抓错物体骗" if fooled else "否", fmt(wo["theta_done"])])
    out += ["问题 5（抓错物体，`rollout` test_unseen）：θ_done 在 `rollout` val 上按平衡准确率选；"
            "“会被抓错物体骗” = FPR_wrong 比其余失败高 10 个百分点以上且差的区间不含 0。", "",
            md_table(["方法", "FPR_wrong", "其余失败", "差", "95% 区间", "判断", "θ_done"], rows) if rows else "（无）", ""]
    # question 6
    rows = []
    for m in methods:
        a = role_metrics(mx, m, "demo_gx", "test_unseen")
        b = role_metrics(mx, m, "rollout", "test_unseen")
        f1 = ((a or {}).get("f1@10") or {}).get("value")
        au = ((b or {}).get("auc_end") or {}).get("value")
        if f1 is None or au is None:
            continue
        rows.append([NAMES.get(m, m), fmt(f1), fmt(au), "达到" if f1 >= 0.7 and au >= 0.8 else "没有达到"])
    out += ["问题 6（E1.3：`demo_gx` unseen F1@10 ≥ 0.7 且 `rollout` unseen AUC_end ≥ 0.8，点估计）：", "",
            md_table(["方法", "demo_gx F1@10", "rollout AUC_end", "E1.3"], rows) if rows else "（无）", ""]
    numbers["comparisons"] = comp
    numbers["selection"] = {"critic_readout": crit, "best_zero_shot_auc": best, "best_zero_shot_f1": best_f1,
                            "best_zero_shot_auc_without_libero_in_training": clean}
    return out

def section_branch_critic():
    """critic did not store per-continuation scores: its branch numbers are cited from critic/outputs/eval/metrics.json
    (minhao_auc_*, fork_rank), no paired comparison (GOAL.md 4.3)."""
    m = jl(f"{P.CR}/outputs/eval/metrics.json")
    rows = []
    for k in ("critic", "critic_s2k", "value_dgac", "progress_reg", "siglip_cos", "time"):
        r = m["methods"].get(k)
        if not r:
            continue
        for split in ("unseen", "seen"):
            x = r[split]
            rows.append([k, split, fmt_ci(x.get("minhao_auc_final_progress")), fmt_ci(x.get("minhao_auc_success_head")),
                         fmt_ci(x.get("fork_rank")), fmt_ci(x.get("fork_rank_success_head"))])
    return ["### branch · critic 和基线（引用）", "",
            "critic 没有存逐条续写的分数，这里直接引用 `critic/outputs/eval/metrics.json`（d5f44，12-02）：Minhao 续写的 AUC 用的是 "
            "`success_any`（对应本表 `branch` 的 AUC_end（success_any）一列），分叉排序用的是动作块（事前预测），"
            "VLM 的分叉排序看的是续写画面（事后）。不做成对比较。", "",
            md_table(["方法", "划分", "AUC（最终进度）", "AUC（成功概率头）", "分叉排序（动作块）", "分叉排序（成功概率头）"], rows), ""]


def section_summary(mx, methods, numbers):
    """Key numbers, generated from the metrics files (no hand-written numbers)."""
    def v(m, s, role, k):
        r = role_metrics(mx, m, s, role)
        return None if not r or not r.get(k) else r[k].get("value")

    rows = []
    for m in methods:
        if m.endswith("@progress") or m == "zs_gvl":
            continue
        rows.append([NAMES.get(m, m), fmt(v(m, "rollout", "val", "auc_end")), fmt(v(m, "rollout", "test_unseen", "auc_end")),
                     fmt(v(m, "rollout", "test_seen", "auc_end")), fmt(v(m, "demo_gx", "test_unseen", "auc_end")),
                     fmt(v(m, "demo_gx", "test_unseen", "f1@10")), fmt(v(m, "branch", "test_unseen", "auc_end"))])
    ro = [e for e in E.load() if e["source"] == "rollout"]
    n_un = sum(1 for e in ro if e["held"])
    s_un = sum(1 for e in ro if e["held"] and e["success"])
    gvl = []
    if "zs_gvl" in mx:
        g_ro = role_metrics(mx, "zs_gvl", "rollout", "test_unseen") or {}
        g_dg = role_metrics(mx, "zs_gvl", "demo_gx", "test_unseen") or {}
        gvl = [f"- GVL（Qwen3-VL-8B，只作描述，不进第 6 节的选择）：`demo_gx` test_unseen 示范上的 ρ "
               f"{fmt_ci(g_dg.get('rho'))}，`rollout` test_unseen 最终进度的 AUC {fmt_ci(g_ro.get('auc_final_progress'))}"
               "（第 3.y 节）。"]
    return ["## 0 摘要", "",
            f"- 新回合共 {len(ro):,} 条（每条一次试验），其中留出任务 {n_un:,} 条、成功 {s_un} 条；重跑的留出格子和已有结果的对照见第 1.2 节。",
            *gvl,
            "- 主指标 `rollout` test_unseen 的 AUC_end 和其他几个数（点估计，区间见第 3 节）：", "",
            md_table(["方法", "rollout val", "rollout unseen", "rollout seen", "demo_gx unseen", "demo_gx unseen F1@10",
                      "branch unseen"], rows), ""]


def section_fixes():
    """Problems found while running M3 and fixed (GOAL.md 2: after results only bugs are fixed, and every fix goes into
    the report). The failed runs' meta files are kept under outputs/predictions/_runs/."""
    out = ["## 8 运行中发现并修过的问题", "",
           "第 2 节规定看到结果以后只修 bug，修过的写进报告。下面前两条是程序崩溃，发生时这个方法还没有任何 val 或测试分数"
           "（零条预测）；修过以后，这个方法照原来的顺序从 val 开始重跑一次（`code/scripts/m3_chain2.sh`，`logs/m3/chain2.log`）。"
           "查询、提示词、读出和判定规则都没有改。", ""]
    rows = []
    for p in sorted(glob.glob(f"{P.PREDICTIONS}/_runs/zs_robometer_failed_*/run_*.meta.json")):
        m = jl(p)
        rows.append(["Robometer-4B", os.path.relpath(p, P.VA), ", ".join(m["files"]),
                     " ".join(str(x) for x in m["worker_rcs"]), sum(v["scored"] for v in m["files"].values())])
    for d in sorted(glob.glob(f"{P.PREDICTIONS}/_runs/zs_qwen35_9b_speed_failed_*")):
        shards = sorted(glob.glob(f"{d}/*.shard*.jsonl"))
        names = sorted({os.path.basename(p).split(".shard")[0] for p in shards})
        rows.append(["Qwen3.5-9B（吞吐测试）", os.path.relpath(d, P.VA) + "/", ", ".join(names), "引擎退出（EngineDeadError）",
                     sum(sum(1 for _ in open(p)) for p in shards)])
    if rows:
        out += [md_table(["方法", "失败的运行", "查询文件", "worker 退出码", "写出的预测"], rows), ""]
    out += ["- **Robometer-4B**（2026-12-07 18:53–19:00，`logs/m3/chain.log`）：RBM 把一个批次里每条轨迹的逐帧头输出 "
            "`torch.stack` 在一起（`robometer/models/rbm.py` 的 `_apply_heads_to_hidden_states`），`done` 查询的帧数从 2 到 8 不等，"
            "混在一个批次里就报 `stack expects each tensor to be equal size`，8 个 worker 在第一批就退出。`m3_chain.sh` 的门槛按"
            "“读不出的比例”判断，零条预测算成 0%，所以没有拦住，测试也照样崩了。修法：`run_robometer.py` 按帧数分批（d598770），"
            "单条轨迹的输入不变；`m3_chain2.sh` 的门槛改成最新一次运行的 worker 全部退出码 0、val 查询全部有分数。"
            "原来按空吞吐算出的 f（`estimate_zs_robometer.json`）作废，移到失败目录里，重跑 val 后重新估计。",
            "- **Qwen3.5-9B**（19:04–19:07，吞吐测试）：vLLM 0.19.1 给它的 gated delta net 层运行时编译 FlashInfer 的 prefill 核，"
            "用的是系统的 nvcc 11.8，不支持 `-std=c++20`，引擎退出，`m3_chain.sh` 记成“跳过”。修法：`run_vlm.py` 给这个模型"
            "传 vLLM 自己的开关 `gdn_prefill_backend=\"triton\"`（d598770，用 vLLM 自带的 Triton/FLA 实现），其余方法不变。",
            "- **Robometer-4B 的速度**（19:25–19:34，不影响分数）：8 个 worker 同时跑时每卡只有约 2.5 条/秒，机器负载约 300（180 核），"
            "是每个进程的 torch 默认每核一个线程、互相抢 CPU。`run_robometer.py` 改成每个 worker 16 个线程（3c5dbcb），重启后 val "
            "从已写的分片续跑（同一个模型、同样的输入），每卡约 11 条/秒。", ""]
    return out


def section_limits():
    return ["## 7 局限", "",
            "- 新回合只来自 B 侧三个策略（b32、b36、b0）在 36 个训练任务和 4 个留出任务上的回合；`rollout` 的 unseen 只有 S1、S2、O1、O2 四个任务。",
            "- Minhao 的渲染器和 HDF5、新回合不同（机械臂颜色），`branch` 上的数混着渲染差异。",
            "- 三个奖励模型只用 `done` 查询里的俯视帧（RoboReward 是单视角视频模型，SOLE-R1 用它“第一帧 / 当前帧”的模板，只看查询的第一帧和最后一帧；"
            "Robometer 用俯视帧序列），没有用腕部画面；Qwen3-VL 系列用全部 8 帧加腕部。",
            "- Robometer-4B 的训练集含 LIBERO 的四个套件，没见过的任务上的数标“可能见过”；SOLE-R1 的 2 TB 训练数据没有逐条查。",
            "- 推理模式（`zs_qwen3vl8b_cot`）按第 3.4 节的规则，val 和 test_seen 只做了一半的回合（每个任务按回合编号的 sha256 排序取前一半），test_unseen 是全部。",
            "- critic 在 `branch` 上的数直接引用它自己的 `metrics.json`（`success_any` 标签、动作块的分叉排序），不和 VLM 做成对比较。",
            "- critic 在 `rollout` 上的画面是 256 缩到 128 的 vc 画面，和它训练时的 128 渲染不完全一样（核对：SigLIP 余弦约 0.99），没有特征校正。", ""]


def section_methods(mx, methods):
    rows = []
    desc = {
        "critic": "critic 主模型（`$CR/outputs/models/critic`），最终进度读出", "critic@head": "critic 主模型，成功概率头",
        "critic_s2k": "critic 第 2,000 步的变体", "value_dgac": "DGAC 价值（只训成功概率头），按价值的阈值读出",
        "value_dgac@head": "DGAC 价值，成功概率头", "progress_reg": "进度回归", "siglip_cos": "SigLIP 余弦", "time": "t/T",
        "zs_qwen3vl8b": "Qwen3-VL-8B-Instruct（0c351dd），只答模式", "zs_qwen3vl8b_cot": "同上，推理模式（f = 1/2）",
        "zs_gvl": "Qwen3-VL-8B-Instruct，GVL 式 16 帧", "zs_roboreward": "RoboReward-8B（3a185b4），1–5 分期望",
        "zs_sole": "SOLE-R1-8B（4b322fb），进度 %", "zs_robometer": "Robometer-4B（beef63b），最后一帧成功概率",
        "zs_robometer@progress": "Robometer-4B，最后一帧进度（只用来算 ρ）", "zs_qwen35_9b": "Qwen3.5-9B（c202236），只答模式"}
    for m in methods:
        est = f"{P.OUTPUTS}/m3/estimate_{m.split('@')[0]}.json"
        f = jl(est)["fraction"] if os.path.exists(est) else (1.0 if m.startswith("zs_") else "—")
        if m == "zs_qwen3vl8b_cot":
            f = 0.5
        rows.append([NAMES.get(m, m), desc.get(m, ""), f, mx[m].get("vc_version", "")])
    return ["### 3.0 方法", "", "f 是第 3.4 节缩小子集的比例（val 和 test_seen；test_unseen 都不缩）。", "",
            md_table(["方法", "说明", "f", "打分时的代码版本"], rows), ""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=BASELINES + ZERO_SHOT)
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    mx = load_metrics(args.methods)
    methods = [m for m in args.methods if m in mx]
    numbers = {"time_utc": time.strftime("%F %T", time.gmtime()), "methods": methods}
    inline = {}
    head = ["# REPORT_A：VLM critic 的数据和评测（A，p5wsv）", "",
            f"脚本 `code/scripts/make_report_a.py` 生成（{numbers['time_utc']} UTC）。数字都来自 `vlm_critic/A` 下的文件"
            "（`outputs/metrics/`、`outputs/m2/`、`data/`）或任务书第 1 节列出的已有结果文件。打分代码版本见 `DONE_A.json`。", ""]
    body = section_summary(mx, methods, numbers) + section_rollouts(numbers) + section_frames(numbers, inline)
    body += section_metrics(mx, methods, numbers)
    body += section_format(methods, numbers) + section_reward_models() + section_comparisons(mx, methods, numbers)
    try:
        fig_roc(mx, [m for m in methods if not m.endswith("@progress") and m != "zs_gvl"], f"{FIG}/roc_rollout_unseen.png")
        body += ["## 6 rollout test_unseen 的 ROC", "", "![roc](figures/roc_rollout_unseen.png)", ""]
        inline["figures/roc_rollout_unseen.png"] = f"{FIG}/roc_rollout_unseen.png"
    except Exception as e:  # noqa: BLE001
        body += [f"（ROC 图失败：{e}）", ""]
    body += section_limits() + section_fixes()
    text = "\n".join(head + body) + "\n"
    with open(f"{R}/REPORT_A.md", "w") as f:
        f.write(text)
    for rel, p in inline.items():
        if os.path.exists(p):
            b64 = base64.b64encode(open(p, "rb").read()).decode()
            text = text.replace(f"]({rel})", f"](data:image/png;base64,{b64})")
    with open(f"{R}/REPORT_A_inline.md", "w") as f:
        f.write(text)
    with open(f"{R}/numbers_a.json", "w") as f:
        json.dump(numbers, f, indent=1, default=str)
    print(f"wrote {R}/REPORT_A.md ({len(text)} chars), methods {methods}")


if __name__ == "__main__":
    main()
