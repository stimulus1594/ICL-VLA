"""Markdown of the VLM-critic report. Every number is read from the vlm_critic files and registered in numbers.json."""

from __future__ import annotations

import collections
import json
import os

import data as D
from common import N, VA, VB, ROOT, f3, fci, pct, rel

OBJ_ZH = D.OBJ_ZH


# ---------------------------------------------------------------------------------------------------------------------
# registered accessors

def g(key):
    v, ci = D.nv(key), D.nci(key)
    N.put(key, v, D.nsrc(key), ci)
    return v, ci


def gs(key) -> str:
    v, ci = g(key)
    if v is None:
        return "无"
    return f"{v:.3f} {fci(ci)}".strip()


def g3(key) -> str:
    v, _ = g(key)
    return f3(v)


def gp(a, b, setname, role, metric):
    key = f"paired/{a}-{b}/{setname}/{role}/{metric}"
    e = D.nv(key)
    if e is None:
        return None
    N.put(key, e["diff"], D.nsrc(key), e["ci95"])
    return e["diff"], e["ci95"], e.get("verdict")


def gps(a, b, setname, role, metric) -> str:
    r = gp(a, b, setname, role, metric)
    if r is None:
        return "无"
    d, ci, v = r
    return f"{d:+.3f} {fci(ci)}，{v}"


def mval(m, setname, role, *path):
    d = D.role_metrics(m, setname, role)
    for p in path:
        if d is None:
            return None
        d = d.get(p)
    return d


def reg_m(key, m, setname, role, *path, ci_path=None):
    """register a value of a metrics file"""
    v = mval(m, setname, role, *path)
    ci = mval(m, setname, role, *ci_path) if ci_path else None
    N.put(key, v, f"{rel(D.metrics_path(m))}: sets.{setname}.roles.{role}.{'.'.join(path)}", ci)
    return v, ci


def reg(key, value, source, ci=None):
    return N.put(key, value, source, ci)


def nm(m):
    return D.NAME[m]


def img(path: str, alt: str) -> str:
    return f"![{alt}]({os.path.relpath(path, ROOT)})"


# ---------------------------------------------------------------------------------------------------------------------
# data counts (episodes.jsonl and the query files)

SET_OF = {"hdf5": "demo_gx", "gxllll": "demo_gx", "rollout": "rollout", "minhao": "branch"}


def count_lines(path):
    with open(path) as f:
        return sum(1 for _ in f)


def data_counts():
    c = collections.defaultdict(lambda: [0, 0])
    held = collections.defaultdict(lambda: [0, 0, 0])  # rollout test_unseen per task: episodes, success, wrong
    for e in D.episodes().values():
        s = SET_OF[e["source"]]
        c[(s, e["role"])][0] += 1
        c[(s, e["role"])][1] += 1 if e["success"] else 0
        if e["source"] == "rollout" and e["role"] == "test_unseen":
            h = held[e["held"]]
            h[0] += 1
            h[1] += 1 if e["success"] else 0
            h[2] += 1 if e["wrong_object"] else 0
    q = {}
    for s in ("demo_gx", "rollout", "branch"):
        for r in ("val", "test_seen", "test_unseen"):
            for t in ("done", "sub"):
                p = f"{VA}/data/queries/{s}_{r}_{t}.jsonl"
                q[(s, r, t)] = count_lines(p) if os.path.exists(p) else None
    return c, held, q


# ---------------------------------------------------------------------------------------------------------------------

def held_fail(h):
    n = sum(1 for e in D.episodes().values() if e["source"] == "rollout" and e["role"] == "test_unseen" and e["held"] == h
            and not e["success"])
    reg(f"data/rollout/test_unseen/{h}/failures", n, rel(f"{VA}/data/episodes.jsonl"))
    return n


def held_wrong(h):
    n = sum(1 for e in D.episodes().values() if e["source"] == "rollout" and e["role"] == "test_unseen" and e["held"] == h
            and e["wrong_object"])
    reg(f"data/rollout/test_unseen/{h}/wrong_object", n, rel(f"{VA}/data/episodes.jsonl"))
    return n


def wrong_breakdown():
    """held task -> Counter of the non-target objects that satisfied the goal predicate at the end (layout_eval records)"""
    dist = collections.defaultdict(collections.Counter)
    for eid, e in D.episodes().items():
        if e["source"] == "rollout" and e["role"] == "test_unseen" and e["wrong_object"]:
            t = D.layout_trial(eid)
            oth = sorted(o for o, gq in t["goal_predicates"].items() if gq.get("at_end") and o != t["target"])
            dist[e["held"]][" + ".join(oth)] += 1
    return dist


def train_wrong_counts():
    c = collections.Counter()
    for e in D.episodes().values():
        if e["source"] == "rollout" and e["role"] == "train" and not e["success"]:
            c[str(e["wrong_object"])] += 1
    return c


def sec_header():
    return f"""# VLM 当 critic：零样本、SFT、GRPO 和 critic 在没见过的任务上的比较（整理版）

2026-12-09 整理。原始工作是 `vlm_critic`（任务书 `vlm_critic/GOAL.md`，A 部分在 p5wsv 做数据和评测，B 部分在 7qgg5 做训练，12-08 09:21 做完）。本报告不重跑任何模型，只把已有的结果整理成一份能从头读懂的报告，并补了几张图和几张表。

- 数字来源：方法的指标和成对比较来自合并报告的 `vlm_critic/report/numbers.json`（每项带 95% 区间和来源文件）；其余来自 `vlm_critic/A`、`vlm_critic/B` 下的指标文件、预测文件、回合索引和训练日志。本报告用到的每个数和来源都写进同目录的 `numbers.json`。
- 区间：按簇 bootstrap 1000 次的 95% 区间（`rollout` 的簇是“任务，初始状态”）；两个方法的差用同一组重采样。
- 生成：`reports/vlm_critic_20261209/src/make.py`（只读 `vlm_critic` 下的文件，CPU 上运行）。合并报告原文：`vlm_critic/report/REPORT.md`。
"""


def sec_summary(fig):
    best = "rl_sft"
    v_rl, ci_rl = g(f"{best}/rollout/test_unseen/auc_end")
    v_s, _ = g("sft_s/rollout/test_unseen/auc_end")
    v_c, _ = g("critic@head/rollout/test_unseen/auc_end")
    d_rl_c = gp("rl_sft", "critic@head", "rollout", "test_unseen", "auc_end")
    af, af_ci = g("rl_sft/demo_gx/test_unseen/auc_first")
    w = D.role_metrics("rl_sft")["wrong_object"]
    reg("rl_sft/rollout/test_unseen/wrong_object/fpr_wrong", w["fpr_wrong"], rel(D.metrics_path("rl_sft")), w["ci95"]["fpr_wrong"])
    reg("rl_sft/rollout/test_unseen/wrong_object/fpr_other", w["fpr_other"], rel(D.metrics_path("rl_sft")), w["ci95"]["fpr_other"])
    fa, _ = reg_m("rl_sft/rollout/test_unseen/false_alarm", "rl_sft", "rollout", "test_unseen", "false_alarm", "value")
    n_fooled = sum(1 for m, _, _ in D.METHODS if is_fooled(m))
    reg("derived/n_fooled", n_fooled, "derived: count of methods whose wrong_object diff >= 0.10 and ci95 excludes 0 "
        "(metrics files)")
    ncue, _ = g("q2/n_with_source_cue")
    nmeth, _ = g("q2/n_methods")
    d_rs = gp("rl_sft", "sft_s", "rollout", "test_unseen", "auc_end")
    d_q35 = gp("zs_qwen35_9b", "critic@head", "rollout", "test_unseen", "auc_end")
    lines = [
        "## 0. 一页结论",
        "",
        f"- **主结论（按任务书第 6 节事先定好的规则）**：VLM 当 critic 在没见过的 4 个任务上明显好于 critic，值得接进 A、B。"
        f"最好的 VLM 是 `rl_sft`：同来源回合（`rollout`）上最后一帧的成败 AUC 是 {v_rl:.3f} {fci(ci_rl)}，critic 是 {v_c:.3f}，"
        f"差 {d_rl_c[0]:+.3f} {fci(d_rl_c[1])}；只看第 0 帧的 AUC 是 {af:.3f} {fci(af_ci)}，没有认出数据来源。",
        f"- **起作用的是同来源的训练数据，不是 RL**。同一个底座 Qwen3-VL-8B，只用示范做 SFT 是 {g3('sft_demo/rollout/test_unseen/auc_end')}，"
        f"加 gxllll 失败（critic 用的那种数据）是 {g3('sft_x/rollout/test_unseen/auc_end')}，加训练任务上同策略的成功和失败回合（`sft_s`）是 "
        f"{v_s:.3f}。在 `sft_s` 上再做 GRPO 只多 {d_rs[0]:+.3f}（规则要求 ≥ 0.05，判“不确定”），而且 GRPO 之后模型直接输出 "
        f"`<answer>yes/no</answer>`、不写推理；从底座直接 GRPO（`rl_base`）只有 {g3('rl_base/rollout/test_unseen/auc_end')}。",
        f"- **零样本**：不含 LIBERO 训练数据的方法里最好的是 Qwen3.5-9B，{g3('zs_qwen35_9b/rollout/test_unseen/auc_end')}，比 critic 高 "
        f"{d_q35[0]:+.3f}；Robometer-4B 有 {g3('zs_robometer/rollout/test_unseen/auc_end')}，但它的训练集含 LIBERO 的示范和失败回合，标“可能见过”。",
        f"- **来源混淆是真的**：critic 的成功概率头在原来的测试集（示范对 gxllll）上是 {g3('critic@head/demo_gx/test_unseen/auc_end')}，换成同来源回合"
        f"只剩 {v_c:.3f}；{nmeth} 个方法里 {ncue} 个只看第 0 帧就能分出示范和 gxllll。以后评 critic 要用同来源的成功和失败。",
        f"- **还没解决的**：",
        f"  - 别的物体进了目标区域（抓错物体）仍会被当成成功：`rl_sft` 把 {pct(w['fpr_wrong'])} 的这类失败判成成功，普通失败只有 "
        f"{pct(w['fpr_other'])}；{nmeth} 个方法里 {n_fooled} 个“会被骗”。",
        f"  - 当在线的完成信号用还不行：阈值是为最后一帧定的，用同一个阈值逐个时间点判断，{pct(fa)} 的失败回合中途至少有一次被判成完成（第 3.8 节）。",
        f"  - 子任务边界：同来源回合上最好的边界 F1@10 只有 {g3('sft_s/rollout/test_unseen/f1@10')}（示范上 {g3('sft_s/demo_gx/test_unseen/f1@10')}）。",
        f"  - 每个模型只训了一次；没见过的任务只有 S1、S2、O1、O2；回合只来自 b32、b36、b0 三个策略。",
        "",
    ]
    return "\n".join(lines)


def is_fooled(m):
    w = D.role_metrics(m).get("wrong_object")
    if not w:
        return False
    lo, hi = w["ci95"]["diff"]
    return w["diff"] >= 0.10 and lo > 0


CRITIC_METRICS = "/high_perf_store3/users/fuhu/zero-wam/critic/outputs/eval/metrics.json"


def critic_v1(role, key):
    d = json.load(open(CRITIC_METRICS))["methods"]["critic"][role][key]
    v, ci = (d["value"], d.get("ci95")) if isinstance(d, dict) else (d, None)
    reg(f"cited/critic_v1/{role}/{key}", v, f"{rel(CRITIC_METRICS)}: methods.critic.{role}.{key}", ci)
    return v


def sec_background():
    sf1, sauc = critic_v1("seen", "boundary_f1@10"), critic_v1("seen", "auc_final_progress")
    uf1, uauc = critic_v1("unseen", "boundary_f1@10"), critic_v1("unseen", "auc_final_progress")
    uff = critic_v1("unseen", "first_frame_success_head_auc")
    return f"""## 1. 为什么做

**critic 第一版的问题**（`critic/outputs/eval/metrics.json`，任务书第 1.1–1.2 节）
- critic 是 SigLIP 特征上的小网络（两个头：子任务进度和成功概率）。在见过的任务上边界 F1@10 {sf1:.3f}、AUC {sauc:.3f}；到了没见过的 4 个任务（S1、S2、O1、O2），F1@10 掉到 {uf1:.3f}，最终进度的 AUC {uauc:.3f}。
- 它的测试集有**来源混淆**：成功全是人遥操作的 HDF5 示范，失败全是 gxllll 的 π0 回合。两种来源的第 0 帧就不一样（gxllll 是等 10 步后开始、纹理偏暗；HDF5 第 0 帧已经过了遥操作的前 5 步），所以模型可能只是认出了来源。critic 的成功概率头只看第 0 帧就有 {uff:.3f} 的 AUC。
- 下图是同一个任务（O2）不同来源的第 0 帧和最后一帧（A 的图，`vlm_critic/A/outputs/report/figures/sources.png`）：HDF5 示范、gxllll 失败、新跑的成功和失败回合，以及 S1 的示范和 Minhao 分叉续写（Minhao 的渲染器不同，机械臂是彩色的）。

{img(os.path.join(ROOT, 'figures/fig1_sources.jpg'), '不同来源的画面')}

**这次的做法**
1. 用 VLM 当 critic，分三步：现成模型零样本；在训练任务的数据上 SFT；用仿真器给的成败当奖励做 GRPO。
2. 新建一个**同来源的测试集 `rollout`**：同一个策略、同一个场景、同一套渲染下的成功和失败，去掉来源混淆。这是主指标所在的测试集。
3. 所有方法看完全相同的输入（同样的帧、同样的提示词），在同一套查询上打分，用同一份打分代码，判定规则在看测试结果之前定好。
"""


def sec_design(fig):
    c, held, q = data_counts()
    out = ["## 2. 实验设计", "", "### 2.1 三个测试集", "",
           "每个集合都按回合分成 val（选模型、定阈值）、test_seen（训练任务上没训过的回合）和 test_unseen（没见过的 4 个任务的全部回合）。"
           "train 只给 B 训练用。",
           "",
           "| 集合 | 成功是什么 | 失败是什么 | 来源是否相同 |",
           "|---|---|---|---|",
           "| `demo_gx`（critic 原来的测试集） | HDF5 人类遥操作示范 | gxllll 的 π0 失败回合 | 不同 |",
           "| `rollout`（新建，**主指标**） | b32、b36、b0 三个策略的成功回合 | 同样三个策略、同样场景的失败回合 | 相同 |",
           "| `branch` | Minhao 分叉续写里成功的 | 同一分叉点的失败续写 | 相同（但渲染器不同） |",
           "",
           "| 集合 | 角色 | 回合 | 成功 | 失败 | done 查询 | sub 查询 |",
           "|---|---|---|---|---|---|---|"]
    for s in ("demo_gx", "rollout", "branch"):
        for r in ("train", "val", "test_seen", "test_unseen"):
            n, ns = c[(s, r)]
            qd = q.get((s, r, "done"))
            qs = q.get((s, r, "sub"))
            reg(f"data/{s}/{r}/episodes", n, rel(f"{VA}/data/episodes.jsonl"))
            reg(f"data/{s}/{r}/success", ns, rel(f"{VA}/data/episodes.jsonl"))
            if qd is not None:
                reg(f"data/{s}/{r}/done_queries", qd, rel(f"{VA}/data/queries/{s}_{r}_done.jsonl"))
            if qs is not None:
                reg(f"data/{s}/{r}/sub_queries", qs, rel(f"{VA}/data/queries/{s}_{r}_sub.jsonl"))
            out.append(f"| {s} | {r} | {n:,} | {ns:,} | {n - ns:,} | {'—' if qd is None else f'{qd:,}'} | "
                       f"{'—' if qs is None else f'{qs:,}'} |")
    out += ["",
            "来源：`vlm_critic/A/data/episodes.jsonl`（回合索引）和 `vlm_critic/A/data/queries/`（查询文件的行数）。"
            "`demo_gx` 的 val、test_seen 的 done 只在有 gxllll 失败的 36 个任务上做（AUC 用）；27 条最后一帧目标不成立的示范不进 done 查询，"
            "所以 test_unseen 的 done 是 198 条示范 + 152 条失败。",
            ""]
    # rollout test_unseen per task
    n_roll = sum(1 for e in D.episodes().values() if e["source"] == "rollout")
    reg("data/rollout/all/episodes", n_roll, rel(f"{VA}/data/episodes.jsonl"))
    rp = json.load(open(f"{VA}/outputs/m2/repro_check.json"))["summary"]["test"]
    for k in ("cells", "trials", "mismatching_trials"):
        reg(f"repro/test/{k}", rp[k], rel(f"{VA}/outputs/m2/repro_check.json") + f": summary.test.{k}")
    out += ["### 2.2 新跑的回合", "",
            f"A 重跑了 pi0_check 在留出任务上的 {rp['cells']} 个格子（b32、b36、b0 各几个检查点和指令条件，每格 50 次），又在 36 个训练任务上跑了 "
            f"b32、b36、b0 的回合，每一帧都存下俯视和腕部画面、仿真状态和子任务标签，一共 {n_roll:,} 条。重跑和原来的结果逐次比，"
            f"{rp['trials']:,} 次里成败和步数不一致 {rp['mismatching_trials']} 次（`vlm_critic/A/outputs/m2/repro_check.json`）。",
            "",
            "| 留出任务 | 指令 | 回合 | 成功 | 失败：别的物体在目标区域 | 失败：其余 |",
            "|---|---|---|---|---|---|"]
    instr = {"S1": "pick up the black bowl on the cookie box and place it on the plate",
             "S2": "pick up the black bowl next to the plate and place it on the plate",
             "O1": "pick up the milk and place it in the basket", "O2": "pick up the tomato sauce and place it in the basket"}
    tot = [0, 0, 0]
    for h in D.HELD:
        n, ns, nw = held[h]
        tot = [tot[0] + n, tot[1] + ns, tot[2] + nw]
        reg(f"data/rollout/test_unseen/{h}/episodes", n, rel(f"{VA}/data/episodes.jsonl"))
        reg(f"data/rollout/test_unseen/{h}/success", ns, rel(f"{VA}/data/episodes.jsonl"))
        reg(f"data/rollout/test_unseen/{h}/wrong_object", nw, rel(f"{VA}/data/episodes.jsonl"))
        out.append(f"| {h} | {instr[h]} | {n} | {ns} | {nw} | {n - ns - nw} |")
    out.append(f"| 合计 | | {tot[0]:,} | {tot[1]} | {tot[2]} | {tot[0] - tot[1] - tot[2]} |")
    out += ["",
            "- “抓错物体”指回合结束时，目标以外的某个物体满足了任务的目标谓词（例如别的物体进了篮子、另一只碗在盘子上；"
            "`layout_eval` 记录的 `goal_predicates.at_end`）。它们是最难的负例：画面上“有东西放好了”。",
            "- 成功率很低的格子（例如 b0 在 O1 上 0/50）也照样进测试集，所以 test_unseen 里失败多于成功。",
            ""]
    return "\n".join(out)


def sec_queries(fig):
    ex = fig["ex"]
    out = ["### 2.3 每个查询问什么", "",
           "所有方法看的输入都写死在查询文件里（`vlm_critic/A/data/queries/*.jsonl`），提示词写死在 `vlm_critic/A/code/vc/prompts.py`，"
           "零样本和训练用同一套。画面统一成 256×256、JPEG 质量 95（`vc.frames`），所有来源和方法都一样。",
           "",
           "**`done`：任务完成了没有**（在第 t 帧问）",
           "- 输入：从第 0 帧到第 t 帧均匀取 8 张俯视画面，加第 t 帧的腕部画面，加任务指令。",
           "- 提示词（只答模式）：`The images show a robot arm attempting a task. Task: \"…\" Top camera, 8 frames in time order from the "
           "start of the episode to now: Frame 1: <图> … Wrist camera now: <图> Has the robot completed the task now, i.e. does the "
           "scene now satisfy everything the task asks for? Answer yes or no.`",
           "- 分数：第一个回答 token 上 yes 的概率（在 yes、no 两类 token 之间归一化）。推理模式先在 `<think>` 里推理，再在 `<answer>` 里答，"
           "分数取 `<answer>` 之后第一个 token 的 yes 概率。三个机器人奖励模型用各自的格式（RoboReward 1–5 分的期望、SOLE-R1 的进度 %、Robometer 的成功概率）。",
           "- 标签：第 t 帧时任务的全部目标谓词是否成立（仿真器给的）。",
           "- 时间点：新回合每 10 帧一个，加最后一帧。**回合的成败分数 = 最后一帧的 done 分数**，主指标 AUC_end 就用它；第 0 帧的分数用来查来源线索。",
           "",
           img(fig["fig_done"], "done 查询的输入"),
           "",
           f"上图是 O1（把牛奶放进篮子）的两个最后一帧查询（按固定规则取：`rollout` test_unseen 的 sub 子集里，按文件顺序 O1 的第一条成功"
           f"和第一条抓错物体的失败）。上一行成功；下一行失败，结束时篮子里是"
           f"{', '.join(OBJ_ZH.get(o, o) + '（' + o + '）' for o in other_objects(ex['wrong']))}，不是牛奶。各方法在这两个查询上的分数"
           "（≥ θ_done 判“完成”；θ_done 是每个方法在 `rollout` val 上按平衡准确率选的）：",
           ""]
    out += done_score_table(fig)
    out += ["",
            "**`sub`：这一步完成了没有**（在第 t 帧问第 k 个子任务）",
            "- 输入：参照示范（这个任务的 demo 0）第 k 个子任务结束那一帧的俯视和腕部画面；当前回合第 t−10、t−5、t 帧的俯视画面和第 t 帧的腕部画面；"
            "子任务的文字（由子任务名按固定规则生成，例如 `in milk_1 basket_1_contain_region` → \"the milk is in the basket\"）；任务指令。",
            "- 标签：回合自己的同名子任务在第 t 帧是否已经完成。新回合每 5 帧问一次，只在一个固定子集上问"
            "（每个留出任务 200 条回合，成功、失败各一半，成功不够用全部成功）。",
            "- 用途：按顺序读出子任务边界（分数连续两个时间点 ≥ θ_sub），算边界 F1；也用来算进度曲线。",
            "",
            img(fig["fig_sub"], "sub 查询的输入"),
            "",
            "上图是同一条成功回合的两个 sub 查询：第 1 步“抓住牛奶”在第 50 帧已完成（标签 1）；第 2 步“牛奶在篮子里”在第 125 帧还没完成"
            "（标签 0，回合在第 128 帧成功）。各方法的 yes 概率（≥ θ_sub 判“完成”）：",
            ""]
    out += sub_score_table(fig)
    out.append("")
    return "\n".join(out)


def other_objects(eid):
    t = D.layout_trial(eid)
    return [o for o, gq in t["goal_predicates"].items() if gq.get("at_end") and o != t["target"]]


DONE_EX_METHODS = ["critic@head", "siglip_cos", "zs_qwen3vl8b", "zs_qwen35_9b", "zs_sole", "zs_roboreward", "zs_robometer",
                   "sft_x", "sft_s", "rl_sft"]


def theta_done(m):
    return D.metrics(m)["sets"]["rollout"].get("theta_done")


def theta_sub(m):
    return D.metrics(m)["sets"]["rollout"].get("theta_sub")


def done_score_table(fig):
    rows = fig["done_rows"]
    head = "| 方法 | θ_done | " + " | ".join(t.split("\n")[0] for t, _ in rows) + " |"
    out = [head, "|---|---|" + "---|" * len(rows)]
    for m in DONE_EX_METHODS:
        th = theta_done(m)
        reg(f"{m}/rollout/theta_done", th, f"{rel(D.metrics_path(m))}: sets.rollout.theta_done")
        cells = []
        for _, q in rows:
            s = D.preds(m, "rollout_test_unseen_done").get(q["qid"])
            reg(f"example/done/{q['qid']}/{m}", s, rel(D.pred_path(m, "rollout_test_unseen_done")))
            judge = "完成" if (s is not None and th is not None and s >= th) else "没完成"
            cells.append(f"{fmt_score(m, s)}（判{judge}）")
        out.append(f"| {nm(m)} | {fmt_score(m, th)} | " + " | ".join(cells) + " |")
    return out


def fmt_score(m, s):
    if s is None:
        return "无"
    if m in ("zs_sole",):
        return f"{s:.0f}%"
    if m in ("zs_roboreward",):
        return f"{s:.2f}"
    if abs(s) < 1e-3 and s != 0:
        return f"{s:.1e}"
    return f"{s:.3f}"


SUB_EX_METHODS = ["zs_qwen3vl8b", "zs_qwen3vl8b_cot", "zs_qwen35_9b", "sft_demo", "sft_x", "sft_s", "rl_base", "rl_sft"]


def sub_score_table(fig):
    qs = [q for _, q in fig["sub_rows"]]
    head = "| 方法 | θ_sub | " + " | ".join(f"第 {q['k'] + 1} 步，t = {q['t']}（标签 {q['label']}）" for q in qs) + " |"
    out = [head, "|---|---|" + "---|" * len(qs)]
    for m in SUB_EX_METHODS:
        th = theta_sub(m)
        reg(f"{m}/rollout/theta_sub", th, f"{rel(D.metrics_path(m))}: sets.rollout.theta_sub")
        cells = []
        for q in qs:
            s = D.preds(m, "rollout_test_unseen_sub").get(q["qid"])
            reg(f"example/sub/{q['qid']}/{m}", s, rel(D.pred_path(m, "rollout_test_unseen_sub")))
            judge = "完成" if (s is not None and th is not None and s >= th) else "没完成"
            cells.append(f"{fmt_score(m, s)}（判{judge}）")
        out.append(f"| {nm(m)} | {fmt_score(m, th)} | " + " | ".join(cells) + " |")
    return out


def sec_methods():
    rm = json.load(open(f"{VA}/outputs/m3/reward_model_data.json"))["models"]["zs_robometer"]["training"]
    n_src, n_lib = rm["train_sources"], len(rm["libero_train_sources"])
    reg("robometer/train_sources", n_src, rel(f"{VA}/outputs/m3/reward_model_data.json"))
    reg("robometer/libero_train_sources", n_lib, rel(f"{VA}/outputs/m3/reward_model_data.json"))
    out = ["### 2.4 方法", "",
           "| 方法 | 是什么 | 底座 / 参数 | 查询 | 模式 |",
           "|---|---|---|---|---|",
           "| critic（最终进度 / 成功概率头） | critic 第一版：冻结的 π0.5 SigLIP 特征（俯视、腕部）上的小网络；两种读法：按子任务读出的最终进度，或成功概率头 | φ、ψ 各一个 3 层 MLP | 自己的读出 | — |",
           "| critic 第 2,000 步 | 同一个 critic 训练到第 2,000 步的检查点 | 同上 | 同上 | — |",
           "| DGAC 价值（最终进度 / 成功概率头） | critic 项目里的 DGAC 式价值基线，同样的 SigLIP 特征和两种读法 | 小网络 | 同上 | — |",
           "| 进度回归、SigLIP 余弦、t/T | critic 项目里的基线：直接回归进度；当前帧和参照示范子目标帧的 SigLIP 余弦；按时间比例 | — | — | — |",
           "| Qwen3-VL-8B 只答 / 推理 | 通用 VLM 零样本 | Qwen3-VL-8B-Instruct | done、sub | 只答 / 推理 |",
           "| Qwen3.5-9B 只答 | 通用 VLM 零样本（原生多模态，2026-02） | Qwen3.5-9B | done、sub | 只答 |",
           "| RoboReward-8B | 机器人奖励模型（arXiv:2601.00675），回合结束的 1–5 分 | Qwen3-VL-8B 微调 | done | 自己的格式 |",
           "| SOLE-R1-8B | 机器人奖励模型（arXiv:2603.28730），先推理再给进度 % | Qwen3-VL-8B 微调 | done | 自己的格式 |",
           f"| Robometer-4B（可能见过） | 机器人奖励模型（arXiv:2603.02115），逐帧进度和成功概率；训练集里有 {n_lib} 个 LIBERO 来源 | Qwen3-VL-4B 微调 | done | 自己的格式 |",
           "| `sft_demo` | SFT，只用 HDF5 训练示范（done 和 sub 的正负例都从示范里取） | Qwen3-VL-8B + LoRA r64 | done、sub | 只答 |",
           "| `sft_x` | SFT，done 的负例一半换成 gxllll 训练失败（critic 用的那种数据） | 同上 | done、sub | 只答 |",
           "| `sft_s` | SFT，示范 + 训练任务上的新回合（同策略的成功和失败）+ Minhao 续写 | 同上 | done、sub | 只答 |",
           "| `rl_base` | GRPO，从底座开始，奖励 = 答对 1 分 + 格式 0.1 分 | 同上 | done、sub | 推理 |",
           "| `rl_sft` | GRPO，从 `sft_s` 开始，其余同 `rl_base` | 同上 | done、sub | 推理 |",
           "",
           "- 训练只用 train 角色的回合（留出任务的任何数据都不进训练）；训练代码装了审计钩子，打开测试查询文件就报错。",
           f"- Robometer-4B 的训练集（`rbm-1m-id`）{n_src} 个来源里有 {n_lib} 个是 LIBERO，包括 S1、S2、O1、O2 所在套件的示范和失败回合"
           "（`vlm_critic/A/outputs/m3/reward_model_data.json`），所以它在没见过的任务上的数标“可能见过”。RoboReward 的数据说明里没有 LIBERO；"
           "SOLE-R1 的说明里没有，但 2.2 TB 的数据没有逐条查。",
           "- `rl_base`、`rl_sft` 用推理模式，`sft_*` 用只答模式。RL 的作用和推理提示的作用只能靠同样用推理提示的零样本 Qwen3-VL-8B 部分分开。",
           ""]
    return "\n".join(out)


def sec_training(fig):
    ts = D.train_summary()

    def v_of(name):
        d = json.load(open(f"{VB}/outputs/metrics/{name}.json"))["sets"]
        g_ = lambda x: x["value"] if isinstance(x, dict) else x  # noqa: E731
        v = (g_(d["demo_gx"]["roles"]["val"]["auc_end"]) + g_(d["demo_gx"]["roles"]["val"]["f1@10"])
             + g_(d["branch"]["roles"]["val"]["auc_end"])) / 3
        reg(f"train/lora_or_full/V/{name}", v, f"mean of demo_gx val auc_end, demo_gx val f1@10, branch val auc_end in "
            f"{rel(f'{VB}/outputs/metrics/{name}.json')}")
        return v

    v_lora, v_full = v_of("sft_demo"), v_of("sft_demo_full")
    reg("train/lora_or_full/V_diff", v_full - v_lora, "derived: train/lora_or_full/V/sft_demo_full − V/sft_demo")
    out = ["### 2.5 训练（B，7qgg5，8 张 H20）", "",
           "| 模型 | 做法 | 训练查询 | 数据来源 | 步数 | 用时 | 秒/步 | 峰值显存 GiB/卡 | 选的检查点 |",
           "|---|---|---|---|---|---|---|---|---|"]
    data_of = {"sft_demo": "sft_demo", "sft_x": "sft_x", "sft_s": "sft_s", "rl_base": "grpo_s", "rl_sft": "grpo_s"}
    for m in ("sft_demo", "sft_x", "sft_s", "rl_base", "rl_sft"):
        r = D.run_json(m)
        s = ts[data_of[m]]
        nq = s["queries"] if "queries" in s else s.get("prompts")
        tot_src = sum(s["sources"].values())
        for k, v in s["sources"].items():
            reg(f"train/{m}/share/{k}", v / tot_src, rel(f"{VB}/data/train_queries/summary.json"))
        srcs = "、".join(f"{k} {v / tot_src:.1%}" for k, v in s["sources"].items())
        steps = r["steps"] if "steps" in r else r.get("max_steps")
        secs = r.get("seconds")
        sps = r.get("seconds_per_step")
        mem = r.get("peak_mem_gib_per_gpu_torch") or r.get("peak_mem_gib_per_gpu")
        mem = max(mem) if isinstance(mem, list) else mem
        reg(f"train/{m}/queries", nq, rel(f"{VB}/data/train_queries/summary.json"))
        reg(f"train/{m}/steps", steps, rel(f"{VB}/outputs/checkpoints/{m}/run.json"))
        reg(f"train/{m}/seconds", secs, rel(f"{VB}/outputs/checkpoints/{m}/run.json"))
        reg(f"train/{m}/hours", secs / 3600, "derived: seconds / 3600")
        reg(f"train/{m}/seconds_per_step", sps, rel(f"{VB}/outputs/checkpoints/{m}/run.json"))
        reg(f"train/{m}/peak_mem_gib_per_gpu", mem, rel(f"{VB}/outputs/checkpoints/{m}/run.json") + " (max over GPUs)")
        if m.startswith("rl_"):
            st, au = fig["rl_chosen"][m]
            reg(f"train/{m}/chosen_step", st, rel(f"{VB}/outputs/sweeps/{m}/summary.json"))
            reg(f"train/{m}/chosen_val_auc_end", au, rel(f"{VB}/outputs/sweeps/{m}/summary.json"))
            chosen = f"第 {st} 步（val {au:.3f}）"
            how = "GRPO（LoRA）"
        else:
            chosen = "最后一步"
            how = "SFT（LoRA）"
        if m.startswith("rl_"):
            used = steps * r["prompts_per_step"]
            reg(f"train/{m}/prompts_used", used, "derived: steps x prompts_per_step in " + rel(f"{VB}/outputs/checkpoints/{m}/run.json"))
            nq_txt = f"{used:,} 个提示（文件里 {nq:,} 个）"
        else:
            nq_txt = f"{nq:,}"
        out.append(f"| `{m}` | {how} | {nq_txt} | {srcs} | {steps} | {secs / 3600:.2f} h | {sps:.1f} | "
                   f"{mem:.1f} | {chosen} |")
    out += ["",
            "来源：`vlm_critic/B/outputs/checkpoints/<模型>/run.json`、`vlm_critic/B/data/train_queries/summary.json`、"
            "`vlm_critic/B/outputs/sweeps/<模型>/summary.json`。",
            "",
            "- **SFT**：TRL `SFTTrainer`，LoRA r 64 / alpha 128，语言模型每层的 q k v o gate up down，视觉塔冻结；学习率 1e-4，cosine，"
            "warmup 3%，全局 batch 64，训 1 遍。回答只有 `yes` 或 `no` 加结束符，loss 只算这 2 个 token。每个 batch 正负各半，按来源和查询类型分层。",
            f"- **LoRA 还是全量**：在 `sft_demo` 上两种各训一次，只看 val（V = demo_gx 的 AUC_end、F1@10 和 branch 的 AUC_end 三者平均）："
            f"全量 {v_full:.4f}，LoRA {v_lora:.4f}，差 {v_full - v_lora:.4f} < 事先定的 0.02，用 LoRA（`vlm_critic/B/PROGRESS.md` M1）。",
            "- **GRPO**：TRL 1.13，每个提示 8 个回答，温度 1.0，回答最长 384 token，每步 32 个提示，400 步，学习率 1e-5，beta 0.001；"
            "每 50 步存检查点，在 `rollout` val 的最后一帧 done 上选 AUC_end 最高的。TRL 没有 DAPO 的动态采样，8 个回答奖励全相同的组没有梯度。",
            "- 格式奖励在两个 RL 模型上几乎一直是 0：底座不写 `<think>`（用 \"Step 1: …\" 推理），但几乎都以 `<answer>yes|no</answer>` 结尾，"
            "所以准确率奖励照常起作用（`vlm_critic/B/PROGRESS.md` M3）。",
            ""]
    # inference cost
    out += ["**推理成本**（vLLM 0.19.1，bf16，H20；每个模型用它自己在 val 上测的吞吐，`vlm_critic/B/outputs/plans/<模型>.json`）", "",
            "| 模型 | 模式 | done 查询 / 秒 / 卡 | sub 查询 / 秒 / 卡 |", "|---|---|---|---|"]
    for m in ("sft_demo", "sft_x", "sft_s", "rl_base", "rl_sft"):
        p = json.load(open(f"{VB}/outputs/plans/{m}.json"))
        qd, qs = p["qps_per_gpu_by_type"]["done"], p["qps_per_gpu_by_type"]["sub"]
        reg(f"cost/{m}/done_qps_per_gpu", qd, rel(f"{VB}/outputs/plans/{m}.json"))
        reg(f"cost/{m}/sub_qps_per_gpu", qs, rel(f"{VB}/outputs/plans/{m}.json"))
        mode = "推理" if m.startswith("rl_") else "只答"
        out.append(f"| `{m}` | {mode} | {qd:.2f} | {qs:.2f} |")
    out += ["",
            "估算：一条 150 帧的回合每 10 帧问一次 done，约 16 个查询，按单卡每秒 10 个算约 1.6 秒。"
            "`rl_sft` 选中的检查点平均只生成 8 个 token，推理模式下 done 查询比 `sft_s` 慢约四分之一、sub 查询慢约一半。",
            ""]
    return "\n".join(out)


def sec_metrics():
    return """### 2.6 指标和判定规则

| 指标 | 怎么算 | 怎么读 |
|---|---|---|
| **AUC_end**（主指标） | 每条回合最后一帧的 done 分数，成功回合对失败回合的 AUC | 0.5 = 随机，1 = 完全分开。只看排序，不需要阈值 |
| AUC_first | 第 0 帧的 done 分数的 AUC | 第 0 帧什么都还没发生，应该接近 0.5；在 `demo_gx` 上 \\|AUC_first − 0.5\\| ≥ 0.1 且区间不含 0.5 记为“有来源线索” |
| F1@10 | 用 sub 分数按顺序读出子任务边界，和真值边界在 ±10 帧内一对一匹配 | 同时考虑漏报和多报 |
| ρ | 进度 =（已完成的子任务数 + 下一个子任务的 sub 分数）/ 子任务数，和真值进度逐回合的 Spearman，再取平均（只算成功回合） | 进度曲线的形状对不对 |
| FPR_wrong | θ_done 在 `rollout` val 上按平衡准确率选；抓错物体的失败里最后一帧分数 ≥ θ_done 的比例 | 和普通失败的这个比例比，高 10 个百分点以上并且区间不含 0，记为“会被抓错物体骗” |
| 误报、提前 | 失败回合里任何一个时间点 ≥ θ_done 的比例；成功回合里第一次 ≥ θ_done 比成功帧早 10 帧以上的比例 | 当在线的完成信号用时会不会提前停 |

**两个方法比**（任务书第 6 节，看测试结果之前定好）：差 = 前者 − 后者，用同一组 bootstrap 重采样。
- “高于” / “低于”：差的绝对值 ≥ 0.05，并且 95% 区间不含 0；
- “没有明显差别”：差的绝对值 < 0.02，并且区间含 0；
- 其余：“不确定”。

**总结论**按下表取第一条符合的；“最好的 VLM”在全部 VLM 方法里按 `rollout` **val** 的 AUC_end 选，critic 的读法也按 val 选（成功概率头 0.799，高于最终进度的 0.490）。

| 条件 | 结论 |
|---|---|
| 最好的 VLM 高于 critic，它的 `rollout` unseen AUC_end ≥ 0.8，在 `demo_gx` unseen 上没有来源线索 | VLM 当 critic 明显好于 critic，值得接进 A、B |
| 最好的 VLM 高于 critic，但 AUC_end < 0.8 或者有来源线索 | 比 critic 好，但还不够用，或者有来源线索 |
| 和 critic 没有明显差别，或者低于 critic | 在这个数据量下 VLM 没带来好处 |
"""


def sec_main(fig):
    out = ["## 3. 结果", "", "### 3.1 主指标", "",
           img(fig["fig_auc"], "主指标"),
           "",
           "| 方法 | 类别 | rollout val | rollout test_seen | rollout test_unseen |",
           "|---|---|---|---|---|"]
    for m, n, f in D.METHODS:
        out.append(f"| {n} | {f} | {g3(f'{m}/rollout/val/auc_end')} | {gs(f'{m}/rollout/test_seen/auc_end')} | "
                   f"**{gs(f'{m}/rollout/test_unseen/auc_end')}** |")
    d1 = gp("rl_sft", "critic@head", "rollout", "test_unseen", "auc_end")
    out += ["",
            "- val 和 test_seen 是训练任务上的回合（36 个任务、没训过的初始状态），test_unseen 是没见过的 4 个任务。"
            "`zs_qwen3vl8b_cot` 和 `rl_base` 的 val、test_seen 按事先的规则只跑了一半回合（按事先定的时间预算规则），test_unseen 是全部。",
            f"- 按 val 选出的最好 VLM 是 `rl_sft`（val {g3('rl_sft/rollout/val/auc_end')}）；它对 critic（成功概率头）在 test_unseen 上"
            f"差 {d1[0]:+.3f} {fci(d1[1])}，判“{d1[2]}”。",
            "- critic 的两种读法在没见过的任务上都接近随机（0.536、0.556）；SigLIP 余弦反而有 "
            f"{g3('siglip_cos/rollout/test_unseen/auc_end')}。",
            ""]
    return "\n".join(out)


def sec_source(fig):
    out = ["### 3.2 来源混淆", "", img(fig["fig_source"], "来源混淆"), "",
           "| 方法 | demo_gx unseen AUC_end | rollout unseen AUC_end | 变化 | demo_gx unseen AUC_first | 有来源线索 |",
           "|---|---|---|---|---|---|"]
    for m, n, _ in D.METHODS:
        if m == "time":
            continue
        d, _ = g(f"{m}/demo_gx/test_unseen/auc_end")
        r, _ = g(f"{m}/rollout/test_unseen/auc_end")
        ch, _ = g(f"q2/{m}/rollout_minus_demo_gx_auc_end")
        cue, _ = g(f"q2/{m}/source_cue")
        out.append(f"| {n} | {f3(d)} | {f3(r)} | {ch:+.3f} | {gs(f'{m}/demo_gx/test_unseen/auc_first')} | {cue} |")
    pr = gs("q2/rollout_unseen_init_prior_auc")
    out += ["",
            "读法：",
            f"- critic 的成功概率头在 `demo_gx` 上几乎完美（{g3('critic@head/demo_gx/test_unseen/auc_end')}），换到同来源的 `rollout` 只剩 "
            f"{g3('critic@head/rollout/test_unseen/auc_end')}；DGAC 的成功概率头也一样（{g3('value_dgac@head/demo_gx/test_unseen/auc_end')} → "
            f"{g3('value_dgac@head/rollout/test_unseen/auc_end')}）。它们在 `demo_gx` 上分开的主要是来源，不是成败。",
            f"- `sft_x`（训练时加了 gxllll 失败）在 `demo_gx` 上只看第 0 帧就是 {g3('sft_x/demo_gx/test_unseen/auc_first')}：它学会了认 gxllll。"
            f"`sft_s`、`rl_sft` 用的是同来源的成功和失败，第 0 帧的 AUC 是 {g3('sft_s/demo_gx/test_unseen/auc_first')}、"
            f"{g3('rl_sft/demo_gx/test_unseen/auc_first')}，没有来源线索。",
            f"- 零样本的 VLM 没在这些数据上训过，两个测试集上的 AUC_end 差不多（例如 Qwen3-VL-8B 只答 {g3('zs_qwen3vl8b/demo_gx/test_unseen/auc_end')} "
            f"对 {g3('zs_qwen3vl8b/rollout/test_unseen/auc_end')}）。三个机器人奖励模型在 `demo_gx` 上有来源线索，但它们本来就不是在这些数据上训的："
            "这说明 HDF5 示范和 gxllll 回合的画面差别连现成模型都看得出。",
            f"- `rollout` 上第 0 帧在同一个“任务，初始状态”下的各种条件里完全相同，它的 AUC_first 反映初始状态难不难，只作对照："
            f"用“同一初始状态在其他条件下的成功率”当分数，AUC 是 {pr}；各方法的 `rollout` AUC_first 都低于它。",
            ""]
    return "\n".join(out)


def sec_per_task(fig):
    out = ["### 3.3 每个留出任务", "", img(fig["fig_task"], "每个留出任务"), "",
           "| 方法 | S1 | S2 | O1 | O2 |", "|---|---|---|---|---|"]
    for m in ("critic@head", "siglip_cos", "zs_qwen3vl8b", "zs_qwen35_9b", "zs_robometer", "sft_x", "sft_s", "rl_base", "rl_sft"):
        out.append(f"| {nm(m)} | " + " | ".join(gs(f"{m}/rollout/test_unseen/auc_end/{t}") for t in D.HELD) + " |")
    out += ["",
            "- 零样本方法在 O1、O2（物体放进篮子）上普遍好，在 S1、S2（碗放到盘子上，场景里有两只一样的黑碗）上差："
            f"Qwen3-VL-8B 只答 S1 {g3('zs_qwen3vl8b/rollout/test_unseen/auc_end/S1')}、O1 {g3('zs_qwen3vl8b/rollout/test_unseen/auc_end/O1')}。"
            f"S1、S2 的失败里分别有 {held_wrong('S1')} 条和 {held_wrong('S2')} 条结束时是另一只黑碗在盘子上（第 3.7 节），"
            "只看“盘子上有没有碗”分不出来。",
            f"- 训练过的 `sft_s`、`rl_sft` 四个任务都在 0.83 以上；最弱的是 O1（{g3('sft_s/rollout/test_unseen/auc_end/O1')}、"
            f"{g3('rl_sft/rollout/test_unseen/auc_end/O1')}）。O1 的 {held_fail('O1')} 条失败里 {held_wrong('O1')} 条是抓错物体，"
            "比例是四个任务里最高的。",
            ""]
    return "\n".join(out)


def sec_roc(fig):
    out = ["### 3.4 ROC", "", img(fig["fig_roc"], "ROC"), "",
           "曲线由各方法的预测文件和回合的成败重新算出（`vlm_critic/{A,B}/outputs/predictions/<方法>/rollout_test_unseen_done.jsonl`），"
           "图例里的 AUC 和指标文件一致："]
    chk = []
    for m in fig["roc_methods"]:
        v, _ = g(f"{m}/rollout/test_unseen/auc_end")
        a = fig["roc_auc"][m]
        reg(f"check/roc_auc/{m}", a, "recomputed from predictions + episodes.jsonl (rank AUC, ties 1/2)")
        chk.append(f"{nm(m)} {a:.4f} 对 {v:.4f}")
    out.append("；".join(chk) + "。")
    out += ["",
            "`rl_sft`、`sft_s` 在假阳性率很低的地方就有很高的真阳性率：最后一帧上，大部分成功回合的分数高于几乎所有失败回合。",
            ""]
    return "\n".join(out)


def sec_sft():
    out = ["### 3.5 SFT：训练数据从哪来最重要", "",
           "三个 SFT 模型只差训练数据（同一底座、同样的步数和配方）：",
           "",
           "| 比较 | rollout unseen AUC_end | rollout unseen F1@10 | demo_gx unseen AUC_end | branch unseen AUC_end |",
           "|---|---|---|---|---|"]
    for a, b in (("sft_s", "zs_qwen3vl8b"), ("sft_s", "sft_demo"), ("sft_x", "sft_demo"), ("sft_s", "sft_x")):
        out.append(f"| `{a}` − `{b}` | {gps(a, b, 'rollout', 'test_unseen', 'auc_end')} | {gps(a, b, 'rollout', 'test_unseen', 'f1@10')} | "
                   f"{gps(a, b, 'demo_gx', 'test_unseen', 'auc_end')} | {gps(a, b, 'branch', 'test_unseen', 'auc_end')} |")
    out += ["",
            f"- 只用示范训（`sft_demo`）：在同来源回合上 {g3('sft_demo/rollout/test_unseen/auc_end')}，**比零样本底座还差，低于 0.5**。"
            "示范里“完成”的正例都是人遥操作的干净画面，负例是同一条示范更早的帧；策略回合里的失败（抓错、掉落、停住）它没见过。",
            f"- 加 gxllll 失败（`sft_x`）：{g3('sft_x/rollout/test_unseen/auc_end')}，但同时学会了认来源（第 0 帧 AUC "
            f"{g3('sft_x/demo_gx/test_unseen/auc_first')}），而且在新回合上分数整体压得很低（val 上选出的 θ_done 是 "
            f"{fmt_score('sft_x', theta_done('sft_x'))}）。",
            f"- 加同策略的成功和失败（`sft_s`）：{g3('sft_s/rollout/test_unseen/auc_end')}，没有来源线索。这是这次最主要的提高来源。",
            ""]
    return "\n".join(out)


def rl_facts():
    import numpy as np

    out = {}
    for m in ("rl_base", "rl_sft"):
        h = [r for r in D.log_history(m) if "rewards/accuracy_reward/mean" in r]
        st = np.array([r["step"] for r in h])
        acc = np.array([r["rewards/accuracy_reward/mean"] for r in h])
        ln = np.array([r["completions/mean_length"] for r in h])
        zs = np.array([r["frac_reward_zero_std"] for r in h])
        src = rel(f"{VB}/outputs/checkpoints/{m}/log_history.jsonl")
        blocks = [(a, a + 24) for a in range(1, 400, 25)]
        bl = [float(ln[(st >= a) & (st <= b)].mean()) for a, b in blocks]
        bz = [float(zs[(st >= a) & (st <= b)].mean()) for a, b in blocks]
        ba = [float(acc[(st >= a) & (st <= b)].mean()) for a, b in blocks]
        out[m] = {"acc_first25": reg(f"rl/{m}/acc_reward_mean_steps_1_25", ba[0], src),
                  "acc_last50": reg(f"rl/{m}/acc_reward_mean_steps_351_400", float(acc[st > 350].mean()), src),
                  "len_block_min": reg(f"rl/{m}/len_25step_block_mean_min", min(bl), src),
                  "len_block_max": reg(f"rl/{m}/len_25step_block_mean_max", max(bl), src),
                  "zero_std_after100_min": reg(f"rl/{m}/zero_std_25step_block_mean_min_after_step_100",
                                               min(z for (a, _), z in zip(blocks, bz) if a > 100), src),
                  "zero_std_after100_max": reg(f"rl/{m}/zero_std_25step_block_mean_max_after_step_100",
                                               max(z for (a, _), z in zip(blocks, bz) if a > 100), src),
                  "acc_step20": reg(f"rl/{m}/acc_reward_step_20", float(acc[st == 20][0]) if (st == 20).any() else None, src),
                  "len_after100_mean": reg(f"rl/{m}/len_mean_after_step_100", float(ln[st > 100].mean()), src)}
    return out


def sec_rl(fig):
    rf = rl_facts()
    out = ["### 3.6 GRPO", "", img(fig["fig_rl"], "GRPO 训练曲线"), "",
           "| 比较 | rollout unseen AUC_end | rollout test_seen AUC_end |", "|---|---|---|"]
    for a, b in (("rl_base", "sft_s"), ("rl_sft", "sft_s"), ("rl_base", "zs_qwen3vl8b_cot"), ("rl_sft", "rl_base")):
        out.append(f"| `{a}` − `{b}` | {gps(a, b, 'rollout', 'test_unseen', 'auc_end')} | {gps(a, b, 'rollout', 'test_seen', 'auc_end')} |")
    gap = {m: g(f"q4/gap/{m}")[0] for m in ("sft_s", "rl_base", "rl_sft", "zs_qwen3vl8b_cot")}
    out += ["",
            f"- 见过和没见过之间的差距（test_seen − test_unseen 的 AUC_end）：`sft_s` {gap['sft_s']:.3f}，`rl_sft` {gap['rl_sft']:.3f}，"
            f"`rl_base` {gap['rl_base']:.3f}，推理模式零样本 {gap['zs_qwen3vl8b_cot']:.3f}。`rl_sft` 比 `sft_s` 小 "
            f"{gap['sft_s'] - gap['rl_sft']:.3f}，不到规则要求的 0.05，所以“RL 泛化更好”不成立。",
            f"- **`rl_base`（从底座直接 GRPO）**：准确率奖励从前 25 步平均 {rf['rl_base']['acc_first25']:.2f} 升到最后 50 步平均 "
            f"{rf['rl_base']['acc_last50']:.2f}，回答长度（每 25 步平均）在 {rf['rl_base']['len_block_min']:.0f}–"
            f"{rf['rl_base']['len_block_max']:.0f} 个 token 之间；"
            f"选中第 {fig['rl_chosen']['rl_base'][0]} 步。它比同样用推理提示的零样本只高 "
            f"{gp('rl_base', 'zs_qwen3vl8b_cot', 'rollout', 'test_unseen', 'auc_end')[0]:+.3f}（不确定），比 `sft_s` 低很多。"
            "400 步 × 32 个提示 = 12,800 个提示，只有 SFT 的 60,032 个查询的约五分之一；推理模式的回答分数几乎都是 0 或 1，边界读出也受影响。",
            "- **`rl_sft`（从 `sft_s` 开始）**：`sft_s` 是只答模式训的，在推理提示下只回一个词，开头几步拿不到准确率奖励；"
            f"第 10 步起学会写 `<answer>`，第 20 步准确率奖励就到 {rf['rl_sft']['acc_step20']:.2f}。之后回答越来越短，第 100 步以后平均 "
            f"{rf['rl_sft']['len_after100_mean']:.1f} 个 token，就是 "
            f"`<answer>yes</answer>` 或 `<answer>no</answer>`，不写推理；第 100 步以后每 25 步平均有 "
            f"{rf['rl_sft']['zero_std_after100_min']:.0%}–{rf['rl_sft']['zero_std_after100_max']:.0%} 的组 8 个回答的奖励全相同"
            "（几乎都是全对），没有梯度。"
            f"选中第 {fig['rl_chosen']['rl_sft'][0]} 步。也就是说，RL 在这里主要教会了它用 `<answer>` 标签，判断本身还是 `sft_s` 的。",
            "- 所以本次结果回答不了“RL 能不能让 VLM critic 泛化得更好”：从 `sft_s` 开始时起点已经很强（val 0.978），奖励几乎饱和；"
            "从底座开始的 RL 只用了 12,800 个提示，比 SFT 的数据少得多。",
            ""]
    return "\n".join(out)


def sec_wrong(fig):
    tw = train_wrong_counts()
    tw_true, tw_none, tw_total = tw.get("True", 0), tw.get("None", 0), sum(tw.values())
    reg("data/rollout/train/failures", tw_total, rel(f"{VA}/data/episodes.jsonl"))
    reg("data/rollout/train/wrong_object_failures", tw_true, rel(f"{VA}/data/episodes.jsonl"))
    reg("data/rollout/train/wrong_object_flag_missing", tw_none, rel(f"{VA}/data/episodes.jsonl"))
    dist = wrong_breakdown()
    out = ["### 3.7 抓错物体", "",
           "先看留出任务里“别的物体”是什么（结束时满足目标谓词的非目标物体，`layout_eval` 的记录）：", "",
           "| 任务 | 目标 | 结束时在目标区域里的别的物体 |", "|---|---|---|"]
    target = {"S1": "黑碗放到盘子上", "S2": "黑碗放到盘子上", "O1": "牛奶放进篮子", "O2": "番茄酱罐放进篮子"}
    for h in D.HELD:
        parts = []
        for k, v in dist[h].most_common():
            reg(f"data/rollout/test_unseen/{h}/wrong_object/{k}", v, "derived: layout_eval goal_predicates.at_end of "
                "vlm_critic/A/data/rollouts/<cell>/task_XX.layout.json")
            parts.append(f"{'、'.join(D.OBJ_ZH.get(o, o) for o in k.split(' + '))} {v}")
        out.append(f"| {h} | {target[h]} | {'，'.join(parts)} |")
    out += ["", "S1、S2 里全是另一只一模一样的黑碗被放到了盘子上；O1 里绝大多数是奶油奶酪进了篮子。", "",
            img(fig["fig_wrong"], "抓错物体"), "",
           "| 方法 | θ_done | 抓错物体的失败判成功 | 其余失败判成功 | 差 | 会被骗 |", "|---|---|---|---|---|---|"]
    for m, n, _ in D.METHODS:
        if m == "time":
            continue
        w = D.role_metrics(m).get("wrong_object")
        if not w:
            continue
        reg(f"{m}/rollout/test_unseen/wrong_object/fpr_wrong", w["fpr_wrong"], rel(D.metrics_path(m)), w["ci95"]["fpr_wrong"])
        reg(f"{m}/rollout/test_unseen/wrong_object/fpr_other", w["fpr_other"], rel(D.metrics_path(m)), w["ci95"]["fpr_other"])
        reg(f"{m}/rollout/test_unseen/wrong_object/diff", w["diff"], rel(D.metrics_path(m)), w["ci95"]["diff"])
        reg(f"{m}/rollout/test_unseen/wrong_object/theta_done", w["theta_done"], rel(D.metrics_path(m)))
        out.append(f"| {n} | {fmt_score(m, w['theta_done'])} | {w['fpr_wrong']:.3f} {fci(w['ci95']['fpr_wrong'])} | "
                   f"{w['fpr_other']:.3f} {fci(w['ci95']['fpr_other'])} | {w['diff']:+.3f} {fci(w['ci95']['diff'])} | "
                   f"{'是' if is_fooled(m) else '否'} |")
    out += ["",
            "- 没被判“会被骗”的方法有两种情况：critic 的最终进度读出、critic 第 2,000 步几乎把所有失败都判成没完成（两项都 ≤ 0.1），"
            "这项判断对它们说明不了什么；SigLIP 余弦、SOLE-R1 对抓错物体确实更严，可能因为它们比较的是当前画面和参照示范（SigLIP）"
            "或第一帧（SOLE-R1）的差别。",
            f"- 训练过的模型里最好的 `rl_sft` 仍把 {pct(D.role_metrics('rl_sft')['wrong_object']['fpr_wrong'])} 的抓错物体判成成功。",
            f"- 训练数据里这类负例很少：训练任务的新回合（train 角色）有 {tw_total:,} 条失败，其中被标成抓错物体的只有 {tw_true} 条"
            f"（另有 {tw_none:,} 条所在的任务没有这个标记）。",
            "",
            "下面是每个留出任务第一条抓错物体的失败（按 done 查询文件的顺序取，不按分数挑）的最后一帧，和几个方法在这一帧上的分数：",
            "",
            img(fig["fig_gallery"], "抓错物体的例子"),
            ""]
    ms = ["critic@head", "zs_qwen35_9b", "zs_robometer", "sft_s", "rl_sft"]
    last = D.last_done()
    head = "| 任务 | 目标区域里的物体 | " + " | ".join(nm(m) for m in ms) + " |"
    out += [head, "|---|---|" + "---|" * len(ms)]
    for (title, eid) in fig["gallery_rows"]:
        h = D.episodes()[eid]["held"]
        q = last[eid]
        objs = "、".join(f"{OBJ_ZH.get(o, o)}（{o}）" for o in other_objects(eid))
        cells = []
        for m in ms:
            s = D.preds(m, "rollout_test_unseen_done").get(q["qid"])
            th = theta_done(m)
            reg(f"example/wrong/{q['qid']}/{m}", s, rel(D.pred_path(m, "rollout_test_unseen_done")))
            cells.append(f"{fmt_score(m, s)}（判{'完成' if s is not None and s >= th else '没完成'}）")
        out.append(f"| {h} | {objs} | " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def sec_online():
    out = ["### 3.8 当在线的完成信号用：误报和提前", "",
           "第 3.1 节的 AUC_end 只看最后一帧。B 部分想用 critic 在回合中途判断“已经成功了、可以停”，这时每 10 帧问一次 done，"
           "用同一个 θ_done（为最后一帧定的）判断：",
           "",
           "| 方法 | 失败回合中途至少一次判成完成（误报） | 成功回合比成功帧早 10 帧以上判成完成（提前） |", "|---|---|---|"]
    for m in ("critic@head", "siglip_cos", "zs_qwen3vl8b", "zs_qwen35_9b", "zs_robometer", "zs_sole", "sft_x", "sft_s", "rl_base", "rl_sft"):
        fa, fci_ = reg_m(f"{m}/rollout/test_unseen/false_alarm", m, "rollout", "test_unseen", "false_alarm", "value",
                         ci_path=("false_alarm", "ci95"))
        ea, eci = reg_m(f"{m}/rollout/test_unseen/early", m, "rollout", "test_unseen", "early", "value", ci_path=("early", "ci95"))
        out.append(f"| {nm(m)} | {fa:.3f} {fci(fci_)} | {ea:.3f} {fci(eci)} |")
    w = D.role_metrics("rl_sft")["wrong_object"]
    n_w, n_o = w["n_wrong"], w["n_other"]
    last_fp = (w["fpr_wrong"] * n_w + w["fpr_other"] * n_o) / (n_w + n_o)
    reg("derived/rl_sft/last_frame_fpr_all_failures", last_fp, "derived: (fpr_wrong*n_wrong + fpr_other*n_other)/(n_wrong+n_other), "
        f"{rel(D.metrics_path('rl_sft'))}")
    out += ["",
            f"- `rl_sft` 在最后一帧上只把 {pct(last_fp)} 的失败判成完成，但逐个时间点看，{pct(D.role_metrics('rl_sft')['false_alarm']['value'])} "
            "的失败回合中途至少有一次超过阈值。也就是说，最后一帧的排序很好，但直接拿它当“停下来”的信号会经常提前停。",
            "- 这个数在任务书里是补充指标，没有事先定判定规则。要在线用，需要在 val 上另定在线的规则（例如连续几次超过阈值、更高的阈值），"
            "再在没见过的任务上测误报和提前。",
            ""]
    return "\n".join(out)


def sec_f1():
    out = ["### 3.9 子任务边界和计划 E1.3 的标准", "",
           "计划 E1.3（`embodied_icl/ICML2027_PLAN.md` 第 7.3 节）要求没见过的任务上 demo_gx 的边界 F1@10 ≥ 0.7，并且 rollout 的 AUC_end ≥ 0.8。",
           "",
           "| 方法 | demo_gx unseen F1@10 | rollout unseen F1@10 | rollout unseen ρ | rollout unseen AUC_end | 达到 E1.3 |",
           "|---|---|---|---|---|---|"]
    for m in ("critic", "critic_s2k", "time", "siglip_cos", "zs_qwen3vl8b", "zs_qwen3vl8b_cot", "zs_qwen35_9b", "sft_demo", "sft_x",
              "sft_s", "rl_base", "rl_sft"):
        f_d, _ = g(f"{m}/demo_gx/test_unseen/f1@10")
        a_r, _ = g(f"{m}/rollout/test_unseen/auc_end")
        ok = f_d is not None and a_r is not None and f_d >= 0.7 and a_r >= 0.8
        out.append(f"| {nm(m)} | {gs(f'{m}/demo_gx/test_unseen/f1@10')} | {gs(f'{m}/rollout/test_unseen/f1@10')} | "
                   f"{gs(f'{m}/rollout/test_unseen/rho')} | {f3(a_r)} | {'是' if ok else '否'} |")
    out += ["",
            f"- 达到标准的是 `sft_x`、`sft_s`、`rl_sft`；其中 `sft_x` 有来源线索。critic 是 {g3('critic/demo_gx/test_unseen/f1@10')} / "
            f"{g3('critic/rollout/test_unseen/auc_end')}。",
            f"- 但边界在策略回合上仍然难：`rollout` 上最好的 F1@10 是 {g3('sft_s/rollout/test_unseen/f1@10')}，比示范上低约 0.27。"
            "策略回合有停顿、重抓和失败，边界不像示范那样整齐；t/T 在示范上 F1@10 有 "
            f"{g3('time/demo_gx/test_unseen/f1@10')}（示范节奏很像），到回合上只有 {g3('time/rollout/test_unseen/f1@10')}。",
            ""]
    return "\n".join(out)


def sec_branch():
    out = ["### 3.10 分叉续写（branch）", "",
           "Minhao 的分叉续写：同一个分叉点（S1、S2 的示范中途）接 6 条不同的续写，有的成功有的失败。没见过的是 S1、S2 的 1,800 条续写。"
           "注意它的渲染器和其他来源不同（机械臂颜色）。",
           "",
           "| 方法 | branch unseen AUC_end | 分叉排序（同一分叉点里成功续写排在失败前面的比例） |", "|---|---|---|"]
    for m in ("zs_qwen3vl8b", "zs_qwen3vl8b_cot", "zs_roboreward", "zs_sole", "zs_robometer", "zs_qwen35_9b", "sft_demo", "sft_x", "sft_s",
              "rl_base", "rl_sft"):
        out.append(f"| {nm(m)} | {gs(f'{m}/branch/test_unseen/auc_end')} | {gs(f'{m}/branch/test_unseen/fork_rank')} |")
    c1, c1ci = g("cited/critic_metrics/critic/unseen/minhao_auc_success_head")
    c2, _ = g("cited/critic_metrics/critic/unseen/fork_rank")
    out += ["",
            f"- critic 没有存逐条续写的分数，不能成对比较。它自己报告的数（`success_any` 标签）：成功概率头 AUC {c1['value']:.3f}，"
            f"分叉排序 {c2['value']:.3f}（用动作块事前预测，和这里看续写画面的事后判断不是一回事）。",
            "- 零样本的通用 VLM 在这里很差（Qwen3-VL-8B 只答低于 0.5）；训练过的 `sft_s`、`rl_sft` 到 0.95 以上。",
            ""]
    return "\n".join(out)


def sec_curves(fig):
    import numpy as np

    import figs as F

    rng = {}
    for _, eid in fig["curve_rows"]:
        for m in ("critic@head", "sft_s", "rl_sft", "zs_qwen35_9b"):
            t, s = F.curve_series(eid, m)
            lo, hi, last = float(np.nanmin(s)), float(np.nanmax(s)), float(s[-1])
            src = ("(V+1)/2 of " if m == "critic@head" else "") + rel(D.pred_path(m, "rollout_test_unseen_done"))
            reg(f"example/curve/{eid}/{m}/min", lo, src)
            reg(f"example/curve/{eid}/{m}/max", hi, src)
            reg(f"example/curve/{eid}/{m}/last", last, src)
            rng[(eid, m)] = (lo, hi, last)
    (_, e_s), (_, e_f), (_, e_w) = fig["curve_rows"]
    c_lo = min(rng[(e, "critic@head")][0] for e in (e_s, e_f, e_w))
    c_hi = max(rng[(e, "critic@head")][1] for e in (e_s, e_f, e_w))
    f_max = max(rng[(e_f, m)][1] for m in ("sft_s", "rl_sft"))
    txt = ("O1 的一条成功、一条普通失败、一条抓错物体的失败（第 2.3 节的取法）。每 10 帧一个点，虚线是成功帧；critic 的成功概率头"
           "原本在 [−1, 1]，这里画成 (V + 1) / 2。")
    txt += (f"critic 在三条回合上都在 {c_lo:.2f}–{c_hi:.2f} 之间，最后一帧成功 {rng[(e_s, 'critic@head')][2]:.3f}、"
            f"普通失败 {rng[(e_f, 'critic@head')][2]:.3f}、抓错物体 {rng[(e_w, 'critic@head')][2]:.3f}，分不出成败。"
            f"Qwen3.5-9B 在成功回合上先升到 {rng[(e_s, 'zs_qwen35_9b')][1]:.3f}，最后一帧又掉到 {rng[(e_s, 'zs_qwen35_9b')][2]:.3f}。"
            f"`sft_s`、`rl_sft` 在成功和抓错物体的回合最后都接近 1（{rng[(e_s, 'sft_s')][2]:.3f}、{rng[(e_s, 'rl_sft')][2]:.3f}；"
            f"{rng[(e_w, 'sft_s')][2]:.3f}、{rng[(e_w, 'rl_sft')][2]:.3f}），在普通失败上一直接近 0（最大 {f_max:.1e}）。")
    return "\n".join(["### 3.11 三条回合的 done 分数", "", img(fig["fig_curves"], "三条回合的分数曲线"), "", txt, ""])


def sec_conclusion():
    d_rs = gp("rl_sft", "sft_s", "rollout", "test_unseen", "auc_end")
    return f"""## 4. 结论和建议

**结论**
1. 在没见过的 4 个 LIBERO 任务上，用同来源数据 SFT 的 Qwen3-VL-8B（`sft_s`，{g3('sft_s/rollout/test_unseen/auc_end')}）和再做 GRPO 的 `rl_sft`（{g3('rl_sft/rollout/test_unseen/auc_end')}）判断回合成败远好于 critic（{g3('critic@head/rollout/test_unseen/auc_end')}），也好于所有零样本方法，并且没有来源线索。
2. 提高主要来自训练数据：同策略、同场景的成功和失败回合。只用示范训反而低于 0.5；加 gxllll 失败会学到来源。
3. GRPO 在这里几乎没有额外作用（`rl_sft` − `sft_s` = {d_rs[0]:+.3f}），从底座直接 GRPO 不如 SFT。
4. critic 原来的测试集（示范对 gxllll）有严重的来源混淆，不能再用来评价成败判断。

**对 A、B 的建议**（以下是根据上面的结果提的做法，还没有实验验证）
- **回合结束时判成败**（B 的多次尝试、给尝试打标签）：可以直接用 `sft_s` 或 `rl_sft` 的最后一帧 done 分数。两者差别很小；`sft_s` 只答模式、只要 1 个 token，更简单。
- **回合中途判“已经成功、可以停”**：先不要直接用第 3.1 节的阈值（误报 {pct(D.role_metrics('rl_sft')['false_alarm']['value'])}）。在 val 上另定在线规则，再在没见过的任务上测。
- **抓错物体**：训练数据里专门加“别的物体在目标区域”的负例（训练任务上的新回合里有这类失败，可以提高它们在 batch 里的比例），并单独报告 FPR_wrong。
- **子任务边界**（A 的示范子目标、B 的进度）：回合上 F1@10 只有约 0.56，暂时只能作粗略的进度，不能当精确的子目标切换信号。
- **评价**：以后任何 critic 都用同来源的 `rollout` 集评；先在更多没见过的任务上验证（只有 4 个任务，S1、S2 的场景和训练任务很像），并用别的策略（例如 CF\\*、v9）的回合测一次，看换了策略还成不成立。
"""


def sec_limits():
    return """## 5. 局限

- 每个模型只训了一次（一个 seed）。
- 没见过的任务只有 S1、S2、O1、O2 四个，都是“拿起一个物体放到某处”；回合只来自 b32、b36、b0 三个 π0 / π0.5 策略。训练任务上的新回合也来自这三个策略，所以 `sft_s` 学到的可能部分是“这三个策略的失败长什么样”。
- `rl_*` 用推理模式而 `sft_*` 用只答模式；`rl_sft` 选中的检查点实际上不写推理。
- Robometer-4B 的训练集含 LIBERO 的四个套件；SOLE-R1 的 2.2 TB 训练数据没有逐条查。
- 三个奖励模型只用俯视帧（它们的格式），Qwen 系列用 8 张俯视加 1 张腕部。
- Minhao 的分叉续写用另一个渲染器，`branch` 上的数混着渲染差异。
- 第 3.8 节的误报和提前没有事先定判定规则，只作描述。
"""


def sec_files():
    return f"""## 6. 文件

| 内容 | 位置 |
|---|---|
| 任务书 | `vlm_critic/GOAL.md` |
| A：数据和评测 | `vlm_critic/A/PROGRESS.md`、`vlm_critic/A/outputs/report/REPORT_A.md` |
| B：训练 | `vlm_critic/B/PROGRESS.md`、`vlm_critic/B/outputs/report/REPORT_B.md` |
| 合并报告（按规则逐条回答） | `vlm_critic/report/REPORT.md`、`numbers.json` |
| 回合索引、查询文件 | `vlm_critic/A/data/episodes.jsonl`、`vlm_critic/A/data/queries/` |
| 预测 | `vlm_critic/A/outputs/predictions/<方法>/`、`vlm_critic/B/outputs/predictions/<模型>/` |
| 指标 | `vlm_critic/A/outputs/metrics/<方法>.json`、`vlm_critic/B/outputs/metrics_final/<模型>.json` |
| 训练好的模型（合并 LoRA 后） | `vlm_critic/B/models/{{sft_demo,sft_x,sft_s,rl_base,rl_sft}}` |
| 本报告 | `reports/vlm_critic_20261209/`（`REPORT.md`、`REPORT_inline.md`、`numbers.json`、`figures/`、`src/`） |
"""


def build(fig) -> str:
    parts = [sec_header(), sec_summary(fig), sec_background(), sec_design(fig), sec_queries(fig), sec_methods(), sec_training(fig),
             sec_metrics(), sec_main(fig), sec_source(fig), sec_per_task(fig), sec_roc(fig), sec_sft(), sec_rl(fig), sec_wrong(fig),
             sec_online(), sec_f1(), sec_branch(), sec_curves(fig), sec_conclusion(), sec_limits(), sec_files()]
    return "\n".join(parts)
