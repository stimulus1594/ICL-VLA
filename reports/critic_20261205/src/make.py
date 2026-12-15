"""Visual report of the critic (demonstration-subgoal contrastive critic, first version, robot data only).

  cd /high_perf_store3/users/fuhu/zero-wam/reports/critic_20261205
  mkdir -p tmp && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp \
      /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make.py && rm -rf tmp

Inputs: see data.py (read only); score profiles are recomputed with critic/lib on the CPU (scores.py).
Writes numbers.json, figures/*.png, REPORT.md and REPORT_inline.md.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import data as D  # noqa: E402
import figs  # noqa: E402
from fig_design import fig_design  # noqa: E402
from scores import profiles  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
font_manager.fontManager.addfont(CJK_FONT)
plt.rcParams.update({
    "font.family": ["DejaVu Sans", font_manager.FontProperties(fname=CJK_FONT).get_name()],
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
})


def examples(d):
    """Fixed selection rule (no cherry-picking): seen tasks demo 45, unseen tasks demo 2 (reference demo 0)."""
    tm = d["tasks"]
    sp0, ob1 = tm["libero_spatial"][0], tm["libero_object"][1]
    s1, o1 = tm["libero_spatial"][3], tm["libero_object"][7]
    sc = [("见过的任务 · libero_spatial 0（" + D.short(sp0) + "）", D.find_hdf5(d, "libero_spatial", sp0, 45)),
          ("没见过 · S1（" + D.short(s1) + "）", D.find_hdf5(d, "libero_spatial", s1, 2)),
          ("见过的任务 · libero_object 1（" + D.short(ob1) + "）", D.find_hdf5(d, "libero_object", ob1, 45)),
          ("没见过 · O1（" + D.short(o1) + "）", D.find_hdf5(d, "libero_object", o1, 2))]
    k10 = next(t for t in tm["libero_10"] if t.startswith("KITCHEN_SCENE3_turn_on_the_stove"))
    pr = [("见过的任务 · 成功示范 · " + D.short(k10) + " demo_45", D.find_hdf5(d, "libero_10", k10, 45)),
          ("见过的任务 · gxllll 失败回合 · 同一任务 " + D.first_gx(d, "libero_10", k10, "test_seen")["episode"],
           D.first_gx(d, "libero_10", k10, "test_seen")),
          ("没见过 · S1 · 成功示范 demo_2", D.find_hdf5(d, "libero_spatial", s1, 2)),
          ("没见过 · S1 · gxllll 失败回合 " + D.first_gx(d, "libero_spatial", s1, "test_unseen")["episode"],
           D.first_gx(d, "libero_spatial", s1, "test_unseen")),
          ("没见过 · O1 · 成功示范 demo_2", D.find_hdf5(d, "libero_object", o1, 2)),
          ("没见过 · O1 · gxllll 失败回合 " + D.first_gx(d, "libero_object", o1, "test_unseen")["episode"],
           D.first_gx(d, "libero_object", o1, "test_unseen"))]
    return [{"label": lab.split("（")[0], "task_text": lab.split("（", 1)[1].rstrip("）"), "id": e["id"]} for lab, e in sc], pr


def stats(d):
    """Final critic progress of the AUC sets (same sets as the evaluation): (n >= 0.95, n, median)."""
    import numpy as np

    eps, cur = d["eps"], d["curves"]["critic"]
    gx_seen = {(e["suite"], e["task"]) for e in eps if e["source"] == "gxllll" and e["split"] == "test_seen"}
    sets = {"seen_pos": [e for e in eps if e["source"] == "hdf5" and e["split"] == "test_seen" and (e["suite"], e["task"]) in gx_seen],
            "seen_neg": [e for e in eps if e["source"] == "gxllll" and e["split"] == "test_seen"],
            "un_pos": [e for e in eps if e["source"] == "hdf5" and e["split"] == "test_unseen"],
            "un_neg": [e for e in eps if e["source"] == "gxllll" and e["split"] == "test_unseen"]}
    out = {}
    for k, es in sets.items():
        f = np.array([cur[str(e["id"])]["p"][-1] for e in es])
        out[k] = (int((f >= 0.95).sum()), len(f), float(np.median(f)))
    ts = d["metrics"]["test_sets"]
    assert out["seen_pos"][1] == ts["seen_auc_pos"] and out["seen_neg"][1] == ts["seen_auc_neg"]
    assert out["un_pos"][1] == ts["unseen_auc_pos"] and out["un_neg"][1] == ts["unseen_auc_neg"]
    return out


def report_md(d, prof) -> str:
    m = d["metrics"]["methods"]
    st = stats(d)
    hv = [r for k, r in d["pu"]["runs"].items() if k != "pu_baselines" and r.get("readout") == "handover"]
    pu_n = len(hv)
    pu_v = (min(r["val"]["boundary_f1@10"] for r in hv), max(r["val"]["boundary_f1@10"] for r in hv))
    pu_p = (min(r["pu"]["boundary_f1@10"] for r in hv), max(r["pu"]["boundary_f1@10"] for r in hv))
    V = lambda me, part, k: m[me][part][k]["value"] if isinstance(m[me][part].get(k), dict) else m[me][part].get(k)  # noqa: E731
    ci = lambda me, part, k: m[me][part][k]["ci95"]  # noqa: E731
    fp = d["fork_prior"]
    ts = d["metrics"]["test_sets"]
    man = d["manifest"]["sources"]
    ok = sum(x["det_matches_eval"] for x in prof)
    log = d["logs"]["critic"]
    best_sub = min(log, key=lambda r: r["val_sub"])
    last = log[-1]

    def row(lab, part, k, thr):
        v = V("critic", part, k)
        c = ci("critic", part, k)
        return f"| {lab} | ≥ {thr} | {v:.3f} [{c[0]:.3f}, {c[1]:.3f}] | {'达到' if v >= thr else '没达到'} |"

    tasks_rows = "\n".join(
        f"| {me_lab} | " + " | ".join(f"{m[me]['unseen_per_task'][k]['boundary_f1@10']:.2f}" for k in D.HELD) + " | "
        + " | ".join(f"{m[me]['unseen_per_task'][k]['auc_final_progress']:.2f}" for k in D.HELD) + " |"
        for me, me_lab in (("critic", "critic"), ("time", "t/T"), ("progress_reg", "监督进度回归"), ("siglip_cos", "SigLIP 余弦"),
                           ("value_dgac", "DGAC 价值")))
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    return f"""# critic 第一版：示范子目标对比 critic，可视化（{now} UTC）

本文件由 `src/make.py` 生成。数字都从第 9 节列出的 critic 结果文件里读。第 3 节的分数曲线是用 critic 自己的代码和训好的模型在 CPU 上重算的；同样的读出参数下，判出的边界和评测记录逐条一致（{ok}/{len(prof)} 条）。图在 `figures/` 里；只能拿到一个文件时看 `REPORT_inline.md`。

**一句话**：critic 在见过的任务上能切出子目标（F1 {V('critic', 'seen', 'boundary_f1@10'):.3f}），也能用最终进度分开成败（AUC {V('critic', 'seen', 'auc_final_progress'):.3f}）。但它分不出动作续写的好坏（分叉排序 {V('critic', 'seen', 'fork_rank'):.3f}），只按扰动类型打分都有 {fp['test_seen']['rung_prior_fork_rank']['value']:.3f}。在没见过的任务上，F1 掉到 {V('critic', 'unseen', 'boundary_f1@10'):.3f}，AUC 掉到 {V('critic', 'unseen', 'auc_final_progress'):.3f}，和直接用 SigLIP 余弦差不多。它区分子目标的本事是按任务记住的，没有学到"抓住了""放好了"这种通用的判断。

## 1. critic 是什么

![设计](figures/fig1_design.png)

用途（计划第 5.5、6.2 节）：A 线和 B 线共用一个 critic。拿示范的子目标帧当目标，用它切分示范、跟踪一次尝试的进度、发现卡住、给动作候选打分。本版只用机器人数据，不含人手。

## 2. 验收（G1）

| 指标 | 要求 | critic（主模型） | 结果 |
|---|---|---|---|
{row('见过的任务：子目标边界 F1（±10 步）', 'seen', 'boundary_f1@10', 0.8)}
{row('见过的任务：成败 AUC（最终进度）', 'seen', 'auc_final_progress', 0.85)}
{row('见过的任务：分叉排序', 'seen', 'fork_rank', 0.8)}
{row('没见过的任务：子目标边界 F1（±10 步）', 'unseen', 'boundary_f1@10', 0.7)}
{row('没见过的任务：成败 AUC（最终进度）', 'unseen', 'auc_final_progress', 0.8)}

测试集：
- 边界 F1：见过 {ts['seen_demos']} 条示范，没见过 {ts['unseen_demos']} 条。
- AUC：见过 {ts['seen_auc_pos']} 条成功对 {ts['seen_auc_neg']} 条失败，没见过 {ts['unseen_auc_pos']} 对 {ts['unseen_auc_neg']}。
- 分叉排序：见过 {m['critic']['seen']['fork_rank']['n_branch_points']} 个分叉点，没见过 {m['critic']['unseen']['fork_rank']['n_branch_points']} 个。

## 3. critic 看到的是什么：目标帧和分数曲线

![分数曲线](figures/fig2_scores.png)

每格上面是参照示范的目标帧 g1…gM 和末帧，下面是测试示范逐帧对每个目标的分数 f(o_t, g_k)。黑虚线是标签的子任务结束，红线是 critic 判出的边界。例子按固定规则选：见过的任务取 demo 45，没见过的任务取 demo 2，不挑。
- **见过的任务**（左列）：每个目标的分数在自己那一段最高，到边界时被下一个目标超过。交接读出靠的就是这种先后结构。
- **没见过的任务**（右列）：几个目标的分数挤在一起，没有清楚的交接，判出的边界对不上标签。

## 4. 进度曲线

![进度曲线](figures/fig3_progress.png)

蓝线是 critic 的进度（竖线是它判出的边界），绿线是监督进度回归，灰点线是 t/T，黑虚线是标签算出的进度。gxllll 失败回合没有子任务标签。
- 见过的任务上，成功示范的台阶和标签边界基本对齐。这里按规则选到的失败回合也被判到了 1.0，属于少数：见过的任务上，最终进度 ≥ 0.95 的成功示范有 {st['seen_pos'][0]}/{st['seen_pos'][1]} 条，失败回合只有 {st['seen_neg'][0]}/{st['seen_neg'][1]} 条（失败的中位数 {st['seen_neg'][2]:.2f}）。
- 没见过的任务上，台阶的位置不准：S1 的成功示范在标签的第一个边界之前就到了 1.0；S1 的失败回合从 0.5 开始，第一个子目标在第 0 帧就被判为到达。最终进度 ≥ 0.95 的成功示范是 {st['un_pos'][0]}/{st['un_pos'][1]} 条，失败回合是 {st['un_neg'][0]}/{st['un_neg'][1]} 条（失败的中位数 {st['un_neg'][2]:.2f}）。

## 5. 和基线、消融比

![指标](figures/fig4_metrics.png)

- **边界 F1**：见过的任务上 critic 最好；没见过的任务上 t/T 最好（{V('time', 'unseen', 'boundary_f1@10'):.3f}）。同一任务的示范节奏很接近，所以 ±10 步的边界 F1 主要考时间，不太考视觉。
- **AUC**：DGAC 价值在两种任务上都比 critic 高：见过 {V('value_dgac', 'seen', 'auc_final_progress'):.3f}，没见过 {V('value_dgac', 'unseen', 'auc_final_progress'):.3f}。
- **分叉排序**：所有方法都远低于只按扰动类型打分（点线）。
- **消融**：去掉子目标正样本后 F1 掉到 {V('critic_no_sub', 'seen', 'boundary_f1@10'):.3f}（见过）、{V('critic_no_sub', 'unseen', 'boundary_f1@10'):.3f}（没见过），是最关键的一项。去掉动作对比或成功概率头，F1 和 AUC 基本不变。
- **读出方式**：照任务书原文用单阈值，见过的任务 F1 只有 {V('critic_thr', 'seen', 'boundary_f1@10'):.3f}。

## 6. 没见过的任务：分任务和"伪留出"选择实验

![没见过的任务](figures/fig5_unseen.png)

| 方法 | S1 F1 | S2 F1 | O1 F1 | O2 F1 | S1 AUC | S2 AUC | O1 AUC | O2 AUC |
|---|---|---|---|---|---|---|---|---|
{tasks_rows}

- (b)(c) 是为了不拿 S1–O2 做选择另做的实验：训练时再拿掉 4 个训练任务（libero_spatial 1、6，libero_object 0、9），在这 4 个任务上比较各种变体。
- 用交接读出的 {pu_n} 个 critic 变体，在 val 上 F1 是 {pu_v[0]:.2f}–{pu_v[1]:.2f}，在拿掉的 4 个任务上只有 {pu_p[0]:.2f}–{pu_p[1]:.2f}。点都远在对角线下面：在见过的任务上越好，不代表在没见过的任务上越好。只有 t/T 在两边差不多。

## 7. 来源差别的检查

![来源检查](figures/fig6_confound.png)

- (a) gxllll 是另一套环境录的 π0 回合：转了 180°，Object 场景偏暗。统一以后，首帧和 HDF5 的差别降到 HDF5 之间的水平。
- (b) 成功都来自 HDF5，失败都来自 gxllll，所以一个分数如果在第 0 帧就能分开成败，用的就是来源差别。
  - critic 的进度在第 0 帧是 {V('critic', 'seen', 'first_frame_progress_auc'):.2f}，没有用到来源差别。
  - 成功概率头在第 0 帧就有 {V('critic', 'seen', 'first_frame_success_head_auc'):.3f}，它的 AUC（{V('critic', 'seen', 'auc_success_head'):.3f}）不能当证据。
  - 原因之一是两边的起始状态本来就不同：gxllll 从基准初始状态空等 10 步开始，HDF5 第 0 帧已经过了遥操作的前几步（`critic/outputs/eval/start_state_diff.json`）。
- (c) Minhao 续写的成败来自同一个渲染器、同一个分叉点，没有来源差别：
  - critic 最终进度 {V('critic', 'seen', 'minhao_auc_final_progress'):.3f} / {V('critic', 'unseen', 'minhao_auc_final_progress'):.3f}；
  - 成功概率头 {V('critic', 'seen', 'minhao_auc_success_head'):.3f} / {V('critic', 'unseen', 'minhao_auc_success_head'):.3f}；
  - 最终状态里确实有成败信息。

## 8. 训练曲线和分叉排序

![训练和分叉](figures/fig7_train_fork.png)

- (a) 训练损失一直在降。val 上的子目标项在第 {best_sub['step']} 步最低（{best_sub['val_sub']:.3f}），训完回到 {last['val_sub']:.3f}。
- (b) 动作对比项的训练配对准确率到 {last['train_act_pair_acc']:.2f}，val 停在 {last['val_act_pair_acc']:.2f}：它在 {fp['train']['mixed_outcome']} 个有成有败的训练分叉点上背下了答案。
- (c) 训练分叉点上，各种续写的成功率差别很大：原动作 {fp['train_success_rate_by_type']['anchor']:.2f}，换成别的示范的动作只有 {fp['train_success_rate_by_type']['cross_demo']:.2f}。只按这个类型先验打分，分叉排序就有 {fp['test_seen']['rung_prior_fork_rank']['value']:.3f}；critic 连这个都没学到。

## 9. 结论和数字来源

- 见过的任务：切子目标、判成败达标，分叉排序没达标。
- 没见过的任务：都没达标，和原始 SigLIP 特征差不多。按计划 G1 的退路，B 线先用仿真真值，critic 继续改。
- 数据：HDF5 示范 {man['hdf5']['episode']['episodes']:,} 条，gxllll 失败 {man['gxllll']['episode']['episodes']:,} 条，Minhao 续写 {man['minhao']['continuation']['episodes']:,} 条。

| 内容 | 文件 |
|---|---|
| 全部指标 | `critic/outputs/eval/metrics.json` |
| 进度曲线、判出的边界 | `critic/outputs/eval/curves/<方法>.json`；episode 表 `critic/outputs/features/bank/episodes.json` |
| 分数曲线 | 用 `critic/lib/crit`（Scorer、Evaluator）和 `critic/outputs/models/critic/model.pt` 在 CPU 上重算 |
| 缩略图 | `shared/datasets/libero_original_hdf5/<suite>/<task>_demo.hdf5` 的 `agentview_rgb`（转 180° 显示） |
| 伪留出选择、分叉先验、来源检查、图像统一 | `critic/outputs/eval/{{pu_selection,fork_rung_prior,source_probe,start_state_diff,image_check}}.json` |
| 训练曲线 | `critic/outputs/models/<名字>/train_log.jsonl` |
| 原报告 | `critic/outputs/report/REPORT.md`（d5f44 会话写的，更细） |
"""


def inline_md(md: str) -> str:
    refs = {}

    def ref(mm):
        key = mm.group(2).rsplit("/", 1)[-1].rsplit(".", 1)[0]
        refs[key] = mm.group(2)
        return f"![{mm.group(1)}][{key}]"

    body = re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.png)\)", ref, md)
    defs = [f"[{k}]: data:image/png;base64,{base64.b64encode((HERE / v).read_bytes()).decode()}" for k, v in refs.items()]
    return body.rstrip() + "\n\n" + "\n\n".join(defs) + "\n"


def main():
    d = D.load()
    ex, pr = examples(d)
    prof = profiles(d, ex)
    FIG.mkdir(exist_ok=True)
    fig_design(d, FIG / "fig1_design.png")
    figs.fig_scores(d, prof, FIG / "fig2_scores.png")
    figs.fig_progress(d, [(lab, e) for lab, e in pr], FIG / "fig3_progress.png")
    figs.fig_metrics(d, FIG / "fig4_metrics.png")
    figs.fig_unseen(d, FIG / "fig5_unseen.png")
    figs.fig_confound(d, FIG / "fig6_confound.png")
    figs.fig_train_fork(d, FIG / "fig7_train_fork.png")
    keep = {"score_examples": [{"label": x["label"], "episode_id": x["id"], "reference_id": x["ref"], "det": x["det"],
                                "det_recorded": x["rec_det"], "det_matches_eval": x["det_matches_eval"]} for x in prof],
            "progress_examples": [{"label": lab, "episode_id": e["id"]} for lab, e in pr]}
    (HERE / "numbers.json").write_text(json.dumps(keep, indent=1, ensure_ascii=False))
    md = report_md(d, prof)
    (HERE / "REPORT.md").write_text(md)
    (HERE / "REPORT_inline.md").write_text(inline_md(md))
    print("REPORT.md, REPORT_inline.md, 7 figures; det matches:", [x["det_matches_eval"] for x in prof])


if __name__ == "__main__":
    main()
