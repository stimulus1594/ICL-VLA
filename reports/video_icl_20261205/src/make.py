"""Visual report of video_icl (ContextFlow-pi0.5 with video-only demonstrations; human videos from LIBERO-Ego).

  cd /high_perf_store3/users/fuhu/zero-wam/reports/video_icl_20261205
  mkdir -p tmp && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp \
      /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make.py && rm -rf tmp

Inputs: see data.py (read only). Writes numbers.json, figures/*.png, REPORT.md and REPORT_inline.md.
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

HERE = pathlib.Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
font_manager.fontManager.addfont(CJK_FONT)
plt.rcParams.update({
    "font.family": ["DejaVu Sans", font_manager.FontProperties(fname=CJK_FONT).get_name()],
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
})


def pairs_spec():
    a, b = ["vid_a/s42", "vid_a/s43"], ["vid_b/s42", "vid_b/s43"]
    spec = []
    for lab, ms in (("vid_a", a), ("vid_b", b), ("vid_a_ds", ["vid_a_ds/s42"]), ("vid_b_ds", ["vid_b_ds/s42"])):
        spec += [(f"{lab} h4 vs h5", [(m, "h4", "h5") for m in ms]), (f"{lab} h4 vs h6", [(m, "h4", "h6") for m in ms]),
                 (f"{lab} h1 vs h2", [(m, "h1", "h2") for m in ms])]
    for lab in ("vid_a_robot", "vid_b_robot"):
        spec += [(f"{lab} r4 vs r5", [(f"{lab}/s42", "r4", "r5")]), (f"{lab} r4 vs r6", [(f"{lab}/s42", "r4", "r6")])]
    return spec


def report_md(res, pr, pt, base, fr) -> str:
    R = lambda ms, c, k="total": res[ms]["held"][c][k]  # noqa: E731
    T = lambda ms, c: res[ms]["train"][c]["total"]  # noqa: E731

    def pp(lab):
        q = pt[lab]
        return f"{q['a']} 对 {q['b']}（/{q['n']}），只有前者成功 {q['only_a']} 对、只有后者成功 {q['only_b']} 对，p = {q['p']:.2g}"

    def probe_mean(ms):
        return sum(pr[ms][k]["without"]["other_task"] for k in D.HELD) / 4

    hum = [f"{m}/{s}" for m, s in D.HUMAN]
    o1_max = max(res[ms]["held"][c]["O1"] for ms in hum for c in D.HCOND)
    s2_max = max(res[f"{m}/{s}"]["held"][c]["S2"] for m, s in D.HUMAN + D.ROBOT for c in res[f"{m}/{s}"]["held"])
    tr_min = min(res[f"{m}/{s}"]["train"]["r1" if "robot" in m else "h1"]["total"] for m, s in D.HUMAN + D.ROBOT)
    va = [pr[ms][k]["without"]["other_task"] for ms in ("vid_a/s42", "vid_a/s43") for k in ("S1", "S2")]
    vo = [pr[ms][k]["without"]["other_task"] for ms in ("vid_a/s42", "vid_a/s43") for k in ("O1", "O2")]
    vr = [pr["vid_a_robot/s42"][k]["without"]["other_task"] for k in ("O1", "O2")]
    sp_lo, sp_hi, ob_lo, ob_hi, rob_lo, rob_hi = min(va), max(va), min(vo), max(vo), min(vr), max(vr)
    rows = []
    for m, s in D.HUMAN:
        ms = f"{m}/{s}"
        rows.append(f"| {m} {s} | {R(ms, 'h1')} | {R(ms, 'h2')} | {R(ms, 'h3')} | **{R(ms, 'h4')}** | {R(ms, 'h5')} | {R(ms, 'h6')} | "
                    f"{R(ms, 'h7_d1')} / {R(ms, 'h7_d2')} |")
    for m, s in D.ROBOT:
        ms = f"{m}/{s}"
        rows.append(f"| {m} {s} | {R(ms, 'r1')} | {R(ms, 'r2')} | {R(ms, 'r3')} | **{R(ms, 'r4')}** | {R(ms, 'r5')} | {R(ms, 'r6')} | — |")
    trows = []
    for m, s in D.HUMAN + D.ROBOT:
        ms = f"{m}/{s}"
        c = ("r1", "r4", "r6") if "robot" in m else ("h1", "h4", "h6")
        trows.append(f"| {m} {s} | {T(ms, c[0])} | {T(ms, c[1])} | {T(ms, c[2])} | {probe_mean(ms):.4f} |")
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    return f"""# video_icl：只用视频做示范的 ContextFlow-π0.5，可视化（{now} UTC）

本文件由 `src/make.py` 生成，数字都从第 9 节列出的结果文件里读，配对检验按逐次结果重新算。图在 `figures/` 里；只能拿到一个文件时看 `REPORT_inline.md`。

**一句话**：示范里只给人手视频时，两种上下文专家都没能在 4 个留出任务上从视频认出要做哪个任务。不给指令时，给本任务的视频（h4）不比给配对任务的视频（h5）或什么都不给（h6）好。换成机器人俯视视频后，随机初始化的上下文专家可以从视频认出任务：本任务的视频 {R('vid_a_robot/s42', 'r4')}/200，配对任务的视频 {R('vid_a_robot/s42', 'r5')}/200。所以人手视频的问题出在人手、头戴视角和画面风格跟机器人差得太远。

## 1. 问的是什么、怎么做的

![模型和评测条件](figures/fig2_design.png)

- 起因：CF* 不读示范的图像，只读示范的状态和动作序列（换掉示范图像，预测只变 0.0006 以内）。
- 本实验的假设：示范里只给视频，再在一半训练样本里去掉指令，模型就只能从视频里读出要做哪个任务。
- 4 个留出任务只差"做哪个"：S1、S2 是拿哪只黑碗，O1、O2 是把哪个物体放进篮子。抓和放的动作在训练任务里都有。

## 2. 示范长什么样

![示范](figures/fig1_demos.png)

评测时给模型看的示范，每条取 16 帧（图里每隔一帧画一张）。人手视频是 LIBERO-Ego 的 demo_00；机器人视频是 A8 示范的俯视相机（LeRobot episode {', '.join(f"{k} {fr[k]['robot_episode']}" for k in D.HELD)}）。

- 人手视频是 LIBERO-Ego 里另一套渲染器画出来的人手，头戴视角，640×480，缩放到 224。
- 机器人视频和训练数据是同一个相机、同一种渲染。

## 3. 留出任务

![留出任务](figures/fig3_heldout.png)

4 个留出任务合计的成功次数（/200）。h4 和 r4 是主结果：不给指令，只看本任务的视频。

| 模型 | h1 / r1 视频+指令 | h2 / r2 无视频+指令 | h3 / r3 配对视频+指令 | h4 / r4 只给本任务视频 | h5 / r5 只给配对视频 | h6 / r6 什么都不给 | h7 换第 2 / 3 条视频 |
|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

对照：B0（只给指令）{base['B0']}/200；B1（用示范微调 100 步，学习率 2.5e-6）{base['B1']}/200；CF-A'（机器人示范的状态、动作和图像）{base["CF-A'"]}/200。

配对检验（双侧精确 McNemar，按种子、任务、初始状态配对）：
- vid_a h4 对 h5：{pp('vid_a h4 vs h5')}；h4 对 h6：{pp('vid_a h4 vs h6')}。
- vid_b h4 对 h5：{pp('vid_b h4 vs h5')}；h4 对 h6：{pp('vid_b h4 vs h6')}。
- vid_a_robot r4 对 r5：{pp('vid_a_robot r4 vs r5')}；r4 对 r6：{pp('vid_a_robot r4 vs r6')}。
- vid_b_robot r4 对 r5：{pp('vid_b_robot r4 vs r5')}。
- 机器 D 的独立示范 SigLIP：vid_a_ds h4 对 h5 是 {pp('vid_a_ds h4 vs h5')}；vid_b_ds h4 对 h5 是 {pp('vid_b_ds h4 vs h5')}。

读法：
- **人手视频模型都没有读出任务**。vid_a 的 h4 只有 {R('vid_a/s42', 'h4')}、{R('vid_a/s43', 'h4')}/200。vid_b 的 h4 有 {R('vid_b/s42', 'h4')}、{R('vid_b/s43', 'h4')}/200，但什么都不给（h6）也有 {R('vid_b/s42', 'h6')}、{R('vid_b/s43', 'h6')}/200。
- **有指令时，视频也没有带来提升**：h1 对 h2（去掉视频）vid_a 是 {pp('vid_a h1 vs h2')}，vid_b 是 {pp('vid_b h1 vs h2')}；h3（给错视频）也没有变差。
- **机器人视频能读**，但只限于随机初始化的上下文专家（vid_a_robot）。用 pi05_base 权重的 vid_b_robot，换成机器人视频也不行。
- **独立的示范 SigLIP（_ds）**：vid_a_ds 的 h4 比 h5 多 {R('vid_a_ds/s42', 'h4') - R('vid_a_ds/s42', 'h5')} 次，其中 S1 多 {R('vid_a_ds/s42', 'h4', 'S1') - R('vid_a_ds/s42', 'h5', 'S1')} 次；vid_b_ds 反过来，h5 比 h4 高。没有可靠的提升（机器 D 的结论，`video_icl/outputs/report/REPORT_D_conclusions.md`）。

## 4. 分任务

![分任务](figures/fig4_tasks.png)

- 人手视频的 6 个模型在 O1 上、所有条件下{'都是 0/50' if o1_max == 0 else f'最多 {o1_max}/50'}。成功大多在 S1 和 O2 上。
- vid_a_robot 在 r4 下 S1 {R('vid_a_robot/s42', 'r4', 'S1')}、O1 {R('vid_a_robot/s42', 'r4', 'O1')}、O2 {R('vid_a_robot/s42', 'r4', 'O2')}，换成配对视频（r5）几乎全部失败。
- S2 在所有模型、所有条件下最多 {s2_max}/50。

## 5. 训练任务

![训练任务](figures/fig5_train.png)

| 模型 | 视频+指令 | 只给视频 | 什么都不给 | 离线探针：换成配对任务的视频（不给指令，4 个留出任务平均） |
|---|---|---|---|---|
{chr(10).join(trows)}

- 训练任务门槛都过了（视频+指令最少也有 {tr_min}/200），所以留出任务上的失败不是没训好。
- **vid_a 在训练任务上是靠视频认任务的**：什么都不给时只有 {T('vid_a/s42', 'h6')}、{T('vid_a/s43', 'h6')}/200，只给视频就有 {T('vid_a/s42', 'h4')}、{T('vid_a/s43', 'h4')}/200。它学会了"看视频认出训练过的任务"，但没有推广到没见过的任务。
- **vid_b 不需要视频**：什么都不给也有 {T('vid_b/s42', 'h6')}、{T('vid_b/s43', 'h6')}/200。它靠当前画面和写在文字里的状态就能认出大部分训练任务。

## 6. 离线探针

![离线探针](figures/fig6_probe.png)

不给指令，把视频换成配对任务的、换成本任务的另一条、打乱帧序或去掉，看前 5 个预测动作变多少。
- vid_b 两个种子对视频内容几乎没有反应：换成配对视频只变 {probe_mean('vid_b/s42'):.4f}、{probe_mean('vid_b/s43'):.4f}。
- vid_a 的反应集中在 Spatial：S1、S2 是 {sp_lo:.3f}–{sp_hi:.3f}，O1、O2 只有 {ob_lo:.4f}–{ob_hi:.4f}。vid_a_robot 在 O1、O2 上也有 {rob_lo:.3f}–{rob_hi:.3f}，和它在 O1、O2 上能成功一致。
- 打乱帧序几乎没有影响：所有模型都不看帧的顺序。
- 有反应不等于读对了任务。按 video_icl 任务书的读法，要换成配对视频后误差明显变大才算读出了任务，人手视频的模型都没有做到（`video_icl/outputs/report/REPORT.md` 第 5 节）。

## 7. 画面

![画面](figures/fig7_rollouts.png)

每行是某个条件下第 0 次试验的俯视画面，每步一帧：
- 第 1、2 行：机器人视频模型在 O1 上。给本任务的视频成功；换成 O2 的视频就失败。
- 第 3、4 行：人手视频模型在 O1、O2 上，只给本任务的人手视频。

## 8. 结论

- 只用人手视频做示范，在 LIBERO 的留出任务上读不出要做哪个任务；有指令时也带不来提升。
- 同样的结构和配方换成机器人视频，随机初始化的上下文专家能从视频认出没见过的任务（r4 {R('vid_a_robot/s42', 'r4')} 对 r5 {R('vid_a_robot/s42', 'r5')}）。所以差距主要在人手视频和机器人画面之间：手和机械臂的外观、头戴和俯视的视角、渲染风格。这个实验分不开这三样。
- 用 pi05_base 权重的上下文专家（vid_b 型）连机器人视频也不读：预训练的语言通路让它可以不看视频。
- 后来的 CapPro 复现（人手视频加字幕损失）结果也一样，见 `cappro/outputs/report/REPORT.md`。
- 局限：机器人视频的两个诊断模型和机器 D 的两个模型都只有一个种子；vid_a 在 S1 上换一条人手视频，成功次数能从 4 变到 31–39（s43）。

## 9. 数字来源

| 内容 | 文件 |
|---|---|
| 闭环结果 | `video_icl/outputs/eval/<model>/<seed>/<held,train>/<condition>/<suite>/task_XX.json` |
| 离线探针 | `video_icl/outputs/eval/<model>/<seed>/probe.json`（`results.<task>.without.<variant>.change`） |
| 示范帧 | `video_icl/data/ego_frames/<suite>/task<NN>/demo_00.npz`；`contextflow_pi05/data/libero4/task_<100+task_index>/ep_00/top_image.npy`（按 `round(linspace(0, n−1, 16))` 取 16 帧） |
| 画面 | `video_icl/outputs/eval/<model>/<seed>/held/<condition>/<suite>/videos/task_XX_trial_0_*.mp4` |
| 对照 B0、B1、CF-A' | `video_icl/outputs/baselines/{{b0,b1_paper,cf_a2}}/`（见同目录 `SOURCES.md`） |
| 设计 | `video_icl/GOAL.md`、`GOAL_D.md` |
"""


def inline_md(md: str) -> str:
    refs = {}

    def ref(m):
        key = m.group(2).rsplit("/", 1)[-1].rsplit(".", 1)[0]
        refs[key] = m.group(2)
        return f"![{m.group(1)}][{key}]"

    body = re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.png)\)", ref, md)
    defs = [f"[{k}]: data:image/png;base64,{base64.b64encode((HERE / v).read_bytes()).decode()}" for k, v in refs.items()]
    return body.rstrip() + "\n\n" + "\n\n".join(defs) + "\n"


def main():
    res = D.results()
    pr = D.probes()
    pt = D.paired(res, pairs_spec())
    base = D.baselines()
    fr = D.frames()
    FIG.mkdir(exist_ok=True)
    figs.fig_demos(fr, FIG / "fig1_demos.png")
    figs.fig_design(FIG / "fig2_design.png")
    figs.fig_heldout(res, base, FIG / "fig3_heldout.png")
    figs.fig_tasks(res, FIG / "fig4_tasks.png")
    figs.fig_train(res, FIG / "fig5_train.png")
    figs.fig_probe(pr, FIG / "fig6_probe.png")
    figs.fig_rollouts(res, FIG / "fig7_rollouts.png")
    keep = {ms: {"held": {c: {k: v for k, v in r.items() if k != "_t"} for c, r in d["held"].items()}, "train": d["train"]}
            for ms, d in res.items()}
    (HERE / "numbers.json").write_text(json.dumps({"results": keep, "paired": pt, "probe": pr, "baselines": base}, indent=1))
    md = report_md(res, pr, pt, base, fr)
    (HERE / "REPORT.md").write_text(md)
    (HERE / "REPORT_inline.md").write_text(inline_md(md))
    print("REPORT.md, REPORT_inline.md, 7 figures")


if __name__ == "__main__":
    main()
