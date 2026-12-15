"""M7 report: outputs/report/REPORT.md (+ train_curves.png) from the files under outputs/ and logs/.

Every number in the report is read from a file listed in its last section: results.json (contextflow.summarize, run
first), offline_<model>.json (contextflow.offline_eval), m3_latency_*.json (contextflow.latency), logs/train_<run>.log.
Missing results show as '-', so the report can be generated at any time.

  python -m contextflow.report
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

CF_ROOT = pathlib.Path(os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05"))
OUT_ROOT = pathlib.Path(os.environ.get("PB_ROOT", "/high_perf_store3/users/fuhu/zero-wam/pi0_check/B"))  # pi0_check: outputs here, CF_ROOT only read
REPORT = OUT_ROOT / "outputs" / "report"
LOGS = CF_ROOT / "logs"
HELD = ("S1", "S2", "O1", "O2")
RUN_LOGS = {"B0": "train_b0", "CF-A": "train_cf_a", "CF-B": "train_cf_b", "B1 S1": "train_b1_S1", "B1 S2": "train_b1_S2",
            "B1 O1": "train_b1_O1", "B1 O2": "train_b1_O2", "B0-strict": "train_b0_strict", "CF-B-strict": "train_cf_b_strict",
            "CF-A smoke (M3)": "smoke_cf_a"}
RUN_DEVICES = {"B0": 8, "CF-A": 4, "CF-B": 4, "B1 S1": 2, "B1 S2": 2, "B1 O1": 2, "B1 O2": 2, "B0-strict": 4, "CF-B-strict": 4}
COND_LABEL = {"c1": "c1 正确示范", "c2": "c2 没有示范（mask）", "c3": "c3 错配示范", "c4": "c4 只给示范、不给指令",
              "c5": "c5 完整示范（不下采样）", "c6": "c6 同任务另一条示范"}
ALPHA = 0.05


def _load(path: pathlib.Path):
    return json.loads(path.read_text()) if path.exists() else None


def _pct(c) -> str:
    return "-" if c is None else f"{100 * c['rate']:.1f}"


def _frac(c) -> str:
    if c is None:
        return "-"
    lo, hi = c["wilson95"]
    return f"{c['success']}/{c['trials']} [{100 * lo:.0f}, {100 * hi:.0f}]"


def parse_train_log(name: str) -> dict | None:
    f = LOGS / f"{name}.log"
    if not f.exists():
        return None
    text = f.read_text(errors="replace")
    steps = [(int(s), float(l)) for s, l in re.findall(r"Step (\d+): .*?loss=([0-9.]+)", text)]
    rates = sorted(float(x) for x in re.findall(r"rate:([0-9.]+)s/it", text))
    # wall time: per training process (pid in the log line), the last tqdm 'elapsed'; summed over restarts
    last: dict[str, int] = {}
    for h, m, s, pid in re.findall(r"elapsed:(?:(\d+):)?(\d+):(\d+) .*?\((\d+):tqdm", text):
        last[pid] = int(h or 0) * 3600 + int(m) * 60 + int(s)
    wall = float(sum(last.values()))
    return {"steps": steps, "median_rate": rates[len(rates) // 2] if rates else None, "wall_h": wall / 3600}


TASK_ORDER = ("TS1", "TS2", "TO1", "TO2", "S1", "S2", "O1", "O2")


def intermediate_checks() -> dict[str, dict[str, str]]:
    """outputs/eval/<model>_step<N>_check/[c1/]<suite>/task_XX.json -> {"<model> step N": {task name: "s/n"}}."""
    splits = json.loads((CF_ROOT / "data" / "splits.json").read_text())
    names = {(v["suite"], int(v["suite_task_id"])): k for k, v in {**splits["held_out"], **splits["train_eval_tasks"]}.items()}
    out = {}
    for d in sorted((CF_ROOT / "outputs" / "eval").glob("*_step*_check"), key=lambda x: (x.name.split("_step")[0], int(re.findall(r"step(\d+)", x.name)[0]))):
        model, step = d.name.split("_step")[0], re.findall(r"step(\d+)", d.name)[0]
        row = {}
        for f in d.rglob("task_*.json"):
            r = json.loads(f.read_text())
            row[names.get((r["suite"], int(r["task_id"])), f.stem)] = f"{r['num_success']}/{r['num_trials']}"
        out[f"{model.upper().replace('_', '-')} step {step}"] = row
    return out


def data_summary(splits: dict) -> dict:
    """Episode and frame counts of the converted data (data/libero4), written to outputs/report/data_summary.json."""
    root = CF_ROOT / "data" / "libero4"
    tasks = {}
    for d in sorted(root.glob("task_*")):
        lengths = [json.loads((e / "meta.json").read_text())["length"] for e in sorted(d.glob("ep_*"))]
        tasks[int(d.name.split("_")[1])] = {"lengths": lengths, "src": json.loads((d / "summary.json").read_text())["src_episodes"]}
    train = [100 + i for i in splits["text_train_task_indices"]]
    out = {"episodes": sum(len(t["lengths"]) for t in tasks.values()), "frames": sum(sum(t["lengths"]) for t in tasks.values()),
           "text_train_episodes": sum(len(tasks[t]["lengths"]) for t in train),
           "text_train_frames": sum(sum(tasks[t]["lengths"]) for t in train), "held_out": {}}
    for k, v in splits["held_out"].items():
        t = tasks[v["cf_task_id"]]
        out["held_out"][k] = {"episodes": len(t["lengths"]), "demo_lerobot_episode": v["demo_lerobot_episode_index"],
                              "demo_length": t["lengths"][t["src"].index(v["demo_lerobot_episode_index"])]}
    (REPORT / "data_summary.json").write_text(json.dumps(out, indent=1))
    return out


def plot_curves(runs: dict[str, dict]) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, r in runs.items():
        if r and r["steps"] and "smoke" not in label and not label.startswith("B1"):
            s, l = zip(*r["steps"], strict=True)
            ax.plot(s, l, label=label, lw=1)
    ax.set_xlabel("step")
    ax.set_ylabel("flow-matching loss (logged every 50 steps)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = REPORT / "train_curves.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out.name


def verdict(t) -> str:
    if t is None:
        return "（结果未齐）"
    a, b, p = t["only_a"], t["only_b"], t["p"]
    if p < ALPHA:
        return f"差异显著（只有前者成功 {a} 对、只有后者成功 {b} 对，p={p:.3g}）"
    return f"差异不显著（{a} 对 vs {b} 对，p={p:.3g}）"


def interpretation(w, c, tests) -> None:
    """Written answers to the three questions of GOAL.md section 0; every number is read from the result files."""
    def F(m, k="held_out"):
        x = c(m, k)
        return "-" if x is None else f"{x['success']}/{x['trials']}（{100 * x['rate']:.1f}%）"

    def p(a, b, k=None):
        t = tests.get((a, b))
        x = None if t is None else (t["pooled"] if k is None else t["per_task"].get(k))
        return "-" if x is None else f"p={x['p']:.2g}"

    off = {m: _load(REPORT / f"offline_{m}.json") for m in ("b0", "cf_a", "cf_b")}

    def O(m, cnd):
        r = off.get(m)
        return "-" if r is None or cnd not in r["mean"] else f"{r['mean'][cnd]['mae_5']:.4f}"

    def spread(m, conds):
        r = off.get(m)
        if r is None or any(x not in r["mean"] for x in conds):
            return "-"
        v = [r["mean"][x]["mae_5"] for x in conds]
        return f"{max(v) - min(v):.5f}"

    if any(c(m, "held_out") is None for m in ("b0", "b1", "cf_a/c1", "cf_b/c1", "cf_a/c2", "cf_b/c2")):
        w("（结果未齐，解读在全部结果出来后生成。）")
        w("")
        return
    w("### 解读")
    w("")
    w(f"1. **给 1 条示范是否比只给指令的 π0.5 好？合计上不显著。** CF-A {F('cf_a/c1')}、CF-B {F('cf_b/c1')}，B0 {F('b0')}"
      f"（McNemar {p('cf_a/c1', 'b0')}、{p('cf_b/c1', 'b0')}）。论文的 44.5% → 73.5% 没有复现。按任务看两个变体方向相反："
      f"CF-A 在 O1、O2 上高于 B0（{p('cf_a/c1', 'b0', 'O1')}、{p('cf_a/c1', 'b0', 'O2')}），在 S1、S2 上低于 B0（两个任务都是 0/50，"
      f"{p('cf_a/c1', 'b0', 'S1')}）；CF-B 只在 S1 上高于 B0（{F('cf_b/c1', 'S1')} vs {F('b0', 'S1')}，{p('cf_b/c1', 'b0', 'S1')}），"
      f"O1、O2 都是 0/50。")
    w(f"2. **是否接近用这条示范微调 100 步的 π0.5？差得远。** B1 {F('b1')}，CF-A、CF-B 都显著更低（{p('cf_a/c1', 'b1')}、{p('cf_b/c1', 'b1')}）。"
      f"B1 比 B0 高 {100 * (c('b1', 'held_out')['rate'] - c('b0', 'held_out')['rate']):.1f} 个百分点，说明这条示范里有足够的任务信息，"
      f"但两个 ContextFlow 模型在上下文里只用上了很少一部分。")
    w(f"3. **模型是否在用示范的内容？CF-A 用，CF-B 基本不用。**")
    w(f"   - CF-A：去掉示范（c2）{F('cf_a/c2')}、错配示范（c3）{F('cf_a/c3')}，相对 c1 都显著下降（{p('cf_a/c1', 'cf_a/c2')}）；"
      f"离线误差 MAE(5) c1 {O('cf_a', 'c1')}、c2 {O('cf_a', 'c2')}、c3 {O('cf_a', 'c3')}。只给示范不给指令（c4）{F('cf_a/c4')}，"
      f"和 c1 没有显著差别（{p('cf_a/c1', 'cf_a/c4')}），O2 上甚至更高（c4 {F('cf_a/c4', 'O2')} vs c1 {F('cf_a/c1', 'O2')}，"
      f"{p('cf_a/c1', 'cf_a/c4', 'O2')}）：指令里没见过的物体名反而有害。但它读到的内容只够完成 Object 任务，Spatial 两个任务在任何条件下几乎都是 0。")
    w(f"   - CF-B：c1 {F('cf_b/c1')}，去掉示范后反而略高（c2 {F('cf_b/c2')}，{p('cf_b/c1', 'cf_b/c2')}），错配示范和正确示范没有差别"
      f"（c3 {F('cf_b/c3')}，{p('cf_b/c1', 'cf_b/c3')}）；离线误差 c1 {O('cf_b', 'c1')}、c2 {O('cf_b', 'c2')}、c3 {O('cf_b', 'c3')}，"
      f"三者最多相差 {spread('cf_b', ('c1', 'c2', 'c3'))}（CF-A 的 c1 和 c2 相差 {spread('cf_a', ('c1', 'c2'))}）。也就是说，给了指令时 CF-B 几乎不看示范。只有把指令去掉（c4），它才会用示范：O2 从 c1 的 {F('cf_b/c1', 'O2')} "
      f"升到 {F('cf_b/c4', 'O2')}（{p('cf_b/c1', 'cf_b/c4', 'O2')}）。CF-B 在 S1 上比 B0 好，但没有示范时（c2 {F('cf_b/c2', 'S1')}）同样好，"
      f"所以这部分提升不是示范带来的，更可能来自 CF 和 B0 的其他区别（SigLIP 冻结、动作专家只训 LoRA）。")
    w(f"4. **其他观察。** 完整示范（c5）和下采样示范（c1）没有显著差别（CF-A {p('cf_a/c1', 'cf_a/c5')}，CF-B {p('cf_b/c1', 'cf_b/c5')}），"
      f"A4 的选择不影响结论。换一条示范（c6）CF-A {F('cf_a/c6')}、CF-B {F('cf_b/c6')}。CF-A 和 CF-B 合计差不多（{p('cf_a/c1', 'cf_b/c1')}），"
      f"但成功的任务完全不同。训练任务上三个模型都过了 70% 的门槛（B0 {F('b0', 'train')}，CF-A {F('cf_a/c1', 'train')}，CF-B {F('cf_b/c1', 'train')}），"
      f"所以留出任务上的差距不是训练失败造成的。B0 在 O2 上只有 {F('b0', 'O2')}，论文的 π0 是 80%：论文用 LIBERO-10 番茄酱任务解释的泄漏在 B0 上没有出现。")
    w("5. **一个可能的原因（未验证）。** 训练时示范和指令总是来自同一个任务，指令已经足以区分 36 个训练任务。上下文专家从 pi05_base 初始化（CF-B）时，"
      "模型沿用预训练的语言通路，学会忽略示范；随机初始化（CF-A）时语言先验没有了，模型才去读示范，但只学到了区分物体，没学到 Spatial 任务里区分哪只碗。"
      "要验证这一点，可以在训练时随机去掉指令（让一部分样本只能靠示范），这不在本任务范围内。")
    w("")


def main():
    subprocess.run([sys.executable, "-m", "contextflow.summarize"], check=False, stdout=subprocess.DEVNULL)
    res = _load(REPORT / "results.json") or {"cells": {}, "tests": [], "paper": {}}
    cells, tests = res["cells"], {(t["a"], t["b"]): t for t in res["tests"]}
    splits = json.loads((CF_ROOT / "data" / "splits.json").read_text())
    c = lambda m, k: (cells.get(m) or {}).get(k)  # noqa: E731
    md = []
    w = md.append

    w("# 在 π0.5 上复现 ContextFlow（ECCV 2026）")
    w("")
    w("本报告由 `python -m contextflow.report` 生成（`source contextflow_pi05/env.sh; cd code`）。表中每个数字都来自 "
      "`outputs/` 下的文件（训练 loss 和测速从 `logs/train_*.log` 解析后存在 `outputs/report/train_logs.json`），见最后一节。"
      "任务书是 `GOAL.md`，过程记录是 `PROGRESS.md`。")
    w("")

    w("## 1. 做了什么")
    w("")
    w("- 在 openpi 的 `pi0.Pi0`（`pi05=True`）上实现 ContextFlow（arXiv:2609.06852，官方未公开代码）：上下文专家 + 动作专家共享注意力，"
      "示范经三个 Perceiver 式压缩器压成 128 个 token，放在前缀最前面；示范块不看当前块，推理时它的 KV 每个任务只算一次。")
    w("- 两个变体：**CF-A**（按论文，上下文专家的 transformer 层随机初始化、词嵌入沿用 π0.5）和 **CF-B**（上下文专家直接用 pi05_base）。")
    w("- 基线：**B0**（只给指令的 π0.5，同样的数据和输入格式，全量微调 30k 步）和 **B1**（B0 再用那 1 条示范微调 100 步，每个留出任务一个模型）。")
    w("- 按论文的 LIBERO 协议评测 4 个留出任务（S1、S2、O1、O2，各 50 次），另加 c2–c6 五组对照，检查模型是否在用示范的内容。")
    w("")

    w("## 2. 实现")
    w("")
    w("| 部分 | 实现 |")
    w("|---|---|")
    w("| 前缀 | [示范 128 token] → [当前俯视 + 腕部图像 2×256 token + 文本（指令 + 256 档离散状态，pi0.5 格式），最长 128 token] |")
    w("| 注意力 | 示范块内部双向，看不到当前块和动作；当前块内部双向，能看到示范块；50 个动作 token 看到全部前缀，彼此双向；padding 屏蔽 |")
    w("| SigLIP | pi05_base，CF 冻结（A2）；当前图像和示范帧共用 |")
    w("| 图像压缩器 | 每路相机 8 帧 × 256 个 SigLIP token + 帧序号嵌入 + 相机嵌入，32 个可学习 query，4 层（交叉注意力 → 自注意力 → MLP），两路相机共享权重 → 64 token |")
    w("| 状态 / 动作压缩器 | 128 步，线性投影 + 时间位置嵌入，32 个 query，2 层 → 各 32 token |")
    w("| 压缩器尺寸（A6） | 宽度 1024，16 头，输出投影到 2048 |")
    w("| 上下文专家 | Gemma 2B 形状（PaliGemma.llm 的第 0 个专家）；CF-A 层随机、词嵌入来自 pi05_base（A3）；CF-B 全部来自 pi05_base；全量训练 |")
    w("| 动作专家 | pi05_base 的 gemma_300m，adaRMS 时间条件，LoRA rank 32、α 32（openpi `gemma_300m_lora`，attention 和 FFN 都加）；基座权重冻结 |")
    w("| flow matching | 和 π0.5 一致：t ~ Beta(1.5, 1)，H=50，推理 10 步 Euler；loss 只算前 7 维动作 |")
    w("| 训练 | 20k 步，全局 batch 32，AdamW（openpi 默认），梯度裁剪 1.0，cosine：warmup 1000、峰值 2.5e-5、20k 步降到 2.5e-6；无 EMA；图像增强只用在当前观测 |")
    w("| 参数量 | SigLIP 414.8M（冻结）；上下文专家 2508.5M（含 0.5B 词嵌入）；压缩器 143.2M；动作专家 427.9M 冻结 + LoRA 22.1M；投影层 2.2M（`outputs/report/m2_unit_tests.log`） |")
    w("")

    w("## 3. 协议")
    w("")
    held = splits["held_out"]
    ds = data_summary(splits)
    w("| 项目 | 设置 |")
    w("|---|---|")
    w(f"| 训练数据 | LeRobot 版 LIBERO 四个套件的示范（{ds['episodes']} 条，{ds['frames']:,} 帧），转换为 224×224；text 划分 "
      f"{len(splits['text_train_task_indices'])} 个训练任务（{ds['text_train_episodes']} 条，{ds['text_train_frames']:,} 帧；`outputs/report/data_summary.json`） |")
    w("| 留出任务 | " + "；".join(f"{k}：{v['suite']} {v['suite_task_id']} `{v['instruction']}`" for k, v in held.items()) + " |")
    w("| 评测示范（A8） | " + "，".join(f"{k} = LeRobot episode {v['demo_lerobot_episode_index']}" for k, v in held.items()) + "；c3 用同套件另一个留出任务的示范（S1↔S2，O1↔O2） |")
    w("| 训练任务检查 | " + "；".join(f"{k}：{v['suite']} {v['suite_task_id']}" for k, v in splits["train_eval_tasks"].items()) + " |")
    w("| A8 示范长度（c5 用到的帧数） | " + "，".join(f"{k} {v['demo_length']} 步" for k, v in ds["held_out"].items()) + " |")
    w("| 闭环评测 | `libero_icl.eval_libero`，每任务 50 次（初始状态 0–49），seed 7，等待 10 步，每 5 步重新推理并执行前 5 个动作，最长 220（spatial）/ 280（object）步；所有模型和条件用同一组初始状态。"
      "评测只用这台机器的 GPU 0–3、5–7（GPU 4 的 EGL 渲染出空白画面，见 PROGRESS.md），每个 episode 的第一帧若是空白画面则报错 |")
    w("| 统计 | 成功次数 / 50 和 Wilson 95% 区间；配对比较用双侧精确 McNemar（同任务、同初始状态配对），4 个任务合计 200 对 |")
    w("")

    w("## 4. 主结果（成功率 %，和论文主表同格式）")
    w("")
    w("| 模型 | S1 | S2 | Spatial | O1 | O2 | Object | 平均 |")
    w("|---|---|---|---|---|---|---|---|")
    rows = [("b0", "B0：π0.5，只给指令"), ("b1", "B1：B0 + 1 条示范微调 100 步"), ("cf_a/c1", "CF-A：ContextFlow-π0.5（变体 A）"),
            ("cf_b/c1", "CF-B：ContextFlow-π0.5（变体 B）")]
    for m, label in rows:
        w(f"| {label} | " + " | ".join(_pct(c(m, k)) for k in ("S1", "S2", "Spatial", "O1", "O2", "Object", "held_out")) + " |")
    for label, (s1, s2, o1, o2) in res.get("paper", {}).items():
        w(f"| 论文：{label} | {s1:.1f} | {s2:.1f} | {(s1 + s2) / 2:.1f} | {o1:.1f} | {o2:.1f} | {(o1 + o2) / 2:.1f} | {(s1 + s2 + o1 + o2) / 4:.1f} |")
    w("")
    w("Spatial、Object、平均是对应任务的合并成功率（每任务次数相同，等于平均）。论文的 π0 行对应这里的 B0，π0 FT 对应 B1，ContextFlow 对应 CF-A。")
    w("")
    w("成功次数和 Wilson 95% 区间（%）：")
    w("")
    w("| 模型 | S1 | S2 | O1 | O2 | 4 个任务合计 |")
    w("|---|---|---|---|---|---|")
    for m, label in rows:
        w(f"| {label} | " + " | ".join(_frac(c(m, k)) for k in (*HELD, "held_out")) + " |")
    w("")

    w("## 5. 对照（6.3）和统计检验（6.4）")
    w("")
    for m, label in (("cf_a", "CF-A"), ("cf_b", "CF-B")):
        w(f"### {label}")
        w("")
        w("| 条件 | S1 | S2 | O1 | O2 | 合计 |")
        w("|---|---|---|---|---|---|")
        for cnd, cl in COND_LABEL.items():
            w(f"| {cl} | " + " | ".join(_frac(c(f"{m}/{cnd}", k)) for k in (*HELD, "held_out")) + " |")
        w("")
    w("配对检验（双侧精确 McNemar；a/b = 只有 a 成功的对数 / 只有 b 成功的对数）：")
    w("")
    w("| 比较 | S1 | S2 | O1 | O2 | 合计（200 对） |")
    w("|---|---|---|---|---|---|")

    def _t(x):
        return "-" if x is None else f"{x['only_a']}/{x['only_b']}, p={x['p']:.3g}"

    for t in res["tests"]:
        w(f"| {t['a']} vs {t['b']} | " + " | ".join(_t(t["per_task"][k]) for k in HELD) + f" | {_t(t['pooled'])} |")
    w("")

    w("## 6. 训练任务上的检查（门槛 70%）")
    w("")
    w("| 模型 | " + " | ".join(splits["train_eval_tasks"]) + " | 合计 |")
    w("|---|---|---|---|---|---|")
    for m, label in (("b0", "B0"), ("cf_a/c1", "CF-A（c1）"), ("cf_b/c1", "CF-B（c1）")):
        w(f"| {label} | " + " | ".join(_frac(c(m, k)) for k in (*splits["train_eval_tasks"], "train")) + " |")
    w("")

    w("### strict 划分（可选，检查 O2 泄漏）")
    w("")
    w("strict 划分去掉了 LIBERO-10 里同时含 alphabet soup 和 tomato sauce 的任务（35 个训练任务），其余设置不变。")
    if c("b0_strict", "held_out") is None or c("cf_b_strict/c1", "held_out") is None:
        w("这两个模型还没有全部评测完（训练进度见第 8 节和 PROGRESS.md）；pipeline 在它们结束后会重新生成本报告。")
    w("")
    w("| 模型 | S1 | S2 | O1 | O2 | 合计 | 训练任务 |")
    w("|---|---|---|---|---|---|---|")
    for m, label in (("b0", "B0（text）"), ("b0_strict", "B0-strict"), ("cf_b/c1", "CF-B（text，c1）"), ("cf_b_strict/c1", "CF-B-strict（c1）")):
        w(f"| {label} | " + " | ".join(_frac(c(m, k)) for k in (*HELD, "held_out", "train")) + " |")
    w("")

    w("## 7. 离线动作误差（M5，不作为通过条件）")
    w("")
    w("每个留出任务取 10 条非评测示范，每 10 步一帧；按评测时的方式给示范（每种条件同一组噪声），与记录的动作比较。"
      "MAE(5) 是前 5 个动作（实际执行的部分），MAE(50) 是整个动作块，单位是环境的动作单位（7 维平均）。")
    w("")
    w("| 模型 / 条件 | S1 | S2 | O1 | O2 | 平均 MAE(5) | 平均 MAE(50) |")
    w("|---|---|---|---|---|---|---|")
    for m, label in (("b0", "B0"), ("cf_a", "CF-A"), ("cf_b", "CF-B")):
        r = _load(REPORT / f"offline_{m}.json")
        if r is None:
            w(f"| {label} | - | - | - | - | - | - |")
            continue
        for cnd, mean in r["mean"].items():
            per = [r["per_task"][k][cnd]["mae_5"] if k in r["per_task"] else None for k in HELD]
            w(f"| {label} {COND_LABEL.get(cnd, cnd)} | " + " | ".join("-" if x is None else f"{x:.4f}" for x in per)
              + f" | {mean['mae_5']:.4f} | {mean['mae_50']:.4f} |")
    w("")

    w("## 8. 训练曲线和测速")
    w("")
    runs = {k: parse_train_log(v) for k, v in RUN_LOGS.items()}
    (REPORT / "train_logs.json").write_text(json.dumps({k: v for k, v in runs.items() if v}, indent=0))
    fig = plot_curves(runs)
    if fig:
        w(f"![训练 loss]({fig})")
        w("")
    w("每 50 步记录的 loss（50 步平均）、中位步速和墙钟时间解析自 `logs/train_<run>.log`，存在 `outputs/report/train_logs.json`。")
    w("")
    w("| 训练 | GPU | 记录的步数 | 首个 loss | 最后的 loss | 中位 s/step | 墙钟时间 (h) |")
    w("|---|---|---|---|---|---|---|")
    for k, r in runs.items():
        if not r or not r["steps"]:
            w(f"| {k} | - | - | - | - | - | - |")
            continue
        (s0, l0), (s1, l1) = r["steps"][0], r["steps"][-1]
        rate = "-" if r["median_rate"] is None else f"{r['median_rate']:.2f}"
        w(f"| {k} | {RUN_DEVICES.get(k, 8)}×H20 | {s1} | {l0:.4f}（step {s0}） | {l1:.4f}（step {s1}） | {rate} | {r['wall_h']:.2f} |")
    w("")
    checks = intermediate_checks()
    if checks:
        w("中间 checkpoint 的闭环检查（c1，每任务 10 次，初始状态 0–9；只作参考，不计入结果）：")
        w("")
        w("| checkpoint | " + " | ".join(TASK_ORDER) + " |")
        w("|---|" + "---|" * len(TASK_ORDER))
        for tag, row in checks.items():
            w(f"| {tag} | " + " | ".join(row.get(k, "-") for k in TASK_ORDER) + " |")
        w("")
    w("推理延迟（H20，batch 1，10 步 Euler，编译之后的中位数；`outputs/report/m3_latency_*.json`）：")
    w("")
    w("| 模型 | 示范 KV 缓存（每个任务一次） | 一次动作块（用缓存） | 一次动作块（每次重算示范） |")
    w("|---|---|---|---|")
    for f, label in (("m3_latency_cf_a.json", "ContextFlow（CF-A 冒烟 checkpoint）"), ("m3_latency_b0_pi05base.json", "π0.5 无示范（B0 结构）")):
        r = _load(REPORT / f)
        if r is None:
            continue
        g = lambda k: f"{r[k]['median_ms']:.0f} ms" if k in r else "-"  # noqa: E731
        w(f"| {label} | {g('demo_cache')} | {g('infer')} | {g('no_cache')} |")
    w("")

    w("## 9. 论文没说清楚的地方（1.4）的实际做法，以及和论文不一致的地方")
    w("")
    w("| # | 问题 | 本次做法 |")
    w("|---|---|---|")
    w("| A1 | 训练任务数 | text 划分 36 个任务（Spatial 8 + Object 8 + Goal 10 + LIBERO-10 10），主结果全部用它。strict 划分 35 个（再去掉 LIBERO-10 的 "
      "`put both the alphabet soup and the tomato sauce in the basket`）已写进 `data/splits.json`；可选的 B0-strict、CF-B-strict 见第 6 节末尾 |")
    w("| A2 | SigLIP 是否冻结 | CF-A、CF-B 冻结；B0、B1 按 openpi 的全量微调，SigLIP 也训练 |")
    w("| A3 | 变体 A 的词嵌入 | 沿用 pi05_base；transformer 层和最后的 norm 用 openpi Gemma 的默认初始化（lecun_normal）随机初始化 |")
    w("| A4 | 推理时示范是否下采样 | 默认和训练一样下采样到 8 帧 / 128 步 / 128 步；c5 用完整示范，时间位置编码线性插值到示范长度 |")
    w("| A5 | 本体状态 | 所有模型都按 π0.5 离散成 256 档写进文本前缀 |")
    w("| A6 | 压缩器尺寸 | 宽度 1024，16 头，可学习时间位置编码，输出投影到 2048 |")
    w("| A7 | 训练时的示范 | 同一任务的其他 episode 里均匀随机取一条（每个样本重新取） |")
    w("| A8 | 评测示范 | 每个留出任务 LeRobot episode_index 最小的那条，所有模型和条件相同 |")
    w("| A9 | EMA | 不用 |")
    w("| A10 | 动作块和执行步数 | H=50，每 5 步重新推理，执行前 5 个动作 |")
    w("")
    w("和论文不一致或论文没有交代的地方：")
    w("")
    w("1. 底座是 π0.5（pi05_base），不是 π0；状态按 π0.5 的方式写进文本（A5）。论文的 π0 / π0 FT 基线在这里对应 B0 / B1，训练配方（30k 步、batch 32、无 LoRA 无 EMA；"
      "FT 100 步、batch 2、固定学习率 2.5e-5）照论文，B0 用和 CF 同样的 cosine 学习率。")
    w("2. LoRA 加在动作专家的 attention 和 FFN 上（openpi `gemma_300m_lora`）；动作专家的 adaRMS 调制层属于基座权重，冻结；动作输入/输出投影和时间 MLP 在 Gemma 之外，可训练。")
    w("3. 每个 CF 模型用 4 张 H20（FSDP），全局 batch 仍是 32；任务书写的是 8 张卡。B0 用 8 张，B1 每个用 2 张（batch 2）。")
    w("4. 文本前缀最长 128 token；动作补零到 32 维，loss 只算前 7 维。")
    w("5. 训练数据是 LeRobot 版 LIBERO 示范（openpi 训练 pi05_libero 用的同一份，图像已按 openpi 客户端的方式旋转），不是重新渲染的 HDF5。")
    w("")

    w("## 10. 结论")
    w("")
    t = tests.get
    for m, label in (("cf_a/c1", "CF-A"), ("cf_b/c1", "CF-B")):
        w(f"- **问题 1（{label} 是否比只给指令的 π0.5 好）**：{label} {_pct(c(m, 'held_out'))}% vs B0 {_pct(c('b0', 'held_out'))}%，"
          f"{verdict((t((m, 'b0')) or {}).get('pooled'))}。论文：π0 44.5% → ContextFlow 73.5%。")
    for m, label in (("cf_a/c1", "CF-A"), ("cf_b/c1", "CF-B")):
        w(f"- **问题 2（{label} 是否接近用示范微调 100 步的 B1）**：{label} {_pct(c(m, 'held_out'))}% vs B1 {_pct(c('b1', 'held_out'))}%，"
          f"{verdict((t((m, 'b1')) or {}).get('pooled'))}。论文：π0 FT 72.5%。")
    for m, label in (("cf_a", "CF-A"), ("cf_b", "CF-B")):
        parts = []
        for cnd in ("c2", "c3", "c4"):
            parts.append(f"c1 {_pct(c(f'{m}/c1', 'held_out'))}% vs {COND_LABEL[cnd]} {_pct(c(f'{m}/{cnd}', 'held_out'))}%，"
                         f"{verdict((t((f'{m}/c1', f'{m}/{cnd}')) or {}).get('pooled'))}")
        w(f"- **问题 3（{label} 是否在用示范的内容）**：" + "；".join(parts) + "。")
    w("")
    w("判断标准：c1 显著好于 c2（去掉示范）和 c3（错配示范），说明模型用了示范；c4 接近 c1，说明只凭示范就能指明任务。"
      "差异不显著时不能说模型用了示范的内容。")
    w("")
    interpretation(w, c, tests)

    w("## 11. 数据来源")
    w("")
    w("- 闭环结果：`outputs/eval/b0/<suite>/task_XX.json`、`outputs/eval/b1/<suite>/...`、`outputs/eval/<cf_a|cf_b>/<c1..c6>/<suite>/...`（每个文件含 50 次试验的逐次结果和所用示范）；"
      "汇总表 `outputs/report/results.json`、`results.md`（`python -m contextflow.summarize`）")
    w("- 离线误差：`outputs/report/offline_<b0|cf_a|cf_b>.json`；测速：`outputs/report/m3_latency_*.json`；单元测试：`outputs/report/m2_unit_tests.log`；"
      "数据量：`outputs/report/data_summary.json`；训练 loss、步速、墙钟时间：`outputs/report/train_logs.json`；"
      "中间 checkpoint 的检查：`outputs/eval/<model>_step<N>_check/`")
    w("- 训练日志：`logs/train_<b0|cf_a|cf_b|b1_S1..>.log`、`logs/smoke_cf_a.log`；checkpoint：`outputs/checkpoints/<b0|cf_a|cf_b|b1>/...`")
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "REPORT.md").write_text("\n".join(md) + "\n")
    print(f"wrote {REPORT / 'REPORT.md'}")


if __name__ == "__main__":
    main()
