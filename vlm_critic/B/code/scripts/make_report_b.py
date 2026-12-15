"""B's report (vlm_critic/GOAL.md 7): environment and versions, the training curves of the 5 models, the chosen
checkpoints and the metric tables. Every number is read from a file under vlm_critic/B (outputs/metrics/*.json,
outputs/checkpoints/*/log_history.jsonl and run*.json, outputs/sweeps/*/summary.json, predictions meta files, logs/m0).

  python scripts/make_report_b.py            # -> outputs/report/REPORT_B.md, outputs/report/figures/*.png
"""

from __future__ import annotations

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VB = "/high_perf_store3/users/fuhu/zero-wam/vlm_critic/B"
OUT = f"{VB}/outputs/report"
FIG = f"{OUT}/figures"
MODELS = ("sft_demo", "sft_x", "sft_s", "rl_base", "rl_sft")
EXTRA = ("sft_demo_full",)
SETS = ("demo_gx", "rollout", "branch")
ROLES = ("val", "test_seen", "test_unseen")
METRICS = ("auc_end", "auc_first", "f1@10", "f1@5", "rho", "fork_rank", "false_alarm", "early")


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def jlines(p):
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def fmt(v, ci=None, nd=3):
    if v is None or (isinstance(v, float) and v != v):
        return "无"
    s = f"{v:.{nd}f}"
    if ci and all(c is not None for c in ci):
        s += f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"
    return s


def metric_cell(r: dict | None, m: str) -> str:
    if not r or m not in r:
        return "无"
    x = r[m]
    return fmt(x.get("value"), x.get("ci95"))


def table(rows: list[list[str]], head: list[str]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def sft_curve(name: str, ax) -> str | None:
    rows = [r for r in jlines(f"{VB}/outputs/checkpoints/{name}/log_history.jsonl") if "loss" in r]
    if not rows:
        return None
    ax.plot([r["step"] for r in rows], [r["loss"] for r in rows], lw=1)
    ax.set_title(f"{name}: train loss (answer tokens)")
    ax.set_xlabel("step")
    ax.set_yscale("log")
    return f"outputs/checkpoints/{name}/log_history.jsonl"


GRPO_KEYS = [("reward", "reward (accuracy + 0.1 format)"), ("rewards/accuracy_reward/mean", "accuracy reward"),
             ("rewards/format_reward/mean", "format reward"), ("completions/mean_length", "answer length (tokens)"),
             ("kl", "KL to start"), ("frac_reward_zero_std", "groups with equal rewards"), ("loss", "loss")]


def grpo_curves(name: str) -> str | None:
    rows = [r for r in jlines(f"{VB}/outputs/checkpoints/{name}/log_history.jsonl") if "reward" in r]
    if not rows:
        return None
    sw = jload(f"{VB}/outputs/sweeps/{name}/summary.json")
    n = len(GRPO_KEYS) + (1 if sw else 0)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4 * ((n + 1) // 2), 6))
    axes = axes.ravel()
    for ax, (k, t) in zip(axes, GRPO_KEYS):
        xs = [r["step"] for r in rows if k in r]
        ys = [r[k] for r in rows if k in r]
        ax.plot(xs, ys, lw=0.8)
        if k == "kl":  # spikes of 10-200 next to a median of 0.3-0.6
            ax.set_yscale("log")
        ax.set_title(t + (" (log)" if k == "kl" else ""), fontsize=9)
        ax.set_xlabel("step", fontsize=8)
    if sw:
        ax = axes[len(GRPO_KEYS)]
        st = sorted(sw["steps"], key=int)
        ax.plot([int(s) for s in st], [sw["steps"][s]["auc_end"] for s in st], "o-")
        ax.axvline(sw.get("chosen_step", 0), color="r", ls="--", lw=0.8)
        ax.set_title("rollout val AUC_end (last frame)", fontsize=9)
        ax.set_xlabel("step", fontsize=8)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(name)
    fig.tight_layout()
    p = f"{FIG}/curves_{name}.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    md = ["# vlm_critic B：训练报告（7qgg5）", "",
          "脚本 `code/scripts/make_report_b.py` 生成；每个数都来自 `vlm_critic/B` 下注明的文件。", ""]
    # environment
    md += ["## 环境和版本", ""]
    gpu = open(f"{VB}/logs/m0/gpus.txt").read().splitlines() if os.path.exists(f"{VB}/logs/m0/gpus.txt") else []
    md += [f"- 主机 `{gpu[1] if len(gpu) > 1 else '?'}`；GPU（`logs/m0/gpus.txt`）：" +
           "; ".join(x for x in gpu[3:4]) + f"，共 {sum(1 for x in gpu if 'NVIDIA H20' in x)} 张。"]
    freeze = {}
    if os.path.exists(f"{VB}/logs/m0/pip_freeze_train.txt"):
        for line in open(f"{VB}/logs/m0/pip_freeze_train.txt"):
            if "==" in line:
                k, v = line.strip().split("==", 1)
                freeze[k] = v
    keys = ("torch", "triton", "vllm", "transformers", "trl", "peft", "accelerate", "datasets", "flashinfer-python",
            "numpy", "pillow", "scipy")
    md += ["- 训练环境 `envs/train`（`logs/m0/pip_freeze_train.txt`）：" +
           "，".join(f"{k} {freeze.get(k, '?')}" for k in keys) + "；torch 是 CUDA 12.8 版（驱动 535）。"]
    dl = jload(f"{VB}/models/Qwen3-VL-8B-Instruct/DOWNLOAD.json")
    if dl:
        md += [f"- 底座 `{dl['repo']}` @ `{dl['revision']}`，从 {dl['mirror']} 下载，sha256 和镜像一致的文件 "
               f"{sum(1 for f in dl['files'].values() if f.get('sha256') and f['sha256'] == f.get('sha256_local'))} 个 LFS 文件，"
               f"不一致 {len(dl['bad'])} 个（`models/Qwen3-VL-8B-Instruct/DOWNLOAD.json`，`SHA256SUMS`）。"]
    md += [""]
    # training
    md += ["## 训练", ""]
    rows = []
    for name in MODELS + EXTRA:
        rj = jload(f"{VB}/outputs/checkpoints/{name}/run.json")
        if not rj:
            continue
        a = rj.get("args", {})
        kind = "GRPO" if "prompts_per_step" in rj else ("SFT 全量" if a.get("full") else "SFT LoRA")
        sw = jload(f"{VB}/outputs/sweeps/{name}/summary.json")
        chosen = f"第 {sw['chosen_step']} 步" if sw and "chosen_step" in sw else "最后"
        rows.append([name, kind, os.path.relpath(rj["data"], VB), str(rj.get("queries", rj.get("prompts"))),
                     str(rj["steps"]), f"{rj['seconds'] / 3600:.2f}", f"{rj['seconds_per_step']:.1f}",
                     f"{rj['train_loss']:.4f}", f"{max(rj.get('peak_mem_gib_per_gpu', rj.get('peak_mem_gib_per_gpu_torch', [0]))):.1f}",
                     chosen, os.path.relpath(rj.get("base", ""), VB) if rj.get("base", "").startswith(VB) else rj.get("base", "")])
    md += [table(rows, ["模型", "做法", "数据", "查询数", "步数", "小时", "秒/步", "平均 loss", "峰值显存 GiB",
                        "选的检查点", "起点"]), "",
           "来源：`outputs/checkpoints/<模型>/run.json`，GRPO 的检查点选择见 `outputs/sweeps/<模型>/summary.json`。", ""]
    # SFT curves
    sft_names = [n for n in MODELS[:3] + EXTRA if os.path.exists(f"{VB}/outputs/checkpoints/{n}/log_history.jsonl")]
    if sft_names:
        fig, axes = plt.subplots(1, len(sft_names), figsize=(4 * len(sft_names), 3), squeeze=False)
        for ax, n in zip(axes[0], sft_names):
            sft_curve(n, ax)
        fig.tight_layout()
        fig.savefig(f"{FIG}/curves_sft.png", dpi=110)
        plt.close(fig)
        md += ["![SFT loss](figures/curves_sft.png)", "",
               "SFT 训练 loss（只算回答的 2 个 token），来源 `outputs/checkpoints/<模型>/log_history.jsonl`。", ""]
    for n in MODELS[3:]:
        p = grpo_curves(n)
        if p:
            md += [f"![{n}](figures/{os.path.basename(p)})", "",
                   f"{n}：GRPO 每步的奖励、回答长度、KL 等（`outputs/checkpoints/{n}/log_history.jsonl`），"
                   f"右下是每 50 步检查点在 rollout val 最后一帧 `done` 上的 AUC_end（`outputs/sweeps/{n}/summary.json`），"
                   "红线是选中的检查点。", ""]
            sw = jload(f"{VB}/outputs/sweeps/{n}/summary.json")
            if sw:
                st = sorted(sw["steps"], key=int)
                md += [table([[s, fmt(sw["steps"][s]["auc_end"]), fmt(sw["steps"][s]["balanced_acc@0.5"]),
                               f"{sw['steps'][s]['mean_tokens']:.0f}",
                               ", ".join(f"{k} {v}" for k, v in sorted(sw["steps"][s]["status"].items()))] for s in st],
                             ["步", "val AUC_end", "val 平衡准确率 @0.5", "回答平均 token", "读出状态"]), ""]
    # metrics
    md += ["## 指标", "",
           "`vc.score`（`vc_code`，版本见各 metrics 文件的 `vc_version`）算出，`outputs/metrics/<模型>.json`。区间是 bootstrap "
           "1000 次的 95% 区间（val 不算区间）。`sft_*` 用只答模式，`rl_*` 用推理模式。", ""]
    for s in SETS:
        for role in ROLES:
            rows = []
            for n in MODELS + EXTRA:
                mj = jload(f"{VB}/outputs/metrics/{n}.json")
                r = (mj or {}).get("sets", {}).get(s, {}).get("roles", {}).get(role)
                if r is None:
                    continue
                cells = [n] + [metric_cell(r, m) for m in METRICS]
                wo = r.get("wrong_object")
                cells.append(fmt(wo["fpr_wrong"]) + " / " + fmt(wo["fpr_other"]) if wo else "无")
                rows.append(cells)
            if rows:
                md += [f"### {s} · {role}", "",
                       table(rows, ["模型", "AUC_end", "AUC_first", "F1@10", "F1@5", "ρ", "分叉排序", "误报",
                                    "提前", "FPR_wrong / 其余"]), ""]
    # per held-out task (test_unseen)
    rows = []
    for n in MODELS:
        mj = jload(f"{VB}/outputs/metrics/{n}.json")
        for s_ in ("rollout", "demo_gx", "branch"):
            per = (mj or {}).get("sets", {}).get(s_, {}).get("roles", {}).get("test_unseen", {}).get("per_task")
            if not per:
                continue
            for h in ("S1", "S2", "O1", "O2"):
                r = per.get(h)
                if r is None:
                    continue
                rows.append([n, s_, h, metric_cell(r, "auc_end"), metric_cell(r, "auc_first"), metric_cell(r, "f1@10"),
                             metric_cell(r, "rho"),
                             (fmt(r["wrong_object"]["fpr_wrong"]) + " / " + fmt(r["wrong_object"]["fpr_other"]))
                             if r.get("wrong_object") else "无"])
    if rows:
        md += ["### 每个留出任务（test_unseen）", "",
               table(rows, ["模型", "集合", "任务", "AUC_end", "AUC_first", "F1@10", "ρ", "FPR_wrong / 其余"]), ""]
    # readout status (reasoning mode: no <answer> / cut off -> 0.5)
    rows = []
    for n in MODELS:
        tot = {}
        for mp in sorted(glob.glob(f"{VB}/outputs/predictions/{n}/run_*.meta.json")):
            m = jload(mp)
            for fname, fm in m["files"].items():
                tot[fname] = fm
        for fname in sorted(tot):
            st = tot[fname]["status"]
            nq = sum(st.values())
            bad = nq - st.get("ok", 0)
            rows.append([n, fname, str(nq), str(bad), fmt(bad / nq if nq else None),
                         ", ".join(f"{k} {v}" for k, v in sorted(st.items()) if k != "ok") or "无"])
    if rows:
        md += ["### 读出状态", "",
               "只答模式读不出 = 前 20 个候选里没有 yes/no；推理模式读不出 = 没有 `<answer>`（no_answer）或被截断（truncated），这些分数记 "
               "0.5。来源：`outputs/predictions/<模型>/run_*.meta.json`（同一文件多次运行取最后一次）。", "",
               table(rows, ["模型", "查询文件", "查询数", "读不出", "比例", "明细"]), ""]
    with open(f"{OUT}/REPORT_B.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"{OUT}/REPORT_B.md")


if __name__ == "__main__":
    main()
