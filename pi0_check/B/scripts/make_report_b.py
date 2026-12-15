"""REPORT_B.md of pi0_check (GOAL.md 7, B): pi0_check/B/outputs/report/REPORT_B.md, numbers_b.json and figures/ from
the files under pi0_check/B/outputs/ and logs/, relayout's b0h cells and contextflow_pi05's B0 training-task cells (the
existing result files of GOAL.md 1). Every number in the report is read from those files by this script.

  source pi0_check/B/env.sh; python pi0_check/B/scripts/make_report_b.py
"""

from __future__ import annotations

import json
import pathlib
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pcstats as P  # noqa: E402

OUT = P.PB / "outputs" / "report"
FIG = OUT / "figures"
STEPS = (10000, 20000, 29999)
INSTR = ("true", "butter", "empty")
MODELS = {"B36": "b36", "B32": "b32"}
CONFIG = {"B36": "pc_b36", "B32": "pc_b32"}


def git(path, *args) -> str:
    r = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True)
    return r.stdout.strip()


# ---------------------------------------------------------------------------------------------------------------------
# cells

def b_path(model_dir: str, step: int, instr: str, key: str) -> pathlib.Path:
    suite, tid = {**P.HELD, **P.TRAIN}[key]
    return P.PB / "outputs/eval" / model_dir / str(step) / instr / suite / f"task_{tid:02d}.json"


def b0_path(step: int, instr: str, key: str) -> pathlib.Path:
    """B0: step 29999 true held-out = relayout's b0h; training tasks = contextflow_pi05's B0 cells (its report section
    6); the rest from pi0_check/B (GOAL.md 4.6)."""
    suite, tid = {**P.HELD, **P.TRAIN}[key]
    if step == 29999 and instr == "true" and key in P.HELD:
        return P.RL / "outputs/eval/b0h/none" / suite / f"task_{tid:02d}.json"
    if step == 29999 and instr == "true" and key in P.TRAIN:
        return P.CF / "outputs/eval/b0" / suite / f"task_{tid:02d}.json"
    return b_path("b0", step, instr, key)


def collect() -> dict:
    cells = {}
    for m, d in MODELS.items():
        for s in STEPS:
            for i in INSTR:
                for k in list(P.HELD) + list(P.TRAIN):
                    c = P.load(b_path(d, s, i, k))
                    if c is not None:
                        cells[(m, s, i, k)] = c
    for s in STEPS:
        for i in INSTR:
            for k in list(P.HELD) + list(P.TRAIN):
                c = P.load(b0_path(s, i, k))
                if c is not None:
                    cells[("B0", s, i, k)] = c
    return cells


def get(cells, m, s, i, keys) -> dict | None:
    out = {k: cells.get((m, s, i, k)) for k in keys}
    return out if all(out.values()) else None


# ---------------------------------------------------------------------------------------------------------------------
# training logs

STEP_RE = re.compile(r"Step (\d+): grad_norm=([^,]+), loss=([^,]+), param_norm=(\S+)")
PROG_RE = re.compile(r"(\d\d:\d\d:\d\d)\.\d+ \[I\] Progress on: ([0-9.]+)(k?)it/")
RATE_RE = re.compile(r"rate:([0-9.]+)s/it")


def train_log(cfg: str) -> dict:
    log = P.PB / "logs" / f"train_{cfg}.log"
    if not log.exists():
        return {}
    text = log.read_text(errors="replace")
    rows = [(int(s), float(g), float(l)) for s, g, l, _ in STEP_RE.findall(text)]
    starts = re.findall(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \S+ start " + cfg, text)
    ends = re.findall(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) exit (\d+)", text)
    rates = [float(x) for x in RATE_RE.findall(text)]
    per_k = {}
    for s, g, l in rows:
        per_k.setdefault(s // 1000, []).append(l)
    return {"log": str(log), "starts": starts, "ends": ends, "steps": rows,
            "median_s_per_step": statistics.median(rates) if rates else None,
            "loss_per_1000": {k * 1000: sum(v) / len(v) for k, v in sorted(per_k.items())},
            "last_step": rows[-1][0] if rows else None}


def wall_hours(t: dict) -> float | None:
    if not t.get("starts") or not t.get("ends"):
        return None
    f = "%Y-%m-%d %H:%M:%S"
    a = time.mktime(time.strptime(t["starts"][0], f))
    b = time.mktime(time.strptime(t["ends"][-1][0], f))
    return (b - a) / 3600


# ---------------------------------------------------------------------------------------------------------------------
# figures

def figures(cells, logs) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    out = {}
    # training loss
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for cfg, t in logs.items():
        if t.get("steps"):
            ax.plot([s for s, _, _ in t["steps"]], [l for _, _, l in t["steps"]], label=cfg, lw=0.8)
    ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("loss (mean of 50 steps)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "b_train_loss.png", dpi=120); plt.close(fig)
    out["loss"] = "figures/b_train_loss.png"
    # held-out success vs checkpoint
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, (name, keys) in zip(axes, (("Object (O1+O2)", ("O1", "O2")), ("Spatial (S1+S2)", ("S1", "S2")))):
        for m in ("B0", "B36", "B32"):
            xs, ys, lo, hi = [], [], [], []
            for s in STEPS:
                g = get(cells, m, s, "true", keys)
                if g:
                    k = sum(c.k for c in g.values())
                    a, b = P.wilson(k, 100)
                    xs.append(s); ys.append(k); lo.append(k - 100 * a); hi.append(100 * b - k)
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, label=m)
        ax.set_title(name); ax.set_xlabel("checkpoint step"); ax.set_xticks(STEPS); ax.grid(alpha=0.3)
    axes[0].set_ylabel("successes / 100 (Wilson 95%)"); axes[0].legend()
    fig.tight_layout(); fig.savefig(FIG / "b_steps.png", dpi=120); plt.close(fig)
    out["steps"] = "figures/b_steps.png"
    return out


# ---------------------------------------------------------------------------------------------------------------------

def main() -> None:
    cells = collect()
    pap = P.paper()
    logs = {c: train_log(c) for c in ("pc_b36", "pc_b32")}
    num: dict = {"generated_utc": time.strftime("%F %T", time.gmtime()), "paper": pap, "cells": {}, "comparisons": {},
                 "fate": {}, "gate": {}, "training": {}}
    for (m, s, i, k), c in sorted(cells.items(), key=lambda x: str(x[0])):
        num["cells"][f"{m}/{s}/{i}/{k}"] = {"k": c.k, "n": c.n, "file": str(c.path)}
    md: list[str] = []
    w = md.append
    code_tag = git(P.PB / "code", "describe", "--tags", "--always", "--dirty")
    w("# pi0_check B：用我们的代码训的两个只给指令的 π0（B36、B32）")
    w("")
    w(f"本报告由 `python pi0_check/B/scripts/make_report_b.py` 生成（{num['generated_utc']} UTC）。每个数字都读自 "
      "`pi0_check/B/outputs/`、`pi0_check/B/logs/` 下的文件，或任务书第 1 节列出的已有结果文件"
      "（relayout 的 b0h 格子、contextflow_pi05 的 B0 训练任务格子、`contextflow_pi05/GOAL.md` 第 49 行的论文数），"
      "文件路径写在每节末尾和 `outputs/report/numbers_b.json` 里。任务书 `pi0_check/GOAL.md` 第 4 节，执行记录 `pi0_check/B/PROGRESS.md`。")
    w("")

    # --- 1 settings
    w("## 1. 设置")
    w("")
    rc = json.loads((OUT / "render_check.json").read_text())
    sc = json.loads((OUT / "splits_check.json").read_text())
    w("| 项目 | B36（`pc_b36`） | B32（`pc_b32`） | B0（`b0`，已有） |")
    w("|---|---|---|---|")
    w("| 底座 | π0（`pi05=False`），pi0_base | 同左 | π0.5，pi05_base |")
    w(f"| 训练任务 | text 划分 36 个（{sc['counts']['text']['converted_episodes']} 条，{sc['counts']['text']['converted_frames']:,} 帧） "
      f"| 官方 32 个（{sc['counts']['official32']['converted_episodes']} 条，{sc['counts']['official32']['converted_frames']:,} 帧） | text 划分 36 个 |")
    w("| 状态 | 连续，动作专家的一个 token（`state_proj`） | 同左 | 离散成 256 档文字放进提示词 |")
    w("| 时间条件 | 和动作 token 拼接后过 MLP（`action_time_mlp_in/out`） | 同左 | adaRMS |")
    w("| 提示词 | π0 格式（不含状态），最长 48 token | 同左 | π0.5 格式（含状态），最长 128 |")
    w("| 数据、归一化 | `contextflow_pi05/data/libero4`（224×224）；分位数归一化，`contextflow_pi05/data/norm_stats.json`（36 个任务的绝对动作，B32 也用它，不重算） | 同左 | 同左 |")
    w("| loss、动作 | 前 7 维，H = 50，动作专家 gemma_300m，SigLIP 也训练，openpi 的图像增强 | 同左 | 同左 |")
    w("| 配方 | 30k 步，batch 32，cosine（warmup 1000，峰值 2.5e-5，30k 降到 2.5e-6），AdamW（openpi 默认，梯度裁剪 1.0），无 EMA，seed 42 | 同左 | 同左 |")
    w(f"| 训练 | 4 张 H20（GPU 0–3），FSDP 4 | 4 张 H20（GPU 4–7），FSDP 4 | 8 张卡 |")
    w("")
    try:  # the configs themselves (pi0_check/B/code at the current checkout), field by field against b0
        import dataclasses as _dc

        from contextflow import config as _cfg

        b0c = _cfg.get_config("b0")
        rows = []
        for name in ("pc_b36", "pc_b32"):
            c = _cfg.get_config(name)
            dm = {k: (v, getattr(c.model, k)) for k, v in _dc.asdict(b0c.model).items() if getattr(c.model, k) != v}
            dt = {f.name: (getattr(b0c, f.name), getattr(c, f.name)) for f in _dc.fields(b0c)
                  if f.name != "model" and getattr(c, f.name) != getattr(b0c, f.name)}
            rows.append((name, dm, dt))
        num["config_diff_vs_b0"] = {n: {"model": {k: list(map(str, v)) for k, v in dm.items()},
                                        "train": {k: list(map(str, v)) for k, v in dt.items()}} for n, dm, dt in rows}
        w("和 `b0` 配置逐字段比（`contextflow/config.py`，脚本读配置对象得出；其余字段全部相同）：")
        w("")
        w("| 配置 | 模型字段（b0 → 这个配置） | 训练字段（b0 → 这个配置） |")
        w("|---|---|---|")
        for n, dm, dt in rows:
            fm = "；".join(f"`{k}` {a} → {b}" for k, (a, b) in dm.items())
            ft = "；".join(f"`{k}` {a} → {b}" for k, (a, b) in dt.items())
            w(f"| `{n}` | {fm} | {ft} |")
        w("")
    except Exception as e:  # noqa: BLE001
        w(f"（读配置对象失败：{e!r}）")
        w("")
    w(f"- 代码：`pi0_check/B/code`（contextflow_pi05/code 的克隆，分支 `pi0_check`，从 ce84a63 开出），训练和评测用 tag `pc_b_m1`"
      f"（{git(P.PB / 'code', 'rev-parse', '--short', 'pc_b_m1^{commit}')}）；当前 `git describe`：`{code_tag}`。"
      f"评测外挂 `layout_eval` 是 layout_test 的 tag `{git(P.PB / 'layout_lib', 'describe', '--tags')}`。")
    w(f"- 机器：{rc['host']}；渲染自检 8 张卡都是 top_sum {rc['gpus']['0']['top_sum']}、wrist_sum {rc['gpus']['0']['wrist_sum']}"
      f"（all_identical = {rc['all_identical']}，`outputs/report/render_check.json`）。")
    w(f"- 32 个任务的核对（`outputs/report/splits_check.json`）：官方 `LIBERO_UNSEEN_TASKS` 对应 task_index {sc['unseen_task_indices']}；"
      f"32 个任务的指令和 40 个任务去掉这 8 条逐字相同 = {sc['official32_instructions_equal_40_minus_unseen']}。")
    w("")
    w("- 归一化统计量：B36、B32 都直接用 `contextflow_pi05/data/norm_stats.json`（B0 的，按 36 个训练任务的绝对动作算的分位数），不重算；"
      "B32 的训练任务少 4 个，统计量仍是 36 个任务的（任务书第 4.3 节）。官方客户端对我们的客户端只在 A 做（A32），B 没有这一项。")
    w("")
    w("**训练**")
    w("")
    w("| 模型 | 第 0 步 loss | 最后记录的步 | 最后 1000 步平均 loss | 中位 s/步 | 墙钟时间（小时） | 日志 |")
    w("|---|---|---|---|---|---|---|")
    for m, cfg in CONFIG.items():
        t = logs[cfg]
        if not t.get("steps"):
            w(f"| {m} | — | — | — | — | — | `logs/train_{cfg}.log`（还没有） |")
            continue
        lk = max(t["loss_per_1000"])
        wh = wall_hours(t)
        num["training"][m] = {"step0_loss": t["steps"][0][2], "last_step": t["last_step"], "last_1000_mean_loss": t["loss_per_1000"][lk],
                              "median_s_per_step": t["median_s_per_step"], "wall_hours": wh, "log": t["log"],
                              "loss_per_1000": t["loss_per_1000"]}
        w(f"| {m} | {t['steps'][0][2]:.4f} | {t['last_step']} | {t['loss_per_1000'][lk]:.4f}（{lk}–{lk + 999}） | "
          f"{t['median_s_per_step']} | {'—' if wh is None else f'{wh:.1f}'} | `logs/train_{cfg}.log` |")
    w("")
    # speed test (M1, 200 steps each, both at the same time) and peak GPU memory
    sp = {}
    for cfg in ("pc_b36", "pc_b32"):
        lp = P.PB / "logs" / f"speed_{cfg}.log"
        if lp.exists():
            tx = lp.read_text(errors="replace")
            rates = [float(x) for x in RATE_RE.findall(tx)]
            sp[cfg] = statistics.median(rates) if rates else None
    mem = {}
    gp = P.PB / "logs" / "speed_gpu.csv"
    if gp.exists():
        for line in gp.read_text().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[2].endswith("MiB"):
                g, m_ = int(parts[1]), int(parts[2].split()[0])
                mem[g] = max(mem.get(g, 0), m_)
    if sp:
        num["speed_test"] = {"median_s_per_step": sp, "peak_mib_per_gpu": mem}
        w(f"测速（M1，两个模型同时各跑 200 步，`logs/speed_pc_b36.log`、`logs/speed_pc_b32.log`）：中位 {sp.get('pc_b36')} / {sp.get('pc_b32')} s/步；"
          f"每张卡显存峰值 {max(mem.values()):,} MiB（`logs/speed_gpu.csv`，15 s 采样）。30k 步的正式训练见上表。")
        w("")
    # the parsed training and speed-test logs go under outputs/ (the numbers above and the loss figure trace to this file)
    tl_out = {cfg: {k: t.get(k) for k in ("log", "starts", "ends", "median_s_per_step", "last_step", "loss_per_1000")}
              | {"steps": [{"step": a, "grad_norm": g_, "loss": l_} for a, g_, l_ in t.get("steps", [])]}
              for cfg, t in logs.items()}
    tl_out["speed_test"] = num.get("speed_test")
    (OUT / "train_logs.json").write_text(json.dumps(tl_out, indent=0, default=str))
    w("训练日志解析后存在 `outputs/report/train_logs.json`（每 50 步的 loss 和梯度范数、起止时间、步速、测速），上表、测速和 loss 曲线都读自它的来源日志 `logs/train_pc_b3*.log`、`logs/speed_*.log`。")
    w("")
    figs = figures(cells, logs)
    w(f"![训练 loss]({figs['loss']})")
    w("")
    s0p = OUT / "step0_check.json"
    if s0p.exists():
        s0 = json.loads(s0p.read_text())
        num["step0_check"] = s0
        w("**第 0 步核对**（`outputs/report/step0_check.json`，`scripts/step0_check.py`，CPU float32）：pi0_base 按训练的做法装进 B36 的 π0 路径和 openpi 的 "
          "`pi0.Pi0(Pi0Config(pi05=False))`，B36 训练第 0 步的那一批数据（32 个样本），同一个 rng：")
        w("")
        w("| 量 | 我们 | openpi（LIBERO 输入，3 个相机，第 3 个 mask 掉） | 最大差 | openpi（只给 2 个相机）对我们的最大差 |")
        w("|---|---|---|---|---|")
        tc = s0["two_camera_openpi"]
        w(f"| 前 7 维 loss（不增强） | {s0['loss_7dims_ours']:.9f} | {s0['loss_7dims_openpi']:.9f} | {s0['loss_7dims_max_abs_diff']:.1e} | {tc['loss_7dims_max_abs_diff_vs_ours']:.1e} |")
        w(f"| 速度 v_t | — | — | {s0['v_t_max_abs_diff']:.1e}（最大绝对值 {s0['v_t_max_abs']:.2f}） | {tc['v_t_max_abs_diff_vs_ours']:.1e} |")
        w(f"| `sample_actions`（10 步） | — | — | {s0['sample_actions_max_abs_diff']:.1e}（最大绝对值 {s0['sample_actions_max_abs']:.2f}） | {tc['sample_actions_max_abs_diff_vs_ours']:.1e} |")
        w("")
        w(f"- loss 一致（< 1e-5）。openpi 在 LIBERO 上多一个全零、mask 掉的相机，它只改变 float32 归约的长度：openpi 自己 3 个相机对 2 个相机的 "
          f"`sample_actions` 也差 {tc['sample_actions_max_abs_diff_vs_three_camera_openpi']:.1e}；只给 2 个相机时（和我们相同的 token 序列）三项都逐位相同。")
        w(f"- 带训练图像增强的第 0 步 loss：CPU float32 {s0['train_step0_loss_ours_cpu_f32_augmented']:.4f}；训练日志（GPU bf16）"
          f"{num['training'].get('B36', {}).get('step0_loss', float('nan')):.4f}。")
        w("")

    # --- 2 tests
    w("## 2. π0 路径的测试（第 4.2 节）")
    w("")
    tl = OUT / "pi0_path_tests.log"
    if tl.exists():
        tt = tl.read_text(errors="replace")
        summ = re.findall(r"=+ (\d+ passed[^=]*?) in [0-9.]+s", tt)
        eq = re.search(r"pi0 equivalence, max abs diff: (\{[^}]*\})", tt)
        off = re.search(r"official fork pi0.Pi0 vs ours, sample_actions max abs diff ([0-9.e+-]+)", tt)
        base = re.search(r"pi0_base: (\d+) arrays, ([0-9.]+)B parameters; model: (\d+) arrays; only in the model (\[[^]]*\]); only in pi0_base (\[[^]]*\]); shape differences (\[[^]]*\])", tt)
        init = re.search(r"training init: (\d+) arrays \(([^)]*)\), (\d+) differ from pi0_base", tt)
        tok = re.search(r"(\d+) prompts, valid tokens (\d+)-(\d+) of 48", tt)
        b0b = re.search(r"b0 bitwise equal to ce84a63: loss ([0-9.]+)", tt)
        head = tt.splitlines()[0] if tt else ""
        num["tests"] = {"summary": summ, "equivalence": eq and eq.group(1), "official_fork": off and off.group(1),
                        "pi0_base": base and base.groups(), "init": init and init.groups(), "tokens": tok and tok.groups(),
                        "log": str(tl), "header": head}
        w(f"`contextflow/tests/`（CPU，`outputs/report/pi0_path_tests.log`，{head}）：{'; '.join(summ) if summ else '（没有总结行）'}。")
        w("")
        w("| 测试 | 结果 |")
        w("|---|---|")
        if eq:
            d = json.loads(eq.group(1).replace("'", '"'))
            w(f"| 等价（dummy 尺寸，float32，openpi `pi0.Pi0(pi05=False)` 的参数原样装进我们的模型） | 最大差：v_t {d['v_t']:.1e}，前 7 维 loss {d['loss_7dims']:.1e}，32 维 loss {d['loss_32dims']:.1e}，`sample_actions` {d['sample_actions']:.1e}（都要求 < 1e-5） |")
        if tok:
            w(f"| 分词（40 个任务的指令，加 butter 和空指令） | {tok.group(1)} 条和 openpi π0 的 `TokenizePrompt(PaligemmaTokenizer(48))` 逐位相同，有效 token {tok.group(2)}–{tok.group(3)} 个，没有截断 |")
        if base and init:
            w(f"| 加载 pi0_base（真实权重，CPU） | pi0_base {base.group(1)} 个数组、{base.group(2)}B 参数；模型 {base.group(3)} 个数组；只在模型里 {base.group(4)}，只在 pi0_base 里 {base.group(5)}，形状不同 {base.group(6)}；训练初始化后 {init.group(1)} 个数组（{init.group(2)}）有 {init.group(3)} 个和 pi0_base 不同 |")
        if b0b:
            w(f"| B0 不变（对 ce84a63） | 配置、数据集样本、策略输入、真实尺寸模型带增强的 loss 和 `sample_actions` 逐位相同 |")
        w("| 推理 | `ContextFlowPolicy`（`--config pc_b36 / pc_b32`）对训练帧构造的输入和训练样本逐位相同；`debug_pc` 训练 3 步、存、加载、推理 |")
        if off:
            w(f"| 官方 fork（可选） | 同样的参数放进 `cf_official/code_official` 的 `pi0.Pi0`（另一个进程、另一个环境），`sample_actions` 最大差 {float(off.group(1)):.1e} |")
        w("")

    # --- 3 protocol recheck
    pr = json.loads((OUT / "protocol_recheck.json").read_text())
    num["protocol_recheck"] = {k: {kk: v[kk] for kk in ("successes", "difference", "identical_trials", "same_success", "same_steps",
                                                         "same_first_close_step")} for k, v in pr["cells"].items()}
    w("## 3. 协议复核（第 4.5 节）")
    w("")
    w("B0 第 29999 步，用本机和 `pi0_check/B/code` 重跑 relayout 的 b0h 的 S2、O2 两格，逐次对照（`outputs/report/protocol_recheck.json`）：")
    w("")
    w("| 格子 | b0h | 重跑 | 差 | 成败相同 | 步数相同 | 第一次合夹爪的步数相同 | 完全相同的试验 |")
    w("|---|---|---|---|---|---|---|---|")
    for k, c in pr["cells"].items():
        w(f"| {k} | {c['successes'][0]}/50 | {c['successes'][1]}/50 | {c['difference']} | {c['same_success']}/50 | {c['same_steps']}/50 | "
          f"{c['same_first_close_step']}/50 | {c['identical_trials']}/50 |")
    w("")
    w(f"b0h 在 {pr['cells']['S2']['reference_host']} 上用 relayout 代码 {pr['cells']['S2']['reference_code']} 跑；重跑在 "
      f"{pr['cells']['S2']['rerun_host']}，代码 {pr['cells']['S2']['rerun_code']}。差不超过 8 次的要求：{'通过' if pr['pass'] else '没通过'}。")
    w("")

    # --- B0 small checks (4.6)
    w("## 4. B0 的小检查（第 4.6 节，现有的 `--config b0`，只用到 `--instruction`）")
    w("")
    w("| 检查点 | 指令 | S1 | S2 | O1 | O2 | 文件 |")
    w("|---|---|---|---|---|---|---|")
    for st, ins, keys in ((10000, "true", P.HELD), (20000, "true", P.HELD), (29999, "butter", ("O1", "O2")), (29999, "empty", ("O1", "O2"))):
        g = {k: cells.get(("B0", st, ins, k)) for k in keys}
        vals = [P.fmt_ci(g[k].k, 50) if k in g and g[k] else ("—" if k not in g else "待评测") for k in P.HELD]
        w(f"| {st} | {ins} | {' | '.join(vals)} | `outputs/eval/b0/{st}/{ins}/<suite>/task_XX.json` |")
    w("")
    w("第 29999 步 `true` 的已有结果（b0h）和去向见第 5、6 节。")
    w("")

    # --- 4 results
    w("## 5. 成功次数（每格 50 次，[ ] 是 Wilson 95% 区间，%）")
    w("")
    w("### 5.1 留出任务，`true` 指令")
    w("")
    w("| 模型 | 检查点 | S1 | S2 | O1 | O2 | Spatial | Object | 合计 |")
    w("|---|---|---|---|---|---|---|---|---|")
    w(f"| 论文 π0 | — | {pap['per_task']['S1']}/50 | {pap['per_task']['S2']}/50 | {pap['per_task']['O1']}/50 | {pap['per_task']['O2']}/50 | "
      f"{pap['Spatial']}/100 | {pap['Object']}/100 | {pap['total']}/200 |")
    for m in ("B0", "B36", "B32"):
        for s in STEPS:
            g = {k: cells.get((m, s, "true", k)) for k in P.HELD}
            if not any(g.values()):
                w(f"| {m} | {s} | 待评测 | | | | | | |")
                continue
            row = [P.fmt_ci(g[k].k, 50) if g[k] else "—" for k in P.HELD]
            sp = P.fmt_ci(g["S1"].k + g["S2"].k, 100) if g["S1"] and g["S2"] else "—"
            ob = P.fmt_ci(g["O1"].k + g["O2"].k, 100) if g["O1"] and g["O2"] else "—"
            tot = P.fmt_ci(sum(c.k for c in g.values()), 200) if all(g.values()) else "—"
            w(f"| {m} | {s} | {' | '.join(row)} | {sp} | {ob} | {tot} |")
    w("")
    w(f"![留出任务随检查点的变化]({figs['steps']})")
    w("")
    w("B0 第 29999 步是 relayout 的 b0h（`relayout/outputs/eval/b0h/none/<suite>/task_XX.json`），第 10000、20000 步是本任务的 B0 小检查（任务书第 4.6 节，本报告第 4 节）。")
    w("")
    w("### 5.2 训练任务门槛（第 29999 步，`true`，门槛 TS1 + TS2 + TO1 + TO2 ≥ 140/200）")
    w("")
    w("| 模型 | TS1 | TS2 | TO1 | TO2 | 合计 | 过门槛 |")
    w("|---|---|---|---|---|---|---|")
    for m in ("B0", "B36", "B32"):
        g = get(cells, m, 29999, "true", P.TRAIN)
        if not g:
            w(f"| {m} | 待评测 | | | | | |")
            continue
        tot = sum(c.k for c in g.values())
        num["gate"][m] = {"total": tot, **{k: c.k for k, c in g.items()}, "pass": tot >= P.GATE}
        w(f"| {m} | {' | '.join(P.fmt_ci(g[k].k, 50) for k in P.TRAIN)} | {P.fmt_ci(tot, 200)} | {'是' if tot >= P.GATE else '**否**'} |")
    w("")
    w("B0 的训练任务格子是 contextflow_pi05 的（`contextflow_pi05/outputs/eval/b0/<suite>/task_XX.json`，它报告的第 6 节，没有颜色修正）；"
      "B36、B32 用本任务的协议（带颜色修正）。TS1 = libero_spatial 6，TS2 = libero_spatial 4，TO1 = libero_object 9，TO2 = libero_object 4。")
    w("")
    w("### 5.3 换指令（第 29999 步，O1、O2）")
    w("")
    w("“成功”仍是原任务的判定（O1：牛奶进篮子；O2：番茄酱罐进篮子）；黄油进篮子的次数见第 6 节去向表的“进篮子”。")
    w("")
    w("| 模型 | 指令 | O1 | O2 | Object |")
    w("|---|---|---|---|---|")
    for m in ("B0", "B36", "B32"):
        for i in INSTR:
            g = get(cells, m, 29999, i, ("O1", "O2"))
            if not g:
                w(f"| {m} | {i} | 待评测 | | |")
                continue
            w(f"| {m} | {i} | {P.fmt_ci(g['O1'].k, 50)} | {P.fmt_ci(g['O2'].k, 50)} | {P.fmt_ci(g['O1'].k + g['O2'].k, 100)} |")
    w("")

    # --- 5 fate
    w("## 6. 去向（第 29999 步，O1、O2，三种指令）")
    w("")
    w("每格 50 次：第一次合夹爪时离哪个物体最近（`first_close.dist_objects_now` 里最小的，不算篮子；没合上单独算一类），"
      "抓起了什么（`lifted`，抬高超过 5 cm），什么进过篮子（`goal_predicates` 在某一步为真）。读自各格的 `task_XX.layout.json`。")
    w("")
    w("| 模型 | 任务 | 指令 | 合夹爪时最近的物体 | 抓起 | 进篮子 |")
    w("|---|---|---|---|---|---|")
    for m in ("B0", "B36", "B32"):
        for k in ("O1", "O2"):
            fs = {}
            for i in INSTR:
                c = cells.get((m, 29999, i, k))
                if c is None or c.layout is None:
                    w(f"| {m} | {k} | {i} | 待评测 | | |")
                    continue
                f = P.fate(c)
                fs[i] = f
                num["fate"][f"{m}/{k}/{i}"] = f
                show = lambda d: "，".join(f"{P.cn(o)} {v}" for o, v in d.items()) or "—"  # noqa: E731
                w(f"| {m} | {k} | {i} | {show(f['nearest_at_first_close'])} | {show(f['lifted'])} | {show(f['in_basket'])} |")
            if len(fs) == 3:
                num["fate"][f"{m}/{k}/rule"] = P.fate_rule(fs, k)
    w("")
    w("按第 6 节问题 6 的规则（`true` 时离目标最近 ≥ 50% 且 `butter` 时离黄油最近 ≥ 50% 为“按物体名找目标”；三种指令最常去的是同一个物体、比例两两相差不到 20 个百分点为“不看物体名”）：")
    w("")
    w("| 模型 | 任务 | `true` 离目标最近 | `butter` 离黄油最近 | 三种指令最常去的物体 | 该物体的比例（true / butter / empty） | 判定 |")
    w("|---|---|---|---|---|---|---|")
    for m in ("B0", "B36", "B32"):
        for k in ("O1", "O2"):
            r = num["fate"].get(f"{m}/{k}/rule")
            if r is None:
                w(f"| {m} | {k} | 待评测 | | | | |")
                continue
            modes = " / ".join(P.cn(r["modes"][i]) for i in INSTR)
            sh = " / ".join(f"{100 * r['mode_shares'][i]:.0f}%" for i in INSTR)
            w(f"| {m} | {k} | {100 * r['target_share_true']:.0f}% | {100 * r['butter_share_butter']:.0f}% | {modes} | "
              f"{sh}（{'同一个物体' if r['same_mode'] else '不是同一个物体'}，最多差 {100 * r['mode_spread']:.0f} 个百分点） | {r['rule']} |")
    w("")

    # --- 6 comparisons within B
    w("## 7. B 内部的比较（第 29999 步，`true`，Object 100 对为主）")
    w("")
    w("按（任务，初始状态）配对，双侧精确 McNemar；判定照第 6 节：差 ≥ 20 次且 p < 0.01 为高于 / 低于，差 < 10 次且 p ≥ 0.05 为没有明显差别，其他为不确定。")
    w("")
    w("| 比较 | 范围 | 前者 | 后者 | 差 | 只有前者成功 | 只有后者成功 | p | 判定 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for a, b, q in (("B36", "B0", "问题 2（底座）"), ("B32", "B36", "问题 4（训练任务）")):
        for scope, keys in (("Object", ("O1", "O2")), ("Spatial", ("S1", "S2")), ("4 个任务", tuple(P.HELD))):
            ga, gb = get(cells, a, 29999, "true", keys), get(cells, b, 29999, "true", keys)
            if not ga or not gb:
                w(f"| {a} 对 {b}（{q}） | {scope} | 待评测 | | | | | | |")
                continue
            r = P.paired(ga, gb, keys)
            num["comparisons"][f"{a}_vs_{b}/{scope}"] = r
            w(f"| {a} 对 {b}（{q}） | {scope} | {r['a']}/{r['n']} | {r['b']}/{r['n']} | {r['diff']:+d} | {r['a_only']} | {r['b_only']} | "
              f"{P.fmt_p(r['p'])} | {r['verdict'] if scope == 'Object' else r['verdict'] + '（补充）'} |")
    w("")
    w("只有 Object 进结论（第 6 节）；Spatial 和 4 个任务合计只作补充。合并报告里另有问题 3、5（A32、A40）。")
    w("")
    o2, o4 = num["comparisons"].get("B36_vs_B0/Object"), num["comparisons"].get("B32_vs_B36/Object")
    if o2 and o4:
        w(f"B 这一侧的结果：底座（问题 2）B36 对 B0 是“{o2['verdict']}”（Object {o2['a']} 对 {o2['b']}，p = {P.fmt_p(o2['p'])}）；"
          f"训练任务（问题 4）B32 对 B36 是“{o4['verdict']}”（{o4['a']} 对 {o4['b']}，p = {P.fmt_p(o4['p'])}）。")
    w("")

    # --- 7 checks
    w("## 8. 核对")
    w("")
    for name in ("recheck", "b0_small", "m3"):
        p = OUT / f"cells_check_{name}.json"
        if p.exists():
            c = json.loads(p.read_text())
            num.setdefault("cells_check", {})[name] = {"ok": c["ok"], "cells": c["cells"]}
            w(f"- `outputs/report/cells_check_{name}.json`（`scripts/check_cells.py {name}`）：{c['ok']}/{c['cells']} 格通过"
              "（50 次、初始状态 0–49、seed 7、replan 5、`--perturb none`、`layout_m1`、配置和检查点、指令条件和实际发给模型的指令、颜色修正、代码版本）。")
    w("")
    w("## 9. 文件")
    w("")
    w("- 结果：`pi0_check/B/outputs/eval/<b36|b32|b0>/<步数>/<true|butter|empty>/<suite>/task_XX.json` 和 `.layout.json`；协议复核 `outputs/eval/b0h_recheck/29999/true/`；"
      "B0 第 29999 步 `true`：`relayout/outputs/eval/b0h/none/`、`contextflow_pi05/outputs/eval/b0/`。")
    w("- 检查点：`pi0_check/B/outputs/checkpoints/<pc_b36|pc_b32>/run/<10000|20000|29999>`。训练日志 `pi0_check/B/logs/train_<pc_b36|pc_b32>.log`。")
    w("- 本报告的数字：`outputs/report/numbers_b.json`；图：`outputs/report/figures/`。")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "REPORT_B.md").write_text("\n".join(md) + "\n")
    (OUT / "numbers_b.json").write_text(json.dumps(num, indent=1, ensure_ascii=False, default=str))
    print(f"wrote {OUT / 'REPORT_B.md'} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
