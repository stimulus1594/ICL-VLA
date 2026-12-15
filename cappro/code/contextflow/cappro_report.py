"""cappro M6 (GOAL.md 8): REPORT.md from the result files.

Every success count is recounted here from the per-task result files (task_XX.json: trials with init_state and
success). Sources:
  CapPro, pi05lora_l36, B0 re-test, cappro_l36_nocap   $CP/outputs/eval/<config>/<step>/<held|train>/<cond>/<suite>/task_XX.json
  B0 (original render) and B1                            $CF/outputs/eval/{b0,b1}/<suite>/task_XX.json
  V-R (vid_a), V-P (vid_b), V-R+DS, V-P+DS              $VID/outputs/eval/<model>/<seed>/<held|train>/<cond>/<suite>/task_XX.json
Statistics: Wilson 95% intervals; two-sided exact McNemar tests paired by (task, init state); the smallest difference
detectable with 80% power at alpha 0.05 for the observed share of discordant pairs, with the exact routine of
$ZW/paper_icml2027/scripts/mcnemar_power.py (imported read-only). Numbers used in the text are in
outputs/report/numbers.json.

  source $CP/env.sh; cd $CP/code
  python -m contextflow.cappro_report       # writes $CP/outputs/report/REPORT.md, numbers.json, train_curves.png
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import pathlib
import socket
import subprocess
import time

CP = pathlib.Path(os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro"))
ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
CF = ZW / "contextflow_pi05"
VID = ZW / "video_icl"
REPORT = CP / "outputs" / "report"
HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
TRAIN = {"TS1": ("libero_spatial", 6), "TS2": ("libero_spatial", 4), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
TASKS = {"held": HELD, "train": TRAIN}
N_TRIALS = 50


# ---------------------------------------------------------------------------------------------------------------------
# result files


class Source:
    """One model (checkpoint): where its result files are and which conditions exist."""

    def __init__(self, key: str, label: str, kind: str, root: pathlib.Path, *, seedless: bool = False):
        self.key, self.label, self.kind, self.root = key, label, kind, root

    def path(self, task_set: str, cond: str, name: str) -> pathlib.Path:
        suite, tid = TASKS[task_set][name]
        if self.kind == "flat":  # B0 / B1 of contextflow_pi05: <root>/<suite>/task_XX.json, no condition level
            return self.root / suite / f"task_{tid:02d}.json"
        return self.root / task_set / cond / suite / f"task_{tid:02d}.json"


def load_trials(src: Source, task_set: str, cond: str) -> dict[str, list[bool]] | None:
    """name -> 50 successes ordered by init state (0..49), or None if any file is missing."""
    out = {}
    for name in TASKS[task_set]:
        p = src.path(task_set, cond, name)
        if not p.exists():
            return None
        r = json.loads(p.read_text())
        trials = sorted(r["trials"], key=lambda t: t["init_state"])
        assert [t["init_state"] for t in trials] == list(range(N_TRIALS)), p
        assert r["num_success"] == sum(t["success"] for t in trials), p
        out[name] = [bool(t["success"]) for t in trials]
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(a: dict[str, list[bool]], b: dict[str, list[bool]]) -> dict:
    """Two-sided exact McNemar over the paired (task, init state) trials of a and b."""
    names = [n for n in a if n in b]
    pa = [x for n in names for x in a[n]]
    pb = [x for n in names for x in b[n]]
    only_a = sum(x and not y for x, y in zip(pa, pb))
    only_b = sum(y and not x for x, y in zip(pa, pb))
    nd = only_a + only_b
    k = min(only_a, only_b)
    p = 1.0 if nd == 0 else min(1.0, 2 * sum(math.comb(nd, i) for i in range(k + 1)) / 2 ** nd)
    n = len(pa)
    out = {"pairs": n, "a": sum(pa), "b": sum(pb), "only_a": only_a, "only_b": only_b, "p": p,
           "diff_points": 100 * (sum(pa) - sum(pb)) / n, "discordant_share": nd / n}
    out["min_detectable_points"] = detectable(n, nd / n)
    return out


_POWER = None


def detectable(n: int, d: float) -> int | None:
    """Smallest difference (points) detectable with 80% power (exact McNemar, alpha 0.05) at discordant share d."""
    global _POWER
    if d <= 0:
        return None
    if _POWER is None:
        spec = importlib.util.spec_from_file_location("mcnemar_power", ZW / "paper_icml2027" / "scripts" / "mcnemar_power.py")
        _POWER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_POWER)
    md = _POWER.min_detectable(n, round(d, 3))
    return None if md < 0 else md


def sources() -> dict[str, Source]:
    s = {
        "cappro": Source("cappro", "CapPro（cappro_l36，29999 步）", "tree", CP / "outputs" / "eval" / "cappro_l36" / "29999"),
        "cappro_10000": Source("cappro_10000", "CapPro 10000 步", "tree", CP / "outputs" / "eval" / "cappro_l36" / "10000"),
        "cappro_20000": Source("cappro_20000", "CapPro 20000 步", "tree", CP / "outputs" / "eval" / "cappro_l36" / "20000"),
        "nocap": Source("nocap", "CapPro 去掉 caption 损失（cappro_l36_nocap，29999 步）", "tree",
                        CP / "outputs" / "eval" / "cappro_l36_nocap" / "29999"),
        "lora": Source("lora", "π0.5 LoRA 基线（pi05lora_l36，29999 步）", "tree", CP / "outputs" / "eval" / "pi05lora_l36" / "29999"),
        "b0": Source("b0", "B0 重测（颜色修正）", "tree", CP / "outputs" / "eval" / "b0" / "29999"),
        "b0_raw": Source("b0_raw", "B0 原始渲染（contextflow_pi05）", "flat", CF / "outputs" / "eval" / "b0"),
        "b1": Source("b1", "B1（contextflow_pi05，原始渲染）", "flat", CF / "outputs" / "eval" / "b1"),
    }
    for key, model, seed, label in (("vr_s42", "vid_a", "s42", "V-R s42"), ("vr_s43", "vid_a", "s43", "V-R s43"),
                                    ("vp_s42", "vid_b", "s42", "V-P s42"), ("vp_s43", "vid_b", "s43", "V-P s43"),
                                    ("vrds_s42", "vid_a_ds", "s42", "V-R+DS s42"), ("vpds_s42", "vid_b_ds", "s42", "V-P+DS s42")):
        s[key] = Source(key, label, "tree", VID / "outputs" / "eval" / model / seed)
    return s


# ---------------------------------------------------------------------------------------------------------------------
# tables


def cell(trials: list[bool]) -> str:
    k = sum(trials)
    lo, hi = wilson(k, len(trials))
    return f"{k} [{100 * lo:.0f}–{100 * hi:.0f}]"


def total(tr: dict[str, list[bool]]) -> tuple[int, int, str]:
    k = sum(sum(v) for v in tr.values())
    n = sum(len(v) for v in tr.values())
    lo, hi = wilson(k, n)
    return k, n, f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def table(rows: list[tuple[str, str, dict | None]], task_set: str) -> str:
    names = list(TASKS[task_set])
    lines = ["| 模型 | 条件 | " + " | ".join(names) + " | 合计（Wilson 95%） |", "| --- | --- |" + " --- |" * (len(names) + 1)]
    for label, cond, tr in rows:
        if tr is None:
            lines.append(f"| {label} | {cond} | " + " | ".join("—" for _ in names) + " | 没有结果 |")
            continue
        lines.append(f"| {label} | {cond} | " + " | ".join(cell(tr[n]) for n in names) + f" | {total(tr)[2]} |")
    return "\n".join(lines)


def fmt_p(p: float) -> str:
    return f"{p:.2g}" if p >= 0.001 else f"{p:.1e}"


def mc_row(label: str, m: dict | None) -> str:
    if m is None:
        return f"| {label} | — | — | — | — | — | 没有结果 |"
    md = m["min_detectable_points"]
    verdict = ("显著（p < 0.05）" if m["p"] < 0.05 else
               ("测不出" if md is None or abs(m["diff_points"]) < md else "不显著"))
    return (f"| {label} | {m['a']} 对 {m['b']} | {m['diff_points']:+.1f} | {m['only_a']} 比 {m['only_b']} | {fmt_p(m['p'])} | "
            f"{md if md is not None else '—'} | {verdict} |")


MC_HEAD = ("| 比较（A 对 B） | 成功次数 A 对 B（/200） | 差（点） | 只有 A 成功 比 只有 B 成功 | 精确 McNemar p | "
           "80% 检出能力下可检出的最小差（点） | 判断 |\n| --- | --- | --- | --- | --- | --- | --- |")


def git_head() -> str:
    return subprocess.run(["git", "-C", str(CP / "code"), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def check_files() -> list[dict]:
    out = []
    for p in sorted(REPORT.glob("check_*.json")):
        r = json.loads(p.read_text())
        out.append({"file": p.name, "out_root": r.get("out_root"), "files": r.get("files"), "problems": len(r.get("problems", [])),
                    "config": r.get("config"), "time_utc": r.get("time_utc")})
    return out


def curves() -> str | None:
    """Training curves of the formal runs (action loss, caption loss, caption accuracy, gate) -> train_curves.png."""
    import numpy as np

    runs = [r for r in ("cappro_l36", "pi05lora_l36", "cappro_l36_nocap")
            if (CP / "checkpoints" / r / "run" / "metrics.jsonl").exists()]
    if not runs:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [("action_loss", "action loss (mean over 32 dims)"), ("caption_loss", "caption loss"),
            ("caption_token_accuracy", "caption token accuracy"), ("caption_action_gate", "tanh(gate)")]
    fig, axes = plt.subplots(1, 4, figsize=(22, 4.2))
    for r in runs:
        rows = [json.loads(x) for x in (CP / "checkpoints" / r / "run" / "metrics.jsonl").read_text().splitlines() if x.strip()]
        steps = np.array([x["step"] for x in rows])
        for ax, (k, title) in zip(axes, keys):
            if k not in rows[0]:
                continue
            v = np.array([x[k] for x in rows])
            w = 10
            vs = np.convolve(v, np.ones(w) / w, mode="valid") if len(v) > w else v
            ax.plot(steps[len(steps) - len(vs):], vs, label=r)
            ax.set_title(title)
            ax.set_xlabel("step")
    axes[0].set_yscale("log")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = REPORT / "train_curves.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return str(path)


def train_summary(run: str) -> dict | None:
    """Summary of a formal run's metrics.jsonl. The run's metrics.jsonl, train_config.json and param_report.json are
    copied to outputs/report/train/<run>/ so that every training number in the report has a file under outputs/."""
    import shutil

    p = CP / "checkpoints" / run / "run" / "metrics.jsonl"
    if not p.exists():
        return None
    dst = REPORT / "train" / run
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.jsonl", "train_config.json", "param_report.json"):
        if (p.parent / name).exists():
            shutil.copy2(p.parent / name, dst / name)
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    first, last = rows[0], rows[-1]
    tail = rows[-20:]
    times = sorted(x["step_time"] for x in rows[1:])

    def mean(k):
        return sum(x[k] for x in tail) / len(tail) if k in tail[0] else None

    cfg_lines = (CP / "checkpoints" / run / "run" / "train_config.json").read_text().splitlines()
    hosts = sorted({json.loads(x).get("host", "?") for x in cfg_lines if x.strip()})
    return {"run": run, "hosts": hosts, "first_step": first["step"], "last_step": last["step"], "action_loss_first": first.get("action_loss"),
            "action_loss_last20": mean("action_loss"), "caption_loss_first": first.get("caption_loss"),
            "caption_loss_last20": mean("caption_loss"), "caption_accuracy_last20": mean("caption_token_accuracy"),
            "gate_last": last.get("caption_action_gate"), "step_time_median": times[len(times) // 2] if times else None,
            "peak_mem_gb": max(x["peak_mem_gb"] for x in rows)}


# ---------------------------------------------------------------------------------------------------------------------
# text


def protocol(src: "Source", task_set: str, conds: list[str]) -> dict | None:
    """Evaluation settings of a source's result files, read from each task_XX.json (argv[0] = cf_colorspace_eval means
    the colour fix); None if no file exists."""
    import collections

    c = collections.Counter()
    for cond in conds:
        for name in TASKS[task_set]:
            p = src.path(task_set, cond, name)
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            a = r.get("args", {})
            c[(((r.get("argv") or [""])[0] == "cf_colorspace_eval"), a.get("num_trials"), a.get("seed"), a.get("replan_steps"),
               a.get("init_offset"), str(a.get("checkpoint", "")).rstrip("/").split("/")[-1])] += 1
    if not c:
        return None
    return {"files": sum(c.values()), "settings": [{"colour_fix": k[0], "num_trials": k[1], "seed": k[2], "replan_steps": k[3],
                                                     "init_offset": k[4], "checkpoint_step": k[5], "files": v} for k, v in c.items()]}


def protocol_line(name: str, pr: dict | None) -> str:
    if pr is None:
        return f"- {name}：没有结果文件。"
    parts = [f"{s['files']} 个文件：{'颜色修正' if s['colour_fix'] else '原始渲染'}、{s['num_trials']} 次、seed {s['seed']}、"
             f"每 {s['replan_steps']} 步重规划、初始状态从 {s['init_offset']} 开始、checkpoint {s['checkpoint_step']}" for s in pr["settings"]]
    return f"- {name}：" + "；".join(parts) + "。"


def says(m: dict | None, a: str, b: str) -> str:
    """One sentence on a McNemar comparison of A against B."""
    if m is None:
        return f"{a} 对 {b}：还没有结果。"
    d = m["diff_points"]
    core = (f"{a} {m['a']}/200，{b} {m['b']}/200，差 {d:+.1f} 点；只有 {a} 成功 {m['only_a']} 次，只有 {b} 成功 "
            f"{m['only_b']} 次，p = {fmt_p(m['p'])}")
    if m["p"] < 0.05:
        return core + f"，{'显著高于' if d > 0 else '显著低于'} {b}。"
    return core + f"。{not_sig(m)}，不能说没有差别。"


def sig(m: dict) -> int:
    """+1: A significantly higher than B, -1: significantly lower, 0: not significant (two-sided, alpha 0.05)."""
    return 0 if m["p"] >= 0.05 else (1 if m["diff_points"] > 0 else -1)


def nums(m: dict, a: str, b: str) -> str:
    return f"{a} {m['a']}/200，{b} {m['b']}/200，差 {m['diff_points']:+.1f} 点，p = {fmt_p(m['p'])}"


def not_sig(m: dict) -> str:
    """Why a non-significant difference is reported as "测不出" (GOAL.md 8, 检出能力)."""
    md = m["min_detectable_points"]
    nd = m["only_a"] + m["only_b"]
    if nd == 0:
        return "两边在每个配对上的结果都相同，测不出"
    if md is None:
        return f"不一致的配对只有 {nd} 对，这时 80% 检出能力下能检出的差超过了可能的最大差，测不出"
    if abs(m["diff_points"]) < md:
        return f"小于 80% 检出能力下可检出的最小差 {md} 点，测不出"
    return "不显著"


def answer_higher(m: dict | None, a: str, b: str) -> str:
    """Answer to "is A clearly higher than B?"."""
    if m is None:
        return "还没有结果。"
    s = sig(m)
    if s == 1:
        return f"是，显著更高。{nums(m, a, b)}。"
    if s == -1:
        return f"否，反而显著更低。{nums(m, a, b)}。"
    return f"没有测出更高。{nums(m, a, b)}；{not_sig(m)}。"


def answer_not_lower(m: dict | None, a: str, b: str) -> str:
    """Answer to "is A not lower than B?" (training tasks)."""
    if m is None:
        return "还没有结果。"
    s = sig(m)
    if s == -1:
        return f"否，显著更低。{nums(m, a, b)}。"
    if s == 1:
        return f"是，还显著更高。{nums(m, a, b)}。"
    return f"没有测出更低。{nums(m, a, b)}；{not_sig(m)}。"


def answer_reads_video(m13: dict | None, m12: dict | None) -> str:
    """Question 2 from h1 vs h3 (main) and h1 vs h2 (masked video, off the training distribution)."""
    if m13 is None:
        return "还没有结果。"
    s = sig(m13)
    if s == 1:
        head = f"读。换成配对任务的视频（h3）后显著变差：{nums(m13, 'h1', 'h3')}。"
    elif s == -1:
        head = f"换成配对任务的视频（h3）后反而显著变好，不像是按本任务的视频在做：{nums(m13, 'h1', 'h3')}。"
    else:
        head = (f"按预先定的 200 对检验，没有测出 CapPro 按视频内容行动：换成配对任务的视频（h3）后没有测出变差。"
                f"{nums(m13, 'h1', 'h3')}；{not_sig(m13)}。")
    if m12 is not None:
        tail = {1: "屏蔽视频（h2）后显著变差", -1: "屏蔽视频（h2）后反而显著变好", 0: "屏蔽视频（h2）后没有测出变化"}[sig(m12)]
        head += f"{tail}：{nums(m12, 'h1', 'h2')}（h2 不在训练分布里，只作参考）。"
    return head


def answer_video_alone(m45: dict | None, m46: dict | None, m14: dict | None = None) -> str:
    """Question 5 from h4 vs h5 (task's video vs paired task's video, no instruction), h4 vs h6 and h1 vs h4."""
    if m45 is None:
        return "还没有结果。"
    s = sig(m45)
    if s == 1:
        head = f"在一定程度上能。不给指令时，本任务视频（h4）显著好于配对任务视频（h5）：{nums(m45, 'h4', 'h5')}。"
    elif s == -1:
        head = f"不能。不给指令时，配对任务视频（h5）反而显著好于本任务视频（h4）：{nums(m45, 'h4', 'h5')}。"
        if max(m45["a"], m45["b"]) <= 10:
            head += "两种视频下成功率都不超过 5%。"
    else:
        head = f"没有测出视频能单独说明任务。不给指令时，本任务视频（h4）对配对任务视频（h5）：{nums(m45, 'h4', 'h5')}；{not_sig(m45)}。"
    if m46 is not None:
        head += f"h4 对屏蔽视频（h6）：{nums(m46, 'h4', 'h6')}。"
    if m14 is not None:
        head += f"去掉指令时成功次数从 h1 的 {m14['a']}/200 变成 h4 的 {m14['b']}/200（p = {fmt_p(m14['p'])}）。"
    return head + "CapPro 训练时一直给指令，h4–h6 只作诊断。"


DIFF_TABLE = """| 项目 | 论文 | 本任务 |
| --- | --- | --- |
| 基准 | RoboTwin 2.0，双臂；13 个 Source 任务，26 个 Target 任务 | LIBERO，单臂；36 个训练任务，4 个留出任务（近邻变体） |
| 人类视频 | 真人用真实物体录制；每个 Source 任务训练用 10 条 | LIBERO-Ego：VR 里在 LIBERO 原场景录制，渲染 MANO 手；每个训练任务 50 条 |
| 机器人数据 | 每个任务 50 条 clean + 500 条 randomized | LIBERO 原始示范，1,516 条 |
| 阶段边界 | 关节轨迹的运动学规则 | 仿真状态算出的子任务标签，按长度归一化 |
| 阶段描述 | 每条视频各自的描述，例如用哪只手 | 同一任务的视频描述相同（一个任务只用一只手） |
| 训练 | batch 128，100k 步 | batch 32，30k 步，和 B0 同样的 cosine 调度，不用 EMA |
| 输入格式 | 3 路相机，14 维状态和动作 | 2 路相机，8 维状态，7 维动作，max_token_len 128 |
| 视频缩放 | 没写 | resize_with_pad，和 video_icl 相同 |
| 评测 | 每个任务 clean 和 randomized 各 10 个 batch × 100 次 | 每个任务 50 个官方初始状态，固定一条视频 |"""

EXTRA_DIFFS = """实现中另外做的决定（细节和依据在 PROGRESS.md 的 M2、M3）：

| 项目 | 本任务的做法 | 和谁不同 |
| --- | --- | --- |
| 动作 loss 的维度 | 公开代码的 `compute_loss_with_metrics`，在 32 维（含补零的 25 维）上平均，和上游 openpi 相同 | B0 只算前 7 维 |
| 第三路相机 | openpi 的 `preprocess_observation` 要求 `right_wrist_0_rgb`：全零图，mask 为 False，在注意力里完全屏蔽，等于没有 | B0 只有两路 |
| 可训练参数的存储 | 可训练参数 float32，冻结参数 bf16。公开代码把门控、caption 槽和角色嵌入建成 bf16，在 bf16 里 lr 2.5e-5 量级的更新会被舍入掉 | 公开代码的建法（训练代码没有公开） |
| 训练范围 | LoRA（VLM 16/16、动作专家 32/32，由公开的 `gemma_2b_lora`/`gemma_300m_lora` 决定）+ SigLIP + 新模块 | B0 全量微调 |
| 单子任务的任务 | open the middle drawer、push the plate、turn on the stove 按夹爪和目标物体第一次接触拆成"接近"和"完成" | 论文按运动学规则人工划分 |
| spatial 任务的描述 | 8 个 spatial 训练任务的两段描述相同（"the black bowl"，不说是哪只） | 照 GOAL.md 的例子 |
| 抓取边界 | 用子任务标签；13 条示范把同一次抓取里断开的接触段合并。标签的抓取比夹爪闭合指令晚，中位数约 11 步（0.064 的进度） | — |
| 每条视频的帧 | 8 帧，round(linspace(0, n−1, 8))，GridS 每帧 32 个 token | video_icl 用 16 帧 |
| 推理时的 chunk_progress | 传 0；公开代码的两条路径都不读它（单元测试验证） | 公开的 RoboTwin 部署代码传 step/(step_lim−1) |"""


def main() -> None:
    S = sources()
    num: dict = {"generated_utc": time.strftime("%F %T", time.gmtime()), "host": socket.gethostname(), "code": git_head()}
    T: dict = {}  # (source, task_set, cond) -> trials

    def get(key: str, task_set: str, cond: str):
        if (key, task_set, cond) not in T:
            T[(key, task_set, cond)] = load_trials(S[key], task_set, cond)
        return T[(key, task_set, cond)]

    hconds = ["h1", "h2", "h3", "h4", "h5", "h6"]
    # ---- main table (held-out)
    main_rows = [(S["cappro"].label, c, get("cappro", "held", c)) for c in hconds]
    main_rows += [(S["lora"].label, "p1", get("lora", "held", "p1")), (S["b0"].label, "p1", get("b0", "held", "p1")),
                  (S["b0_raw"].label, "p1", get("b0_raw", "held", "-")), (S["b1"].label, "p1（1 条机器人示范微调）", get("b1", "held", "-"))]
    train_rows = [(S["cappro"].label, "h1", get("cappro", "train", "h1")), (S["lora"].label, "p1", get("lora", "train", "p1")),
                  (S["b0"].label, "p1", get("b0", "train", "p1")), (S["b0_raw"].label, "p1", get("b0_raw", "train", "-"))]
    for key in ("vr_s42", "vr_s43", "vp_s42", "vp_s43", "vrds_s42", "vpds_s42"):
        train_rows.append((S[key].label, "h1", get(key, "train", "h1")))
    side_rows = []
    for key in ("vr_s42", "vr_s43", "vp_s42", "vp_s43", "vrds_s42", "vpds_s42"):
        side_rows += [(S[key].label, c, get(key, "held", c)) for c in hconds]
    num["held"] = {f"{lab}|{c}": (None if tr is None else {**{n: sum(v) for n, v in tr.items()}, "total": total(tr)[0]})
                   for lab, c, tr in main_rows + side_rows}
    num["train"] = {f"{lab}|{c}": (None if tr is None else {**{n: sum(v) for n, v in tr.items()}, "total": total(tr)[0]})
                    for lab, c, tr in train_rows}

    # ---- McNemar
    def mc(ka, ta, ca, kb, tb, cb):
        a, b = get(ka, ta, ca), get(kb, tb, cb)
        return None if a is None or b is None else mcnemar(a, b)

    tests = {
        "Q1 CapPro h1 vs LoRA p1": mc("cappro", "held", "h1", "lora", "held", "p1"),
        "Q1 CapPro h1 vs B0 re-test p1": mc("cappro", "held", "h1", "b0", "held", "p1"),
        "Q2 CapPro h1 vs h3": mc("cappro", "held", "h1", "cappro", "held", "h3"),
        "Q2 CapPro h1 vs h2": mc("cappro", "held", "h1", "cappro", "held", "h2"),
        "Q3 CapPro train h1 vs LoRA train p1": mc("cappro", "train", "h1", "lora", "train", "p1"),
        "Q3 CapPro train h1 vs B0 re-test train p1": mc("cappro", "train", "h1", "b0", "train", "p1"),
        "Q4 CapPro h1 vs V-P s42 h1": mc("cappro", "held", "h1", "vp_s42", "held", "h1"),
        "Q4 CapPro h1 vs V-P s43 h1": mc("cappro", "held", "h1", "vp_s43", "held", "h1"),
        "Q4 CapPro h1 vs V-R s42 h1": mc("cappro", "held", "h1", "vr_s42", "held", "h1"),
        "Q4 CapPro h1 vs V-R s43 h1": mc("cappro", "held", "h1", "vr_s43", "held", "h1"),
        "Q4 CapPro h1 vs B1": mc("cappro", "held", "h1", "b1", "held", "-"),
        "Q5 CapPro h4 vs h5": mc("cappro", "held", "h4", "cappro", "held", "h5"),
        "Q5 CapPro h4 vs h6": mc("cappro", "held", "h4", "cappro", "held", "h6"),
        "Q5 CapPro h1 vs h4": mc("cappro", "held", "h1", "cappro", "held", "h4"),
        "ref LoRA p1 vs B0 re-test p1": mc("lora", "held", "p1", "b0", "held", "p1"),
        "ref B0 re-test vs B0 raw": mc("b0", "held", "p1", "b0_raw", "held", "-"),
    }
    num["mcnemar"] = tests
    t = tests
    t2 = {"nocap h1 vs h3": mc("nocap", "held", "h1", "nocap", "held", "h3"),
          "nocap h1 vs h2": mc("nocap", "held", "h1", "nocap", "held", "h2"),
          "CapPro h1 vs nocap h1": mc("cappro", "held", "h1", "nocap", "held", "h1"),
          "CapPro train h1 vs nocap train h1": mc("cappro", "train", "h1", "nocap", "train", "h1"),
          "CapPro 10000 h1 vs h3": mc("cappro_10000", "held", "h1", "cappro_10000", "held", "h3"),
          "CapPro 20000 h1 vs h3": mc("cappro_20000", "held", "h1", "cappro_20000", "held", "h3"),
          "CapPro 29999 h1 vs h3": tests["Q2 CapPro h1 vs h3"],
          "CapPro h4 vs h7_d1": mc("cappro", "held", "h4", "cappro", "held", "h7_d1"),
          "CapPro h4 vs h7_d2": mc("cappro", "held", "h4", "cappro", "held", "h7_d2")}
    num["mcnemar_t2"] = t2
    nh_path = REPORT / "nhat.json"
    nh = json.loads(nh_path.read_text()) if nh_path.exists() else None

    # ---- text
    L = []
    L.append("# CapPro 在 LIBERO-Ego 上的复现：报告")
    L.append("")
    L.append(f"由 `contextflow/cappro_report.py`（代码提交 {num['code']}）在 {num['host']} 上于 {num['generated_utc']} UTC 从结果文件生成。"
             "表里的数是 50 次中的成功次数，方括号里是 Wilson 95% 区间（百分数），合计是 4 个任务共 200 次。p 值都是双侧精确 McNemar，"
             "按（任务，初始状态）配对。所有数字也写在 `outputs/report/numbers.json`。")
    L.append("")
    L.append("条件：h1 本任务视频 + 指令；h2 屏蔽视频 + 指令；h3 配对任务视频 + 指令；h4 本任务视频、不给指令；h5 配对任务视频、不给指令；"
             "h6 屏蔽视频、不给指令；p1 不看视频的模型 + 指令。视频都是 LIBERO-Ego 的 demo_00，配对关系 S1↔S2、O1↔O2。")
    L.append("")
    L.append("## 1. 结论")
    L.append("")
    L.append("每个问题先给一句回答，下面列出依据的配对检验（双侧精确 McNemar，按（任务，初始状态）配对，n = 200）和分任务的成功次数。")
    L.append("")

    def per_task(pairs: list[tuple[str, str, str, str]], task_set: str = "held") -> str:
        """'S1 a/b, S2 ...' for (label, key, task set, cond) pairs, from the same result files; for two sources also
        the per-task exact McNemar (only A : only B, p), a post-hoc split without a multiple-comparison correction."""
        trs = [(lab, get(k, ts, c)) for lab, k, ts, c in pairs]
        if any(tr is None for _, tr in trs):
            return ""
        cells = []
        for n in TASKS[task_set]:
            cell_ = f"{n} " + " / ".join(str(sum(tr[n])) for _, tr in trs)
            if len(trs) == 2:
                m = mcnemar({n: trs[0][1][n]}, {n: trs[1][1][n]})
                cell_ += f"（{m['only_a']}:{m['only_b']}，p = {fmt_p(m['p'])}）"
            cells.append(cell_)
        head = "分任务（" + " / ".join(lab for lab, _ in trs) + "，每格 /50"
        if len(trs) == 2:
            head += "；括号里是只有前者成功 : 只有后者成功和按任务单独做的精确 McNemar，事后拆分，没有做多重比较校正"
        return head + "）：" + "，".join(cells) + "。"

    def split_note(ka: str, ta: str, ca: str, kb: str, tb: str, cb: str, a: str, b: str) -> str:
        """Per-task exact McNemar of A vs B (post hoc, uncorrected): the tasks where it is significant, by direction."""
        A, B = get(ka, ta, ca), get(kb, tb, cb)
        if A is None or B is None:
            return ""
        hi, lo = [], []
        for n in TASKS[ta]:
            m = mcnemar({n: A[n]}, {n: B[n]})
            if m["p"] < 0.05:
                (hi if m["diff_points"] > 0 else lo).append(f"{n} {m['a']} 对 {m['b']}（{m['only_a']}:{m['only_b']}，p = {fmt_p(m['p'])}）")
        if not hi and not lo:
            return "按任务拆开看，没有一个任务的差别显著。"
        parts = []
        if hi:
            parts.append(f"{a} 高于 {b}的有 " + "、".join(hi))
        if lo:
            parts.append(f"{a} 低于 {b}的有 " + "、".join(lo))
        return "按任务拆开看（事后拆分，没有做多重比较校正），显著的任务里，" + "；".join(parts) + "。"

    L.append("### 问题 1：给指令时，CapPro 在 4 个留出任务上是否明显高于不看视频的 π0.5？")
    L.append("")
    L.append("**回答**：对同配方的 LoRA 基线，" + answer_higher(t["Q1 CapPro h1 vs LoRA p1"], "CapPro（h1）", "LoRA 基线（p1）") +
             "对 B0 重测，" + answer_higher(t["Q1 CapPro h1 vs B0 re-test p1"], "CapPro（h1）", "B0（p1）") +
             split_note("cappro", "held", "h1", "lora", "held", "p1", "CapPro", "LoRA 基线") +
             split_note("cappro", "held", "h1", "b0", "held", "p1", "CapPro", "B0").replace("按任务拆开看（事后拆分，没有做多重比较校正），", "对 B0，"))
    L.append("")
    L.append("- 对同样配方的 LoRA 基线：" + says(t["Q1 CapPro h1 vs LoRA p1"], "CapPro（h1）", "LoRA 基线（p1）") + " " +
             per_task([("CapPro h1", "cappro", "held", "h1"), ("LoRA p1", "lora", "held", "p1")]))
    L.append("- 对 B0（本任务重测，颜色修正）：" + says(t["Q1 CapPro h1 vs B0 re-test p1"], "CapPro（h1）", "B0（p1）") + " " +
             per_task([("CapPro h1", "cappro", "held", "h1"), ("B0 p1", "b0", "held", "p1")]))
    s1_video = CP / "outputs" / "eval" / "cappro_l36" / "29999" / "held" / "h1" / "libero_spatial" / "videos" / "task_03_trial_0_failure.mp4"
    if s1_video.exists():
        L.append(f"- 观察（只看了 1 次试验）：S1 上 h1 是 0/50。保存下来的 trial 0 视频 `{s1_video.relative_to(CP)}` 里，机器人去拿的是柜子顶上的碗"
                 "（训练任务 spatial 9 \"on the wooden cabinet\" 的目标），把它放到了盘子上；饼干盒上的碗（S1 的目标）一直没动，220 步用完判失败。"
                 "这是看第 90、130、160、190、219 帧得出的，不推广到 50 次。")
    L.append("")
    L.append("### 问题 2：CapPro 读不读视频？")
    L.append("")
    L.append("**回答**：" + answer_reads_video(t["Q2 CapPro h1 vs h3"], t["Q2 CapPro h1 vs h2"]) +
             split_note("cappro", "held", "h1", "cappro", "held", "h3", "h1", "h3") + nhat_clause(nh))
    L.append("")
    L.append("- 错配视频（h3）：" + says(t["Q2 CapPro h1 vs h3"], "h1", "h3") + " 论文里错配视频让 Target Avg 从 29.5 掉到 8.0。 " +
             per_task([("h1", "cappro", "held", "h1"), ("h3", "cappro", "held", "h3")]))
    L.append("- 屏蔽视频（h2，训练时没见过的输入，只作参考）：" + says(t["Q2 CapPro h1 vs h2"], "h1", "h2") + " " +
             per_task([("h1", "cappro", "held", "h1"), ("h2", "cappro", "held", "h2")]))
    L.append("")
    L.append("### 问题 3：训练任务上，CapPro 是否不低于基线？")
    L.append("")
    L.append("**回答**：对 LoRA 基线，" + answer_not_lower(t["Q3 CapPro train h1 vs LoRA train p1"], "CapPro（h1）", "LoRA 基线（p1）") +
             "对 B0 重测，" + answer_not_lower(t["Q3 CapPro train h1 vs B0 re-test train p1"], "CapPro（h1）", "B0（p1）"))
    L.append("")
    L.append("- 对 LoRA 基线：" + says(t["Q3 CapPro train h1 vs LoRA train p1"], "CapPro（h1）", "LoRA 基线（p1）") +
             " 论文的 Source 是 68.6 对 64.2。 " +
             per_task([("CapPro h1", "cappro", "train", "h1"), ("LoRA p1", "lora", "train", "p1"), ("B0 p1", "b0", "train", "p1")], "train"))
    L.append("- 对 B0 重测：" + says(t["Q3 CapPro train h1 vs B0 re-test train p1"], "CapPro（h1）", "B0（p1）"))
    L.append("")
    L.append("### 问题 4：和 B0、B1、V-R、V-P 相比如何？")
    L.append("")
    q4 = [(k, lab, t[k]) for k, lab in (("Q4 CapPro h1 vs V-P s42 h1", "V-P s42"), ("Q4 CapPro h1 vs V-P s43 h1", "V-P s43"),
                                         ("Q4 CapPro h1 vs V-R s42 h1", "V-R s42"), ("Q4 CapPro h1 vs V-R s43 h1", "V-R s43"),
                                         ("Q4 CapPro h1 vs B1", "B1"))]
    if all(m is not None for _, _, m in q4) and t["Q1 CapPro h1 vs B0 re-test p1"] is not None:
        def rel(m: dict, lab: str) -> str:
            head = {1: f"显著高于 {lab}", -1: f"显著低于 {lab}", 0: f"和 {lab} 没有测出差别"}[sig(m)]
            return f"{head}（{m['a']} 对 {m['b']}，p = {fmt_p(m['p'])}）"

        L.append("**回答**：同一协议下，CapPro 的 h1 " + rel(t["Q1 CapPro h1 vs B0 re-test p1"], "B0 重测") + "；" +
                 "；".join(rel(m, lab) for _, lab, m in q4) + "。" +
                 split_note("cappro", "held", "h1", "vp_s42", "held", "h1", "CapPro", "V-P s42") +
                 split_note("cappro", "held", "h1", "vp_s43", "held", "h1", "CapPro", "V-P s43").replace(
                     "按任务拆开看（事后拆分，没有做多重比较校正），", "对 V-P s43，") + "h1–h6 的完整对照见第 4 节。")
    else:
        L.append("**回答**：还没有结果。")
    L.append("")
    L.append("CapPro 的 h1 和像素视频模型、B1 的配对比较：")
    for k, lab, m in q4:
        L.append(f"- 对 {lab}：" + says(m, "CapPro（h1）", lab))
    L.append("")
    L.append("### 问题 5：不给指令时（h4–h6），视频能不能单独说明任务？（诊断）")
    L.append("")
    L.append("**回答**：" + answer_video_alone(t["Q5 CapPro h4 vs h5"], t["Q5 CapPro h4 vs h6"], t["Q5 CapPro h1 vs h4"]))
    L.append("")
    L.append("- 本任务视频对配对任务视频：" + says(t["Q5 CapPro h4 vs h5"], "h4", "h5") + " " +
             per_task([("h4", "cappro", "held", "h4"), ("h5", "cappro", "held", "h5"), ("h6", "cappro", "held", "h6")]))
    L.append("- 本任务视频对屏蔽视频：" + says(t["Q5 CapPro h4 vs h6"], "h4", "h6"))
    L.append("- 去掉指令的影响：" + says(t["Q5 CapPro h1 vs h4"], "h1", "h4"))
    L.append("")
    L.append("### 问题 6（T2）：去掉 caption 损失后，h1 和 h3 的差是否消失？离线 N̂_swap、N̂_none 是多少？")
    L.append("")
    L.append("**回答**：" + answer_q6(t2, nh))
    L.append("")
    L.append("细节见第 9 节。")
    L.append("")
    L.append("## 2. 留出任务主表")
    L.append("")
    L.append(table(main_rows, "held"))
    L.append("")
    L.append("B0 原始渲染和 B1 来自 `contextflow_pi05/outputs/eval/{b0,b1}/`，评测时没有颜色修正；B1 是每个留出任务各自用 1 条机器人示范微调 100 步的模型。")
    L.append("")
    L.append("## 3. 训练任务检查（TS1 spatial 6、TS2 spatial 4、TO1 object 9、TO2 object 4）")
    L.append("")
    L.append(table(train_rows, "train"))
    L.append("")
    L.append("## 4. 同一协议下的并排比较：video_icl 的像素视频模型（h1–h6）")
    L.append("")
    L.append("V-R = `vid_a`（上下文专家随机初始化），V-P = `vid_b`（pi05_base 初始化），+DS = 视频帧用单独的 SigLIP；都训练 20k 步、"
             "16 帧视频、一半样本去掉指令。数字从 `video_icl/outputs/eval/<模型>/<种子>/held/` 重新数。")
    L.append("")
    L.append(table([(S["cappro"].label, c, get("cappro", "held", c)) for c in hconds] + side_rows, "held"))
    L.append("")
    L.append("## 5. 配对检验")
    L.append("")
    L.append(MC_HEAD)
    for k, m in tests.items():
        L.append(mc_row(k, m))
    L.append("")
    L.append("200 个配对时，按 `paper_icml2027/scripts/mcnemar_power.py` 的精确算法，80% 检出能力下能检出的最小差随不一致配对的比例变化，"
             "大约 10–13 个点。比这小的差写作\"测不出\"。")
    L.append("")
    # ---- training
    L.append("## 6. 训练")
    L.append("")
    tr_sum = {r: train_summary(r) for r in ("cappro_l36", "pi05lora_l36", "cappro_l36_nocap")}
    num["training"] = tr_sum
    cpath = curves()
    L.append("| run | 训练主机 | 记录到的步数 | action loss（第一步 → 最后 20 次记录） | caption loss | caption 准确率（最后 20 次） | tanh(γ) 最后 | 秒/步（中位数） | 峰值显存/卡 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r, s in tr_sum.items():
        if s is None:
            L.append(f"| {r} | 还没有 | | | | | | | |")
            continue
        cap = (f"{s['caption_loss_first']:.3f} → {s['caption_loss_last20']:.3f}" if s["caption_loss_first"] is not None else "—")
        acc = f"{s['caption_accuracy_last20']:.3f}" if s["caption_accuracy_last20"] is not None else "—"
        gate = f"{s['gate_last']:.4f}" if s["gate_last"] is not None else "—"
        L.append(f"| {r} | {', '.join(h.split('-worker')[0] for h in s['hosts'])} | {s['first_step']}–{s['last_step']} | "
                 f"{s['action_loss_first']:.4f} → {s['action_loss_last20']:.4f} | {cap} | "
                 f"{acc} | {gate} | {s['step_time_median']:.2f} | {s['peak_mem_gb']:.1f} GB |")
    L.append("")
    if cpath:
        L.append(f"曲线：`{pathlib.Path(cpath).relative_to(CP)}`（10 次记录滑动平均）。表中的数来自各 run 的 `metrics.jsonl`，"
                 "生成报告时复制到 `outputs/report/train/<run>/`（连同 `train_config.json`、`param_report.json`）。")
    L.append("")
    L.append("pi05lora_l36 在 d9r42、cappro_l36_nocap 在 p5wsv 上训练和评测（`GOAL_offload.md`），用的是本仓库 tag `cappro_m3` 的代码、"
             "同样的配置和命令，过程见 `PROGRESS_offload_d9r42.md`、`PROGRESS_offload_p5wsv.md`；cappro_l36 和 B0 重测在 r5hcz 上。"
             "每个结果文件里都记了评测主机（`host`）。")
    L.append("")
    L.append("## 7. 和论文比（只比方向）")
    L.append("")
    dirs = []
    m1, m2, m3 = t["Q1 CapPro h1 vs LoRA p1"], t["Q2 CapPro h1 vs h3"], t["Q3 CapPro train h1 vs LoRA train p1"]
    m4 = mc("cappro", "held", "h1", "nocap", "held", "h1")
    for claim, paper, m, want in (
            ("视频带来提升（CapPro h1 高于同配方基线）", "成立：Target Avg 29.5 对 10.5；A1 45.0 对 34.6", m1, "+"),
            ("错配视频变差（h1 高于 h3）", "成立：Target Avg 29.5 对 8.0；A1 45.0 对 24.9", m2, "+"),
            ("训练任务不掉（CapPro h1 不低于基线）", "成立：Source 68.6 对 64.2", m3, ">="),
            ("caption 损失有用（T2：CapPro h1 高于去掉 caption 损失的模型 h1）", "成立：Target Avg 29.5 对 16.5；A1 45.0 对 40.9", m4, "+")):
        if m is None:
            dirs.append(f"| {claim} | {paper} | 还没有结果 |")
            continue
        d, p = m["diff_points"], m["p"]
        if want == "+":
            ok = ("成立" if d > 0 and p < 0.05 else "方向相同，但不显著" if d > 0 else
                  "相反：显著更低" if p < 0.05 else "没有看到：持平或方向相反，不显著")
        else:
            ok = ("不成立：显著更低" if d < 0 and p < 0.05 else "成立：显著更高" if d > 0 and p < 0.05 else
                  f"没有测出更低，但方向是低 {-d:.1f} 点（不显著）" if d < 0 else "成立：持平或更高，不显著")
        dirs.append(f"| {claim} | {paper} | {ok}：{m['a']} 对 {m['b']}（/200），p = {fmt_p(m['p'])} |")
    L.append("| 论文的结论 | 论文（RoboTwin，%） | 本任务 |\n| --- | --- | --- |")
    L += dirs
    L.append("")
    L.append("本任务换了基准，数字不和论文直接比；本任务的 4 个留出任务最接近论文的 Target-A1。")
    L.append("")
    L.append("## 8. 和论文的差异")
    L.append("")
    L.append(DIFF_TABLE)
    L.append("")
    L.append(EXTRA_DIFFS)
    L.append("")
    L.append("## 9. T2")
    L.append("")
    t2_rows = [(S["nocap"].label, c, get("nocap", "held", c)) for c in ("h1", "h2", "h3")]
    t2_rows += [(S["cappro"].label, c, get("cappro", "held", c)) for c in ("h7_d1", "h7_d2")]
    t2_rows += [(S["cappro_10000"].label, c, get("cappro_10000", "held", c)) for c in ("h1", "h3")]
    t2_rows += [(S["cappro_20000"].label, c, get("cappro_20000", "held", c)) for c in ("h1", "h3")]
    L.append(table(t2_rows, "held"))
    L.append("")
    L.append(table([(S["nocap"].label, "h1", get("nocap", "train", "h1"))], "train"))
    L.append("")
    L.append(MC_HEAD)
    for k, m in t2.items():
        L.append(mc_row(k, m))
    L.append("")
    L.append("- 去掉 caption 损失后 h1 对 h3：" + says(t2["nocap h1 vs h3"], "h1", "h3") + " 论文里去掉 caption 损失后 Target 从 29.5 掉到 16.5。")
    L.append("- CapPro 对去掉 caption 损失的模型（都是 h1）：" + says(t2["CapPro h1 vs nocap h1"], "CapPro", "去掉 caption 损失"))
    L.append("- 训练过程中 h1 对 h3（同一个 cappro_l36 的 10000、20000、29999 步）：" +
             "；".join(f"{st} 步 " + (f"{m['a']} 对 {m['b']}，p = {fmt_p(m['p'])}" if m else "还没有结果")
                      for st, m in (("10000", t2["CapPro 10000 h1 vs h3"]), ("20000", t2["CapPro 20000 h1 vs h3"]),
                                    ("29999", t2["CapPro 29999 h1 vs h3"]))) + "。")
    L.append("- 不给指令时换一条本任务视频（h4 用 demo_00，h7_d1、h7_d2 用 demo_01、demo_02）：" +
             "；".join(f"h4 对 {c} " + (f"{m['a']} 对 {m['b']}，p = {fmt_p(m['p'])}" if m else "还没有结果")
                      for c, m in (("h7_d1", t2["CapPro h4 vs h7_d1"]), ("h7_d2", t2["CapPro h4 vs h7_d2"]))) + "。")
    if nh is not None:
        L.append("")
        L.append(nhat_section(nh))
    L.append("")
    L.append("## 10. 核对")
    L.append("")
    chk = check_files()
    num["checks"] = chk
    L.append("| 检查文件 | 结果目录 | 文件数 | 问题数 | 检查时间（UTC） |\n| --- | --- | --- | --- | --- |")
    for c in chk:
        L.append(f"| `{c['file']}` | `{c['out_root']}` | {c['files']} | {c['problems']} | {c['time_utc']} |")
    L.append("")
    L.append("流水线的检查文件名只分（配置，步数，held/train），所以 `check_cappro_l36_29999_held.json` 被 T2 的 h7 检查（8 个文件）"
             "覆盖了；h1–h6 的 24 个文件用同样的参数另查一次，结果在 `check_cappro_l36_29999_held_h1-h6.json`。")
    L.append("")
    L.append("每个来源的评测设置，从结果 json 的 `args` 和 `argv` 读出（`argv[0]` 是 `cf_colorspace_eval` 就是开了颜色修正）：")
    L.append("")
    proto = {}
    for key, ts, conds in (("cappro", "held", hconds), ("cappro", "train", ["h1"]), ("lora", "held", ["p1"]), ("lora", "train", ["p1"]),
                           ("b0", "held", ["p1"]), ("b0", "train", ["p1"]), ("b0_raw", "held", ["-"]), ("b0_raw", "train", ["-"]),
                           ("b1", "held", ["-"]), ("vr_s42", "held", hconds), ("vr_s43", "held", hconds), ("vp_s42", "held", hconds),
                           ("vp_s43", "held", hconds), ("vrds_s42", "held", hconds), ("vpds_s42", "held", hconds),
                           ("vr_s42", "train", ["h1"]), ("vr_s43", "train", ["h1"]), ("vp_s42", "train", ["h1"]),
                           ("vp_s43", "train", ["h1"]), ("vrds_s42", "train", ["h1"]), ("vpds_s42", "train", ["h1"]),
                           ("nocap", "held", ["h1", "h2", "h3"]), ("nocap", "train", ["h1"]), ("cappro", "held", ["h7_d1", "h7_d2"]),
                           ("cappro_10000", "held", ["h1", "h3"]), ("cappro_20000", "held", ["h1", "h3"])):
        pr = protocol(S[key], ts, conds)
        proto[f"{key}|{ts}|{','.join(conds)}"] = pr
        L.append(protocol_line(f"{S[key].label}，{'留出任务' if ts == 'held' else '训练任务检查'} {'、'.join(conds) if conds != ['-'] else ''}".rstrip(), pr))
    num["protocol"] = proto
    sha = REPORT / "cappro_release_sha256_m6.json"
    if sha.exists():
        r = json.loads(sha.read_text())
        L.append("")
        L.append(f"CapPro 发布文件的 sha256：{r['num_release_files']} 个发布文件、{r['num_merged_tree_copies']} 份合并树拷贝，"
                 f"和 M0 记录（{r['record_time_utc']} UTC）{'全部相同' if r['identical'] else '有不同：' + json.dumps(r['differences'])}"
                 f"（`outputs/report/cappro_release_sha256_m6.json`）。")
    (REPORT / "REPORT.md").write_text("\n".join(L) + "\n")
    (REPORT / "numbers.json").write_text(json.dumps(num, indent=1, default=str))
    print(f"wrote {REPORT / 'REPORT.md'} ({len(L)} lines) and numbers.json")


def nhat_section(r: dict) -> str:
    return r.get("markdown", "")


def _ci(x: list | tuple) -> str:
    """N-hat value [95% interval] in units of 1e-3."""
    return f"{1e3 * x[0]:+.2f} [{1e3 * x[1]:+.2f}, {1e3 * x[2]:+.2f}]"


def nhat_clause(nh: dict | None, config: str = "cappro_l36", step: int = 29999) -> str:
    """One sentence on the offline N-hat of a checkpoint (given instruction): does the action loss change when the video
    is swapped for the paired task's or masked? Based on whether the 95% bootstrap interval excludes 0."""
    v = (nh or {}).get("cappro", {}).get(f"{config}_{step}")
    if v is None:
        return ""
    x = v["instr"]

    def word(ci):
        return "变大" if ci[1] > 0 else "变小" if ci[2] < 0 else "没有测出变化"

    return (f"离线 N̂（T2，{config} {step} 步，留出任务 320 帧，给指令，单位 1e-3）：换成配对任务的视频，动作 loss {word(x['N_swap'])}"
            f"（N̂_swap {_ci(x['N_swap'])}，L(正确) {1e3 * x['L_correct']:.1f}）；屏蔽视频，动作 loss {word(x['N_none'])}"
            f"（N̂_none {_ci(x['N_none'])}）。")


def answer_q6(t2: dict, nh: dict | None) -> str:
    """Question 6 (T2): h1 vs h3 with and without the caption loss, and the offline N-hat (given instruction)."""
    parts = []
    m_cap, m_nocap = t2.get("CapPro 29999 h1 vs h3"), t2.get("nocap h1 vs h3")
    if m_nocap is None:
        parts.append("去掉 caption 损失的模型（cappro_l36_nocap）还没有闭环结果。")
    else:
        def word(m):
            return {1: "h1 显著高于 h3", -1: "h1 显著低于 h3", 0: "h1 和 h3 没有测出差别"}[sig(m)]
        cap_txt = f"CapPro 是 {m_cap['a']} 对 {m_cap['b']}（p = {fmt_p(m_cap['p'])}，{word(m_cap)}）" if m_cap else "CapPro 还没有结果"
        parts.append(f"闭环：h1 对 h3，{cap_txt}；去掉 caption 损失后是 {m_nocap['a']} 对 {m_nocap['b']}"
                     f"（p = {fmt_p(m_nocap['p'])}，{word(m_nocap)}）。")
        if m_cap is not None and sig(m_cap) == 0:
            parts.append("CapPro 自己的 h1–h3 差在 200 对上就没有测出，所以\"差是否消失\"在这里无从判断。")
        m_cn = t2.get("CapPro h1 vs nocap h1")
        if m_cn is not None:
            parts.append(f"两个模型的 h1：CapPro {m_cn['a']}/200，去掉 caption 损失 {m_cn['b']}/200，p = {fmt_p(m_cn['p'])}。")
    if nh is None or not nh.get("cappro"):
        parts.append("离线 N̂ 还没有算。")
    else:
        rows = []
        for key, v in nh["cappro"].items():
            x = v["instr"]
            rel = 100 * x["N_swap"][0] / x["L_correct"] if x["L_correct"] else float("nan")
            rows.append(f"{v['meta']['config']} {v['meta']['step']} 步：N̂_swap {_ci(x['N_swap'])}（L(正确) 的 {rel:+.1f}%），"
                        f"N̂_none {_ci(x['N_none'])}")
        parts.append("离线 N̂（留出任务 320 帧，给指令，单位 1e-3，7 维速度 MSE，方括号是 95% bootstrap 区间）：" + "；".join(rows) + "。")
        nec = nh.get("necessity_recomputed", {})
        refs = [f"{k.rsplit('_', 1)[0]} {k.rsplit('_', 1)[1]} 步 N̂_swap {_ci(v['noinstr']['N_swap'])}"
                for k, v in nec.items() if k.endswith("_19999") and k.split("_s4")[0] in ("vid_a", "vid_b")]
        if refs:
            parts.append("necessity 的 V-R、V-P（不给指令，和它们的闭环 c1−c3 对应的那一遍）：" + "；".join(refs) + "。")
    return "".join(parts)


if __name__ == "__main__":
    main()
