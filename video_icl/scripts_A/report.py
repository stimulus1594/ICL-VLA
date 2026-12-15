"""A-M7: build video_icl/outputs/report/REPORT.md (GOAL.md 10) from the files under video_icl/outputs/.

Every closed-loop result file (outputs/eval/**/task_XX.json) is classified by its own content: model = args.config,
seed / step from args.checkpoint (.../<model>/s<seed>/<step>), task from (suite, task_id), condition from
(demo, demo_index, no_prompt), number of trials. The existing results of GOAL.md 9 are the snapshot in
outputs/baselines/ (SOURCES.md). Training logs are parsed into outputs/report/train_logs.json and plotted into
outputs/report/train_curves.png. All numbers of the tables and tests are computed here; outputs/report/numbers.json
holds them for the written conclusions (outputs/report/conclusions.md, included verbatim when present).

  source $VID_ROOT/env.sh; python $VID_ROOT/scripts_A/report.py
"""

from __future__ import annotations

import collections
import glob
import json
import math
import os
import pathlib
import re
import sys

VID = pathlib.Path(os.environ.get("VID_ROOT", "/high_perf_store3/users/fuhu/zero-wam/video_icl"))
OUT = VID / "outputs"
REP = OUT / "report"
sys.path.insert(0, str(VID / "scripts_A"))
import trainlog  # noqa: E402

HELD = ["S1", "S2", "O1", "O2"]
TRAIN = ["TS1", "TS2", "TO1", "TO2"]
TASKS = {("libero_spatial", 3): "S1", ("libero_spatial", 8): "S2", ("libero_object", 7): "O1", ("libero_object", 5): "O2",
         ("libero_spatial", 6): "TS1", ("libero_spatial", 4): "TS2", ("libero_object", 9): "TO1", ("libero_object", 4): "TO2"}
MODELS = ["vid_a", "vid_b", "vid_a_robot", "vid_b_robot"]
SEEDS = {"vid_a": [42, 43], "vid_b": [42, 43], "vid_a_robot": [42], "vid_b_robot": [42]}
H_CONDS = ["h1", "h2", "h3", "h4", "h5", "h6", "h7_d1", "h7_d2"]
R_CONDS = ["r1", "r2", "r3", "r4", "r5", "r6"]
COND_TEXT = {
    "1": "task's video, instruction", "2": "no demo, instruction", "3": "paired task's video, instruction",
    "4": "task's video, no instruction", "5": "paired task's video, no instruction", "6": "no demo, no instruction",
}
PAPER_CF = {"S1": 43, "S2": 21, "O1": 38, "O2": 45}  # GOAL.md 9: the paper's ContextFlow, percentages converted to /50


def cond_of(a: dict) -> str | None:
    demo, k, np_ = a.get("demo"), int(a.get("demo_index", 0)), int(a.get("no_prompt", 0))
    base = {("human", 0): "h1", ("none", 0): "2", ("human_mismatch", 0): "h3", ("human", 1): "h4",
            ("human_mismatch", 1): "h5", ("none", 1): "6", ("robot_video", 0): "r1", ("robot_video_mismatch", 0): "r3",
            ("robot_video", 1): "r4", ("robot_video_mismatch", 1): "r5"}
    if demo == "human" and k in (1, 2):
        return f"h7_d{k}" if np_ else None
    return base.get((demo, np_))


def load_results() -> tuple[dict, list[str]]:
    """{(model, seed, step, n_trials, cond, task): result} and a list of problems (duplicates)."""
    res, problems = {}, []
    for f in sorted(glob.glob(str(OUT / "eval" / "**" / "task_*.json"), recursive=True)):
        r = json.load(open(f))
        a = r.get("args", {})
        model = a.get("config")
        m = re.search(r"/(s\d+)/(\d+)/?$", a.get("checkpoint", "") or "")
        if model not in MODELS or not m:
            continue
        seed, step = int(m.group(1)[1:]), int(m.group(2))
        task = TASKS.get((r["suite"], r["task_id"]))
        cond = cond_of(a)
        if cond in ("2", "6"):  # masked demo: h or r by the model's family
            cond = ("r" if model.endswith("_robot") else "h") + cond
        if task is None or cond is None:
            continue
        key = (model, seed, step, r["num_trials"], cond, task)
        if key in res:
            problems.append(f"duplicate result {key}: {res[key]['_file']} and {f}")
            continue
        r["_file"] = os.path.relpath(f, VID)
        res[key] = r
    return res, problems


def load_baselines() -> dict:
    out = {}
    for name in ("b0", "b1_paper", "b1", "cf_a2", "b0_colorfix", "b1_colorfix"):
        for f in glob.glob(str(OUT / "baselines" / name / "*" / "task_*.json")):
            r = json.load(open(f))
            r["_file"] = os.path.relpath(f, VID)
            out[(name, TASKS[(r["suite"], r["task_id"])])] = r
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p (binomial test on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def trials(r: dict) -> dict[int, bool]:
    return {t["init_state"]: bool(t["success"]) for t in r["trials"]}


class Data:
    def __init__(self):
        self.res, self.problems = load_results()
        self.base = load_baselines()
        self.final = {}  # (model, seed) -> final step with 50-trial results
        for (m, s, st, n, c, t) in self.res:
            if n == 50:
                self.final[(m, s)] = max(self.final.get((m, s), -1), st)

    def get(self, model, seed, cond, task, n=50):
        st = self.final.get((model, seed))
        return None if st is None else self.res.get((model, seed, st, n, cond, task))

    def vec(self, model, seed, cond, tasks=HELD) -> dict | None:
        """{(task, init): success} over the tasks, None if any is missing."""
        out = {}
        for t in tasks:
            r = self.base.get((model, t)) if seed is None else self.get(model, seed, cond, t)
            if r is None:
                return None
            out.update({(t, i): v for i, v in trials(r).items()})
        return out

    def count(self, model, seed, cond, task):
        r = self.base.get((model, task)) if seed is None else self.get(model, seed, cond, task)
        return None if r is None else (r["num_success"], r["num_trials"])


def fmt_total(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def results_table(D: Data, numbers: dict, tasks=HELD, family="held") -> list[str]:
    lines = ["| 模型 | 种子 | 条件 | " + " | ".join(tasks) + " | 合计（Wilson 95%） |",
             "| --- | --- | --- |" + " --- |" * (len(tasks) + 1)]
    for model in MODELS:
        conds = R_CONDS if model.endswith("_robot") else H_CONDS
        for cond in conds:
            per_seed = []
            for seed in SEEDS[model]:
                cells, k_all, n_all, ok = [], 0, 0, True
                for t in tasks:
                    c = D.count(model, seed, cond, t)
                    if c is None:
                        cells.append("-"); ok = False
                    else:
                        lo, hi = wilson(*c)
                        cells.append(f"{c[0]} [{100 * lo:.0f}-{100 * hi:.0f}]")
                        k_all += c[0]; n_all += c[1]
                tot = fmt_total(k_all, n_all) if ok else (f"{k_all}/{n_all}（不全）" if n_all else "-")
                lines.append(f"| {model} | {seed} | {cond} | " + " | ".join(cells) + f" | {tot} |")
                if ok:
                    per_seed.append((k_all, n_all, [D.count(model, seed, cond, t)[0] for t in tasks]))
                    numbers.setdefault(family, {})[f"{model}/s{seed}/{cond}"] = {"k": k_all, "n": n_all,
                                                                                 "per_task": dict(zip(tasks, per_seed[-1][2]))}
            if len(SEEDS[model]) > 1 and len(per_seed) == len(SEEDS[model]):
                mean_tasks = [sum(p[2][i] for p in per_seed) / len(per_seed) for i in range(len(tasks))]
                k = sum(p[0] for p in per_seed); n = sum(p[1] for p in per_seed)
                lines.append(f"| {model} | mean | {cond} | " + " | ".join(f"{x:.1f}" for x in mean_tasks)
                             + f" | {k / len(per_seed):.1f}/{n // len(per_seed)} = {100 * k / n:.1f}%（合并 {fmt_total(k, n)}） |")
                numbers.setdefault(family, {})[f"{model}/mean/{cond}"] = {"k": k, "n": n, "rate": k / n}
    return lines


def baseline_table(D: Data, numbers: dict) -> list[str]:
    rows = [("B0：只给指令（pi05 在 36 个任务上微调）", "b0"), ("B1：用示范微调 100 步，学习率 2.5e-6（论文）", "b1_paper"),
            ("B1，学习率 2.5e-5", "b1"), ("CF-A'：机器人示范的状态、动作和图像 + 指令", "cf_a2")]
    lines = ["| 已有结果 | S1 | S2 | O1 | O2 | 合计（Wilson 95%） | 文件 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for text, name in rows:
        cs = [D.count(name, None, None, t) for t in HELD]
        if None in cs:
            lines.append(f"| {text} | 缺 |"); continue
        k = sum(c[0] for c in cs); n = sum(c[1] for c in cs)
        numbers.setdefault("baselines", {})[name] = {"k": k, "n": n, "per_task": dict(zip(HELD, [c[0] for c in cs]))}
        lines.append(f"| {text} | " + " | ".join(str(c[0]) for c in cs) + f" | {fmt_total(k, n)} | outputs/baselines/{name}/ |")
    paper = json.load(open(OUT / "baselines" / "paper_contextflow.json"))["per_task_of_50"]
    lines.append(f"| 论文的 ContextFlow（百分比换算，没有逐次结果） | " + " | ".join(str(paper[t]) for t in HELD)
                 + f" | {sum(paper.values())}/200 = {sum(paper.values()) / 2:.1f}% | outputs/baselines/paper_contextflow.json（抄自 GOAL.md 第 9 节） |")
    return lines


def paired(D: Data, a: tuple, b: tuple, tasks=HELD) -> dict | None:
    """a, b = (model, seeds tuple or None for a baseline, cond). Pairs (seed, task, init); a baseline is reused for every
    seed of the other side."""
    (ma, sa, ca), (mb, sb, cb) = a, b
    seeds = sa if sa is not None else sb
    if seeds is None:
        return None
    k1 = k2 = both = none = 0
    for s in seeds:
        va = D.vec(ma, None if sa is None else s, ca, tasks)
        vb = D.vec(mb, None if sb is None else s, cb, tasks)
        if va is None or vb is None:
            return None
        for key in va:
            x, y = va[key], vb[key]
            k1 += x and not y; k2 += y and not x; both += x and y; none += (not x) and (not y)
    n = k1 + k2 + both + none
    return {"pairs": n, "a_only": k1, "b_only": k2, "both": both, "neither": none,
            "a_succ": k1 + both, "b_succ": k2 + both, "p": mcnemar(k1, k2)}


def tests(D: Data, numbers: dict) -> list[str]:
    comps = []
    for model in ("vid_a", "vid_b"):
        for x, y in (("h4", "h5"), ("h4", "h6"), ("h1", "h2"), ("h1", "h3"), ("h4", "h7_d1"), ("h4", "h7_d2"), ("h1", "h4")):
            comps.append((f"{model} {x} vs {y}", (model, x, y)))
    for model in ("vid_a_robot", "vid_b_robot"):
        for x, y in (("r4", "r5"), ("r4", "r6"), ("r1", "r2"), ("r1", "r3")):
            comps.append((f"{model} {x} vs {y}", (model, x, y)))
    lines = ["| 比较（前者 vs 后者） | 种子 | 对数 | 成功次数（前 / 后） | 只有前者成功 / 只有后者成功 | p |",
             "| --- | --- | --- | --- | --- | --- |"]

    def add(name, a, b, seeds_label):
        r = paired(D, a, b)
        if r is None:
            lines.append(f"| {name} | {seeds_label} | 缺 | | | |"); return
        numbers.setdefault("tests", {})[f"{name} [{seeds_label}]"] = r
        lines.append(f"| {name} | {seeds_label} | {r['pairs']} | {r['a_succ']} / {r['b_succ']} | {r['a_only']} / {r['b_only']} | {r['p']:.3g} |")

    for name, (model, x, y) in comps:
        for seeds in [(s,) for s in SEEDS[model]] + ([tuple(SEEDS[model])] if len(SEEDS[model]) > 1 else []):
            add(name, (model, seeds, x), (model, seeds, y), "+".join(map(str, seeds)))
    # vid_a vs vid_b, same seed and condition
    for cond in ("h1", "h2", "h3", "h4", "h5", "h6"):
        for seeds in ((42,), (43,), (42, 43)):
            add(f"vid_a {cond} vs vid_b {cond}", ("vid_a", seeds, cond), ("vid_b", seeds, cond), "+".join(map(str, seeds)))
    # robot video vs human video with the same context-expert init (seed 42: the robot models have one seed)
    for robot, human in (("vid_a_robot", "vid_a"), ("vid_b_robot", "vid_b")):
        for rc, hc in (("r4", "h4"), ("r1", "h1"), ("r5", "h5"), ("r6", "h6")):
            add(f"{robot} {rc} vs {human} {hc}", (robot, (42,), rc), (human, (42,), hc), "42")
    # h1, h4 against the existing results (the baseline's 200 trials are paired with each seed)
    for model in ("vid_a", "vid_b"):
        for cond in ("h1", "h4"):
            for base in ("b0", "b1_paper", "cf_a2"):
                for seeds in ((42,), (43,), (42, 43)):
                    add(f"{model} {cond} vs {base}", (model, seeds, cond), (base, None, None), "+".join(map(str, seeds)))
    for model in ("vid_a_robot", "vid_b_robot"):
        for cond in ("r1", "r4"):
            for base in ("b0", "b1_paper", "cf_a2"):
                add(f"{model} {cond} vs {base}", (model, (42,), cond), (base, None, None), "42")
    return lines


def gate_table(D: Data, numbers: dict) -> list[str]:
    lines = ["| 模型 | 种子 | 条件 | " + " | ".join(TRAIN) + " | 合计 | 门槛（h1 / r1 不低于 70%） |",
             "| --- | --- | --- |" + " --- |" * (len(TRAIN) + 2)]
    for model in MODELS:
        conds = ["r1", "r4", "r6"] if model.endswith("_robot") else ["h1", "h4", "h6"]
        for seed in SEEDS[model]:
            for cond in conds:
                cs = [D.count(model, seed, cond, t) for t in TRAIN]
                if None in cs:
                    lines.append(f"| {model} | {seed} | {cond} | " + " | ".join("-" if c is None else str(c[0]) for c in cs) + " | 不全 | |")
                    continue
                k = sum(c[0] for c in cs); n = sum(c[1] for c in cs)
                gate = ("通过" if k >= 0.7 * n else "不通过") if cond in ("h1", "r1") else ""
                numbers.setdefault("gate", {})[f"{model}/s{seed}/{cond}"] = {"k": k, "n": n, "per_task": dict(zip(TRAIN, [c[0] for c in cs]))}
                lines.append(f"| {model} | {seed} | {cond} | " + " | ".join(str(c[0]) for c in cs) + f" | {fmt_total(k, n)} | {gate} |")
    return lines


def mid_table(D: Data) -> list[str]:
    lines = ["| 模型 | 种子 | 步 | 条件 | TS1 | TO1 | S1 | O1 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    keys = sorted({(m, s, st, c) for (m, s, st, n, c, t) in D.res if n == 10})
    for m, s, st, c in keys:
        cells = []
        for t in ("TS1", "TO1", "S1", "O1"):
            r = D.res.get((m, s, st, 10, c, t))
            cells.append("-" if r is None else f"{r['num_success']}/10")
        lines.append(f"| {m} | {s} | {st} | {c} | " + " | ".join(cells) + " |")
    return lines


def probe_tables(numbers: dict) -> list[str]:
    lines = []
    for f in sorted(glob.glob(str(OUT / "eval" / "**" / "probe*.json"), recursive=True)):
        d = json.load(open(f))
        if "mean_over_tasks" not in d or d.get("config") not in MODELS:  # machine D's models are in REPORT_D.md
            continue
        m = re.search(r"/(s\d+)/(\d+)/?$", d["checkpoint"])
        tag = f"{d['config']} {m.group(1) if m else ''} step {m.group(2) if m else '?'}"
        numbers.setdefault("probe", {})[tag] = d["mean_over_tasks"]
        lines += [f"**{tag}**（{os.path.relpath(f, VID)}；示范：{d['demo_kind']}）", "",
                  "| 指令 | " + " | ".join(f"{v} MAE / change" for v in d["variants"]) + " |",
                  "| --- |" + " --- |" * len(d["variants"])]
        for pm in ("with", "without"):
            lines.append(f"| {'给' if pm == 'with' else '不给'}（4 个任务平均） | " + " | ".join(
                f"{d['mean_over_tasks'][pm][v]['mae']:.4f} / {d['mean_over_tasks'][pm][v]['change']:.4f}" for v in d["variants"]) + " |")
        for t in d["results"]:
            for pm in ("with", "without"):
                lines.append(f"| {t}，{'给' if pm == 'with' else '不给'} | " + " | ".join(
                    f"{d['results'][t][pm][v]['mae']:.4f} / {d['results'][t][pm][v]['change']:.4f}" for v in d["variants"]) + " |")
        lines.append("")
    return lines or ["（还没有探针文件）"]


def train_section(numbers: dict) -> list[str]:
    # a training log is found by its content: contextflow.train writes "Running on: <host>, config <name>/<exp>" first
    logs = {}
    for p in glob.glob(str(VID / "logs" / "**" / "*.log"), recursive=True):
        try:
            with open(p, errors="replace") as f:
                head = f.read(200_000)
        except OSError:
            continue
        for m in re.finditer(r"Running on: [^,]+, config (\w+)/s(\d+)\b", head):
            key = (m.group(1), int(m.group(2)))
            if key[0] in MODELS and key[1] in SEEDS[key[0]]:
                # several logs for one run (e.g. a driver log that tees): keep the one with the most step lines
                if key not in logs or len(trainlog.parse(p)) > len(trainlog.parse(logs[key])):
                    logs[key] = p
    rows = ["| 模型 | 种子 | 日志 | 日志行数 | loss 首 → 尾 | s/步（中位数） | 每卡显存峰值 GB | 实际设置（train_config.json） |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    parsed = {}
    for (model, seed), log in logs.items():
        s = trainlog.summary(log)
        cfgs = []
        tc = OUT / "checkpoints" / model / f"s{seed}" / "train_config.json"
        if tc.exists():
            for line in tc.read_text().splitlines():
                c = json.loads(line)
                cfgs.append(f"demo_frames {c['model']['demo_frames']}, demo_siglip_grad {c['model']['demo_siglip_grad']}, "
                            f"fsdp {c['fsdp_devices']}, batch {c['batch_size']}, seed {c['seed']}, host {c['host']}")
        parsed[f"{model}/s{seed}"] = {k: s[k] for k in ("log", "num_log_lines", "first", "last", "median_step_time_s", "peak_mem_gb", "curve")}
        parsed[f"{model}/s{seed}"]["rows"] = trainlog.parse(log)  # every log line: step, loss, grad_norm, step_time, peak_mem_gb
        parsed[f"{model}/s{seed}"]["settings"] = sorted(set(cfgs))
        first, last = s["first"] or {}, s["last"] or {}
        rows.append(f"| {model} | {seed} | {os.path.relpath(log, VID)} | {s['num_log_lines']} | {first.get('loss', float('nan')):.3f} (step {first.get('step')}) -> "
                    f"{last.get('loss', float('nan')):.3f} (step {last.get('step')}) | {s['median_step_time_s']:.2f} | {s['peak_mem_gb']:.1f} | "
                    f"{'; '.join(sorted(set(cfgs))) or '-'} |")
    (REP / "train_logs.json").write_text(json.dumps(parsed, indent=1))
    rows = ["从训练日志解析，结果存在 outputs/report/train_logs.json；设置来自 outputs/checkpoints/<模型>/s<种子>/train_config.json。"
            "s/步：日志行 step_time 的中位数（从第 50 步起，每行是前 50 步的平均墙钟时间）；显存：JAX 的 peak_bytes_in_use。"
            "都是 4 卡 FSDP，每台机器同时跑两个训练。", ""] + rows
    numbers["train"] = {k: {kk: v[kk] for kk in ("median_step_time_s", "peak_mem_gb", "settings")} for k, v in parsed.items()}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for k, v in parsed.items():
            xs = [c[0] for c in v["curve"]]
            ys = [c[1] for c in v["curve"]]
            ax.plot(xs, ys, label=k, lw=1)
        ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("training loss (mean of 50 steps)"); ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(REP / "train_curves.png", dpi=120)
        rows += ["", "训练曲线：outputs/report/train_curves.png（数据 outputs/report/train_logs.json）。"]
    except Exception as e:  # noqa: BLE001
        rows += ["", f"（没画出曲线：{e}）"]
    settings = []
    for name in ("M3_SETTINGS", "M3_SETTINGS_B", "M3_SETTINGS_C"):
        p = VID / "state" / name
        settings.append(f"- state/{name}：" + ("有" if p.exists() else "没有"))
    return rows + ["", "GOAL.md 第 7 节的设置文件：4 个模型都用 state/M3_SETTINGS 的默认设置（16 帧、示范这一路回传梯度），见上表最后一列。"] + settings


def main():
    D = Data()
    numbers = {"problems": D.problems, "final_steps": {f"{m}/s{s}": st for (m, s), st in D.final.items()}}
    L = ["# video_icl 汇总报告：只用人手视频做示范的 ContextFlow-π0.5（LIBERO-Ego）", "",
         "由 `scripts_A/report.py` 从 `video_icl/outputs/` 下的文件生成。表里的数是 50 次中的成功次数，方括号里是 Wilson 95% 区间（百分数）；"
         "合计是 4 个任务（每个种子 200 次）。条件的定义见 GOAL.md 8.2 / 8.3：h1 本任务人手视频 + 指令，h2 不给示范 + 指令，h3 配对任务视频 + 指令，"
         "h4 本任务视频、不给指令（主结果），h5 配对任务视频、不给指令，h6 什么都不给，h7_d1 / h7_d2 本任务的 demo_01 / demo_02、不给指令；"
         "r1–r6 同 h1–h6，视频换成机器人俯视视频。", ""]
    if D.problems:
        L += ["**读结果文件时发现的问题：**", ""] + [f"- {p}" for p in D.problems] + [""]
    con = REP / "conclusions.md"
    L += ["## 1. 结论（逐条回答 GOAL.md 第 0 节）", ""] + (con.read_text().splitlines() if con.exists() else ["（缺 outputs/report/conclusions.md）"]) + [""]
    L += ["## 2. 留出任务结果总表", ""]
    L += ["用的 checkpoint：" + "，".join(f"{m} s{s} 第 {st} 步" for (m, s), st in sorted(D.final.items())) + "。"
          "mean 行是两个种子的平均（成功次数 / 200）和合并后的 400 次。", ""]
    L += results_table(D, numbers) + [""]
    L += ["已有结果（GOAL.md 第 9 节；快照在 outputs/baselines/，来源见 outputs/baselines/SOURCES.md）：", ""]
    L += baseline_table(D, numbers) + [""]
    L += ["## 3. 配对检验（GOAL.md 8.5，双侧精确 McNemar）", "",
          "按（种子, 任务, 初始状态）配对。和已有结果比较时，已有结果的 200 次分别和每个种子配对，所以种子 42+43 那一行里它用了两次。", ""]
    L += tests(D, numbers) + [""]
    L += ["## 4. 训练任务门槛（GOAL.md 8.4）", ""] + gate_table(D, numbers) + [""]
    L += ["## 5. 离线探针（GOAL.md 8.6）", "", "MAE：前 5 步预测动作和真实动作的平均绝对误差（7 维，反归一化后）。"
          "change：和同一指令设置下用正确视频时的预测相比，前 5 步动作的平均绝对变化。查询帧是每个留出任务 3 条机器人示范 × 8 帧，各条件用同一个噪声。", ""]
    L += probe_tables(numbers) + [""]
    L += ["## 6. 训练曲线、每步时间、显存和第 7 节设置", ""] + train_section(numbers) + [""]
    L += ["## 7. 中途检查（GOAL.md 8.7，每格 10 次，不算正式结果）", ""] + mid_table(D) + [""]
    dev = REP / "deviations.md"
    L += ["## 8. 和论文、和 CF-A' 的不一致之处", ""] + (dev.read_text().splitlines() if dev.exists() else ["（缺 outputs/report/deviations.md）"]) + [""]
    (REP / "numbers.json").write_text(json.dumps(numbers, indent=1, default=str))
    (REP / "REPORT.md").write_text("\n".join(L) + "\n")
    print(f"wrote {REP / 'REPORT.md'} ({len(L)} lines), {len(D.res)} result files classified, {len(D.problems)} problems")


if __name__ == "__main__":
    main()
