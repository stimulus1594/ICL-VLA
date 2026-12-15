"""Data loading, statistics, labels and colours for the pi0.5 ICL progress report.

Reads only (nothing under these paths is written):
  icl/outputs/eval/<run>/task_XX.json        closed-loop results (49 held-out LIBERO-90 tasks x 10 trials)
  icl/outputs/offline_eval/probe/*.json       offline context probe
  icl/logs/train/*.log                         training losses
  contextflow_pi05/{PROGRESS.md,logs,outputs}  ContextFlow reproduction in progress
"""

from __future__ import annotations

import collections
import datetime as dt
import json
import math
import os
import pathlib
import re

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
ICL = ZW / "icl"
CF = ZW / "contextflow_pi05"
EVAL = ICL / "outputs" / "eval"
PROBE = ICL / "outputs" / "offline_eval" / "probe"
HERE = pathlib.Path(__file__).resolve().parent.parent  # the report directory
FIG = HERE / "figures"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"  # same font as icl/libero_icl/report.py

# ------------------------------------------------------------------------------------------------ runs and labels
# key: (label in tables/figures, short label, family, colour, hatch)
RUN_INFO = {
    "pi0_fast_libero": ("π0-FAST 基线（pi0_fast_libero，不检索）", "π0-FAST 基线", "fast", "#a63603", None),
    "ricl_run1_task": ("RICL：任务库 kNN + 插值（RICL 原设定）", "RICL 任务库 kNN+插值", "fast", "#fd8d3c", None),
    "ricl_run1_task_nointerp": ("RICL：任务库 kNN，不插值", "RICL 任务库 kNN", "fast", "#fd8d3c", None),
    "ricl_run1_5000_task": ("RICL：任务库 kNN + 插值，5000 步", "RICL 5000 步", "fast", "#fd8d3c", None),
    "ricl_run1_task_random": ("RICL：任务库随机检索", "RICL 任务库随机", "fast", "#fdbe85", None),
    "ricl_run1_shared": ("RICL：共享库 kNN（RICL-Image 设定）", "RICL 共享库 kNN", "fast", "#fd8d3c", "..."),
    "ricl_run1_shared_random": ("RICL：共享库随机检索（RICL-Random 设定）", "RICL 共享库随机", "fast", "#fdbe85", "..."),
    "pi05_libero": ("π0.5 基线（pi05_libero，不检索）", "π0.5 基线", "pi05", "#08306b", None),
    "pi05_ricl_mix_run1_task": ("v1：任务库 kNN", "v1 kNN", "pi05", "#4292c6", None),
    "pi05_ricl_mix_run1_task_random": ("v1：任务库随机检索", "v1 随机", "pi05", "#9ecae1", None),
    "pi05_ricl_mix_run1_shared": ("v1：共享库 kNN", "v1 共享库", "pi05", "#4292c6", "..."),
    "pi05_ricl_mix_run1_task_interp": ("v1：任务库 kNN + 推理时插值", "v1 kNN+插值", "pi05", "#4292c6", None),
    "pi05_ricl_mix_ac_run1_task": ("v2：任务库 kNN", "v2 kNN", "pi05", "#17a2b8", None),
    "pi05_ricl_mix_ac_run1_task_random": ("v2：任务库随机检索", "v2 随机", "pi05", "#9edae5", None),
    "pi05_ricl_mix_ac_pd_run1_task": ("v3：任务库 kNN，带指令", "v3 kNN", "pi05", "#6a51a3", None),
    "pi05_ricl_mix_ac_pd_run1_task_random": ("v3：任务库随机检索，带指令", "v3 随机", "pi05", "#bcbddc", None),
    "pi05_ricl_mix_ac_pd_run1_task_noprompt": ("v3：任务库 kNN，只给示范（不带指令）", "v3 只给示范", "pi05", "#9e9ac8", "//"),
    "knn_copy_task": ("kNN 动作复制：任务库（无模型）", "kNN 动作复制", "copy", "#2ca02c", None),
    "knn_copy_shared": ("kNN 动作复制：共享库（无模型）", "kNN 复制 共享库", "copy", "#98df8a", "..."),
}
RUNS = list(RUN_INFO)
LABEL = {k: v[0] for k, v in RUN_INFO.items()}
SHORT = {k: v[1] for k, v in RUN_INFO.items()}
FAMILY = {k: v[2] for k, v in RUN_INFO.items()}
COLOR = {k: v[3] for k, v in RUN_INFO.items()}
HATCH = {k: v[4] for k, v in RUN_INFO.items()}
BASELINE = {"fast": "pi0_fast_libero", "pi05": "pi05_libero", "copy": "pi05_libero"}

MACHINE_COLOR = {"f7nx7": "#4c72b0", "qkjhj": "#8172b3", "4l4g9": "#55a868", "5fnmt": "#937860"}
MACHINE_NAME = {
    "f7nx7": "t-20261118181804-f7nx7",
    "qkjhj": "t-20261126001512-qkjhj",
    "4l4g9": "t-20261126001552-4l4g9",
    "5fnmt": "t-20261124024819-5fnmt",
}


def utc(ts: float) -> dt.datetime:
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).replace(tzinfo=None)


def T(s: str) -> dt.datetime:
    """'11-25 15:35' -> datetime in 2026 (UTC)."""
    return dt.datetime.strptime("2026-" + s, "%Y-%m-%d %H:%M")


# ------------------------------------------------------------------------------------------------ closed loop
def load_run(name: str) -> dict[int, dict]:
    out = {}
    for f in sorted((EVAL / name).glob("task_*.json")):
        r = json.loads(f.read_text())
        out[r["task_id"]] = r
    return out


R = {n: load_run(n) for n in RUNS}
TASKS = sorted(R["pi05_libero"])
for _n in RUNS:
    assert sorted(R[_n]) == TASKS, f"{_n}: {len(R[_n])} tasks, expected {len(TASKS)}"
TRIALS = {n: {(t, tr["init_state"]): bool(tr["success"]) for t in TASKS for tr in R[n][t]["trials"]} for n in RUNS}
PROMPT = {t: R["pi05_libero"][t]["prompt"] for t in TASKS}
SCENE = {t: re.match(r"(.*?SCENE\d+)_", R["pi05_libero"][t]["task_name"]).group(1) for t in TASKS}
EARLY_V2 = load_run("pi05_ricl_mix_ac_2000_task_2trials")  # v2 step 2000, init states 0-1 only


def succ(n: str, tasks=None) -> int:
    return sum(R[n][t]["num_success"] for t in (TASKS if tasks is None else tasks))


def trials(n: str, tasks=None) -> int:
    return sum(R[n][t]["num_trials"] for t in (TASKS if tasks is None else tasks))


def tasks_with_success(n: str) -> int:
    return sum(R[n][t]["num_success"] > 0 for t in TASKS)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def binom_p(a: int, b: int) -> float:
    """Two-sided exact McNemar / sign test."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def paired(a: str, b: str, tasks=None) -> tuple[int, int, float]:
    """(only a succeeds, only b succeeds, p) over the same (task, init state) trials."""
    A, B = TRIALS[a], TRIALS[b]
    keys = [k for k in A if tasks is None or k[0] in tasks]
    x = sum(A[k] and not B[k] for k in keys)
    y = sum(B[k] and not A[k] for k in keys)
    return x, y, binom_p(x, y)


def fmt_p(p: float) -> str:
    if p >= 0.1:
        return f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}e{int(e)}"


def same_task_fraction(n: str) -> tuple[float, int]:
    same = tot = 0
    for t in TASKS:
        for tr in R[n][t]["trials"]:
            for step in tr["retrieval"]:
                for e in step["retrieved"]:
                    tot += 1
                    same += e[0] == t
    return (same / tot if tot else float("nan")), tot


def eval_window(name: str) -> tuple[dt.datetime, dt.datetime, str]:
    """(first claim, last result, machine) of an eval directory."""
    d = EVAL / name
    claims = list(d.glob("task_*.claim"))
    results = list(d.glob("task_*.json"))
    hosts = collections.Counter()
    for c in claims:
        txt = c.read_text().split()
        if txt:
            hosts[txt[0].split("-")[2]] += 1
    t0 = min(os.path.getmtime(c) for c in claims) if claims else min(os.path.getmtime(r) for r in results)
    t1 = max(os.path.getmtime(r) for r in results)
    return utc(t0), utc(t1), hosts.most_common(1)[0][0] if hosts else "?"


# ------------------------------------------------------------------------------------------------ offline probe
def probe(name: str) -> dict | None:
    p = PROBE / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


# label, kNN context, random frames of the task, other task's demos (kNN)
PROBE_SETS = [
    ("RICL（π0-FAST）", "ricl_knn", "ricl_random", "ricl_other_task"),
    ("v1", "pi05_ricl_mix_knn", "pi05_ricl_mix_random", "pi05_ricl_mix_other_task"),
    ("v2 · 1000 步", "pi05_ricl_mix_ac_1000_knn", "pi05_ricl_mix_ac_1000_random", "pi05_ricl_mix_ac_1000_other_task"),
    ("v2 · 2000 步", "pi05_ricl_mix_ac_2000_knn", "pi05_ricl_mix_ac_2000_random", "pi05_ricl_mix_ac_2000_other_task"),
    ("v2 · 5000 步", "pi05_ricl_mix_ac_5000_knn", "pi05_ricl_mix_ac_5000_random", "pi05_ricl_mix_ac_5000_other_task"),
    ("v2 · 最终", "pi05_ricl_mix_ac_knn", "pi05_ricl_mix_ac_random", "pi05_ricl_mix_ac_other_task"),
    ("v3 · 5000 步 · 带指令", "pi05_ricl_mix_ac_pd_5000_knn", "pi05_ricl_mix_ac_pd_5000_random",
     "pi05_ricl_mix_ac_pd_5000_other_task"),
    ("v3 · 5000 步 · 不带指令", "pi05_ricl_mix_ac_pd_5000_knn_noprompt", "pi05_ricl_mix_ac_pd_5000_random_noprompt",
     "pi05_ricl_mix_ac_pd_5000_other_task_noprompt"),
    ("v3 · 最终 · 带指令", "pi05_ricl_mix_ac_pd_knn", "pi05_ricl_mix_ac_pd_random", "pi05_ricl_mix_ac_pd_other_task"),
    ("v3 · 最终 · 不带指令", "pi05_ricl_mix_ac_pd_knn_noprompt", "pi05_ricl_mix_ac_pd_random_noprompt",
     "pi05_ricl_mix_ac_pd_other_task_noprompt"),
    ("kNN 动作复制（无模型）", "knn_copy", "knn_copy_random", "knn_copy_other_task"),
]
PROBE_NOCTX = [("π0-FAST 基线（无上下文）", "pi0_fast_libero"), ("π0.5 基线（无上下文）", "pi05_libero")]


def probe_row(label, kn, rn, on) -> dict:
    k, r, o = probe(kn), probe(rn), probe(on)
    tasks = sorted(k["per_task"], key=int)
    lr = sum(k["per_task"][t] < r["per_task"][t] for t in tasks)
    lo = sum(k["per_task"][t] < o["per_task"][t] for t in tasks)
    n = len(tasks)
    return {"label": label, "knn": k["mean"], "random": r["mean"], "other": o["mean"], "n": n,
            "gap_random": r["mean"] - k["mean"], "gap_other": o["mean"] - k["mean"],
            "knn_lt_random": lr, "p_random": binom_p(lr, n - lr), "knn_lt_other": lo, "p_other": binom_p(lo, n - lo)}


PROBE_ROWS = [probe_row(*s) for s in PROBE_SETS]
PROBE_BY_LABEL = {r["label"]: r for r in PROBE_ROWS}


# ------------------------------------------------------------------------------------------------ training logs
def parse_loss(path: pathlib.Path) -> tuple[list[int], list[float]]:
    d = {}
    for m in re.finditer(r"Step (\d+): grad_norm=[-0-9.e+naif]+, loss=([-0-9.e+]+)", path.read_text(errors="ignore")):
        d[int(m.group(1))] = float(m.group(2))  # a restarted run overwrites the steps of an earlier attempt
    steps = sorted(d)
    return steps, [d[s] for s in steps]


TRAIN_LOGS = {
    "RICL（π0-FAST）": ICL / "logs/train/ricl_run1.log",
    "v1": ICL / "logs/train/pi05_libero_ricl_mix_run1.log",
    "v2": ICL / "logs/train/pi05_libero_ricl_mix_ac_run1.log",
    "v3": ICL / "logs/train/pi05_libero_ricl_mix_ac_pd_run1.log",
}

# Training windows (UTC), from the first/last timestamps of the training logs and the scheduler logs
# (icl/logs/v2_jobs_*.log, icl/logs/v3_jobs_*.log).
TRAIN_WINDOWS = [
    ("RICL 训练（π0-FAST，10k 步）", [(T("11-23 20:26"), T("11-24 07:53"), "f7nx7", False)]),
    ("v1 训练（10k 步）", [(T("11-24 10:50"), T("11-24 17:56"), "f7nx7", False)]),
    ("v2 训练（10k 步）", [(T("11-25 05:15"), T("11-25 15:34"), "f7nx7", False)]),
    ("v3 训练（10k 步）", [(T("11-25 18:32"), T("11-25 18:43"), "qkjhj", False),
                          (T("11-25 19:51"), T("11-26 03:03"), "qkjhj", False)]),
]
EVENTS = [
    (T("11-25 15:35"), "f7nx7 上的后续任务被 kill", "#d62728"),
    (T("11-25 18:25"), "在 qkjhj 上重启", "#2ca02c"),
]


# ------------------------------------------------------------------------------------------------ ContextFlow
def cf_milestones() -> list[tuple[dt.datetime, str]]:
    out = []
    for line in (CF / "PROGRESS.md").read_text().splitlines():
        m = re.match(r"^## (\d{4}-\d\d-\d\d \d\d:\d\d)(?::\d\d)? (.*)$", line)
        if m:
            out.append((dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M"), m.group(2).strip()))
    return out


def cf_b0_progress() -> dict:
    log = CF / "logs" / "train_b0.log"
    text = log.read_text(errors="ignore")
    steps, losses = parse_loss(log)
    prog = re.findall(r"^(\d\d:\d\d:\d\d)\.\d+ \[I\] Progress on: ([0-9.]+)kit/([0-9.]+)kit", text, flags=re.M)
    mtime = utc(os.path.getmtime(log))
    # Time of day -> datetime: walk back from the last line (written just before the log's mtime), one day per wrap.
    times, day = [], dt.datetime.combine(mtime.date(), dt.time())
    for hhmmss, _, _ in reversed(prog):
        t = dt.datetime.combine(day.date(), dt.datetime.strptime(hhmmss, "%H:%M:%S").time())
        if (times and t > times[-1]) or (not times and t > mtime + dt.timedelta(minutes=5)):
            day -= dt.timedelta(days=1)
            t -= dt.timedelta(days=1)
        times.append(t)
    times.reverse()
    done = [float(d) * 1000 for _, d, _ in prog]
    total = int(round(float(prog[-1][2]) * 1000))
    last = times[-1]
    j = next(i for i, t in enumerate(times) if t >= last - dt.timedelta(minutes=30))  # rate over the last 30 minutes
    rate = (last - times[j]).total_seconds() / max(done[-1] - done[j], 1.0)
    eta = last + dt.timedelta(seconds=rate * (total - done[-1]))
    return {"steps": steps, "losses": losses, "progress_step": int(round(done[-1])), "total": total, "rate": rate,
            "last": last, "eta": eta, "last_step": steps[-1], "last_loss": losses[-1]}


def cf_step2000_check() -> list[dict]:
    splits = json.loads((CF / "data" / "splits.json").read_text())
    names = {(v["suite"], v["suite_task_id"]): k for k, v in splits["train_eval_tasks"].items()}
    out = []
    for f in sorted((CF / "outputs" / "eval" / "b0_step2000_check").glob("*/task_*.json")):
        r = json.loads(f.read_text())
        out.append({"name": names.get((r["suite"], r["task_id"]), f"{r['suite']}:{r['task_id']}"),
                    "prompt": r["prompt"], "succ": r["num_success"], "n": r["num_trials"]})
    return sorted(out, key=lambda x: x["name"])
