"""Machine D helpers for summary_D.md / REPORT_D.md: load closed-loop result files, Wilson intervals, two-sided exact
McNemar tests on (task, init state) pairs, and contextflow.train log parsing.

A result file (task_XX.json of libero_icl.eval_libero / eicl.cf_colorspace_eval) is classified by its own content:
the condition from (args.demo, args.demo_index, args.no_prompt), the task from (suite, task_id), plus args.config,
args.checkpoint and the number of trials.
"""

from __future__ import annotations

import glob
import json
import math
import os
import pathlib
import re

VID = pathlib.Path(os.environ.get("VID_ROOT", "/high_perf_store3/users/fuhu/zero-wam/video_icl"))
HELD = ["S1", "S2", "O1", "O2"]
TRAIN = ["TS1", "TS2", "TO1", "TO2"]
TASKS = {("libero_spatial", 3): "S1", ("libero_spatial", 8): "S2", ("libero_object", 7): "O1", ("libero_object", 5): "O2",
         ("libero_spatial", 6): "TS1", ("libero_spatial", 4): "TS2", ("libero_object", 9): "TO1", ("libero_object", 4): "TO2"}
H_CONDS = ["h1", "h2", "h3", "h4", "h5", "h6", "h7_d1", "h7_d2"]
COND_TEXT = {"h1": "task's video + instruction", "h2": "no demo + instruction", "h3": "paired task's video + instruction",
             "h4": "task's video, no instruction", "h5": "paired task's video, no instruction",
             "h6": "no demo, no instruction", "h7_d1": "task's demo_01, no instruction",
             "h7_d2": "task's demo_02, no instruction"}


def cond_of(a: dict) -> str | None:
    demo, k, np_ = a.get("demo"), int(a.get("demo_index", 0) or 0), int(a.get("no_prompt", 0) or 0)
    if demo == "human" and k in (1, 2):
        return f"h7_d{k}" if np_ else None
    return {("human", 0): "h1", ("none", 0): "h2", ("human_mismatch", 0): "h3", ("human", 1): "h4",
            ("human_mismatch", 1): "h5", ("none", 1): "h6"}.get((demo, np_))


def load_dir(root) -> tuple[dict, list[str]]:
    """{(cond, task): result dict} of every task_*.json under root, and a list of problems (unclassifiable files,
    duplicates, mixed configs or checkpoints)."""
    out, problems, seen = {}, [], set()
    for f in sorted(glob.glob(str(pathlib.Path(root) / "**" / "task_*.json"), recursive=True)):
        r = json.load(open(f))
        a = r.get("args", {})
        cond, task = cond_of(a), TASKS.get((r.get("suite"), r.get("task_id")))
        if cond is None or task is None:
            problems.append(f"{f}: cannot classify (demo {a.get('demo')}, suite {r.get('suite')}, task {r.get('task_id')})")
            continue
        if (cond, task) in out:
            problems.append(f"{f}: duplicate of {out[(cond, task)]['_file']}")
            continue
        r["_file"] = f
        out[(cond, task)] = r
        seen.add((a.get("config"), os.path.normpath(a.get("checkpoint", ""))))
    if len(seen) > 1:
        problems.append(f"{root}: several (config, checkpoint): {sorted(seen)}")
    return out, problems


def successes(r: dict) -> dict[int, bool]:
    return {int(t["init_state"]): bool(t["success"]) for t in r["trials"]}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cell(k: int | None, n: int | None, pct: bool = False) -> str:
    if k is None or not n:
        return "-"
    lo, hi = wilson(k, n)
    if pct:
        return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"{k}/{n} [{100 * lo:.0f}, {100 * hi:.0f}]"


def mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b (only first) and c (only second)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(res1: dict, res2: dict, c1: str, c2: str, tasks=HELD) -> dict | None:
    """Pairs (task, init state) of condition c1 in res1 and c2 in res2; None when a file is missing."""
    both = only1 = only2 = neither = 0
    for t in tasks:
        if (c1, t) not in res1 or (c2, t) not in res2:
            return None
        s1, s2 = successes(res1[(c1, t)]), successes(res2[(c2, t)])
        if set(s1) != set(s2):
            return None
        for i in s1:
            x, y = s1[i], s2[i]
            both += x and y
            only1 += x and not y
            only2 += y and not x
            neither += not x and not y
    return {"pairs": both + only1 + only2 + neither, "first": both + only1, "second": both + only2, "both": both,
            "only_first": only1, "only_second": only2, "neither": neither, "p": mcnemar(only1, only2)}


def fmt_p(p: float) -> str:
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"


STEP = re.compile(r"Step (\d+): (.*)")


def parse_trainlog(log) -> dict:
    """Step rows of a contextflow.train log (a resumed run repeats steps: the last occurrence wins), the launch lines
    of logs/D/scripts/launch_train.sh, and per-segment step times (the first logged step of a segment includes the
    compilation and is left out of the step-time statistics)."""
    text = open(log, errors="replace").read().replace("\r", "\n")
    rows, launches, seg, first_of_seg = [], [], 0, set()
    new_seg = True
    launch = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d .*\b(launch|start)\b")
    for line in text.splitlines():
        if launch.match(line):
            launches.append(line.strip())
            seg += 1
            new_seg = True
            continue
        m = STEP.match(line.strip())
        if not m:
            continue
        d = {"step": int(m.group(1)), "segment": seg}
        for kv in m.group(2).split(","):
            k, _, v = kv.strip().partition("=")
            try:
                d[k] = float(v)
            except ValueError:
                pass
        if new_seg or (rows and d["step"] <= rows[-1]["step"]):  # a restart without a launch line
            first_of_seg.add(len(rows))
            new_seg = False
        rows.append(d)
    times = [r["step_time"] for i, r in enumerate(rows) if i not in first_of_seg and "step_time" in r]
    last = {r["step"]: r for r in rows}
    steps = [last[s] for s in sorted(last)]
    times_sorted = sorted(times)
    med = times_sorted[len(times_sorted) // 2] if times_sorted else None
    return {"log": str(log), "launches": launches, "rows": steps, "step_time_median": med,
            "step_time_p10": times_sorted[len(times_sorted) // 10] if times_sorted else None,
            "step_time_p90": times_sorted[(9 * len(times_sorted)) // 10] if times_sorted else None,
            "peak_mem_gb_max": max((r.get("peak_mem_gb", 0.0) for r in steps), default=None)}
