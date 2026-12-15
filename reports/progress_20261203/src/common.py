"""Paths, colours and small readers shared by collect.py, figs.py and make_report.py (progress report, 2026-12-03).

Everything here only reads files of the other projects; the report writes only into its own directory.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent.parent  # the report directory
FIG = HERE / "figures"
ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
LL = ZW / "libero_latent"
CP = ZW / "cappro"
RL = ZW / "relayout"
LT = ZW / "layout_test"
CFO = ZW / "cf_official"
CRITIC = ZW / "critic"
E51 = ZW / "latent_e51"
PLAN = ZW / "embodied_icl/ICML2027_PLAN.md"
SUBTASK_REPORT = ZW / "reports/libero_subtask_labels_20261203"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"

# status colours (dashboard, Gantt)
C_DONE, C_RUN, C_PLAN, C_WAIT, C_FAIL = "#2e8b57", "#3b7dd8", "#b8c7dd", "#e0a030", "#cc4444"
C_GREY = "#bbbbbb"
LINE_A, LINE_B, LINE_T = "#6a4c93", "#1f77b4", "#7f7f7f"


def rel(p) -> str:
    """Path relative to zero-wam, for the source lists."""
    p = pathlib.Path(p)
    try:
        return str(p.relative_to(ZW))
    except ValueError:
        return str(p)


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, microsecond=0)


def _hms(s: str) -> dt.timedelta:
    """tqdm durations: 'MM:SS', 'H:MM:SS' or 'N day(s), H:MM:SS'."""
    days = 0
    m = re.match(r"(\d+) days?, (.*)", s)
    if m:
        days, s = int(m.group(1)), m.group(2)
    parts = [int(x) for x in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, mi, se = parts
    return dt.timedelta(days=days, hours=h, minutes=mi, seconds=se)


TQDM = re.compile(r"^(\d\d):(\d\d):(\d\d)\.\d+ \[I\] Progress on: ([\d.]+)(k?)it/([\d.]+)(k?)it rate:([\d.]+)s/it "
                  r"remaining:([^ ]+(?: days?, [^ ]+)?) elapsed:([^ ]+(?: days?, [^ ]+)?) ")
STEP_LOSS = re.compile(r"^Step (\d+): (.*)$")


def log_date(path) -> dt.date:
    return dt.datetime.fromtimestamp(pathlib.Path(path).stat().st_mtime, dt.timezone.utc).date()


def tail_lines(path, nbytes: int = 400_000) -> list[str]:
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - nbytes))
        data = f.read().decode("utf-8", "replace")
    return data.replace("\r", "\n").split("\n")


def tqdm_status(path) -> dict:
    """Last tqdm progress line of a training log: step, total, s/step, ETA and start (UTC). The log lines carry only
    the time of day; the date is the log file's modification date (the logs are written every few seconds)."""
    day = log_date(path)
    last = None
    for line in tail_lines(path):
        m = TQDM.match(line)
        if m:
            last = m
    if last is None:
        return {}
    hh, mm, ss = (int(last.group(i)) for i in (1, 2, 3))
    ts = dt.datetime.combine(day, dt.time(hh, mm, ss))
    mtime = dt.datetime.fromtimestamp(pathlib.Path(path).stat().st_mtime, dt.timezone.utc).replace(tzinfo=None)
    if ts > mtime + dt.timedelta(minutes=5):  # the line is from before midnight
        ts -= dt.timedelta(days=1)
    k = lambda v, u: float(v) * (1000 if u == "k" else 1)  # noqa: E731
    step, total = k(last.group(4), last.group(5)), k(last.group(6), last.group(7))
    # the exact step from the last "Step N:" line (tqdm rounds to 0.1k)
    for line in reversed(tail_lines(path)):
        m = STEP_LOSS.match(line)
        if m:
            step = max(step, int(m.group(1)))
            break
    remaining, elapsed = _hms(last.group(9)), _hms(last.group(10))
    return {"log": rel(path), "time_utc": ts.isoformat(sep=" "), "step": int(step), "total": int(total),
            "s_per_step": float(last.group(8)), "eta_utc": (ts + remaining).isoformat(sep=" "),
            "start_utc": (ts - elapsed).isoformat(sep=" "), "fraction": step / total}


def step_metrics(path, key: str = "loss") -> list[tuple[int, float]]:
    """(step, value) of every 'Step N: k=v, ...' line of a log."""
    out = []
    with open(path, errors="replace") as f:
        for line in f.read().replace("\r", "\n").split("\n"):
            m = STEP_LOSS.match(line)
            if not m:
                continue
            kv = dict(x.split("=", 1) for x in m.group(2).split(", ") if "=" in x)
            if key in kv:
                try:
                    out.append((int(m.group(1)), float(kv[key])))
                except ValueError:
                    pass
    return out


def jsonl_metric(path, key: str) -> list[tuple[int, float]]:
    out = []
    for line in pathlib.Path(path).read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if key in d:
            out.append((int(d["step"]), float(d[key])))
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))
