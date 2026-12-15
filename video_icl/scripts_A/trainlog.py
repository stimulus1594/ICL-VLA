"""Parse contextflow.train logs ("Step N: grad_norm=..., loss=..., param_norm=..., step_time=..., peak_mem_gb=...").

  python trainlog.py smoke   -> outputs/report/m3_smoke_vid_a.json (A-M3 criteria), exit 1 if a criterion fails
  python trainlog.py summary LOG [LOG ...] -> json summary per log (loss curve, median step time, peak memory)
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys

VID = pathlib.Path(os.environ.get("VID_ROOT", "/high_perf_store3/users/fuhu/zero-wam/video_icl"))
STEP = re.compile(r"Step (\d+): (.*)")


def parse(log) -> list[dict]:
    rows = []
    for line in open(log, errors="replace"):
        m = STEP.search(line)
        if not m:
            continue
        d = {"step": int(m.group(1))}
        for kv in m.group(2).split(","):
            k, _, v = kv.strip().partition("=")
            try:
                d[k] = float(v)
            except ValueError:
                pass
        rows.append(d)
    # a resumed run repeats steps: keep the last occurrence of every step
    last = {r["step"]: r for r in rows}
    return [last[s] for s in sorted(last)]


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


def summary(log) -> dict:
    rows = parse(log)
    text = open(log, errors="replace").read()
    times = [r["step_time"] for r in rows if "step_time" in r and r["step"] >= 50]
    return {
        "log": str(log),
        "num_log_lines": len(rows),
        "first": rows[0] if rows else None,
        "last": rows[-1] if rows else None,
        "median_step_time_s": median(times),
        "peak_mem_gb": max((r.get("peak_mem_gb", 0) for r in rows), default=None),
        "oom": "RESOURCE_EXHAUSTED" in text or "Out of memory" in text,
        "nan": any(r.get("loss") != r.get("loss") for r in rows),
        "curve": [(r["step"], r.get("loss")) for r in rows],
    }


def smoke() -> int:
    out = {"runs": {}}
    ok = True
    for exp in ("smoke", "smoke_s43"):
        s = summary(VID / "logs" / "vid_a" / "smoke" / f"train_{exp}.log")
        rows = parse(VID / "logs" / "vid_a" / "smoke" / f"train_{exp}.log")  # log lines at steps 0, 50, ..., 250
        first = rows[0]["loss"] if rows else float("nan")
        last = sum(r["loss"] for r in rows[-2:]) / max(1, len(rows[-2:]))
        ck = VID / "outputs" / "checkpoints" / "vid_a" / exp / "299" / "params"
        crit = {
            "checkpoint_299": ck.exists(),
            "loss_drops_by_half": bool(rows) and last < 0.5 * first,
            "step_time_le_5s": s["median_step_time_s"] is not None and s["median_step_time_s"] <= 5.0,
            "no_oom": not s["oom"],
            "no_nan": not s["nan"],
        }
        s.update({"loss_step0": first, "loss_last2_mean": last, "criteria": crit})
        out["runs"][exp] = s
        ok &= all(crit.values())
    episodes = {}
    for c in ("h1", "h4"):
        p = VID / "outputs" / "eval" / "vid_a" / "smoke" / c / "libero_spatial" / "task_03.json"
        if p.exists():
            r = json.loads(p.read_text())
            episodes[c] = {"file": str(p), "num_trials": r["num_trials"], "success": r["num_success"],
                           "steps": r["trials"][0]["steps"], "seconds": r["trials"][0]["seconds"], "demo": r["demo"]}
        else:
            episodes[c] = None
    out["closed_loop_S1_episode"] = episodes
    ok &= all(v is not None and v["num_trials"] == 1 for v in episodes.values())
    out["ok"] = bool(ok)
    dst = VID / "outputs" / "report" / "m3_smoke_vid_a.json"
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))
    for exp, s in out["runs"].items():
        print(exp, {k: s[k] for k in ("loss_step0", "loss_last2_mean", "median_step_time_s", "peak_mem_gb", "criteria")})
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        sys.exit(smoke())
    print(json.dumps([summary(p) for p in sys.argv[2:]], indent=1))
