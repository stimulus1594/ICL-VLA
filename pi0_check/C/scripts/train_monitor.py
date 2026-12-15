"""Training monitor of pi0_check C (GOAL_C.md 3.4; copied from pi0_check/B/scripts/train_monitor.py, f091566, with the
pi0_check/C paths and run): parses logs/train_<config>.log (the "Step N: grad_norm=.., loss=..,
param_norm=.." lines that contextflow.train prints every 50 steps, each the mean of the last 50 steps, and tqdm's s/it),
and writes logs/train_monitor.json: per 1000 steps the mean of the logged losses in [k*1000, (k+1)*1000), the last
logged step, the median s/step, the ETA, the checkpoints on disk. A non-finite loss or grad_norm is flagged ("nan").
Divergence flag: after step 2000, a 1000-step mean loss above the mean of the first 1000 steps.
With --stop_on_nan the training process of a flagged run is sent SIGTERM (GOAL_C.md 7: stop and ask).

  python scripts/train_monitor.py [--loop 300] [--stop_on_nan]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import signal
import subprocess
import time

PCC = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/pi0_check/C")
RUNS = {"pc_b0_32": "run"}
STEP = re.compile(r"Step (\d+): grad_norm=([^,]+), loss=([^,]+), param_norm=(\S+)")
RATE = re.compile(r"([0-9.]+)s/it")


def parse(cfg: str) -> dict:
    log = PCC / "logs" / f"train_{cfg}.log"
    out = {"log": str(log), "exists": log.exists()}
    if not log.exists():
        return out
    text = log.read_text(errors="replace")
    rows = [(int(s), float(g), float(l), float(p)) for s, g, l, p in STEP.findall(text)]
    rates = [float(x) for x in RATE.findall(text)]
    out["last_step"] = rows[-1][0] if rows else None
    out["nan"] = any(not (math.isfinite(g) and math.isfinite(l)) for _, g, l, _ in rows)
    per_k = {}
    for s, g, l, p in rows:
        per_k.setdefault(s // 1000, []).append((l, g))
    out["loss_per_1000"] = {f"{k * 1000}-{k * 1000 + 999}": {"mean_loss": round(sum(x[0] for x in v) / len(v), 4),
                                                            "mean_grad_norm": round(sum(x[1] for x in v) / len(v), 4),
                                                            "n_logs": len(v)} for k, v in sorted(per_k.items())}
    if rows:
        out["step0"] = {"loss": rows[0][2], "grad_norm": rows[0][1], "param_norm": rows[0][3]}
        out["last"] = {"step": rows[-1][0], "loss": rows[-1][2], "grad_norm": rows[-1][1]}
    first = per_k.get(0)
    out["diverged"] = bool(first) and any(k >= 2 and sum(x[0] for x in v) / len(v) > sum(x[0] for x in first) / len(first)
                                          for k, v in per_k.items())
    if rates:
        tail = sorted(rates[-200:])
        med = tail[len(tail) // 2]
        out["median_s_per_step_recent"] = med
        if out["last_step"] is not None:
            out["eta_hours"] = round((29_999 - out["last_step"]) * med / 3600, 2)
    ck = PCC / "outputs" / "checkpoints" / cfg / RUNS[cfg]
    out["checkpoints"] = sorted(int(p.name) for p in ck.iterdir() if p.name.isdigit()) if ck.exists() else []
    out["done_line"] = "Waiting for checkpoint manager to finish" in text
    return out


def pids(cfg: str) -> list[int]:
    r = subprocess.run(["pgrep", "-f", f"contextflow.train --config {cfg} --exp_name {RUNS[cfg]}"], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()]


def once(stop_on_nan: bool) -> dict:
    res = {"time_utc": time.strftime("%F %T", time.gmtime()), "runs": {}}
    for cfg in RUNS:
        r = parse(cfg)
        r["pids"] = pids(cfg)
        if stop_on_nan and r.get("nan") and r["pids"]:
            for pid in r["pids"]:
                os.kill(pid, signal.SIGTERM)
            r["stopped"] = f"SIGTERM to {r['pids']} at {res['time_utc']} (non-finite loss)"
            (PCC / "logs" / f"ALERT_{cfg}_nan").write_text(r["stopped"] + "\n")
        if r.get("diverged"):
            (PCC / "logs" / f"ALERT_{cfg}_diverged").write_text(json.dumps(r["loss_per_1000"], indent=0) + "\n")
        res["runs"][cfg] = r
    (PCC / "logs" / "train_monitor.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--loop", type=int, default=0, help="seconds between checks; 0 = once")
    p.add_argument("--stop_on_nan", action="store_true")
    a = p.parse_args()
    while True:
        res = once(a.stop_on_nan)
        if not a.loop:
            print(json.dumps(res, indent=1))
            return
        if all(not r["pids"] and r.get("done_line") for r in res["runs"].values()):
            return
        time.sleep(a.loop)


if __name__ == "__main__":
    main()
