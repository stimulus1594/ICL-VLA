"""Training records and watch (pi0_check GOAL.md 3.5, 8 A-M2). Plain Python (no openpi import); any env.

  python -m pc_monitor speed [--exp speed]
      s/step and GPU memory of the 200-step speed runs from outputs/train/<config>/<exp>/{steps,metrics}.jsonl
      -> outputs/train/speed_<exp>.json
  python -m pc_monitor watch [--exp run] [--interval 300]
      every interval: for each config, every new multiple of 1000 steps in metrics.jsonl gets one line in PROGRESS.md
      (loss logged at that step = mean of the last 100 steps, mean of the 10 logged values of the 1000-step window,
      grad_norm, s/step of the window, ETA); alerts (PROGRESS.md and outputs/train/ALERTS.md) for a NaN / inf loss, a
      window mean above twice the previous window's (after step 2000), a training process that died before its last
      step, no new step for 30 minutes; once an hour the LeRobot dataset check (nothing under meta/ or data/ newer than
      the reference time) and the size of $PC (alert above 900 GB). Exits when both trainings have finished.
  python -m pc_monitor curve [--exp run]
      outputs/train/<config>/<exp>/loss_1000.json: the per-1000-step table of the watch lines, recomputed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import socket
import statistics
import subprocess
import time

PA = pathlib.Path(__file__).resolve().parents[1]
PC = PA.parent
CONFIGS = ("pc_a32", "pc_a40")
LEROBOT = pathlib.Path("/high_perf_store3/users/fuhu/.cache/huggingface/lerobot/physical-intelligence/libero")
LEROBOT_REF = "2026-12-04 16:00:00 UTC"  # before this task's first process
SIZE_LIMIT_GB = 900


def utc(t: float | None = None) -> str:
    return time.strftime("%F %T", time.gmtime(t))


def read_jsonl(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line being written
    return out


def run_dir(cfg: str, exp: str) -> pathlib.Path:
    return PA / "outputs" / "train" / cfg / exp


def pid_alive(pid: int | None) -> bool:
    return pid is not None and pathlib.Path(f"/proc/{pid}").exists()


def cmd_speed(args) -> None:
    res = {"host": socket.gethostname(), "time_utc": utc(), "exp": args.exp, "configs": {}}
    for cfg in CONFIGS:
        d = run_dir(cfg, args.exp)
        steps = read_jsonl(d / "steps.jsonl")
        metrics = read_jsonl(d / "metrics.jsonl")
        if len(steps) < 3:
            continue
        t = {s["step"]: s["time"] for s in steps}
        pairs = [(a, b) for a, b in zip(sorted(t), sorted(t)[1:]) if a >= 20]
        per = [(t[b] - t[a]) / (b - a) for a, b in pairs]
        first, last = min(s for s in t if s >= 20), max(t)
        mem = [m for r in metrics for m in r.get("memory", [])]
        res["configs"][cfg] = {
            "steps_recorded": sorted(t), "s_per_step_mean": round((t[last] - t[first]) / (last - first), 3),
            "s_per_step_median_10": round(statistics.median(per), 3), "from_step": first, "to_step": last,
            "peak_bytes_in_use_max": max((m.get("peak_bytes_in_use") or 0) for m in mem) if mem else None,
            "bytes_limit": max((m.get("bytes_limit") or 0) for m in mem) if mem else None,
            "loss": {r["step"]: r.get("loss") for r in metrics},
            "eta_30k_hours": round(30_000 * (t[last] - t[first]) / (last - first) / 3600, 1),
        }
    out = PA / "outputs" / "train" / f"speed_{args.exp}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def windows(metrics: list[dict]) -> list[dict]:
    """One row per multiple of 1000 that has a logged step."""
    by = {r["step"]: r for r in metrics if r.get("step") is not None}
    rows = []
    for k in sorted(s for s in by if s % 1000 == 0 and s > 0):
        win = [by[s] for s in sorted(by) if k - 1000 < s <= k]
        prev = by.get(k - 1000)
        losses = [r["loss"] for r in win if isinstance(r.get("loss"), float)]
        rows.append({
            "step": k, "utc": by[k]["utc"], "loss": by[k].get("loss"), "grad_norm": by[k].get("grad_norm"),
            "window_mean_loss": sum(losses) / len(losses) if losses else None, "window_logs": len(win),
            "s_per_step": (by[k]["time"] - prev["time"]) / 1000 if prev else None,
        })
    return rows


def cmd_curve(args) -> None:
    for cfg in CONFIGS:
        d = run_dir(cfg, args.exp)
        rows = windows(read_jsonl(d / "metrics.jsonl"))
        (d / "loss_1000.json").write_text(json.dumps(rows, indent=1))
        print(cfg, len(rows), "rows ->", d / "loss_1000.json")


def append_progress(lines: list[str], header: str | None = None) -> None:
    with open(PA / "PROGRESS.md", "a") as f:
        if header:
            f.write(f"\n## {header}\n")
        for line in lines:
            f.write(f"- {line}\n")


def alert(msg: str) -> None:
    line = f"{utc()} ALERT {msg}"
    with open(PA / "outputs" / "train" / "ALERTS.md", "a") as f:
        f.write(f"- {line}\n")
    append_progress([f"**ALERT** {msg} ({utc()})"])
    print(line, flush=True)


def lerobot_check() -> list[str]:
    r = subprocess.run(["find", "-L", str(LEROBOT / "meta"), str(LEROBOT / "data"), "-newermt", LEROBOT_REF],
                       capture_output=True, text=True, timeout=600)
    return [x for x in r.stdout.splitlines() if x.strip()]


def pc_size_gb() -> float:
    r = subprocess.run(["du", "-s", "--block-size=1", str(PC)], capture_output=True, text=True, timeout=3600)
    try:
        return int(r.stdout.split()[0]) / 1e9
    except (IndexError, ValueError):
        return float("nan")


def cmd_watch(args) -> None:
    state_path = PA / "outputs" / "train" / f"monitor_state_{args.exp}.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"reported": {}, "alerts": []}
    last_hourly = 0.0
    append_progress([f"watch started (pid {os.getpid()}, interval {args.interval} s, exp {args.exp})"],
                    header=f"{utc()} M2 training watch (auto: lib/pc_monitor.py, {socket.gethostname()})")
    while True:
        finished = []
        for cfg in CONFIGS:
            d = run_dir(cfg, args.exp)
            info = json.loads((d / "info.json").read_text()) if (d / "info.json").exists() else {}
            total = info.get("num_train_steps", 30_000)
            pid = info.get("pid")
            resume = d / "info_resume.json"
            if resume.exists():
                pid = json.loads(resume.read_text()).get("pid", pid)
            metrics = read_jsonl(d / "metrics.jsonl")
            steps = read_jsonl(d / "steps.jsonl")
            log = PA / "logs" / "train" / f"{cfg}_{args.exp}.log"
            done = log.exists() and f"[pc_train] done {cfg}/{args.exp}" in log.read_text()[-5000:]
            rep = set(state["reported"].get(cfg, []))
            for row in windows(metrics):
                if row["step"] in rep:
                    continue
                last_t = metrics[-1]["time"] if metrics else time.time()
                eta = (total - row["step"]) * row["s_per_step"] / 3600 if row["s_per_step"] else None
                append_progress([
                    f"{row['utc']} {cfg} step {row['step']}: loss {row['loss']:.4f} (mean of the window "
                    f"{row['window_mean_loss']:.4f}), grad_norm {row['grad_norm']:.3f}, "
                    + (f"{row['s_per_step']:.2f} s/step, ETA {eta:.1f} h" if eta is not None else "")])
                rep.add(row["step"])
                state["reported"].setdefault(cfg, []).append(row["step"])
                bad = row["loss"] is None or not math.isfinite(row["loss"])
                prev = [r for r in windows(metrics) if r["step"] == row["step"] - 1000]
                if bad:
                    alert(f"{cfg} loss is not finite at step {row['step']}: {row['loss']}")
                elif row["step"] > 2000 and prev and prev[0]["window_mean_loss"] and \
                        row["window_mean_loss"] > 2 * prev[0]["window_mean_loss"]:
                    alert(f"{cfg} loss window mean doubled at step {row['step']}: {prev[0]['window_mean_loss']:.4f} -> "
                          f"{row['window_mean_loss']:.4f}")
            for r in metrics:
                if isinstance(r.get("loss"), float) and not math.isfinite(r["loss"]) and \
                        f"nan{cfg}{r['step']}" not in state["alerts"]:
                    state["alerts"].append(f"nan{cfg}{r['step']}")
                    alert(f"{cfg} loss {r['loss']} at logged step {r['step']}")
            if done:
                finished.append(cfg)
                if f"done{cfg}" not in state["alerts"]:
                    state["alerts"].append(f"done{cfg}")
                    ck = sorted(p.name for p in (PA / "checkpoints" / cfg / args.exp).iterdir())
                    append_progress([f"{utc()} {cfg} finished; checkpoint directory: {ck}"])
            elif pid is not None and not pid_alive(pid) and f"dead{cfg}{pid}" not in state["alerts"]:
                state["alerts"].append(f"dead{cfg}{pid}")
                alert(f"{cfg} training process {pid} is gone before the last step (last logged step "
                      f"{metrics[-1]['step'] if metrics else None})")
            elif steps and time.time() - steps[-1]["time"] > 1800 and pid_alive(pid) and \
                    f"hang{cfg}{steps[-1]['step']}" not in state["alerts"]:
                state["alerts"].append(f"hang{cfg}{steps[-1]['step']}")
                alert(f"{cfg} no new step for {(time.time() - steps[-1]['time']) / 60:.0f} min (last step "
                      f"{steps[-1]['step']}), process {pid} alive")
        if time.time() - last_hourly > 3600:
            last_hourly = time.time()
            newer = lerobot_check()
            size = pc_size_gb()
            append_progress([f"{utc()} hourly check: LeRobot meta/ and data/ files newer than {LEROBOT_REF}: "
                             f"{len(newer)}; size of $PC {size:.0f} GB"])
            if newer:
                alert(f"LeRobot dataset has {len(newer)} files newer than {LEROBOT_REF}: {newer[:5]}")
            if size > SIZE_LIMIT_GB:
                alert(f"$PC uses {size:.0f} GB (> {SIZE_LIMIT_GB} GB)")
        state_path.write_text(json.dumps(state, indent=1))
        if len(finished) == len(CONFIGS):
            append_progress([f"{utc()} both trainings finished; watch ends"])
            return
        time.sleep(args.interval)


def cmd_lerobot(args) -> None:
    """outputs/report/lerobot_check_<tag>.json: files under the LeRobot dataset's meta/ and data/ newer than the
    reference time, and a listing (path, size, mtime; logs/lerobot_check/snapshot_<tag>.txt) compared with the one
    taken before this task's first data access (logs/lerobot_check/snapshot_m1_start.txt)."""
    import hashlib

    newer = lerobot_check()
    r = subprocess.run(["find", "-L", ".", "-printf", "%p %s %TY-%Tm-%Td_%TH:%TM:%TS\n"], cwd=LEROBOT,
                       capture_output=True, text=True, timeout=600)
    listing = "\n".join(sorted(x for x in r.stdout.splitlines() if x)) + "\n"
    snap = PA / "logs" / "lerobot_check" / f"snapshot_{args.tag}.txt"
    snap.parent.mkdir(parents=True, exist_ok=True)
    snap.write_text(listing)
    ref = PA / "logs" / "lerobot_check" / "snapshot_m1_start.txt"
    res = {"time_utc": utc(), "host": socket.gethostname(), "dataset": str(LEROBOT), "reference_time": LEROBOT_REF,
           "newer_than_reference": newer, "entries": len(listing.splitlines()),
           "snapshot": str(snap.relative_to(PA)), "snapshot_sha256": hashlib.sha256(listing.encode()).hexdigest(),
           "reference_snapshot": str(ref.relative_to(PA)),
           "identical_to_reference": ref.exists() and ref.read_text() == listing}
    out = PA / "outputs" / "report" / f"lerobot_check_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "newer_than_reference"}), len(newer))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pc_monitor")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("speed")
    s.add_argument("--exp", default="speed")
    s = sub.add_parser("watch")
    s.add_argument("--exp", default="run")
    s.add_argument("--interval", type=int, default=300)
    s = sub.add_parser("curve")
    s.add_argument("--exp", default="run")
    s = sub.add_parser("lerobot")
    s.add_argument("--tag", required=True)
    args = p.parse_args(argv)
    {"speed": cmd_speed, "watch": cmd_watch, "curve": cmd_curve, "lerobot": cmd_lerobot}[args.cmd](args)


if __name__ == "__main__":
    main()
