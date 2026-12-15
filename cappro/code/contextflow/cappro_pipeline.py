"""cappro M4/M5 driver (GOAL.md 6 正式训练, 7 评测): runs the stages in order on all 8 GPUs, skipping finished ones,
so that the run can be restarted at any point (training resumes from its last checkpoint).

Measured speeds (M3, H20): cappro_l36 2.76 s/step and pi05lora_l36 1.20 s/step on 8 GPUs (data parallel), so the two
T1 models finish earliest one after the other on 8 GPUs (about 23 h + 10 h) rather than side by side on 4 + 4 GPUs
(5.3 s/step -> about 44 h for cappro_l36).

Stages (T1 first, then T2):
  train_cappro       cappro_l36/run, 30k steps
  eval_cappro_t1     cappro_l36 29999: held h1-h6, train h1
  train_lora         pi05lora_l36/run, 30k steps
  eval_lora_t1       pi05lora_l36 29999: held p1, train p1
  eval_cappro_t2     cappro_l36 29999 held h7_d1, h7_d2; cappro_l36 10000 and 20000 held h1, h3
  train_nocap        cappro_l36_nocap/run, 30k steps
  eval_nocap_t2      cappro_l36_nocap 29999: held h1, h2, h3, train h1
Evaluation: contextflow.vid_eval (one eicl.cf_colorspace_eval process per (condition, task), colour fix, 50 trials,
init states 0-49, seed 7, replan 5), 3 processes per GPU; held runs on GPUs 0-5, train runs on GPUs 6-7.
Results: $CP/outputs/eval/<config>/<step>/<held|train>/<cond>/<suite>/task_XX.json; logs: $CP/logs/m4, $CP/logs/m5.

  source $CP/env.sh; cd $CP/code
  setsid nohup python -m contextflow.cappro_pipeline >> $CP/logs/pipeline.log 2>&1 < /dev/null &

Offload (2026-12-03, $CP/GOAL_offload.md): pi05lora_l36 (train_lora, eval_lora_t1) runs on d9r42 and
cappro_l36_nocap (train_nocap, eval_nocap_t2) on p5wsv; they write their claim markers state/stage_<stage>.done and
their checkpoints / results to the usual places. This driver never runs those four stages (OFFLOADED), whether or not
the markers exist yet, and never deletes markers. If a trainer of the same config is already running on this host
(e.g. started by an earlier driver), train() waits for it instead of starting another. After the CapPro evaluations it
computes the offline N-hat (contextflow.cappro_nhat) of cappro_l36 10000/20000/29999, and of cappro_l36_nocap once
p5wsv's checkpoints 10000/20000/29999 exist.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

CP = pathlib.Path(os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro"))
CODE = CP / "code"
GPUS = "0,1,2,3,4,5,6,7"
STEPS = 30_000


def log(msg: str) -> None:
    print(f"{time.strftime('%F %T', time.gmtime())} [{socket.gethostname()}] {msg}", flush=True)


def ckpt(config: str, step: int) -> pathlib.Path:
    return CP / "checkpoints" / config / "run" / str(step)


def finished(config: str) -> bool:
    return (ckpt(config, STEPS - 1) / "_CHECKPOINT_METADATA").exists()


def run(cmd: list[str], logfile: pathlib.Path, env: dict | None = None) -> int:
    logfile.parent.mkdir(parents=True, exist_ok=True)
    log(f"run {' '.join(cmd)} >> {logfile}")
    with open(logfile, "a") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=CODE, env={**os.environ, **(env or {})})
        rc = p.wait()
    log(f"exit {rc}: {' '.join(cmd[:6])}")
    return rc


def running_trainers(config: str) -> list[int]:
    """PIDs of contextflow.cappro_train processes of this config (exp run) on this host."""
    out = []
    for d in pathlib.Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        args = [a.decode(errors="replace") for a in cmd if a]
        if "contextflow.cappro_train" in args and "--config" in args and args[args.index("--config") + 1] == config \
                and "--exp_name" in args and args[args.index("--exp_name") + 1] == "run":
            out.append(int(d.name))
    return out


def train(config: str) -> None:
    if finished(config):
        log(f"{config}: already trained ({ckpt(config, STEPS - 1)})")
        return
    pids = running_trainers(config)
    if pids:
        log(f"{config}: trainer already running (pids {pids}); waiting for it")
        while running_trainers(config):
            time.sleep(60)
        log(f"{config}: trainer exited; finished = {finished(config)}")
        if finished(config):
            return
    resume = (CP / "checkpoints" / config / "run").exists() and any(
        p.name.isdigit() for p in (CP / "checkpoints" / config / "run").iterdir())
    for attempt in range(3):
        cmd = [sys.executable, "-m", "contextflow.cappro_train", "--config", config, "--exp_name", "run",
               "--fsdp_devices", "1", "--resume" if resume else "--overwrite"]
        rc = run(cmd, CP / "logs" / "m4" / f"train_{config}.log",
                 env={"CUDA_VISIBLE_DEVICES": GPUS, "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"})
        if finished(config):
            return
        log(f"{config}: training stopped (exit {rc}) before step {STEPS - 1}")
        if rc == 3:  # non-finite loss: do not retry blindly
            raise SystemExit(f"{config}: non-finite loss, see logs/m4/train_{config}.log")
        resume = True
    raise SystemExit(f"{config}: training failed 3 times")


def evaluate(policy: str, config: str, step: int, task_set: str, conds: str, gpus: str, per_gpu: int = 3) -> subprocess.Popen:
    out_root = CP / "outputs" / "eval" / config / str(step) / task_set
    log_dir = CP / "logs" / "m5" / f"{config}_{step}_{task_set}"
    cmd = [sys.executable, "-m", "contextflow.vid_eval", "run", "--policy", policy, "--config", config,
           "--checkpoint", str(ckpt(config, step)), "--out_root", str(out_root), "--log_dir", str(log_dir),
           "--conds", conds, "--tasks", task_set, "--gpus", gpus, "--per_gpu", str(per_gpu)]
    logfile = CP / "logs" / "m5" / f"{config}_{step}_{task_set}.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)
    log(f"start {' '.join(cmd[3:])}")
    return subprocess.Popen(cmd, stdout=open(logfile, "a"), stderr=subprocess.STDOUT, cwd=CODE)


def eval_stage(name: str, jobs: list[tuple]) -> None:
    """jobs: (policy, config, step, task_set, conds, gpus); runs them in parallel and checks the results."""
    for policy, config, step, *_ in jobs:
        assert (ckpt(config, step) / "params").exists(), f"{name}: missing checkpoint {ckpt(config, step)}"
    procs = [(j, evaluate(*j)) for j in jobs]
    bad = []
    for j, p in procs:
        if p.wait() != 0:
            bad.append(j)
    for policy, config, step, task_set, conds, _ in jobs:
        out = CP / "outputs" / "report" / f"check_{config}_{step}_{task_set}.json"
        cmd = [sys.executable, "-m", "contextflow.vid_eval", "check", "--policy", policy, "--config", config,
               "--checkpoint", str(ckpt(config, step)), "--out_root", str(CP / "outputs" / "eval" / config / str(step) / task_set),
               "--conds", conds, "--tasks", task_set, "--out", str(out)]
        run(cmd, CP / "logs" / "m5" / f"check_{config}_{step}_{task_set}.log")
        res = json.loads(out.read_text())
        log(f"{name}: check {config} {step} {task_set} {conds}: {res['files']} files, {len(res['problems'])} problems")
        if res["problems"]:
            bad.append((config, step, task_set, res["problems"][:5]))
    if bad:
        raise SystemExit(f"{name}: failed {bad}")


STAGES = {
    "train_cappro": lambda: train("cappro_l36"),
    "eval_cappro_t1": lambda: eval_stage("eval_cappro_t1", [
        ("cappro", "cappro_l36", STEPS - 1, "held", "h1,h2,h3,h4,h5,h6", "0,1,2,3,4,5"),
        ("cappro", "cappro_l36", STEPS - 1, "train", "h1", "6,7")]),
    "train_lora": lambda: train("pi05lora_l36"),
    "eval_lora_t1": lambda: eval_stage("eval_lora_t1", [
        ("cappro", "pi05lora_l36", STEPS - 1, "held", "p1", "0,1,2,3"),
        ("cappro", "pi05lora_l36", STEPS - 1, "train", "p1", "4,5,6,7")]),
    "eval_cappro_t2": lambda: eval_stage("eval_cappro_t2", [
        ("cappro", "cappro_l36", STEPS - 1, "held", "h7_d1,h7_d2", "0,1"),
        ("cappro", "cappro_l36", 10000, "held", "h1,h3", "2,3,4"),
        ("cappro", "cappro_l36", 20000, "held", "h1,h3", "5,6,7")]),
    "train_nocap": lambda: train("cappro_l36_nocap"),
    "eval_nocap_t2": lambda: eval_stage("eval_nocap_t2", [
        ("cappro", "cappro_l36_nocap", STEPS - 1, "held", "h1,h2,h3", "0,1,2,3,4,5"),
        ("cappro", "cappro_l36_nocap", STEPS - 1, "train", "h1", "6,7")]),
    "nhat_cappro": lambda: nhat("cappro_l36", wait=False),
    "nhat_nocap": lambda: nhat("cappro_l36_nocap", wait=True),
}
# run on other machines (GOAL_offload.md); this driver never runs them and never touches their markers
OFFLOADED = {"train_lora": "d9r42", "eval_lora_t1": "d9r42", "train_nocap": "p5wsv", "eval_nocap_t2": "p5wsv"}
DEFAULT_STAGES = ["train_cappro", "eval_cappro_t1", "train_lora", "eval_lora_t1", "eval_cappro_t2", "train_nocap",
                  "eval_nocap_t2", "nhat_cappro", "nhat_nocap"]


def nhat(config: str, *, wait: bool) -> None:
    """Offline N-hat of a config's checkpoints 10000 / 20000 / 29999, one GPU each (contextflow.cappro_nhat)."""
    steps = (10000, 20000, STEPS - 1)
    while wait and not all((ckpt(config, st) / "_CHECKPOINT_METADATA").exists() for st in steps):
        time.sleep(600)
    procs = []
    for g, st in enumerate(steps):
        if (CP / "outputs" / "loss" / f"{config}_{st}.npz").exists():
            log(f"nhat {config} {st}: done before")
            continue
        assert (ckpt(config, st) / "params").exists(), ckpt(config, st)
        logfile = CP / "logs" / "t2" / f"nhat_{config}_{st}.log"
        logfile.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "contextflow.cappro_nhat", "run", "--config", config, "--step", str(st)]
        log(f"start {' '.join(cmd[2:])} on GPU {g}")
        procs.append((st, subprocess.Popen(cmd, stdout=open(logfile, "a"), stderr=subprocess.STDOUT, cwd=CODE,
                                           env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g),
                                                "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5"})))
    bad = [st for st, p in procs if p.wait() != 0]
    if bad:
        raise SystemExit(f"nhat {config}: failed for steps {bad}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stages", default=",".join(DEFAULT_STAGES))
    args = p.parse_args()
    log(f"pipeline start, stages {args.stages}, pid {os.getpid()}")
    for s in args.stages.split(","):
        done = CP / "state" / f"stage_{s}.done"
        if s in OFFLOADED:
            state = done.read_text().strip() if done.exists() else "no marker yet"
            log(f"stage {s}: offloaded to {OFFLOADED[s]}, not run on this host (marker: {state})")
            continue
        if done.exists():
            log(f"stage {s}: done before ({done.read_text().strip()})")
            continue
        log(f"stage {s}: start")
        STAGES[s]()
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text(f"{time.strftime('%F %T', time.gmtime())} {socket.gethostname()}\n")
        log(f"stage {s}: done")
    log("pipeline finished")


if __name__ == "__main__":
    main()
