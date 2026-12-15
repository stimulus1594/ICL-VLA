"""video_icl closed-loop evaluations (GOAL.md 8): run every (condition, task) of one model checkpoint as its own
`python -m eicl.cf_colorspace_eval` process (texture colour fix on every task, 8.1), several processes per GPU,
skipping finished ones; check the result files against the protocol; print the result table.

Conditions (8.2, 8.3, 8.4):           demo                   instruction
  h1 / r1                              task's video           given
  h2 / r2                              none (masked)          given
  h3 / r3                              paired task's video    given
  h4 / r4                              task's video           dropped
  h5 / r5                              paired task's video    dropped
  h6 / r6                              none (masked)          dropped
  h7_d1, h7_d2                         task's demo_01 / 02    dropped     (human only)
h* use the LIBERO-Ego videos (--demo human / human_mismatch, demo_00 unless h7), r* the robot's top camera
(--demo robot_video / robot_video_mismatch). Task sets: held = S1 S2 O1 O2, train = TS1 TS2 TO1 TO2 (splits.json).
Protocol: 50 trials (init states 0-49), env seed 7, replan every 5 steps, max 220 / 280 steps (Spatial / Object).
p1 (cappro): a model that does not see a video (pi05lora_l36, B0), instruction given (--demo none).
--policy cappro runs contextflow.cappro_policy (cappro_l36, pi05lora_l36, ...), the default contextflow the B0 /
video_icl policy. Results: <out_root>/<cond>/<suite>/task_XX.json, logs: <log_dir>/<cond>_<suite>_<XX>.log.

  source $VID_ROOT/env.sh; cd $VID_ROOT/code
  python -m contextflow.vid_eval run --config vid_a --checkpoint $VID_ROOT/outputs/checkpoints/vid_a/s42/19999 \
      --out_root $VID_ROOT/outputs/eval/vid_a/s42/held --log_dir $VID_ROOT/logs/vid_a/s42/eval_held \
      --conds h1,h2,h3,h4,h5,h6,h7_d1,h7_d2 --tasks held --gpus 0,1,2,3,4,5,6,7 --per_gpu 3
  python -m contextflow.vid_eval check --config vid_a --checkpoint ... --out_root ... --conds ... --tasks held
  python -m contextflow.vid_eval table --out_root ... --conds ... --tasks held
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pathlib
import subprocess
import sys
import time

CF_ROOT = os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
VID_ROOT = os.environ.get("VID_ROOT", "/high_perf_store3/users/fuhu/zero-wam/video_icl")

# cond -> (kind, demo mode, demo_index, no_prompt); kind: "human" or "robot" family
_BASE = {1: ("task", 0), 2: ("none", 0), 3: ("mismatch", 0), 4: ("task", 1), 5: ("mismatch", 1), 6: ("none", 1)}
CONDS: dict[str, tuple[str, int, int]] = {}
for _i, (_d, _np) in _BASE.items():
    CONDS[f"h{_i}"] = ({"task": "human", "mismatch": "human_mismatch", "none": "none"}[_d], 0, _np)
    CONDS[f"r{_i}"] = ({"task": "robot_video", "mismatch": "robot_video_mismatch", "none": "none"}[_d], 0, _np)
CONDS["h7_d1"] = ("human", 1, 1)
CONDS["h7_d2"] = ("human", 2, 1)
# cappro: p1 = a model that does not see a video (pi05lora_l36, B0), instruction given
CONDS["p1"] = ("none", 0, 0)


def splits() -> dict:
    return json.load(open(f"{CF_ROOT}/data/splits.json"))


def task_set(name: str) -> dict[str, tuple[str, int]]:
    """'held' / 'train' / comma list of names (S1,TO1,...) -> {name: (suite, suite_task_id)}."""
    sp = splits()
    allt = {**{k: (v["suite"], v["suite_task_id"]) for k, v in sp["held_out"].items()},
            **{k: (v["suite"], v["suite_task_id"]) for k, v in sp["train_eval_tasks"].items()}}
    if name == "held":
        names = ["S1", "S2", "O1", "O2"]
    elif name == "train":
        names = ["TS1", "TS2", "TO1", "TO2"]
    else:
        names = name.split(",")
    return {n: allt[n] for n in names}


def result_path(out_root, cond: str, suite: str, tid: int) -> pathlib.Path:
    return pathlib.Path(out_root) / cond / suite / f"task_{tid:02d}.json"


def jobs(args) -> list[dict]:
    out = []
    for cond in args.conds.split(","):
        demo, k, no_prompt = CONDS[cond]
        for name, (suite, tid) in task_set(args.tasks).items():
            out.append({"cond": cond, "task": name, "suite": suite, "tid": tid, "demo": demo, "demo_index": k,
                        "no_prompt": no_prompt, "path": result_path(args.out_root, cond, suite, tid)})
    return out


def command(args, j) -> list[str]:
    return [sys.executable, "-m", "eicl.cf_colorspace_eval", "--policy", args.policy, "--config", args.config,
            "--checkpoint", args.checkpoint, "--suite", j["suite"], "--task_ids", str(j["tid"]), "--exclude", "",
            "--num_trials", str(args.num_trials), "--init_offset", "0", "--seed", "7", "--replan_steps", "5",
            "--demo", j["demo"], "--demo_index", str(j["demo_index"]), "--no_prompt", str(j["no_prompt"]),
            "--out_dir", str(j["path"].parent), "--video", str(args.video)]


def run(args) -> None:
    todo = [j for j in jobs(args) if not j["path"].exists()]
    gpus = args.gpus.split(",")
    slots = [g for g in gpus for _ in range(args.per_gpu)]
    log_dir = pathlib.Path(args.log_dir or pathlib.Path(args.out_root) / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"{time.strftime('%F %T', time.gmtime())} {len(todo)} jobs to run on {len(slots)} slots (GPUs {args.gpus})", flush=True)
    running: dict[str, tuple[subprocess.Popen, dict]] = {}
    free = list(range(len(slots)))
    failed = []
    while todo or running:
        while todo and free:
            s = free.pop(0)
            j = todo.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=slots[s], MUJOCO_EGL_DEVICE_ID=slots[s],
                       XLA_PYTHON_CLIENT_MEM_FRACTION=str(args.mem_fraction))
            env["PYTHONPATH"] = env.get("PYTHONPATH", "") + f":{os.environ.get('ZW_ROOT', '/high_perf_store3/users/fuhu/zero-wam')}/embodied_icl"
            log = open(log_dir / f"{j['cond']}_{j['suite']}_{j['tid']:02d}.log", "a")
            p = subprocess.Popen(command(args, j), env=env, stdout=log, stderr=subprocess.STDOUT,
                                 cwd=pathlib.Path(__file__).resolve().parents[1])
            running[str(s)] = (p, j)
            print(f"{time.strftime('%F %T', time.gmtime())} start {j['cond']} {j['task']} on GPU {slots[s]} (pid {p.pid})", flush=True)
        time.sleep(10)
        for s, (p, j) in list(running.items()):
            if p.poll() is not None:
                del running[s]
                free.append(int(s))
                ok = j["path"].exists()
                res = json.loads(j["path"].read_text()) if ok else None
                msg = f"{res['num_success']}/{res['num_trials']}" if res else f"FAILED (exit {p.returncode})"
                if not ok:
                    failed.append(j)
                print(f"{time.strftime('%F %T', time.gmtime())} done {j['cond']} {j['task']}: {msg}", flush=True)
    print(f"{time.strftime('%F %T', time.gmtime())} all done; {len(failed)} failed: {[(j['cond'], j['task']) for j in failed]}", flush=True)
    if failed:
        sys.exit(1)


def expected_demo(j: dict, demo_info: dict, sp: dict, tasks) -> str | None:
    """None if the result's demo matches the condition, else a description of the mismatch."""
    mode = j["demo"]
    if j["cond"] == "p1":  # a model without video: B0's policy has no demo_info, cappro's says mode none / video None
        ok = demo_info is None or (demo_info.get("mode") == "none" and demo_info.get("video") is None
                                   and not demo_info.get("no_prompt"))
        return None if ok else f"p1 with a demo: {demo_info}"
    if demo_info is None or demo_info.get("mode") != mode:
        return f"demo mode {demo_info and demo_info.get('mode')} != {mode}"
    if bool(demo_info.get("no_prompt")) != bool(j["no_prompt"]):
        return f"demo_info no_prompt {demo_info.get('no_prompt')} != {j['no_prompt']}"
    if mode in ("human", "human_mismatch"):
        s, t = (j["suite"], j["tid"]) if mode == "human" else tasks.paired_task(j["suite"], j["tid"])
        want = f"{s}/task{t:02d}/demo_{j['demo_index']:02d}"
        if demo_info.get("ego_video") != want:
            return f"ego video {demo_info.get('ego_video')} != {want}"
    elif mode in ("robot_video", "robot_video_mismatch"):
        want = tasks.demo_episode(j["suite"], j["tid"], "task" if mode == "robot_video" else "mismatch")
        if demo_info.get("lerobot_episode") != want:
            return f"robot demo episode {demo_info.get('lerobot_episode')} != {want}"
    elif demo_info.get("lerobot_episode") is not None:
        return "masked demo has an episode"
    return None


def check(args) -> dict:
    from contextflow.policy import TaskInfo

    sp, tasks = splits(), TaskInfo()
    problems, n = [], 0
    for j in jobs(args):
        n += 1
        tag = f"{j['cond']} {j['task']} ({j['path']})"
        if not j["path"].exists():
            problems.append(f"{tag}: missing")
            continue
        r = json.loads(j["path"].read_text())
        a = r["args"]
        checks = {
            "suite/task": (r["suite"], r["task_id"]) == (j["suite"], j["tid"]),
            "num_trials": r["num_trials"] == args.num_trials == len(r["trials"]) and a["num_trials"] == args.num_trials,
            "init states 0..n-1": [t["init_state"] for t in r["trials"]] == list(range(args.num_trials)) and a["init_offset"] == 0,
            "seed 7": a["seed"] == 7,
            "replan 5": a["replan_steps"] == 5,
            "demo arg": a["demo"] == j["demo"] and a.get("demo_index", 0) == j["demo_index"] and int(a["no_prompt"]) == j["no_prompt"],
            "config": a["config"] == args.config,
            "policy": a.get("policy") == args.policy,
            "checkpoint": args.checkpoint is None or os.path.normpath(a["checkpoint"]) == os.path.normpath(args.checkpoint),
            "colour fix": (r.get("argv") or [""])[0] == "cf_colorspace_eval",
            "num_success": r["num_success"] == sum(t["success"] for t in r["trials"]),
        }
        bad = [k for k, ok in checks.items() if not ok]
        d = expected_demo(j, r.get("demo"), sp, tasks)
        if d:
            bad.append(d)
        if bad:
            problems.append(f"{tag}: {', '.join(bad)}")
    out = {"out_root": str(args.out_root), "files": n, "problems": problems, "config": args.config,
           "checkpoint": args.checkpoint, "num_trials": args.num_trials, "time_utc": time.strftime("%F %T", time.gmtime())}
    print(f"{n} result files checked, {len(problems)} problems")
    for p in problems:
        print("  " + p)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def table(args) -> None:
    names = list(task_set(args.tasks))
    print("| cond | " + " | ".join(names) + " | total |")
    print("| --- |" + " --- |" * (len(names) + 1))
    for cond in args.conds.split(","):
        cells, k_all, n_all = [], 0, 0
        for j in [j for j in jobs(args) if j["cond"] == cond]:
            if j["path"].exists():
                r = json.loads(j["path"].read_text())
                k, n = r["num_success"], r["num_trials"]
                lo, hi = wilson(k, n)
                cells.append(f"{k}/{n} [{lo * 100:.0f}-{hi * 100:.0f}%]")
                k_all, n_all = k_all + k, n_all + n
            else:
                cells.append("-")
        lo, hi = wilson(k_all, n_all)
        tot = f"{k_all}/{n_all} = {100 * k_all / n_all:.1f}% [{lo * 100:.1f}-{hi * 100:.1f}%]" if n_all else "-"
        print(f"| {cond} | " + " | ".join(cells) + f" | {tot} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "check", "table"])
    p.add_argument("--config", default=None)
    p.add_argument("--policy", default="contextflow", choices=["contextflow", "cappro"],
                   help="cappro: contextflow.cappro_policy (CapPro and pi05lora_l36); contextflow: B0 / video_icl models")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--out_root", required=True)
    p.add_argument("--conds", default="h1,h2,h3,h4,h5,h6,h7_d1,h7_d2")
    p.add_argument("--tasks", default="held", help="held, train, or names like S1,TO1")
    p.add_argument("--num_trials", type=int, default=50)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--per_gpu", type=int, default=3)
    p.add_argument("--mem_fraction", type=float, default=0.18)
    p.add_argument("--video", type=int, default=1)
    p.add_argument("--log_dir", default=None)
    p.add_argument("--out", default=None, help="check: write the result as json")
    args = p.parse_args()
    for c in args.conds.split(","):
        assert c in CONDS, f"unknown condition {c}"
    {"run": run, "check": check, "table": table}[args.cmd](args)


if __name__ == "__main__":
    main()
