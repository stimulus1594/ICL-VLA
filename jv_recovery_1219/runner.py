"""Foreground stage runner. Each process releases its JAX buffers before the next."""

import argparse
import json
import subprocess
import sys
import time

from protocol import (
    OUT,
    ROLES,
    ROOT,
    STEPS,
    atomic,
    identity,
    progress,
    read,
    report_dir,
    require,
)


def stages(role, steps=STEPS):
    if role == "base":
        return [["evaluate.py", role, "original"]]
    if role == "zero":
        return [["evaluate.py", role, v] for v in ("strict", "final2_off", "final2_on")]
    require(role in ("full", "partial"), "unknown mode")
    return [
        ["evaluate.py", role, "probe"],
        ["train.py", role, "--steps", str(steps)],
        ["evaluate.py", role, role, "--step", str(steps)],
    ]


def invoke(index, cmd, role):
    f = OUT / f"{role}_{index:02d}.log"
    begin = time.monotonic()
    with f.open("ab") as log:
        # Inherit the worker process group, environment, CUDA mask and cancellation.
        p = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "jv_recovery_1219" / cmd[0]), *cmd[1:]],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        while True:
            try:
                rc = p.wait(timeout=20)
                break
            except subprocess.TimeoutExpired:
                m = read(OUT / "progress.json")
                print(
                    "stage",
                    index,
                    "elapsed_s",
                    round(time.monotonic() - begin),
                    "steps",
                    m.get("steps", 0),
                    "episodes",
                    m.get("episodes", 0),
                    flush=True,
                )
    if rc:
        print(f.read_bytes()[-3400:].decode("utf-8", errors="replace"), file=sys.stderr)
        raise subprocess.CalledProcessError(rc, cmd)


def run(role, resume=False, score_only=False):
    root = report_dir(role)
    plan = stages(role)
    progress(phase=0, steps=0, training=0)
    meta = identity(role)
    if score_only:
        from handoff_eval import upstream

        require(role in ("full", "partial"), "only trained arms have a prior checkpoint")
        checkpoint = upstream(role)
        plan = [plan[-1] + ["--checkpoint", str(checkpoint)]]
    if score_only or role in ("base", "zero"):
        plan.insert(0, ["simulator.py", role])
    for index, cmd in enumerate(plan, 1):
        marker = OUT / f"stage_{index}.json"
        if marker.exists():
            require(
                resume and read(marker) == {"cmd": cmd, "identity": meta}, "stage already run or code changed"
            )
            continue
        atomic(root / "status.json", dict(meta, stage=index, stage_count=len(plan), state="running"))
        try:
            invoke(index, cmd, role)
        except subprocess.CalledProcessError as e:
            atomic(root / "status.json", dict(meta, stage=index, state="failed", exit_code=e.returncode))
            raise
        atomic(marker, {"cmd": cmd, "identity": meta})
    required = {"base": ["original"], "zero": ["strict", "final2_off", "final2_on"]}.get(role, [role])
    scores = {name: read(root / (name + "_scores.json")) for name in required}
    require(
        all(r["episodes"] == (20 if v.startswith("final2") else 120) for v, r in scores.items()),
        "episode coverage",
    )
    atomic(
        root / "status.json",
        dict(meta, state="complete", complete_episodes=sum(x["episodes"] for x in scores.values())),
    )
    atomic(
        root / "done.json", dict(meta, results=scores, scope="seen task dev only", completed=int(time.time()))
    )
    print(json.dumps({k: v["conditions"] for k, v in scores.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--resume", action="store_true", help="skip only identical, fully verified stages")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="load the verified existing 1,000-step EMA tree, no optimization",
    )
    args = parser.parse_args()
    run(args.role, args.resume, args.score_only)
