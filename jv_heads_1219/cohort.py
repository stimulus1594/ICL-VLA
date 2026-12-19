"""Fleet coordinator. All optimizer and evaluation processes are disjoint."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback

import assess
import design
import frozen
import job
from job import N, diagnose, head_source, report
from protocol import OUT, ROOT, atomic, progress, read, require


def spawn(role, stage, rank, origin, attempt):
    path = OUT / f"slot{rank}"
    path.mkdir(exist_ok=True)
    fail = path / (stage + ".failed")
    if fail.is_file():
        fail.replace(path / (stage + ".first_failure"))
    with (path / f"{stage}-{attempt}.log").open("ab") as fp:
        return subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "jv_heads_1219/job.py"), role, stage, str(rank), origin],
            stdout=fp,
            stderr=subprocess.STDOUT,
        )


def group(role, stage, origin, prior=None):
    phase = {"extract": 2, "train": 3, "control": 4, "eval": 6, "paired": 7}[stage]
    n = 1 if stage == "train" else N
    pending = list(range(n))
    running = {}
    errors = {}
    attempts = [0] * n
    next_start = 0
    prior = prior or {"steps": 0, "attempts": 0}
    planned = 320 if role == "fit" else 60
    if stage == "train":
        progress(phase=3, training=1, steps=0, evaluating=0, planned=job.heads.STEPS)
    while True:
        for i, p in list(running.items()):
            code = p.poll()
            if code is None:
                continue
            del running[i]
            local = OUT / f"slot{i}"
            marker = (
                local / "extracted.json"
                if stage == "extract"
                else OUT / "head.json"
                if stage == "train"
                else local / (stage + ".ok")
            )
            if code == 0 and marker.is_file():
                continue
            if attempts[i] < 2 and stage != "train":
                pending.append(i)
            else:
                failure = local / (stage + ".failed")
                errors[i] = read(failure) if failure.exists() else {"exit_code": code}
        if not errors and pending and time.monotonic() >= next_start:
            i = pending.pop(0)
            attempts[i] += 1
            running[i] = spawn(role, stage, i, origin, attempts[i])
            next_start = time.monotonic() + 7
        rows = []
        for i in range(n):
            f = OUT / f"slot{i}" / (stage + ".live")
            if f.is_file():
                rows.append(read(f))
        totals = {k: sum(d[k] for d in rows) for k in ("steps", "attempts", "cells")}
        if stage != "train":
            stats = {
                "phase": phase,
                "training": 0,
                "evaluating": int(stage != "extract"),
                "active": len(running),
                "failed": len(errors),
                "restarts": sum(i > 1 for i in attempts),
                "steps": prior["steps"] + totals["steps"],
                "workers": n,
            }
            if stage == "extract":
                stats.update(candidates=totals["cells"], feature_pairs=totals["attempts"])
            else:
                stats.update(
                    cells=totals["cells"], planned=planned, attempts=prior["attempts"] + totals["attempts"]
                )
            progress(**stats, **next(iter(errors.values()), {}))
        if not running and (errors or not pending):
            break
        time.sleep(3)
    if errors:
        atomic(report() / "failure.json", {"stage": stage, "errors": errors})
        progress(
            phase=9,
            training=0,
            evaluating=0,
            steps=totals["steps"],
            failed=len(errors),
            failed_phase=phase,
            **next(iter(errors.values())),
        )
        raise ChildError(stage)
    return totals


class ChildError(RuntimeError):
    pass


def run(role, origin):
    require(ROOT.parents[2].name == "runs" and OUT == (ROOT / "out").resolve(), "fleet work only")
    require(
        role in ("fit", "human", "robot")
        and int(os.environ["FLEET_GPU_COUNT"]) == len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == N,
        "cohort",
    )
    require((role == "fit") == (origin == os.environ["FLEET_RUN"]), "trainer mapping")
    require(not (report() / "identity.json").exists(), "refuse overwrite")
    progress(phase=1, steps=0, training=0, evaluating=0)
    frozen_path = frozen.checkout(ROOT.parents[2])
    require(frozen.verify_checkpoint(frozen_path) == design.MODEL, "partial-1000 digest")
    design.reference()
    info = {
        "role": role,
        "origin": origin,
        "model": design.MODEL,
        "code": os.environ["FLEET_SHA"],
        "base": "partial-1000-ema",
        "trunk_updates": 0,
        "devices": N,
        "ready": 0.60,
        "done": 0.70,
        "planned": 320 if role == "fit" else 60,
    }
    atomic(report() / "identity.json", info)
    atomic(OUT / "identity.json", info)
    ready = role != "fit" and head_source(origin) is not None
    if role == "fit":
        group(role, "extract", origin)
        group(role, "train", origin)
        baseline = {"steps": 0, "attempts": 0}
    elif ready:
        baseline = {"steps": 0, "attempts": 0}
    else:
        baseline = group(role, "control", origin)
        deadline = time.monotonic() + 3 * 3600
        while head_source(origin) is None:
            require(time.monotonic() < deadline, "head timeout")
            progress(phase=5, training=0, evaluating=0, waiting=1, **baseline)
            time.sleep(15)
    _, metadata = head_source(origin)
    atomic(
        report() / "head_used.json",
        dict(
            info,
            head_sha=metadata["head_sha"],
            training_code=metadata["code"],
            best_step=metadata["best"]["step"],
        ),
    )
    result = group(role, "paired" if ready else "eval", origin, baseline)
    require(head_source(origin)[1]["head_sha"] == metadata["head_sha"], "trained head changed")
    require(frozen.verify_checkpoint(frozen_path) == design.MODEL, "model changed")
    overview = assess.recount(report())
    count = result["attempts"] + baseline["attempts"]
    require(count == overview["eligible"] * (4 if role == "fit" else 12), "count mismatch")
    atomic(
        report() / "done.json",
        dict(
            info,
            head_sha=metadata["head_sha"],
            base_verified_after=True,
            summary=overview,
            attempts=count,
            steps=baseline["steps"] + result["steps"],
        ),
    )


if __name__ == "__main__":
    role, origin = sys.argv[1:]
    try:
        run(role, origin)
    except Exception as exc:
        traceback.print_exc()
        d = diagnose(exc)
        if role == "fit" and not (OUT / "head.json").is_file():
            atomic(OUT / "train_failed.json", d)
        if not isinstance(exc, ChildError):
            progress(phase=9, training=0, steps=0, failed=1, evaluating=0, **d)
            atomic(report() / "failure.json", d)
        time.sleep(105)
        raise
