"""Single-host eight-way evaluation. Read-only checkpoint and resumable matched episodes."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import design
import dual
import fixtures
import frozen
import heads
import job
import object_plan as plan
import object_score
from protocol import OUT, ROOT, array_hash, atomic, progress, read, require

N = 8


def report():
    name = os.environ["FLEET_RUN"]
    require(re.fullmatch(r"jvo19-[a-z0-9-]+", name), "batch")
    return ROOT / "reports/jv_objects_1219" / name


def identity(source, task):
    require(source in plan.SOURCES and task in plan.TASKS, "scope")
    return {
        "source": source,
        "task": task,
        "code": os.environ["FLEET_SHA"],
        "base": "partial-1000-ema",
        "model": plan.MODEL,
        "head_sha": plan.HEAD,
        "step": 80,
        "training": False,
        "ready": 0.6,
        "done": 0.7,
        "cells": 30,
        "branches": 1200,
        "frames": dual.RGB_INDICES,
    }


def checkpoint():
    path, info = job.head_source("jvh19-fit")
    original = read(ROOT / "reports/jv_heads_1219/jvh19-fit/training.json")
    require(
        info == original
        and info["code"] == job.TRAIN_CODE
        and info["head_sha"] == plan.HEAD
        and info["model"] == plan.MODEL
        and info["best"]["step"] == 80
        and info["trunk_updates"] == 0,
        "wrong judgment head",
    )
    return path


def verify():
    path = frozen.checkout(ROOT.parents[2])
    require(frozen.verify_checkpoint(path) == plan.MODEL, "wrong partial-1000")
    heads.load(checkpoint(), plan.HEAD)


def diagnostics(e):
    d = job.diagnose(e)
    for frame in traceback.extract_tb(e.__traceback__):
        stem = Path(frame.filename).stem
        if stem in ("run_objects", "fixtures", "object_plan", "object_score"):
            d["at_" + stem] = frame.lineno
    return d


def run_cell(case, fx, videos, actor, folder, emit):
    info = {"case": case, "fixture": fx, "videos": {k: array_hash(v) for k, v in videos.items()}}
    meta = folder / "case.json"
    if meta.exists():
        require(read(meta) == info, "changed resume case")
    else:
        atomic(meta, info)
    r = dict(info, rows={})
    if fx["eligible"]:
        for layout, mode, code in plan.schedule(case):
            branch = plan.branch(layout, mode, code)
            d = folder / layout
            d.mkdir(exist_ok=True)
            path = d / (branch + ".json")
            if path.exists():
                result = read(path)
            else:
                clip, req = plan.request(mode, code)
                # The actor receives one RGB video, a local ordinal (or AUTO), and its own observation.
                result = dual.run_one(
                    actor,
                    case,
                    videos[clip],
                    req,
                    mode,
                    fx[layout],
                    d / (branch + ".npz"),
                    initial_edit=fixtures.edit(layout),
                    score_bypassed_head=True,
                )
                atomic(path, result)
            r["rows"][branch] = result
            emit(result["steps"])
    plan.validate(r)
    return r


def work(source, task, rank):
    local = job.bind(rank)
    from policy_head import Policy

    require(read(OUT / "identity.json") == identity(source, task), "job drift")
    bank = frozen.supports()
    require(frozen.support_inventory(bank) == design.reference_info()["supports_sha"], "support change")
    actor = Policy(frozen.checkout(ROOT.parents[2]), heads.load(checkpoint(), plan.HEAD))
    records = []
    live = {"steps": 0, "attempts": 0, "cells": 0}

    def emit(steps):
        live["steps"] += steps
        live["attempts"] += 1
        atomic(local / "live.json", live)

    for i, c in enumerate(plan.cases(source, task)[rank::N]):
        folder = local / f"cell{i:02d}"
        folder.mkdir(exist_ok=True)
        fx = fixtures.certify(c)
        r = run_cell(c, fx, plan.videos(bank, c), actor, folder, emit)
        records.append(r)
        atomic(report() / f"part{rank}.json", records)
        live["cells"] = len(records)
        atomic(local / "live.json", live)
    require(actor.calls == actor.inputs_checked, "input boundary")
    atomic(
        local / "ok.json",
        dict(
            live,
            rank=rank,
            calls_this_launch=actor.calls,
            manual_status_calls=actor.overrides,
            model=plan.MODEL,
            head_sha=plan.HEAD,
        ),
    )


def launch(source, task, rank, attempt):
    local = OUT / f"slot{rank}"
    local.mkdir(exist_ok=True)
    fail = local / "failed.json"
    if fail.is_file():
        fail.replace(local / "initial_failure.json")
    with (local / f"attempt{attempt}.log").open("ab") as log:
        return subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), source, task, str(rank)],
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def run(source, task):
    require(ROOT.parents[2].name == "runs" and OUT == (ROOT / "out").resolve(), "fleet only")
    require(
        int(os.environ["FLEET_GPU_COUNT"]) == len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == N,
        "allocation",
    )
    require(not (report() / "identity.json").exists(), "existing result")
    progress(phase=1, training=0, evaluating=1, steps=0, planned=1200)
    verify()
    meta = identity(source, task)
    for path in (OUT, report()):
        atomic(path / "identity.json", meta)
    starts = [0] * N
    pending = list(range(N))
    failures = {}
    running = {}
    after = 0
    while True:
        for rank, p in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[rank]
            local = OUT / f"slot{rank}"
            if rc == 0 and (local / "ok.json").is_file():
                continue
            if starts[rank] < 2:
                pending.append(rank)
            else:
                file = local / "failed.json"
                failures[rank] = read(file) if file.exists() else {"exit_code": rc}
        if pending and time.monotonic() >= after:
            i = pending.pop(0)
            starts[i] += 1
            running[i] = launch(source, task, i, starts[i])
            after = time.monotonic() + 7
        reports = [read(p) for p in OUT.glob("slot*/live.json")]
        totals = {k: sum(x[k] for x in reports) for k in ("steps", "attempts", "cells")}
        progress(
            phase=2,
            training=0,
            evaluating=1,
            planned=1200,
            planned_cells=30,
            active=len(running),
            workers=N,
            failed=len(failures),
            restarts=sum(i > 1 for i in starts),
            **totals,
            **next(iter(failures.values()), {}),
        )
        if not pending and not running:
            break
        time.sleep(3)
    if failures:
        atomic(report() / "failure.json", dict(failures=failures, **totals))
        time.sleep(100)
        return 1
    verify()
    stamp, records, stats = object_score.recount(report())
    checks = [read(OUT / f"slot{i}/ok.json") for i in range(N)]
    require(
        all(
            a["rank"] == i
            and a["cells"] == len(plan.cases(source, task)[i::N])
            and a["model"] == plan.MODEL
            and a["head_sha"] == plan.HEAD
            for i, a in enumerate(checks)
        ),
        "ranks",
    )
    require(
        stamp == meta
        and stats["cells"] == totals["cells"] == 30
        and stats["eligible"] > 0
        and stats["attempts"] == totals["attempts"]
        and totals["steps"] == sum(x["steps"] for r in records for x in r["rows"].values()),
        "count mismatch",
    )
    atomic(
        report() / "done.json",
        dict(
            meta,
            summary=stats,
            starts=starts,
            steps=totals["steps"],
            attempts=totals["attempts"],
            checked_after=True,
            training_steps=0,
            workers=checks,
        ),
    )
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 3:
        try:
            work(args[0], args[1], int(args[2]))
        except Exception as e:
            traceback.print_exc()
            atomic(OUT / f"slot{int(args[2])}" / "failed.json", diagnostics(e))
            raise
    else:
        try:
            rc = run(*args)
        except Exception as e:
            traceback.print_exc()
            details = diagnostics(e)
            atomic(report() / "failure.json", details)
            progress(phase=9, training=0, evaluating=0, steps=0, failed=1, **details)
            time.sleep(100)
            raise
        sys.exit(rc)
