"""A frozen-base trainer and disjoint, paired simulator jobs linked by an atomic manifest."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import design
import frozen
import ground_data
import ground_eval
import heads
import job
import object_plan as plan
import run_objects
import teachers
from protocol import OUT, ROOT, atomic, file_hash, progress, read, require

STAGES = {"generate": 1, "extract": 2, "fit": 3, "baseline": 4, "adapted": 6}


def report():
    name = os.environ["FLEET_RUN"]
    require(re.fullmatch(r"jvgm19-[a-z0-9-]+", name), "grounding run")
    return ROOT / "reports/jv_grounding_1219" / name


def stamp(source, task, origin):
    return {
        "source": source,
        "task": task,
        "origin": origin,
        "code": os.environ["FLEET_SHA"],
        "model": plan.MODEL,
        "head_sha": plan.HEAD,
        "trunk_updates": 0,
        "gate_updates": 0,
        "horizon": teachers.HORIZON,
        "training": source == "fit",
        "support": "single RGB",
        "devices": 8,
    }


def adapter(origin):
    require(re.fullmatch(r"jvgm19-fit[a-z0-9-]*", origin), "training name")
    jobs = list((ROOT.parents[2] / origin).glob("*/work"))
    if not jobs:
        return None
    require(len(jobs) == 1 and jobs[0].resolve().parents[2] == ROOT.parents[2], "ambiguous checkpoint")
    root = jobs[0] / "out"
    if not (root / "release.json").exists():
        require(not (root / "failed.json").exists(), "trainer failed")
        return None
    info = read(root / "release.json")
    require(
        all(info[k] == v for k, v in stamp("fit", "pairs", origin).items())
        and info["verified_after"]
        and info["steps"] > 0,
        "incorrect model release",
    )
    path = root / "grounding.npz"
    require(
        path.resolve().parent == root.resolve() and file_hash(path) == info["adapter_sha"], "model changed"
    )
    return path, info["adapter_sha"]


def diag(e):
    r = run_objects.diagnostics(e)
    for f in traceback.extract_tb(e.__traceback__):
        n = Path(f.filename).stem
        if n.startswith("ground_") or n == "teachers":
            r["at_" + n] = f.lineno
    return r


def worker(source, task, origin, stage, rank):
    local = job.bind(rank)
    require(read(OUT / "identity.json") == stamp(source, task, origin), "source drift")
    metrics = {"cells": 0, "processed": 0, "steps": 0}

    def emit(cells, events, steps):
        metrics["cells"] += cells
        metrics["processed"] += events
        metrics["steps"] += steps
        atomic(local / (stage + ".live"), metrics)

    if stage == "generate":
        ground_data.generate(rank, emit)
    elif stage == "fit":
        ground_data.fit()
    else:
        from ground_agent import GroundPolicy

        learned = ground_data.load_weights(*adapter(origin)) if stage == "adapted" else None
        actor = GroundPolicy(
            frozen.checkout(ROOT.parents[2]), heads.load(run_objects.checkpoint(), plan.HEAD), learned
        )
        if stage == "extract":
            ground_data.extract(rank, actor, emit)
        else:
            bank = frozen.supports()
            require(
                frozen.support_inventory(bank) == design.reference_info()["supports_sha"], "evaluation clips"
            )
            records = []
            for i, c in enumerate(plan.cases(source, task)[rank::8]):
                folder = local / f"case{i:03d}"
                folder.mkdir(exist_ok=True)
                row = ground_eval.sample(c, bank, actor, folder, stage, lambda steps: emit(0, 1, steps))
                if stage == "adapted":
                    ground_eval.compare(read(folder / "baseline.json"), row)
                atomic(folder / (stage + ".json"), row)
                records.append(row)
                atomic(report() / f"{stage}{rank}.json", records)
                emit(1, 0, 0)
            require(actor.calls == actor.inputs_checked, "unexpected action inputs")
    atomic(local / (stage + ".ok"), dict(metrics, rank=rank))


def spawn(source, task, origin, stage, rank, attempt):
    loc = OUT / f"slot{rank}"
    loc.mkdir(exist_ok=True)
    fail = loc / (stage + ".failed")
    if fail.exists():
        fail.rename(loc / (stage + ".first_failure"))
    with (loc / f"{stage}_{attempt}.log").open("ab") as f:
        return subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), source, task, origin, stage, str(rank)],
            stdout=f,
            stderr=subprocess.STDOUT,
        )


def group(source, task, origin, stage):
    n = 1 if stage == "fit" else 8
    active = {}
    pending = list(range(n))
    starts = [0] * n
    errors = {}
    after = 0
    progress(phase=STAGES[stage], training=int(stage == "fit"), evaluating=int(source != "fit"), steps=0)
    while True:
        for i, proc in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del active[i]
            local = OUT / f"slot{i}"
            if rc == 0 and (local / (stage + ".ok")).is_file():
                continue
            if starts[i] < 2 and stage != "fit":
                pending.append(i)
            else:
                file = local / (stage + ".failed")
                errors[i] = read(file) if file.is_file() else {"exit_code": rc}
        if pending and not errors and time.monotonic() >= after:
            rank = pending.pop(0)
            starts[rank] += 1
            active[rank] = spawn(source, task, origin, stage, rank, starts[rank])
            after = time.monotonic() + 6
        values = [read(path) for path in OUT.glob("slot*/" + stage + ".live")]
        total = {k: sum(m[k] for m in values) for k in ("cells", "processed", "steps")}
        if stage != "fit":
            progress(
                phase=STAGES[stage],
                training=0,
                evaluating=int(source != "fit"),
                workers=n,
                active=len(active),
                restarts=sum(s > 1 for s in starts),
                failed=len(errors),
                planned=60 if source == "fit" else 1200,
                **total,
                **next(iter(errors.values()), {}),
            )
        if not active and (not pending or errors):
            break
        time.sleep(3)
    if errors:
        first = next(iter(errors.values()))
        atomic(report() / "failure.json", {"stage": stage, "errors": errors})
        atomic(OUT / "failed.json", first)
        progress(
            phase=9, failed_phase=STAGES[stage], steps=total["steps"], training=0, failed=len(errors), **first
        )
        return None
    return dict(total, starts=starts)


def run(source, task, origin):
    require(ROOT.parents[2].name == "runs" and OUT == (ROOT / "out").resolve(), "fleet only")
    require(
        len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == int(os.environ["FLEET_GPU_COUNT"]) == 8,
        "eight devices required",
    )
    require(
        re.fullmatch("jvgm19-fit[a-z0-9-]*", origin)
        and (
            (source == "fit" and task == "pairs" and os.environ["FLEET_RUN"] == origin)
            or (source in plan.SOURCES and task in plan.TASKS and os.environ["FLEET_RUN"] != origin)
        ),
        "role",
    )
    require(not (report() / "identity.json").exists(), "existing report")
    progress(phase=0, training=0, steps=0)
    run_objects.verify()
    meta = stamp(source, task, origin)
    for path in (OUT, report()):
        atomic(path / "identity.json", meta)
    totals = {}
    for stage in ("generate", "extract", "fit") if source == "fit" else ("baseline", "adapted"):
        if stage == "adapted":
            until = time.monotonic() + 10800
            while adapter(origin) is None:
                require(time.monotonic() < until, "checkpoint timeout")
                progress(phase=5, waiting=1, training=0, evaluating=0, steps=totals["baseline"]["steps"])
                time.sleep(15)
            _, sha = adapter(origin)
            atomic(report() / "adapter.json", dict(meta, adapter_sha=sha))
        rec = group(source, task, origin, stage)
        if rec is None:
            return 1
        totals[stage] = rec
        atomic(report() / "progress.json", dict(meta, completed=totals))
    run_objects.verify()
    if source == "fit":
        info = read(OUT / "fitted.json")
        require(
            totals["generate"]["cells"] == 60
            and info["verified_groups"] == totals["extract"]["processed"] == totals["generate"]["processed"],
            "lost training pairs",
        )
        ground_data.load_weights(OUT / "grounding.npz", info["adapter_sha"])
        result = dict(meta, **info, verified_after=True, stages=totals)
        atomic(report() / "done.json", result)
        atomic(OUT / "release.json", result)
    else:
        require(adapter(origin)[1] == sha, "weight drift")
        summary = ground_eval.assess(*ground_eval.groups(report()))
        require(
            summary["adapted"]["eligible"] > 0
            and totals["adapted"]["processed"]
            == totals["baseline"]["processed"]
            == summary["adapted"]["attempts"],
            "branch mismatch",
        )
        atomic(
            report() / "done.json",
            dict(meta, summary=summary, stages=totals, adapter_sha=sha, verified_after=True),
        )
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 5:
        try:
            worker(*a[:4], int(a[4]))
        except Exception as e:
            traceback.print_exc()
            atomic(OUT / f"slot{int(a[4])}" / (a[3] + ".failed"), diag(e))
            raise
    else:
        try:
            rc = run(*a)
            if rc:
                time.sleep(110)
        except Exception as e:
            traceback.print_exc()
            d = diag(e)
            atomic(OUT / "failed.json", d)
            atomic(report() / "failure.json", d)
            progress(phase=9, steps=0, failed=1, training=0, **d)
            time.sleep(110)
            raise
        sys.exit(rc)
