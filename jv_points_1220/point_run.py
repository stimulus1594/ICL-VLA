"""Train RGB-only candidate proposals and rankers, then run paired closed-loop controls."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import confirm_run as parent
import frozen
import heads
import object_plan as op
import open_run as old
import point_bank as bank
import point_scenes
import point_score as scoring
import point_trials as trials
import run_objects
from protocol import OUT, ROOT, atomic, file_hash, progress, read, require

FITS = ("fit",)
SEEDS = (20041, 20042, 20043)
PHASE = {"encode": 1, "fit": 2, "pilot": 3, "evaluate": 5}
ROLES = ("fit", *trials.EVAL)


def report():
    n = os.environ["FLEET_RUN"]
    require(re.fullmatch("jvpt20-[a-z0-9-]+", n), "batch")
    return ROOT / "reports/jv_points_1220" / n


def width(role):
    return 4 if role == "depth" else 8


def identity(role, prefix):
    return dict(
        old.identity(role, prefix),
        phase_sha=parent.PIN["state"],
        phase_origin=parent.PARENT,
        phase_step=600,
        seeds=list(SEEDS),
        width=width(role),
        calibration_layouts=list(point_scenes.src.LAYOUTS),
        method="candidate heatmap and correlation",
        privileged=["height", "nearest"] if role == "depth" else [],
        gains=trials.GAINS if role == "gain" else {},
    )


def release(prefix, load=False):
    require(re.fullmatch("jvpt20(-[a-z0-9-]+)?", prefix), "prefix")
    runs = ROOT.parents[2]
    folders = list((runs / (prefix + "-fit")).glob("*/work"))
    if not folders:
        return None
    require(len(folders) == 1 and folders[0].resolve().parents[2] == runs, "training source")
    folder = folders[0] / "out"
    require(not folder.is_symlink(), "link")
    if not (folder / "ready.json").is_file():
        require(not (folder / "failed.json").exists(), "training failed")
        return None
    d = read(folder / "ready.json")
    require(
        d["verified_after"] and all(d[k] == v for k, v in identity("fit", prefix).items()), "weight lineage"
    )
    require(not set(d["supports"]["train"]) & set(d["supports"]["val"]), "video leak")
    names = {f"{k}{i}" for k in ("detector", "reader") for i in range(3)}
    require(set(d["weights"]) == names, "seed count")
    params = {}
    for k in sorted(names):
        p = folder / (k + ".npz")
        require(not p.is_symlink() and file_hash(p) == d["weights"][k], "model digest")
        if load:
            params[k] = point_scenes.load(p)
    return d, params


def limits(role, stage):
    if stage == "encode":
        return point_scenes.BLOCKS + len(bank.videos())
    if stage == "fit":
        import correspond
        import point_net

        require(point_net.SEEDS == SEEDS, "seeds")
        return (point_net.STEPS + correspond.STEPS) * len(SEEDS)
    n = len(trials.cases(role))
    if stage == "pilot":
        n = min(n, 2 * width(role))
    return n * len(list(trials.options(role, stage == "pilot")))


def worker(role, prefix, stage, rank):
    local = OUT / f"slot{rank}"
    require(read(OUT / "identity.json") == identity(role, prefix), "changed identity")
    live = {"steps": 0, "cells": 0, "processed": 0}

    def emit(n):
        if stage == "fit":
            live["steps"] = live["processed"] = n
        else:
            live["processed"] += 1
            live["steps"] += n
        atomic(local / (stage + ".live"), live)

    if stage == "fit":
        require(len(os.environ["FLEET_GPU_IDS"].split(",")) == 8 and 0 <= rank < 6, "fit devices")
        bank.fit(rank, emit)
    else:
        local = old.bind(rank, "match" if role == "depth" else "human")
        from point_actor import Diagnostic, Ensemble, Policy

        model = (Diagnostic if role == "depth" else Policy)(
            frozen.checkout(ROOT.parents[2]),
            heads.load(run_objects.checkpoint(), op.HEAD),
            old.prior.original(),
        )
        model.install(*old.previous())
        model.configure()
        params, forbidden = parent.components()
        model.install_new(*params)
        if stage == "encode":
            bank.collect(model, rank, local, emit)
        else:
            pilot = stage == "pilot"
            if not pilot and role != "gain":
                info, params = release(prefix, load=True)
                model.ensemble = Ensemble(params)
                for pool in info["supports"].values():
                    forbidden.update(pool)
            block = trials.cases(role)[rank :: width(role)]
            part = []
            for i, c in enumerate(block[:2] if pilot else block):
                loc = local / f"cell{i:03d}"
                loc.mkdir(exist_ok=True)
                row = trials.cell(role, model, c, loc, forbidden, pilot, emit)
                scoring.audit(row, role, pilot)
                part.append(row)
                live["cells"] += 1
                old.compact(report() / (("warm" if pilot else "part") + str(rank) + ".json"), part)
                atomic(local / (stage + ".live"), live)
        require(model.inputs_checked == model.calls, "policy audit")
    atomic(local / (stage + ".ok"), dict(live, rank=rank))


def diagnostic(e):
    d = parent.diagnostic(e)
    for fr in traceback.extract_tb(e.__traceback__):
        k = Path(fr.filename).stem
        if k.startswith("point_") or k == "correspond":
            d["at_" + k] = fr.lineno
    return d


def spawn(role, prefix, stage, i, attempt):
    local = OUT / f"slot{i}"
    local.mkdir(exist_ok=True)
    fail = local / (stage + ".failed")
    if fail.is_file():
        fail.rename(local / (stage + ".original_failure"))
    with (local / f"{stage}-{attempt}.log").open("ab") as fp:
        return subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), role, prefix, stage, str(i)],
            stdout=fp,
            stderr=subprocess.STDOUT,
        )


def group(role, prefix, stage):
    n = 6 if stage == "fit" else width(role)
    planned = limits(role, stage)
    after = 0
    starts = [0] * n
    pending = list(range(n))
    active = {}
    errors = {}
    progress(phase=PHASE[stage], steps=0, training=int(stage == "fit"), evaluating=int(role not in FITS))
    while True:
        for i, child in list(active.items()):
            code = child.poll()
            if code is None:
                continue
            del active[i]
            local = OUT / f"slot{i}"
            if code == 0 and (local / (stage + ".ok")).exists():
                continue
            if starts[i] < 2 and stage != "fit":
                pending.append(i)
            else:
                path = local / (stage + ".failed")
                errors[i] = read(path) if path.exists() else {"exit_code": code}
        if pending and not errors and time.monotonic() >= after:
            i = pending.pop(0)
            starts[i] += 1
            active[i] = spawn(role, prefix, stage, i, starts[i])
            after = time.monotonic() + 6
        rows = [read(path) for path in OUT.glob("slot*/" + stage + ".live")]
        totals = {k: sum(r[k] for r in rows) for k in ("cells", "steps", "processed")}
        if stage in PHASE:
            progress(
                phase=PHASE[stage],
                workers=n,
                active=len(active),
                failed=len(errors),
                training=int(stage == "fit"),
                evaluating=int(role not in FITS),
                restarts=sum(x > 1 for x in starts),
                planned=planned,
                **totals,
                **next(iter(errors.values()), {}),
            )
        if not active and (not pending or errors):
            break
        time.sleep(3)
    if errors:
        first = next(iter(errors.values()))
        atomic(OUT / "failed.json", first)
        atomic(report() / "failure.json", {"stage": stage, "errors": errors})
        progress(
            phase=9, failed_phase=PHASE[stage], steps=totals["steps"], failed=len(errors), training=0, **first
        )
        return None
    return dict(totals, starts=starts)


def run(role, prefix):
    require(ROOT.parents[2].name == "runs" and OUT == (ROOT / "out").resolve(), "fleet only")
    require(role in ROLES and re.fullmatch("jvpt20(-[a-z0-9-]+)?", prefix), "arm")
    require(
        os.environ["FLEET_RUN"] == prefix + "-" + role
        or (role in trials.EVAL and re.fullmatch(prefix + "-" + role + "-r[0-9]+", os.environ["FLEET_RUN"])),
        "task",
    )
    require(
        int(os.environ["FLEET_GPU_COUNT"])
        == len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
        == width(role),
        "allocation",
    )
    require(not (report() / "identity.json").exists(), "overwrite")
    progress(phase=0, steps=0, training=0)
    old.verify()
    parent.components()
    meta = identity(role, prefix)
    atomic(OUT / "identity.json", meta)
    atomic(report() / "identity.json", meta)
    stages = {}
    weights = {}
    schedule = {"fit": ("encode", "fit"), "gain": ("evaluate",)}.get(role, ("pilot", "evaluate"))
    for stage in schedule:
        if stage == "evaluate" and role != "gain":
            since = time.monotonic()
            info = release(prefix)
            while info is None:
                require(time.monotonic() - since < 7200, "upstream timeout")
                progress(phase=4, steps=0, training=0, evaluating=0, waiting=1)
                time.sleep(12)
                info = release(prefix)
            weights = info[0]["weights"]
            atomic(report() / "components.json", dict(meta, weights=weights))
        res = group(role, prefix, stage)
        if res is None:
            return 1
        stages[stage] = res
        atomic(report() / "stages.json", dict(meta, stages=stages))
    old.verify()
    parent.components()
    if role == "fit":
        stats, supports = bank.verify_fits()
        require(
            stages["encode"]["processed"] == limits(role, "encode")
            and stages["fit"]["processed"] == limits(role, "fit"),
            "coverage",
        )
        result = dict(
            meta,
            weights={k: v["sha"] for k, v in stats.items()},
            fits=stats,
            verified_after=True,
            unique_clips={k: len(v) for k, v in supports.items()},
            stages=stages,
        )
        atomic(report() / "done.json", result)
        atomic(OUT / "ready.json", dict(result, supports=supports))
    else:
        if role != "gain":
            require(release(prefix)[0]["weights"] == weights, "changed training")
        results = scoring.recount(report(), role, width(role))
        require(results["rollouts"] == stages["evaluate"]["processed"], "simulation count")
        old.compact(
            report() / "done.json",
            dict(
                meta,
                weights=weights,
                stages=stages,
                results=results,
                simulation_count=results["rollouts"],
                verified_after=True,
            ),
        )
    return 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    if len(argv) == 4:
        try:
            worker(*argv[:3], int(argv[3]))
        except Exception as e:
            traceback.print_exc()
            atomic(OUT / f"slot{int(argv[3])}" / (argv[2] + ".failed"), diagnostic(e))
            raise
    else:
        try:
            rc = run(*argv)
            if rc:
                time.sleep(105)
        except Exception as e:
            traceback.print_exc()
            details = diagnostic(e)
            atomic(OUT / "failed.json", details)
            atomic(report() / "failure.json", details)
            progress(phase=9, failed=1, training=0, steps=0, **details)
            time.sleep(105)
            raise
        sys.exit(rc)
