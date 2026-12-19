"""Official fleet entry for training two independent modules and running the joint ablation."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import frozen
import heads
import job
import lift_metrics as ev
import numpy as np
import object_plan as op
import on_policy
import open_samples
import phase4
import pick
import run_objects
import splits
import transfer_run as prior
from protocol import OUT, ROOT, atomic, file_hash, progress, read, require

FITS = ("state", "match")
ROLES = FITS + ("human", "robot", "stress")
PHASE = {"capture": 1, "encode": 2, "fit": 3, "pilot": 4, "evaluate": 6}
OLD = {
    "gate": "69cbedb83c1d6fc58f0a7e1c3f55f9224bc50ef0095399c8848010130eda0b49",
    "align": "61e6fb912c4e6c9ecd1dd90f146035a7f824aece35549baf2ead8b7aa44091ab",
}
PARENT = "9dd2788b442f570434f972bab5050ba9643c54d6"


def report():
    name = os.environ["FLEET_RUN"]
    require(re.fullmatch(r"jvoc20-[a-z0-9-]+", name), "name")
    return ROOT / "reports/jv_open_1220" / name


def previous():
    x = []
    for name, digest in OLD.items():
        path = prior.find_out("jvtx19-" + name)
        require(path is not None, "missing upstream")
        meta = read(path / "ready.json")
        require(
            meta["role"] == name
            and meta["verified_after"]
            and meta["code"] == PARENT
            and meta["model"] == op.MODEL
            and meta["adapter"] == prior.ADAPTER
            and meta["sha"] == digest,
            "prior manifest",
        )
        f = path / (name + ".npz")
        require(not f.is_symlink() and file_hash(f) == digest, "prior parameters")
        for rel in (
            "jv_transfer_1219/transfer_policy.py",
            "jv_transfer_1219/on_policy.py",
            "jv_transfer_1219/splits.py",
        ):
            require(file_hash(ROOT / rel) == file_hash(path.parent / rel), "changed prior policy code")
        x.append(prior.parameters(f))
    return x


def verify():
    run_objects.verify()
    prior.original()
    previous()


def identity(role, prefix):
    return dict(
        prior.identity(role, prefix),
        old_gate=OLD["gate"],
        old_align=OLD["align"],
        window=splits.WINDOW,
        states=list(phase4.STATES),
        held_categories=list(open_samples.UNSEEN),
    )


def release(role, prefix):
    require(role in FITS and re.fullmatch(r"jvoc20(-[a-z0-9-]+)?", prefix), "dependency name")
    roots = list((ROOT.parents[2] / (prefix + "-" + role)).glob("*/work"))
    if not roots:
        return None
    require(len(roots) == 1 and roots[0].resolve().parents[2] == ROOT.parents[2], "ambiguous release")
    base = roots[0] / "out"
    require(not base.is_symlink(), "link")
    if not (base / "ready.json").is_file():
        require(not (base / "failed.json").exists(), "trainer failed")
        return None
    info = read(base / "ready.json")
    require(
        all(info[k] == v for k, v in identity(role, prefix).items()) and info["verified_after"],
        "incompatible training",
    )
    f = base / (role + ".npz")
    require(not f.is_symlink() and file_hash(f) == info["sha"], "release digest")
    return info, f


def fit(role):
    def notify(i, d):
        metrics = (
            {"timely": d["timely"], "positive": d["positive"], "early": d["early"]}
            if role == "state"
            else {
                "human_cm": d["human_cm"],
                "robot_cm": d["robot_cm"],
                "human_top1": d["human_top1"],
                "robot_top1": d["robot_top1"],
            }
        )
        progress(phase=3, training=1, evaluating=0, steps=i, planned=module.STEPS, **metrics)

    if role == "state":
        module = phase4
        data, about = phase4.dataset()
    else:
        import visual_match as module

        data, about = open_samples.dataset()
    weights, stats = module.train(data, notify)
    require(not set(about["supports"]["train"]) & set(about["supports"]["val"]), "shared clips")
    path = OUT / (role + ".npz")
    heads.save(path, weights)
    loaded = prior.parameters(path)
    require(
        loaded.keys() == weights.keys() and all(np.array_equal(loaded[k], v) for k, v in weights.items()),
        "reload",
    )
    atomic(OUT / "fit.json", dict(about, **stats, sha=file_hash(path), parameters=sorted(weights)))


def width(role):
    return 4 if role == "match" else 8


def bind(rank, role):
    if width(role) == 8:
        return job.bind(rank)
    devices = os.environ["FLEET_GPU_IDS"].split(",")
    require(len(devices) == len(set(devices)) == 4 and 0 <= rank < 4, "allocation")
    local = OUT / f"slot{rank}"
    local.mkdir(exist_ok=True)
    os.environ.update(
        MUJOCO_EGL_DEVICE_ID=devices[rank],
        MPLCONFIGDIR=str(local / "mpl"),
        NUMBA_CACHE_DIR=str(local / "numba"),
    )
    if hasattr(os, "sched_setaffinity"):
        cpu = sorted(os.sched_getaffinity(0))
        if len(cpu) >= 16:
            os.sched_setaffinity(0, cpu[rank::4][:12])
    import jax

    jax.config.update("jax_cuda_visible_devices", str(rank))
    require(jax.default_backend() == "gpu" and jax.device_count() == 1, "single device")
    import simulator

    simulator.OUT = local
    return local


def limits(role, stage):
    if stage == "capture":
        return 2 * len(list(on_policy.cases()))
    if stage == "encode":
        return len(open_samples.cases())
    if stage == "pilot":
        return 16 * 2 * len(list(pick.options("previous")))
    if stage == "evaluate":
        return len(list(splits.scenes(role))) * 2 * sum(len(list(pick.options(v))) for v in pick.VARIANTS)
    return 0


def compact(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".partial")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False))
    require(tmp.stat().st_size < 5 * 1024 * 1024, "report size")
    tmp.replace(path)


def worker(role, prefix, stage, rank):
    local = bind(rank, role)
    require(read(OUT / "identity.json") == identity(role, prefix), "source changed")
    live = {"steps": 0, "cells": 0, "processed": 0}

    def emit(n, k, t):
        live["cells"] += n
        live["processed"] += k
        live["steps"] += t
        atomic(local / (stage + ".live"), live)

    if stage == "fit":
        fit(role)
    else:
        from open_policy import Policy

        model = Policy(
            frozen.checkout(ROOT.parents[2]), heads.load(run_objects.checkpoint(), op.HEAD), prior.original()
        )
        model.install(*previous())
        model.configure()
        if stage == "capture":
            phase4.collect(model, rank, local, emit)
        elif stage == "encode":
            open_samples.extract(model, rank, local, emit, width(role))
        else:
            pilot = stage == "pilot"
            forbidden = set()
            if not pilot:
                weights = []
                for name in FITS:
                    meta, path = release(name, prefix)
                    for pool in meta["supports"].values():
                        forbidden.update(pool)
                    weights.append(prior.parameters(path))
                model.install_new(*weights)
            cases = list(splits.scenes(role))[rank::8]
            variants = ("previous",) if pilot else pick.VARIANTS
            rows = []
            for i, c in enumerate(cases[:2] if pilot else cases):
                folder = local / f"cell{i:03d}"
                folder.mkdir(exist_ok=True)
                row = pick.sample(c, model, folder, variants, forbidden, lambda n: emit(0, 1, n))
                ev.audit(row, variants)
                rows.append(row)
                compact(report() / (("pilot" if pilot else "part") + str(rank) + ".json"), rows)
                emit(1, 0, 0)
        require(model.inputs_checked == model.calls, "inputs")
    atomic(local / (stage + ".ok"), dict(live, rank=rank))


def diagnostic(e):
    d = prior.diagnostic(e)
    for f in traceback.extract_tb(e.__traceback__):
        k = Path(f.filename).stem
        if k in ("open_run", "visual_match", "open_samples", "phase4", "open_policy", "lift_metrics", "pick"):
            d["at_" + k] = f.lineno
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
    n = 1 if stage == "fit" else width(role)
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
        if stage != "fit":
            progress(
                phase=PHASE[stage],
                workers=n,
                active=len(active),
                failed=len(errors),
                training=0,
                evaluating=int(role not in FITS),
                restarts=sum(x > 1 for x in starts),
                planned=limits(role, stage),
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
    require(
        role in ROLES
        and re.fullmatch("jvoc20(-[a-z0-9-]+)?", prefix)
        and (role not in FITS or os.environ["FLEET_RUN"] == prefix + "-" + role),
        "wrong task",
    )
    require(
        int(os.environ["FLEET_GPU_COUNT"])
        == len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
        == width(role),
        "allocation",
    )
    require(not (report() / "identity.json").exists(), "overwrite")
    progress(phase=0, steps=0, training=0)
    verify()
    meta = identity(role, prefix)
    atomic(OUT / "identity.json", meta)
    atomic(report() / "identity.json", meta)
    stages = {"state": ("capture", "fit"), "match": ("encode", "fit")}.get(role, ("pilot", "evaluate"))
    totals = {}
    hashes = {}
    for stage in stages:
        if stage == "evaluate":
            end = time.monotonic() + 10800
            while True:
                releases = [release(k, prefix) for k in FITS]
                if all(releases):
                    break
                require(time.monotonic() < end, "upstream timeout")
                progress(
                    phase=5,
                    steps=0,
                    waiting=1,
                    training=0,
                    evaluating=0,
                    state_ready=int(bool(releases[0])),
                    match_ready=int(bool(releases[1])),
                )
                time.sleep(12)
            hashes = {k: t[0]["sha"] for k, t in zip(FITS, releases)}
            atomic(report() / "components.json", dict(meta, hashes=hashes))
        outcome = group(role, prefix, stage)
        if outcome is None:
            return 1
        totals[stage] = outcome
        atomic(report() / "stages.json", dict(meta, stages=totals))
    verify()
    if role in FITS:
        info = read(OUT / "fit.json")
        require(file_hash(OUT / (role + ".npz")) == info["sha"], "changed checkpoint")
        result = dict(meta, **info, stages=totals, verified_after=True)
        # The training video manifest stays private. Public reports contain counts and digests.
        public = {k: v for k, v in result.items() if k != "supports"}
        public["clip_counts"] = {k: len(v) for k, v in result["supports"].items()}
        atomic(report() / "done.json", public)
        atomic(OUT / "ready.json", result)
    else:
        require(all(release(k, prefix)[0]["sha"] == hashes[k] for k in FITS), "changed fit")
        stats = ev.recount(report(), role)
        require(totals["evaluate"]["processed"] == 80 * sum(g["eligible"] for g in stats.values()), "counts")
        atomic(
            report() / "done.json",
            dict(meta, hashes=hashes, summary=stats, stages=totals, verified_after=True),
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
