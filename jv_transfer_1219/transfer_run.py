"""Two independent fits, then a paired factorial comparison on three evaluation cohorts."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import frozen
import ground_data
import ground_run
import heads
import job
import numpy as np
import object_plan as op
import on_policy
import run_objects
import splits
import transfer_eval as ev
import view_align
from protocol import OUT, ROOT, atomic, file_hash, progress, read, require

PREV = "ed613df585b5d093c914bb390b80d96cbad8dfa7"
ADAPTER = "9375da23db2b547710980570c4ea796373fcac87c1469ee6912737abfd5e204a"
FITS = ("gate", "align")
ROLES = FITS + ("human", "robot", "stress")
PHASE = {"capture": 1, "encode": 2, "fit": 3, "pilot": 4, "evaluate": 6}


def report():
    name = os.environ["FLEET_RUN"]
    require(re.fullmatch(r"jvtx19-[a-z0-9-]+", name), "bad run")
    return ROOT / "reports/jv_transfer_1219" / name


def find_out(name):
    require(re.fullmatch("jvtx19-[a-z0-9-]+|jvgm19-fit", name), "run name")
    runs = ROOT.parents[2]
    loc = list((runs / name).glob("*/work"))
    if not loc:
        return None
    require(
        len(loc) == 1 and loc[0].resolve().parents[2] == runs and not (loc[0] / "out").is_symlink(),
        "ambiguous origin",
    )
    return loc[0] / "out"


def original():
    path = find_out("jvgm19-fit")
    require(path is not None, "missing frozen action module")
    d = read(path / "release.json")
    ref = read(ROOT / "reports/jv_grounding_1219/jvgm19-fit/done.json")
    require(
        ref == d
        and d["code"] == PREV
        and d["model"] == op.MODEL
        and d["head_sha"] == op.HEAD
        and d["verified_after"]
        and d["adapter_sha"] == ADAPTER,
        "origin",
    )
    for rel in (
        "jv_grounding_1219/ground_model.py",
        "jv_grounding_1219/ground_agent.py",
        "jv_grounding_1219/ground_data.py",
        "jv_heads_1219/dual.py",
        "jv_validation_1219/arena.py",
    ):
        require(file_hash(ROOT / rel) == file_hash(path.parent / rel), "policy source drift")
    return ground_data.load_weights(path / "grounding.npz", ADAPTER)


def identity(role, prefix):
    return {
        "role": role,
        "prefix": prefix,
        "model": op.MODEL,
        "prior_status": op.HEAD,
        "adapter": ADAPTER,
        "code": os.environ["FLEET_SHA"],
        "trunk_updates": 0,
        "action_updates": 0,
        "horizon": splits.WINDOW,
    }


def release(role, prefix):
    require(role in FITS and re.fullmatch(r"jvtx19-[a-z0-9-]+|jvtx19", prefix), "bad fit role")
    base = find_out(prefix + "-" + role)
    if base is None:
        return None
    if not (base / "ready.json").exists():
        require(not (base / "failed.json").exists(), "upstream failed")
        return None
    d = read(base / "ready.json")
    require(
        all(d[k] == v for k, v in identity(role, prefix).items()) and d["verified_after"], "different run"
    )
    check = base / (role + ".npz")
    require(not check.is_symlink() and file_hash(check) == d["sha"], "wrong release")
    return d, check


def parameters(path):
    with np.load(path, allow_pickle=False) as z:
        p = {k: z[k] for k in z.files}
    require(
        p and all(a.dtype == np.float32 and np.isfinite(a).all() for a in p.values()), "nonfinite checkpoint"
    )
    return p


def fit(role):
    def notify(i, m):
        metrics = (
            {"val_stops": m["timely"], "val_pos": m["positive"]}
            if role == "gate"
            else {"human": m["human"], "robot": m["robot"]}
        )
        progress(
            phase=3,
            training=1,
            evaluating=0,
            steps=i,
            planned=on_policy.STEPS if role == "gate" else view_align.STEPS,
            **metrics,
        )

    if role == "gate":
        data, about = on_policy.dataset()
        params, stats = on_policy.train(data, notify)
    else:
        data, about = view_align.dataset()
        params, stats = view_align.train(data, original(), notify)
    require(not set(about["supports"]["train"]) & set(about["supports"]["val"]), "shared frames")
    path = OUT / (role + ".npz")
    heads.save(path, params)
    loaded = parameters(path)
    require(
        set(loaded) == set(params) and all(np.array_equal(loaded[k], v) for k, v in params.items()),
        "cold reload",
    )
    info = dict(about, **stats, sha=file_hash(path), parameters=sorted(params))
    atomic(OUT / "fit.json", info)


def limits(role, stage):
    if stage == "capture":
        return 2 * len(list(on_policy.cases()))
    if stage == "encode":
        return splits.TRAIN_LIMIT + splits.VAL_COUNT
    if stage == "pilot":
        return 16 * 2 * len(list(splits.codes("baseline")))
    if stage == "evaluate":
        return len(list(splits.scenes(role))) * 2 * sum(len(list(splits.codes(v))) for v in splits.MODES)
    return 0


def worker(role, prefix, stage, rank):
    local = job.bind(rank)
    require(read(OUT / "identity.json") == identity(role, prefix), "identity")
    live = {"steps": 0, "cells": 0, "processed": 0}

    def emit(n, k, t):
        live["steps"] += t
        live["cells"] += n
        live["processed"] += k
        atomic(local / (stage + ".live"), live)

    if stage == "fit":
        fit(role)
    else:
        from transfer_policy import TransferPolicy

        model = TransferPolicy(
            frozen.checkout(ROOT.parents[2]), heads.load(run_objects.checkpoint(), op.HEAD), original()
        )
        model.select("baseline")
        if stage == "capture":
            on_policy.collect(model, rank, local, emit)
        elif stage == "encode":
            view_align.extract(model, rank, local, emit)
        else:
            forbidden = set()
            if stage == "evaluate":
                weights = []
                for name in FITS:
                    info, path = release(name, prefix)
                    for pool in info["supports"].values():
                        forbidden.update(pool)
                    weights.append(parameters(path))
                model.install(*weights)
            pilot = stage == "pilot"
            cases = list(splits.scenes(role))[rank::8]
            rows = []
            for i, c in enumerate(cases[:2] if pilot else cases):
                folder = local / f"cell{i:03d}"
                folder.mkdir(exist_ok=True)
                row = ev.run_case(
                    c,
                    model,
                    folder,
                    ("baseline",) if pilot else splits.MODES,
                    forbidden,
                    lambda n: emit(0, 1, n),
                )
                rows.append(row)
                atomic(report() / (("pilot" if pilot else "part") + str(rank) + ".json"), rows)
                emit(1, 0, 0)
            if not pilot:
                require(len(rows) == len(cases), "missing cases")
        require(model.inputs_checked == model.calls, "input audit")
    atomic(local / (stage + ".ok"), dict(live, rank=rank))


def diagnostic(e):
    d = ground_run.diag(e)
    for f in traceback.extract_tb(e.__traceback__):
        k = Path(f.filename).stem
        if k.startswith("transfer_") or k in ("on_policy", "splits", "view_align"):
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
    n = 1 if stage == "fit" else 8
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
        and re.fullmatch("jvtx19(-[a-z0-9-]+)?", prefix)
        and (role not in FITS or os.environ["FLEET_RUN"] == prefix + "-" + role),
        "wrong task",
    )
    require(
        int(os.environ["FLEET_GPU_COUNT"]) == len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 8,
        "allocation",
    )
    require(not (report() / "identity.json").exists(), "overwrite")
    progress(phase=0, steps=0, training=0)
    run_objects.verify()
    original()
    meta = identity(role, prefix)
    atomic(OUT / "identity.json", meta)
    atomic(report() / "identity.json", meta)
    stages = {"gate": ("capture", "fit"), "align": ("encode", "fit")}.get(role, ("pilot", "evaluate"))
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
                    gate_ready=int(bool(releases[0])),
                    align_ready=int(bool(releases[1])),
                )
                time.sleep(12)
            hashes = {k: t[0]["sha"] for k, t in zip(FITS, releases)}
            atomic(report() / "components.json", dict(meta, hashes=hashes))
        outcome = group(role, prefix, stage)
        if outcome is None:
            return 1
        totals[stage] = outcome
        atomic(report() / "stages.json", dict(meta, stages=totals))
    run_objects.verify()
    original()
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
