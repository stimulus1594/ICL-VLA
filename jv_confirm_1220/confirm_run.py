"""Single-node jobs. The verifier trains independently of the four paired replay jobs."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import camera_bank
import clock_trials as trials
import confirm_score as ev
import frozen
import heads
import numpy as np
import object_plan as op
import open_run as old
import rebuild
import run_objects
import verify_rgb
from protocol import OUT, ROOT, atomic, file_hash, progress, read, require

PARENT = "24092f4710d72003c5fcde828de817a0b05cdcfb"
PIN = {
    "state": "bfc97710602b66b3f088cdf3669fa7d69c7fadd2813571f996c566883a3c5336",
    "match": "421adc7fb4d6c0a7a9e303616a34c0c2ee0da7af63720a9996f2abae3ef9bb99",
}
ROLES = ("guard", *ev.ROLES)
FITS = ("guard",)
PHASE = {"encode": 1, "fit": 2, "episodes": 3}


def report():
    name = os.environ["FLEET_RUN"]
    require(re.fullmatch("jvdc20-[a-z0-9-]+", name), "job name")
    return ROOT / "reports/jv_confirm_1220" / name


def shared(name):
    require(re.fullmatch(r"(jvdc20|jvoc20)-[a-z0-9-]+", name), "run name")
    runs = ROOT.parents[2]
    bases = list((runs / name).glob("*/work"))
    if not bases:
        return None
    require(
        len(bases) == 1 and bases[0].resolve().parents[2] == runs and not bases[0].is_symlink(),
        "ambiguous run",
    )
    out = bases[0] / "out"
    require(not out.is_symlink(), "linked release")
    return out


def parameters(folder, name, sha):
    path = folder / (name + ".npz")
    require(not path.is_symlink() and file_hash(path) == sha, "parameter checksum")
    return old.prior.parameters(path)


def components():
    weights = []
    forbidden = set()
    for role, digest in PIN.items():
        name = "jvoc20-" + role
        out = shared(name)
        require(out is not None, "upstream missing")
        ref = read(ROOT / "reports/jv_open_1220" / name / "done.json")
        meta = read(out / "ready.json")
        expected = dict(old.identity(role, "jvoc20"), code=PARENT, sha=digest, verified_after=True)
        require(all(ref[k] == meta[k] == v for k, v in expected.items()), "not Phase release")
        require(
            meta["best"] == ref["best"] and meta["best"]["step"] == (600 if role == "state" else 1350),
            "selection",
        )
        require(not (set(meta["supports"]["train"]) & set(meta["supports"]["val"])), "overlap")
        for clips in meta["supports"].values():
            forbidden.update(clips)
        for rel in (
            "jv_open_1220/phase4.py",
            "jv_open_1220/open_policy.py",
            "jv_open_1220/visual_match.py",
            "jv_open_1220/open_samples.py",
            "jv_transfer_1219/splits.py",
            "jv_grounding_1219/ground_agent.py",
        ):
            require(file_hash(ROOT / rel) == file_hash(out.parent / rel), "modified parent")
        weights.append(parameters(out, role, digest))
    return weights, forbidden


def identity(role, prefix):
    return dict(
        old.identity(role, prefix),
        upstream=PARENT,
        phase_sha=PIN["state"],
        match_sha=PIN["match"],
        replay=True,
        main_baseline="phase",
        verifier_classes=verify_rgb.N,
        delay_steps=[0, 1, 5],
        oracle_arms=list(trials.ARMS[2:]) if role.startswith("oracle-") else [],
    )


def release(prefix, *, optional=False):
    base = shared(prefix + "-guard")
    if base is None:
        return None
    if not (base / "ready.json").exists():
        require(optional or not (base / "failed.json").exists(), "guard failed")
        return None
    meta = read(base / "ready.json")
    require(
        all(meta[k] == v for k, v in identity("guard", prefix).items()) and meta["verified_after"],
        "guard lineage",
    )
    require(not set(meta["supports"]["train"]) & set(meta["supports"]["val"]), "cross split")
    return meta, parameters(base, "guard", meta["guard_sha"])


def width(role):
    return camera_bank.WORKERS if role == "guard" else 8


def limits(role, stage):
    if stage == "encode":
        return len(camera_bank.physical_cases()) + len(camera_bank.supports())
    if stage == "episodes":
        return len(trials.cases(role)) * 2 * len(trials.CODES) * len(trials.arms(role))
    return 0


def fit():
    data, supports = camera_bank.dataset()
    counts = rebuild.inventory(data)
    atomic(report() / "coverage.json", {"initial": counts})

    def notify(n, split, have):
        if n % 4 == 0:
            progress(
                phase=2,
                training=1,
                steps=n,
                validation=int(split == "val"),
                **{"have_" + str(i): int(a) for i, a in enumerate(have)},
            )

    require(min(counts["train"]["demo"]) > 0, "empty demonstration category")
    if min(counts["train"]["wrist"]) < 8 or min(counts["val"]["wrist"]) < 2:
        from confirm_agent import Frozen

        model = Frozen(
            frozen.checkout(ROOT.parents[2]),
            heads.load(run_objects.checkpoint(), op.HEAD),
            old.prior.original(),
        )
        coverage = rebuild.supplement(data, model, notify)
    else:
        coverage = {"before": counts, "after": counts, "supplemental": 0}
    atomic(report() / "coverage.json", coverage)
    params, stats = verify_rgb.fit(*data)
    stats["coverage"] = coverage
    path = OUT / "guard.npz"
    heads.save(path, params)
    sha = file_hash(path)
    loaded = parameters(OUT, "guard", sha)
    require(all(np.array_equal(loaded[k], v) for k, v in params.items()), "reload")
    atomic(OUT / "fit.json", {"guard_sha": sha, "stats": stats, "supports": supports})
    progress(
        phase=2,
        training=1,
        steps=1,
        planned=1,
        demo_acc=stats["demo_acc"],
        wrist_acc=stats["wrist_acc"],
        same_keep=stats["same_keep"],
        different_accept=stats["different_accept"],
    )


def worker(role, prefix, stage, rank):
    local = old.bind(rank, "match" if role == "guard" else "human")
    require(read(OUT / "identity.json") == identity(role, prefix), "changed identity")
    live = {"cells": 0, "steps": 0, "processed": 0}

    def emit(n):
        live["processed"] += 1
        live["steps"] += n
        atomic(local / (stage + ".live"), live)

    if stage == "fit":
        fit()
    else:
        from confirm_agent import Frozen

        model = Frozen(
            frozen.checkout(ROOT.parents[2]),
            heads.load(run_objects.checkpoint(), op.HEAD),
            old.prior.original(),
        )
        model.install(*old.previous())
        model.configure()
        params, forbidden = components()
        model.install_new(*params)
        if stage == "encode":
            camera_bank.build(model, rank, local, emit)
        else:
            model.verifier = None
            for i, c in enumerate(trials.cases(role)[rank::8]):
                if model.verifier is None:
                    info = release(prefix, optional=True)
                    if info is not None:
                        doc, model.verifier = info
                        for pool in doc["supports"].values():
                            forbidden.update(pool)
                folder = local / f"cell{i:03d}"
                folder.mkdir(exist_ok=True)
                trials.collect(role, model, c, folder, forbidden, emit)
                live["cells"] += 1
                atomic(local / (stage + ".live"), live)
        require(model.inputs_checked == model.calls, "actor audit")
    atomic(local / (stage + ".ok"), dict(live, rank=rank))


def diagnostic(e):
    d = old.diagnostic(e)
    for fr in traceback.extract_tb(e.__traceback__):
        stem = Path(fr.filename).stem
        if stem.startswith("confirm_") or stem in ("clock_trials", "verify_rgb", "camera_bank"):
            d["at_" + stem] = fr.lineno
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
        if stage != "fit":
            progress(
                phase=PHASE[stage],
                workers=n,
                active=len(active),
                failed=len(errors),
                training=0,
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


def publish(role, prefix):
    deadline = time.monotonic() + 7200
    info = release(prefix, optional=True)
    if info is None:
        rebuild.write_partial(role, report())
    while info is None:
        require(time.monotonic() < deadline, "verifier timeout")
        progress(phase=4, waiting=1, training=0, evaluating=0, steps=0)
        time.sleep(12)
        info = release(prefix)
    doc, guard = info
    forbidden = set().union(*doc["supports"].values())
    atomic(report() / "components.json", dict(identity(role, prefix), guard_sha=doc["guard_sha"]))
    completed = 0
    for rank in range(8):
        part = []
        for i, c in enumerate(trials.cases(role)[rank::8]):
            row = trials.assemble(role, c, OUT / f"slot{rank}" / f"cell{i:03d}", guard, forbidden)
            ev.audit(role, row)
            part.append(row)
            completed += 1
        old.compact(report() / f"part{rank}.json", part)
        progress(
            phase=5, processed=completed, planned=len(trials.cases(role)), steps=0, training=0, evaluating=1
        )
    summary = ev.recount(report(), role)
    require(release(prefix)[0]["guard_sha"] == doc["guard_sha"], "different verifier")
    return doc["guard_sha"], summary


def run(role, prefix):
    require(ROOT.parents[2].name == "runs" and OUT == (ROOT / "out").resolve(), "fleet only")
    require(role in ROLES and re.fullmatch("jvdc20(-[a-z0-9-]+)?", prefix), "role")
    require(
        os.environ["FLEET_RUN"] == prefix + "-" + role
        or (role in ev.ROLES and re.fullmatch(prefix + "-" + role + "-r[0-9]+", os.environ["FLEET_RUN"])),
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
    components()
    meta = identity(role, prefix)
    atomic(OUT / "identity.json", meta)
    atomic(report() / "identity.json", meta)
    stages = {}
    if prefix == "jvdc20-r2":
        previous = rebuild.prior(shared("jvdc20-" + role), role, meta)
        count = rebuild.restore(previous, role)
        receipt = {"source": rebuild.ORIGINAL, "restored": count, "role": role, "read_only": True}
        atomic(report() / "restored.json", receipt)
    for stage in ("encode", "fit") if role == "guard" else ("episodes",):
        result = group(role, prefix, stage)
        if result is None:
            return 1
        stages[stage] = result
        atomic(report() / "stages.json", dict(meta, stages=stages))
    old.verify()
    components()
    if role == "guard":
        d = read(OUT / "fit.json")
        require(d["guard_sha"] == file_hash(OUT / "guard.npz"), "guard changed")
        doc = dict(meta, **d, stages=stages, verified_after=True)
        public = {k: v for k, v in doc.items() if k != "supports"}
        public["support_counts"] = {k: len(v) for k, v in d["supports"].items()}
        atomic(report() / "done.json", public)
        atomic(OUT / "ready.json", doc)
    else:
        digest, summary = publish(role, prefix)
        require(stages["episodes"]["processed"] == summary["rollouts"], "count mismatch")
        old.compact(
            report() / "done.json",
            dict(meta, guard_sha=digest, result=summary, verified_after=True, stages=stages),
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
