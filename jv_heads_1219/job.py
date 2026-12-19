"""Single-host cohorts. Hand off only an atomic head with an exact training run identity."""

from __future__ import annotations

import os
import re
import sys
import traceback
from pathlib import Path

import assess
import design
import dual
import frozen
import heads
import numpy as np
from protocol import (
    DEV,
    HELD,
    OUT,
    ROOT,
    array_hash,
    atomic,
    file_hash,
    pairs,
    progress,
    read,
    require,
)
from worker_eval import diagnostics

N = 8
TRAIN_CODE = "5adc8f1979dd105467a672afc4825e02ac09f37f"


def validate_code(info, origin, work):
    if info["code"] == os.environ["FLEET_SHA"]:
        return
    require(origin == "jvh19-fit" and info["code"] == TRAIN_CODE, "unexpected training version")
    # Only the evaluation harness changed in the paired replay. No alternate model loader.
    for file in (
        "jv_heads_1219/heads.py",
        "jv_heads_1219/policy_head.py",
        "jv_recovery_1219/network.py",
        "jv_validation_1219/actor.py",
        "jv_validation_1219/frozen.py",
        "joint_video_1222/joint_core.py",
        "joint_video_1222/policy_bridge.py",
        "joint_video_1222/runtime.py",
    ):
        require(file_hash(work / file) == file_hash(ROOT / file), "model code mismatch")


def report():
    run = os.environ["FLEET_RUN"]
    require(re.fullmatch(r"jvh19-[a-z0-9-]+", run), "run name")
    return ROOT / "reports/jv_heads_1219" / run


def head_source(origin):
    require(re.fullmatch(r"jvh19-fit[a-z0-9-]*", origin), "origin")
    paths = list((ROOT.parents[2] / origin).glob("*/work"))
    if not paths:
        return None
    require(len(paths) == 1 and paths[0].resolve().parents[2] == ROOT.parents[2], "trainer path")
    base = paths[0] / "out"
    if (base / "head.json").is_file():
        info = read(base / "head.json")
        validate_code(info, origin, paths[0])
        require(
            info["model"] == design.MODEL
            and info["origin"] == origin
            and info["frozen_verified"]
            and info["role"] == "fit",
            "wrong head identity",
        )
        path = base / "status.npz"
        require(
            not path.is_symlink()
            and path.resolve().parent == base.resolve()
            and file_hash(path) == info["head_sha"],
            "invalid head",
        )
        return path, info
    require(not (base / "train_failed.json").is_file(), "trainer failed")
    return None


def bind(rank):
    devices = os.environ["FLEET_GPU_IDS"].split(",")
    require(len(devices) == N and len(set(devices)) == N and 0 <= rank < N, "invalid GPU assignment")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = devices[rank]
    local = OUT / f"slot{rank}"
    local.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(local / "mpl")
    os.environ["NUMBA_CACHE_DIR"] = str(local / "numba")
    if hasattr(os, "sched_setaffinity"):
        valid = sorted(os.sched_getaffinity(0))
        if len(valid) >= 4 * N:
            os.sched_setaffinity(0, valid[rank::N][:12])
    import jax

    jax.config.update("jax_cuda_visible_devices", str(rank))
    require(jax.default_backend() == "gpu" and jax.device_count() == 1, "one logical device")
    import simulator

    simulator.OUT = local
    return local


def train():
    from policy_head import VALIDATION

    caches = []
    checks = []
    for i in range(N):
        folder = OUT / f"slot{i}"
        with np.load(folder / "cache.npz", allow_pickle=False) as f:
            caches.append({k: f[k] for k in f.files})
        checks.append(read(folder / "extracted.json"))
    x, y, dev, keys = (np.concatenate([f[k] for f in caches]) for k in ("x", "y", "dev", "keys"))
    train_keys = set(keys[~dev].tolist())
    val_keys = set(keys[dev].tolist())
    require(
        not (set(keys.tolist()) & (set(DEV) | set(HELD)))
        and not (train_keys & val_keys)
        and val_keys == VALIDATION
        and len(train_keys) >= 6
        and dev.sum() >= 32
        and (~dev).sum() >= 128,
        "data split",
    )
    for mask in (dev, ~dev):
        require((y[mask, 0, 0] > 0).any() and (y[mask, 1, 0] > 0).any(), "unbalanced phases")

    def emit(i, count):
        progress(
            phase=3,
            training=1,
            evaluating=0,
            steps=i,
            planned=heads.STEPS,
            validation_pairs=int(dev.sum()),
            val_both=count,
        )

    result = heads.fit(x, y, dev, OUT / "status.npz", emit)
    meta = read(OUT / "identity.json")
    require(frozen.verify_checkpoint(frozen.checkout(ROOT.parents[2])) == design.MODEL, "weights changed")
    info = dict(
        meta,
        **result,
        train_tasks=sorted(train_keys),
        validation_tasks=sorted(val_keys),
        frozen_verified=True,
        extraction=checks,
        cache_digest=array_hash(x, y, dev),
    )
    atomic(report() / "training.json", info)
    atomic(OUT / "head.json", info)


def trials(role, rank, model, local, stage, emit):
    from arena import prefix_for
    from batches import Support

    regular = role == "fit"
    bank = frozen.supports()
    require(frozen.support_inventory(bank) == design.reference_info()["supports_sha"], "support inventory")
    dev = Support(pairs()) if regular else None
    assigned = assess.setup_cases(role, rank, N)
    rows = []
    steps = attempts = 0
    certs = {}
    output = report() / (("baseline" if stage == "control" else "part") + str(rank) + ".json")
    modes = assess.MODES if regular else (("original", "free") if stage == "control" else ("learned",))
    if stage == "paired":
        require(not regular and model.head is not None, "paired head")
        modes = dual.MODES
    for idx, c in enumerate(assigned):
        cell = local / f"case{idx:03d}"
        cell.mkdir(exist_ok=True)
        record = cell / (stage + ".json")
        if record.exists():
            result = read(record)
        else:
            if regular:
                if c["split"] == "dev":
                    rgb = dev.rgb(
                        dict(c, support_task=c["task"], rank=c["support_rank"], condition="correct")
                    )
                else:
                    rgb = frozen.video_for(bank, c, "correct")
                pre = prefix_for(c["task"], c["init"], c["reset_seed"]) if c["ordinal"] == 2 else None
                result = dict(c, support_sha=array_hash(rgb), eligible=True, arms={})
                if c["ordinal"] == 2 and pre is None:
                    result.update(eligible=False, reason="missing_verified_grasp")
                else:
                    for mode in modes:
                        result["arms"][mode] = assess.ordinary(model, c, rgb, pre, mode, cell)
            else:
                tag = (c["task"], c["init"])
                if stage in ("control", "paired"):
                    if tag not in certs:
                        certs[tag] = dual.certify(c)
                    fixture = certs[tag]
                    result = dict(c, eligible=fixture["a"] and fixture["b"], fixture=fixture, arms={})
                    if not result["eligible"]:
                        result["reason"] = "not_both_feasible"
                else:
                    result = read(cell / "control.json")
                    require(all(result[k] == v for k, v in c.items()), "stale controls")
                if result["eligible"]:
                    for mode in modes:
                        result["arms"][mode] = dual.evaluate(model, c, bank, result["fixture"], mode, cell)
            if stage != "control":
                assess.audit_pair(result, role)
            atomic(record, result)
        require(all(result[k] == v for k, v in c.items()), "resume mismatch")
        if result["eligible"]:
            for mode in modes:
                data = result["arms"][mode]
                branches = data if regular else data["branches"]
                steps += sum(t["steps"] for t in branches.values())
                attempts += len(branches)
        rows.append(result)
        atomic(output, rows)
        emit(len(rows), attempts, steps)
    require(model.calls == model.inputs_checked, "model input audit")
    atomic(
        local / (stage + ".ok"),
        {
            "rank": rank,
            "cells": len(rows),
            "calls": model.calls,
            "head_calls": model.overrides,
            "model": design.MODEL,
            "attempts": attempts,
            "steps": steps,
        },
    )


def child(role, stage, rank, origin):
    local = bind(rank)
    if stage == "train":
        train()
        return
    from policy_head import Policy, extract

    def emit(cells, attempts, steps):
        atomic(local / (stage + ".live"), {"cells": cells, "attempts": attempts, "steps": steps})

    head = None
    if stage in ("eval", "paired"):
        path, info = head_source(origin)
        head = heads.load(path, info["head_sha"])
    model = Policy(frozen.checkout(ROOT.parents[2]), head)
    if stage == "extract":
        extract(model, rank, N, local, emit)
    else:
        trials(role, rank, model, local, stage, emit)


def diagnose(e):
    d = diagnostics(e)
    for frame in traceback.extract_tb(e.__traceback__):
        stem = Path(frame.filename).stem
        if stem in (
            "job",
            "cohort",
            "dual",
            "heads",
            "assess",
            "policy_head",
            "design",
            "actor",
            "batches",
            "frozen",
        ):
            d["at_" + stem] = frame.lineno
    return d


if __name__ == "__main__":
    role, stage, r, origin = sys.argv[1:]
    try:
        child(role, stage, int(r), origin)
    except Exception as e:
        traceback.print_exc()
        atomic(OUT / f"slot{r}" / (stage + ".failed"), diagnose(e))
        raise
