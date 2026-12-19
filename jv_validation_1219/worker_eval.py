"""One resident policy per assigned logical GPU. All output is scoped to a fresh work copy."""

from __future__ import annotations

import argparse
import os
import time
import traceback
from pathlib import Path

from frozen import (
    ROLES,
    TILES,
    assigned,
    checkout,
    report_dir,
    stamp,
    support_inventory,
    supports,
)
from protocol import OUT, ROOT, atomic, read, require


def run(role, rank):
    physical = os.environ["FLEET_GPU_IDS"].split(",")
    require(len(physical) == TILES and len(set(physical)) == TILES and 0 <= rank < TILES, "assignment")
    # Retain the fleet's CUDA_VISIBLE_DEVICES. Bind only this JAX client to its logical index.
    os.environ["MUJOCO_EGL_DEVICE_ID"] = physical[rank]
    private = OUT / f"slot{rank}"
    private.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(private / "mpl")
    os.environ["NUMBA_CACHE_DIR"] = str(private / "numba")
    import jax

    jax.config.update("jax_cuda_visible_devices", str(rank))
    import simulator

    simulator.OUT = private
    from actor import FrozenPolicy
    from trials import run_case

    require(jax.default_backend() == "gpu" and jax.device_count() == 1, "expected one logical GPU per child")
    assignment = assigned(role, rank)
    freeze = read(OUT / "frozen.json")
    require(freeze == stamp(role, freeze["model"]), "different source")
    folder = checkout(ROOT.parents[2])
    keys = supports()
    support_digest = support_inventory(keys)
    actor = FrozenPolicy(folder)
    print("policy loaded", rank, role, flush=True)
    rows = []
    env_steps = attempts = first_ok = 0
    for i, c in enumerate(assignment):
        dest = private / f"cell_{i:03d}"
        record = run_case(role, actor, c, keys, dest)
        atomic(dest / "record.json", record)
        rows.append(record)
        outcomes = list(record.get("detail", {}).values())
        if "initial" in record:
            outcomes.append(record["initial"])
        attempts += len(outcomes)
        env_steps += sum(x["steps"] for x in outcomes)
        first_ok += int(record.get("correct", record.get("first_success", record.get("requested", False))))
        if len(rows) % 3 == 0 or len(rows) == len(assignment):
            atomic(report_dir() / f"part{rank}.json", rows)
        atomic(
            private / "live.json",
            {
                "cells": len(rows),
                "attempts": attempts,
                "steps": env_steps,
                "primary_ok": first_ok,
                "updated": int(time.time()),
            },
        )
        print(rank, i + 1, len(assignment), env_steps, flush=True)
    require(len(rows) == len(assignment) and actor.calls > 0, "missing predictions")
    atomic(
        private / "audit.json",
        {
            "model": freeze["model"],
            "supports_sha": support_digest,
            "rank": rank,
            "query_count": actor.calls,
            "cold_load": True,
            "no_leakage": actor.inputs_checked == actor.calls,
        },
    )


def diagnostics(e):
    import re

    frames = traceback.extract_tb(e.__traceback__)
    result = {"error." + type(e).__name__[:42]: 1}
    for frame in frames:
        name = Path(frame.filename).stem
        if name in (
            "worker_eval",
            "frozen",
            "trials",
            "actor",
            "arena",
            "simulator",
            "network",
            "batches",
            "runtime",
            "policy_bridge",
            "protocol",
            "metrics",
            "dispatch",
        ):
            result["at_" + name] = frame.lineno
    if isinstance(e, ModuleNotFoundError) and re.fullmatch("[A-Za-z0-9_.]{1,35}", e.name or ""):
        result["missing_" + e.name] = 1
    text = str(e).lower()
    for key in (
        "cuda",
        "memory",
        "egl",
        "device",
        "shape",
        "file",
        "support",
        "scene",
        "checkpoint",
        "mismatch",
        "weight",
        "timeout",
        "duplicate",
        "parameter",
        "finite",
    ):
        if key in text:
            result["cause_" + key] = 1
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=ROLES)
    p.add_argument("rank", type=int)
    a = p.parse_args()
    try:
        run(a.role, a.rank)
    except Exception as err:
        atomic(OUT / f"slot{a.rank}" / "failure.json", diagnostics(err))
        raise
