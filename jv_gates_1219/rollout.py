"""Run a complete within-case 3 x 3 gate experiment on one device."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import frozen
import numpy as np
from design import (
    MODEL,
    MODES,
    REQUESTS,
    Recorder,
    assigned,
    check_pairing,
    key,
    query_csv,
    reference,
    requests,
    verify_a,
)
from protocol import OUT, array_hash, atomic, pairs, read, require
from worker_eval import diagnostics


def evaluate_one(case, rgb, prefix, model, private):
    import runtime
    import trials

    require((prefix is not None) == (case["ordinal"] == 2), "wrong request snapshot")
    folder = private / "traces"
    folder.mkdir(parents=True, exist_ok=True)
    order = [(req, m) for req in REQUESTS for m in MODES]
    random.Random(case["first_seed"] + case["ordinal"]).shuffle(order)
    arms = {req: {} for req in REQUESTS}
    traces = []
    for req, mode in order:
        obs = Recorder(mode)
        item, trace = trials.attempt(
            model,
            case,
            rgb,
            runtime.history_inputs(),
            case["first_seed"],
            request=requests(case)[req],
            prefix=prefix,
            gate_study=obs,
        )
        trace["gate_queries"] = np.asarray(json.dumps(obs.queries, allow_nan=False))
        trace["physical_steps"] = np.asarray(obs.transitions, dtype=float).reshape(-1, 8)
        trials.store(folder / f"{req}_{mode}.npz", trace)
        arms[req][mode] = obs.finish(item, case["ordinal"])
        traces.append((case, req, mode, obs.queries))
    check_pairing(arms)
    first = arms["requested"]["A"]
    # The same clips and measured prefix are used in all nine independent episodes.
    result = dict(
        case,
        eligible=True,
        support_sha=array_hash(rgb),
        prefix_sha=array_hash(prefix) if prefix is not None else first["scene_sha"],
        arms=arms,
    )
    if case["split"] == "held":
        result["baseline_audit"] = verify_a(case, result)
    return result, traces


def work(rank, n):
    import time

    physical = os.environ["FLEET_GPU_IDS"].split(",")
    require(len(physical) == n == len(set(physical)) and "0" not in physical, "GPU assignment")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = physical[rank]
    private = OUT / f"slot{rank}"
    private.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(private / "mpl")
    os.environ["NUMBA_CACHE_DIR"] = str(private / "numba")
    # Keep compiler and CPU inference thread pools within this process's share.
    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        available = sorted(os.sched_getaffinity(0))
        if len(available) >= n * 4:
            os.sched_setaffinity(0, available[rank::n][:12])
    import jax

    jax.config.update("jax_cuda_visible_devices", str(rank))
    import simulator

    simulator.OUT = private
    import gate_summary
    from actor import FrozenPolicy
    from arena import prefix_for
    from batches import Support
    from protocol import ROOT

    require(jax.default_backend() == "gpu" and jax.device_count() == 1, "one device required")
    require(read(OUT / "identity.json")["model"] == MODEL, "wrong weights")
    model = FrozenPolicy(frozen.checkout(ROOT.parents[2]))
    dev = Support(pairs())
    held = frozen.supports()
    require(
        frozen.support_inventory(held) == read(frozen.REFERENCE / "done.json")["supports_sha"],
        "held map drift",
    )
    plan = assigned(rank, n)
    report = gate_summary.destination()
    rows = []
    attempts = steps = 0
    for i, case in enumerate(plan):
        path = private / f"cell{i:03d}"
        path.mkdir(exist_ok=True)
        record = path / "result.json"
        if record.is_file():
            result = read(record)
            require(key(result) == key(case), "resume key")
        else:
            if case["split"] == "dev":
                rgb = dev.rgb(
                    dict(case, support_task=case["task"], rank=case["support_rank"], condition="correct")
                )
            else:
                rgb = frozen.video_for(held, case, "correct")
                require(array_hash(rgb) == reference()[key(case)]["support_sha"], "different previous clip")
            prefix = (
                prefix_for(case["task"], case["init"], case["reset_seed"]) if case["ordinal"] == 2 else None
            )
            if case["ordinal"] == 2 and prefix is None:
                result = dict(case, eligible=False, reason="missing_verified_grasp")
            else:
                result, traces = evaluate_one(case, rgb, prefix, model, path)
                # Keep query records small enough for each project's 5 MiB per-file limit.
                query_csv(path / "queries.csv", traces)
            atomic(record, result)
        rows.append(result)
        if result["eligible"]:
            attempts += 9
            steps += sum(x["steps"] for g in result["arms"].values() for x in g.values())
        if len(rows) % 4 == 0 or len(rows) == len(plan):
            gate_summary.publish_rank(report, private, rank, rows)
        atomic(
            private / "live.json",
            {"cells": len(rows), "attempts": attempts, "steps": steps, "updated": int(time.time())},
        )
        print("rank", rank, "groups", len(rows), len(plan), "attempts", attempts, flush=True)
    require(model.inputs_checked == model.calls, "input boundary")
    atomic(
        private / "audit.json",
        {
            "rank": rank,
            "cold_load": True,
            "model": MODEL,
            "all_inputs_checked": True,
            "calls_this_process": model.calls,
            "cells": len(rows),
            "attempts": attempts,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rank", type=int)
    p.add_argument("devices", type=int)
    args = p.parse_args()
    try:
        work(args.rank, args.devices)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        d = diagnostics(exc)
        for frame in traceback.extract_tb(exc.__traceback__):
            name = Path(frame.filename).stem
            if name in ("rollout", "design", "gate_summary"):
                d["at_" + name] = frame.lineno
        atomic(OUT / f"slot{args.rank}" / "failure.json", d)
        raise
