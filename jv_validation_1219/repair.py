"""Complete ONLY uncommitted cells in a stopped validation run, in a fresh work copy."""

from __future__ import annotations

import os
import sys
import time
import traceback

import frozen
import metrics
from protocol import OUT, ROOT, atomic, file_hash, progress, read, require
from worker_eval import diagnostics

ORIGINAL = "97eb3c129d9430bce56b170ac34129eaec9dcee6"


def completed(parent, role, rank):
    result = []
    rows = frozen.assigned(role, rank)
    for i, case in enumerate(rows):
        p = parent / "out" / f"slot{rank}" / f"cell_{i:03d}" / "record.json"
        if not p.is_file():
            continue
        require(not p.is_symlink() and parent in p.resolve().parents, "bad input")
        r = read(p)
        require(all(r.get(k) == v for k, v in case.items()), "wrong upstream case")
        result.append(r)
    return result


def recover(role):
    require(role in frozen.ROLES and os.environ["FLEET_GPU_COUNT"] == "1", "one exclusively assigned device")
    runs = ROOT.parents[2]
    require(runs.name == "runs" and OUT == (ROOT / "out").resolve(), "invalid work directory")
    origin = f"jvp19-{frozen.ROLES.index(role) + 1:02d}-{role}"
    origins = list((runs / origin).glob("*/work"))
    require(len(origins) == 1, "ambiguous parent")
    parent = origins[0].resolve()
    require(parent.parents[2] == runs.resolve(), "unexpected work directory")
    old = parent / "reports/jv_validation_1219" / origin
    new = frozen.report_dir()
    progress(phase=1, steps=0, training=0, evaluating=1)
    identity = read(parent / "out/frozen.json")
    current = frozen.stamp(role, identity["model"])
    require(
        identity["code"] == ORIGINAL and identity == dict(current, code=ORIGINAL),
        "upstream identity mismatch",
    )
    for f in (
        "frozen.py",
        "actor.py",
        "trials.py",
        "arena.py",
        "metrics.py",
        "worker_eval.py",
        "dispatch.py",
    ):
        require(
            file_hash(parent / "jv_validation_1219" / f) == file_hash(ROOT / "jv_validation_1219" / f),
            "evaluation code drift",
        )
    # No live rank can write after the original coordinator reports zero active
    # children and creates status.json. Do not infer a missing row from elapsed time.
    deadline = time.monotonic() + 6 * 3600
    while not (old / "status.json").is_file():
        if (old / "done.json").is_file():
            atomic(new / "status.json", {"state": "not_needed", "origin": origin})
            return
        upstream = read(parent.parent / "status.json")
        require(
            upstream["state"] in ("running", "claiming") and time.monotonic() < deadline,
            "incomplete upstream",
        )
        progress(
            phase=1,
            training=0,
            evaluating=1,
            steps=0,
            waiting=1,
            original_cells=upstream.get("progress", {}).get("cells", 0),
        )
        time.sleep(20)
    failure = read(old / "status.json")
    require(failure["state"] == "incomplete" and failure["failures"], "not an incomplete shard")
    failed = {int(i) for i in failure["failures"]}
    ckpt = frozen.checkout(runs)
    require(frozen.verify_checkpoint(ckpt) == identity["model"], "different policy")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = os.environ["FLEET_GPU_IDS"]
    os.environ["MPLCONFIGDIR"] = str(OUT / "mpl")
    os.environ["NUMBA_CACHE_DIR"] = str(OUT / "numba")
    import jax

    jax.config.update("jax_cuda_visible_devices", "0")
    from actor import FrozenPolicy
    from trials import run_case

    require(jax.device_count() == 1 and jax.default_backend() == "gpu", "unexpected GPU count")
    keys = frozen.supports()
    digest = frozen.support_inventory(keys)
    policy = FrozenPolicy(ckpt)
    all_rows = []
    checks = []
    filled = steps = attempts = 0
    for rank in range(frozen.TILES):
        rows = completed(parent, role, rank)
        prev = {frozen.identifier(r): r for r in rows}
        assigned = frozen.assigned(role, rank)
        old_audit = parent / f"out/slot{rank}/audit.json"
        if old_audit.is_file():
            require(len(assigned) == len(rows), "completed worker row missing")
            outcome = read(old_audit)
        else:
            require(str(rank) in failure["failures"] or not rows, "incomplete live rank")
            start = policy.calls
            for i, case in enumerate(assigned):
                if frozen.identifier(case) in prev:
                    continue
                record = run_case(role, policy, case, keys, OUT / f"slot{rank}" / f"cell_{i:03d}")
                atomic(OUT / f"slot{rank}" / f"cell_{i:03d}" / "record.json", record)
                prev[frozen.identifier(case)] = record
                filled += 1
                outcomes = list(record.get("detail", {}).values())
                if "initial" in record:
                    outcomes.append(record["initial"])
                steps += sum(v["steps"] for v in outcomes)
                attempts += len(outcomes)
                progress(
                    training=0,
                    evaluating=1,
                    phase=2,
                    steps=steps,
                    attempts=attempts,
                    filled=filled,
                    original_cells=failure["cells"],
                    planned=identity["expected"],
                )
            outcome = {
                "rank": rank,
                "model": identity["model"],
                "supports_sha": digest,
                "cold_load": True,
                "no_leakage": policy.inputs_checked == policy.calls,
                "query_count": policy.calls - start,
                "reused_cells": len(rows),
                "recovered_cells": len(assigned) - len(rows),
            }
        require(
            outcome["rank"] == rank
            and outcome["model"] == identity["model"]
            and outcome["supports_sha"] == digest
            and outcome["cold_load"]
            and outcome["no_leakage"],
            "audit mismatch",
        )
        checks.append(outcome)
        part = [prev[frozen.identifier(c)] for c in assigned]
        atomic(new / f"part{rank}.json", part)
        all_rows.extend(part)
    metrics.audit(role, all_rows)
    require(frozen.verify_checkpoint(ckpt) == identity["model"], "checkpoint changed")
    # Keep the immutable protocol identity plus an explicit orchestration version.
    result = dict(
        identity,
        supports_sha=digest,
        checks=checks,
        cold_load=all(x["cold_load"] for x in checks),
        no_leakage=all(x["no_leakage"] for x in checks),
        actual=len(all_rows),
        recovery_code=current["code"],
        origin=origin,
        reused=len(all_rows) - filled,
        filled=filled,
        failed_ranks=sorted(failed),
        by_source=metrics.summarize(role, all_rows),
    )
    atomic(new / "done.json", result)


if __name__ == "__main__":
    try:
        recover(sys.argv[1])
    except Exception as error:
        traceback.print_exc()
        m = diagnostics(error)
        progress(phase=9, failed=1, training=0, evaluating=0, steps=0, **m)
        time.sleep(115)
        raise
