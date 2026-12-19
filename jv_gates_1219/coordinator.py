"""Single-node, paired evaluation. Resume completed cells after a transient child failure."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback

import design
import frozen
import gate_summary
from protocol import OUT, ROOT, atomic, progress, read, require
from worker_eval import diagnostics


def assigned_gpus():
    ids = [int(x) for x in os.environ["FLEET_GPU_IDS"].split(",")]
    n = int(os.environ["FLEET_GPU_COUNT"])
    require(
        len(ids) == len(set(ids)) == n == len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")), "device count"
    )
    require(n >= 1 and set(ids) <= set(range(1, 8)), "must not use reserved device")
    return ids


def start(rank, n, attempt):
    slot = OUT / f"slot{rank}"
    slot.mkdir(exist_ok=True)
    fail = slot / "failure.json"
    if fail.is_file():
        fail.replace(slot / f"previous_{attempt}.json")
    with (OUT / f"rank{rank}_{attempt}.log").open("ab") as log:
        return subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "jv_gates_1219/rollout.py"), str(rank), str(n)],
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def count(n):
    rows = []
    for i in range(n):
        file = OUT / f"slot{i}" / "live.json"
        if file.is_file():
            rows.append(read(file))
    return {k: sum(x[k] for x in rows) for k in ("cells", "attempts", "steps")}


def main():
    ids = assigned_gpus()
    n = len(ids)
    require(ROOT.parents[2].name == "runs" and OUT == (ROOT / "out").resolve(), "isolated fleet copy only")
    report = gate_summary.destination()
    require(not (report / "done.json").exists(), "existing result")
    progress(phase=1, training=0, evaluating=1, planned=320, steps=0)
    path = frozen.checkout(ROOT.parents[2])
    digest = frozen.verify_checkpoint(path)
    require(digest == design.MODEL, "checkpoint differs from prior 01 evaluation")
    design.reference()
    info = {
        "model": digest,
        "checkpoint": "partial-1000-ema",
        "code": os.environ["FLEET_SHA"],
        "reference": design.reference_info()["code"],
        "devices": n,
        "training": False,
        "planned": 320,
        "planned_branches": 2880,
        "modes": {"A": "original", "B": "no_ready", "C": "no_ready_or_done"},
    }
    atomic(OUT / "identity.json", info)
    atomic(report / "identity.json", info)
    running = {}
    launches = [0] * n
    finished = set()
    failures = {}
    next_launch = 0
    while True:
        for rank, p in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[rank]
            slot = OUT / f"slot{rank}"
            if rc == 0 and (slot / "audit.json").is_file():
                finished.add(rank)
            elif launches[rank] >= 2:
                diag = slot / "failure.json"
                failures[rank] = read(diag) if diag.exists() else {"exit_code": rc}
        if not failures and time.monotonic() >= next_launch:
            pending = [i for i in range(n) if i not in finished and i not in running]
            if pending:
                rank = min(pending, key=lambda i: (launches[i], i))
                launches[rank] += 1
                running[rank] = start(rank, n, launches[rank])
                next_launch = time.monotonic() + 9
        totals = count(n)
        progress(
            phase=2,
            training=0,
            evaluating=1,
            planned=320,
            active=len(running),
            workers=n,
            finished=len(finished),
            failed=len(failures),
            restarts=sum(max(x - 1, 0) for x in launches),
            **totals,
            **next(iter(failures.values()), {}),
        )
        if not running and (len(finished) == n or failures):
            break
        time.sleep(3)
    if failures:
        atomic(report / "status.json", dict(info, state="incomplete", failures=failures, **totals))
        time.sleep(110)
        return 1
    checks = [read(OUT / f"slot{k}" / "audit.json") for k in range(n)]
    require(
        all(
            r["model"] == digest
            and r["rank"] == k
            and r["all_inputs_checked"]
            and r["cold_load"]
            and r["cells"] == len(design.assigned(k, n))
            for k, r in enumerate(checks)
        ),
        "rank mismatch",
    )
    require(frozen.verify_checkpoint(path) == digest, "weights changed during validation")
    answer = gate_summary.recount(report)
    require(
        sum(x["eligible"] for x in answer.values()) * 9 == totals["attempts"] and totals["cells"] == 320,
        "branch counts",
    )
    atomic(
        report / "done.json",
        dict(
            info,
            **totals,
            summary=answer,
            checks=checks,
            starts=launches,
            model_verified_after=True,
            training_steps=0,
        ),
    )
    print("gate ablation complete", totals, flush=True)
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:
        traceback.print_exc()
        info = diagnostics(exc)
        for frame in traceback.extract_tb(exc.__traceback__):
            for module in ("coordinator", "design", "gate_summary"):
                if frame.filename.endswith("/" + module + ".py"):
                    info["at_" + module] = frame.lineno
        progress(phase=9, steps=0, training=0, evaluating=0, failed=1, **info)
        time.sleep(110)
        raise
    sys.exit(rc)
