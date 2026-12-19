"""Validation coordinator; no optimizer, fitting or checkpoint writes."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from frozen import (
    ROLES,
    TILES,
    cases,
    checkout,
    report_dir,
    stamp,
    verify_checkpoint,
)
from metrics import audit, summarize
from protocol import OUT, ROOT, atomic, progress, read, require
from worker_eval import diagnostics


def totals(procs):
    snapshot = []
    for i in range(len(procs)):
        file = OUT / f"slot{i}" / "live.json"
        if file.is_file():
            snapshot.append(read(file))
    return {k: sum(x[k] for x in snapshot) for k in ("cells", "steps", "attempts", "primary_ok")}


def run(role):
    require(
        int(os.environ["FLEET_GPU_COUNT"]) == TILES
        and len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == TILES,
        "GPU allocation",
    )
    require(ROOT.parents[2].name == "runs" and OUT == (ROOT / "out").resolve(), "run only in fleet work copy")
    n = len(cases(role))
    report = report_dir()
    require(not (report / "done.json").exists(), "refuse to overwrite")
    progress(phase=1, steps=0, training=0, evaluating=1, planned=n)
    folder = checkout(ROOT.parents[2])
    model = verify_checkpoint(folder)
    frozen = stamp(role, model)
    atomic(OUT / "frozen.json", frozen)
    atomic(report / "identity.json", frozen)
    procs = []
    start = time.monotonic()
    failed = {}
    while True:
        if not failed and len(procs) < TILES and time.monotonic() - start >= len(procs) * 5:
            rank = len(procs)
            with (OUT / f"rank{rank}.log").open("ab") as f:
                procs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(ROOT / "jv_validation_1219/worker_eval.py"),
                            role,
                            str(rank),
                        ],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    )
                )
        running = sum(p.poll() is None for p in procs)
        for k, p in enumerate(procs):
            if p.returncode and k not in failed:
                path = OUT / f"slot{k}" / "failure.json"
                failed[k] = read(path) if path.is_file() else {"exit_code": p.returncode}
        metrics = totals(procs)
        signal = next(iter(failed.values()), {})
        progress(
            **metrics,
            training=0,
            evaluating=1,
            phase=2,
            planned=n,
            active=running,
            started=len(procs),
            failed=len(failed),
            **signal,
        )
        if not running and (len(procs) == TILES or failed):
            break
        time.sleep(5)
    if failed:
        atomic(report / "status.json", dict(frozen, state="incomplete", failures=failed, **metrics))
        # Preserve diagnostic counters over two status publications.
        time.sleep(115)
        return 1
    check = [read(OUT / f"slot{k}" / "audit.json") for k in range(TILES)]
    require(
        len({x["supports_sha"] for x in check}) == 1
        and all(
            x["rank"] == i and x["model"] == model and x["cold_load"] and x["no_leakage"]
            for i, x in enumerate(check)
        ),
        "inconsistent worker inputs",
    )
    rows = audit(role, [r for k in range(TILES) for r in read(report / f"part{k}.json")])
    require(verify_checkpoint(folder) == model, "upstream changed")
    result = dict(
        frozen,
        supports_sha=check[0]["supports_sha"],
        checks=check,
        no_leakage=all(x["no_leakage"] for x in check),
        cold_load=all(x["cold_load"] for x in check),
        actual=len(rows),
        by_source=summarize(role, rows),
        **metrics,
    )
    atomic(report / "done.json", result)
    print("completed", role, metrics, flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=ROLES)
    args = parser.parse_args()
    try:
        rc = run(args.role)
    except Exception as e:
        import traceback

        traceback.print_exc()
        diag = diagnostics(e)
        progress(phase=9, training=0, evaluating=0, failed=1, **diag)
        atomic(report_dir() / "status.json", {"state": "failed", "details": diag})
        time.sleep(115)
        raise
    sys.exit(rc)
