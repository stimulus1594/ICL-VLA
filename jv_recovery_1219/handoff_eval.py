"""Read-only handoff from the pinned FSDP runs on the project pool shared filesystem."""

from __future__ import annotations

import time

from protocol import (
    ROOT,
    STEPS,
    atomic,
    identity,
    progress,
    read,
    report_dir,
    require,
)

TRAIN_SHA = "b0cd6e3bac41c2c3fbc2cc840ac824f824dea53b"
BATCH = {"full": "jv1219-01-full-direct", "partial": "jv1219-02-partial-direct"}


def locate(runs, role):
    require(role in BATCH, "invalid upstream role")
    folders = list((runs / BATCH[role]).glob("*/work"))
    require(len(folders) == 1, "missing or duplicate upstream task")
    work = folders[0]
    require(not work.is_symlink() and work.resolve().parents[2] == runs.resolve(), "upstream root")
    return work


def upstream(role):
    runs = ROOT.parents[2]
    require(runs.name == "runs", "expected isolated fleet checkout")
    work = locate(runs, role)
    batch = BATCH[role]
    basedir = work / "out"
    ckpt = basedir / "checkpoints" / role / str(STEPS)
    deadline = time.monotonic() + 4 * 3600
    while not (basedir / "stage_2.json").is_file():
        state = read(work.parent / "status.json")["state"]
        require(
            state in ("running", "claiming") and time.monotonic() < deadline, "upstream training not available"
        )
        upstream_steps = read(basedir / "progress.json").get("steps", 0)
        progress(phase=5, steps=0, training=0, waiting_checkpoint=1, upstream_steps=upstream_steps)
        time.sleep(30)
    require(not ckpt.is_symlink() and basedir.resolve() in ckpt.resolve().parents, "snapshot outside task")
    saved = read(ckpt / "manifest.json")
    require(
        saved["code"] == TRAIN_SHA
        and saved["role"] == role
        and saved["step"] == STEPS
        and saved["strict_equal"],
        "wrong parent training checkpoint",
    )
    meta = identity(role)
    require(saved["norm_sha"] == meta["norm_sha"], "different normalizer")
    for name in ("network.py", "protocol.py", "train.py", "batches.py"):
        require(saved["source_sha"][name] == meta["source_sha"][name], "training code drift")
    folder = work / "reports" / "jv_recovery_1219" / batch
    snapshot = read(folder / f"milestone_{STEPS}.json")
    require(
        snapshot["checkpoint_written"] and snapshot["inputs_sha"] == saved["inputs_sha"],
        "incomplete checkpoint",
    )
    atomic(
        report_dir(role) / "training_summary.json",
        {
            "source_commit": TRAIN_SHA,
            "role": role,
            "step": STEPS,
            "inputs_sha": saved["inputs_sha"],
            "verified": bool(saved["strict_equal"]),
            "trainable": saved["inventory"]["n_update"],
            "source_norm": saved["norm_sha"],
            "seen": snapshot["seen"],
            "flow": snapshot["flow"],
            "loss": snapshot["loss"],
        },
    )
    # The original, fully immutable task may have failed only on its subsequent
    # simulator import. Keep the original gradient evidence available in that case.
    for name in ("joint_probe", "flow_probe", "effective_updates", "milestone_200", f"milestone_{STEPS}"):
        atomic(report_dir(role) / (name + ".json"), read(folder / (name + ".json")))
    return ckpt
