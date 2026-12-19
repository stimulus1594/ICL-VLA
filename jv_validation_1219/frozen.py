"""Freeze exactly the previous partial-1000 EMA tree and generate disjoint evaluation cells."""

from __future__ import annotations

import hashlib
import json
import os
import re

import numpy as np
import plan
from protocol import NORM, ROOT, array_hash, file_hash, read, require

TRAIN = "b0cd6e3bac41c2c3fbc2cc840ac824f824dea53b"
INPUTS = "2995cc9b0ef6b92ac6b9a3150b3623f2e8a52a561c1a7974043e8063bb0d8f77"
NORMALIZER = "f5ef7c63eadb3271e152789aa51bf8aad4700049380658086cd60530e39fd735"
UPSTREAM = "jv1219-02-partial-direct"
ROLES = ("video", "index", "retry0", "retry1", "retry2")
TILES = 8


def checkout(runs):
    parents = list((runs / UPSTREAM).glob("*/work"))
    require(len(parents) == 1, "upstream must be unique")
    parent = parents[0]
    require(not parent.is_symlink() and parent.resolve().parents[2] == runs.resolve(), "upstream folder")
    out = parent / "out"
    folder = out / "checkpoints/partial/1000"
    require(
        out.resolve() in folder.resolve().parents and (out / "stage_2.json").is_file(), "incomplete trainer"
    )
    return folder


def verify_checkpoint(folder):
    saved = read(folder / "manifest.json")
    summary = read(ROOT / "reports/jv_recovery_1219/jv1219-08-partial-sim/training_summary.json")
    require(
        saved["role"] == summary["role"] == "partial"
        and saved["step"] == summary["step"] == 1000
        and saved["code"] == summary["source_commit"] == TRAIN
        and saved["inputs_sha"] == summary["inputs_sha"] == INPUTS
        and saved["strict_equal"]
        and saved["inventory"]["n_update"] == summary["trainable"] == 1662229200,
        "not partial-1000",
    )
    require(
        file_hash(folder / "norm_stats.json") == file_hash(NORM) == saved["norm_sha"] == NORMALIZER,
        "norm mismatch",
    )
    for f in ("network.py", "protocol.py", "batches.py", "train.py"):
        require(file_hash(ROOT / "jv_recovery_1219" / f) == saved["source_sha"][f], "old loader drift")
    entries = {}
    for p in sorted((folder / "params").rglob("*")):
        require(not p.is_symlink(), "link in parameter tree")
        if p.is_file():
            entries[str(p.relative_to(folder))] = file_hash(p)
    require(entries and any("_METADATA" in k for k in entries), "missing weights")
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cases(role):
    require(role in ROLES, "bad role")
    if role == "video":
        return list(plan.jobs("B"))
    if role == "index":
        return list(plan.jobs("C"))
    return [r for r in plan.jobs("D") if (r["init"] - 35) % 3 == int(role[-1])]


def identifier(r):
    return (r["source"], r["task"], r["init"], r["angle"], r.get("ordinal", 0))


def assigned(role, rank):
    require(0 <= rank < TILES, "rank")
    rows = cases(role)
    if role == "index":
        # Keep both ordinal trials and both sources of a fixture on the same rank.
        return [r for r in rows if (plan.HELD.index(r["task"]) * 15 + r["init"] - 35) % TILES == rank]
    return rows[rank::TILES]


def report_dir():
    tag = os.environ["FLEET_RUN"]
    require(re.fullmatch("[a-zA-Z0-9_-]{1,64}", tag), "invalid run")
    return ROOT / "reports" / "jv_validation_1219" / tag


def stamp(role, model):
    return {
        "role": role,
        "checkpoint": "partial-1000-ema",
        "model": model,
        "trained_at": TRAIN,
        "code": os.environ.get("FLEET_SHA", "local"),
        "inputs_sha": INPUTS,
        "normalizer": NORMALIZER,
        "contract": plan.fingerprint(),
        "expected": len(cases(role)),
        "training": False,
    }


def mismatched(history):
    commands, states, valid = (x.copy() for x in history)
    n = int(valid.sum())
    require(np.array_equal(valid, np.arange(len(valid)) < n), "not a contiguous prefix")
    if n > 1:
        commands[:n] = np.roll(commands[:n], 7 if n > 7 else 1, axis=0)
    return commands, states, valid


def supports():
    # The held-out map is independent of all training rows.
    from arena import task_parts
    from batches import ROBOT

    catalog = read(ROBOT / "suite_map.json")
    result = {}
    for task in plan.HELD + plan.SEEN:
        suite, i = task_parts(task)
        meta = next(m for m in catalog if m["suite"] == suite and int(m["suite_task_id"]) == i)
        tid = int(meta.get("cf_task_id", 100 + int(meta["task_index"])))
        episodes = sorted(
            (d for d in (ROBOT / f"task_{tid:03d}").glob("ep_*") if (d / "top_image.npy").is_file()),
            key=lambda p: int(p.name[3:]),
        )
        require(len(episodes) >= 2, "missing support")
        for rank in (0, 1):
            h = f"human/{suite}/{i:02d}/demo_{rank:02d}"
            r = f"robot/{tid}/{episodes[rank].name}"
            result[task, "human", rank] = h
            result[task, "robot", rank] = r
    return result


def video_for(keys, case, condition):
    from batches import clip

    if condition == "blank":
        return np.zeros((16, 224, 224, 3), np.uint8)
    require(condition in ("correct", "wrong"), "unsupported condition")
    task = case["task"] if condition == "correct" else plan.WRONG[case["task"]]
    return clip(keys[task, case["source"], case["support_rank"]])[0]


def support_inventory(keys):
    from batches import clip

    hashes = {k: array_hash(clip(v)[0]) for k, v in keys.items()}
    for (task, src, rank), sha in hashes.items():
        require(sha != hashes[task, src, 1 - rank], "two distinct demonstration clips required")
        if task in plan.HELD:
            require(sha != hashes[plan.WRONG[task], src, rank], "wrong video equals correct video")
    return hashlib.sha256(json.dumps(sorted(hashes.items())).encode()).hexdigest()
