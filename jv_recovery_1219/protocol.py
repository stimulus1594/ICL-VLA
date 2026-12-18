"""Shared experiment contract. No model or simulator imports."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ZW = Path(os.environ.get("ZW_ROOT", ROOT))
RELEASE = "joint_video_release_1222"
MARKERS = ROOT / RELEASE / "exchange"
BASE = ZW / "video_icl/outputs/checkpoints/vid_a_robot/s42/19999"
NORM = ZW / "contextflow_pi05/data/norm_stats.json"
DEV = {"object04": "object09", "object09": "object04", "spatial04": "spatial06", "spatial06": "spatial04"}
HELD = {"spatial03", "spatial08", "object05", "object07"}
ROLES = ("base", "zero", "full", "partial")
OUT = Path(os.getenv("FLEET_OUT", str(ROOT / "out"))).resolve()
STEPS = 1000
SEED = 42
KEYS = ("correct", "wrong", "blank")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def atomic(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + f".{os.getpid()}")
    temp.write_text(json.dumps(doc, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def progress(**metrics):
    require(
        len(metrics) <= 64 and all(type(x) in (int, float) and np.isfinite(x) for x in metrics.values()),
        "invalid progress",
    )
    atomic(OUT / "progress.json", dict(metrics, updated_unix=int(time.time())))


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def array_hash(*arrays):
    h = hashlib.sha256()
    for v in arrays:
        a = np.ascontiguousarray(v)
        h.update(str((a.shape, str(a.dtype))).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def asset(marker, name):
    doc = read(MARKERS / (marker + ".json"))
    root = ZW / RELEASE / doc["owner"] / doc["relative"]
    path = root / name
    require(
        path.is_file() and file_hash(path) == doc["files"][name]["sha256"],
        "wrong or missing " + marker + "/" + name,
    )
    return path


def candidate():
    doc = read(MARKERS / "candidate-final2.json")
    return ZW / RELEASE / doc["owner"] / doc["relative"]


def report_dir(role):
    require(role in ROLES, "role")
    # Scope by the immutable fleet batch; no host identifier appears in public reports.
    import re

    batch = os.environ.get("FLEET_RUN", "local-" + role)
    require(re.fullmatch("[A-Za-z0-9_-]{1,64}", batch), "batch name")
    return ROOT / "reports" / "jv_recovery_1219" / batch


def identity(role):
    return {
        "role": role,
        "code": os.getenv("FLEET_SHA", "local"),
        "seed": SEED,
        "norm_sha": file_hash(NORM),
        "base": "vid_a_robot/s42/19999",
        "source_sha": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }


def key_of(r):
    return r["suite"].removeprefix("libero_") + f"{int(r['task_id']):02d}"


def pairs():
    import bc_batches

    path = asset("pairs-bc17r1", "pairs.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    counts = bc_batches.audit(rows)
    require(counts == {"train": 1225, "dev": 291}, "expected repaired training split")
    require(all(key_of(x) not in HELD for x in rows), "held task in training manifest")
    require(len({key_of(r) for r in rows if r["split"] == "train"}) == 36, "training task count")
    return rows


def scenarios(conditions=KEYS, sources=("robot", "human")):
    for task, other in DEV.items():
        for init in range(30, 35):
            for source in sources:
                seed = (
                    (1 if task.startswith("spatial") else 2) * 10_000_000
                    + int(task[-2:]) * 100_000
                    + init * 100
                )
                for cond in conditions:
                    yield {
                        "task": task,
                        "init": init,
                        "source": source,
                        "condition": cond,
                        "support_task": other if cond == "wrong" else task,
                        "rank": init - 30,
                        "first_seed": seed + 3,
                        "reset_seed": seed + 4,
                    }


def sample_key(r):
    return r["source"], r["task"], r["init"], r["condition"]


def summarize(records, expected):
    keys = {sample_key(r) for r in expected}
    records = list(records)
    require(
        len(records) == len(keys) and {sample_key(r) for r in records} == keys,
        "incomplete or duplicate dev episodes",
    )
    summaries = {}
    groups = {}
    for r in records:
        require(type(r["success"]) is bool and r["finite"] is True, "missing outcome")
        name = r["source"] + "_" + r["condition"]
        count = summaries.setdefault(name, {"n": 0, "success": 0})
        count["n"] += 1
        count["success"] += int(r["success"])
        k = sample_key(r)[:3]
        group = groups.setdefault(k, {})
        require(
            all(
                x["scene_sha"] == r["scene_sha"] and x["first_seed"] == r["first_seed"] for x in group.values()
            ),
            "scene or RNG changed across conditions",
        )
        require(
            r["support_sha"] not in {x["support_sha"] for x in group.values()},
            "identical supports across conditions",
        )
        group[r["condition"]] = r
    effects = {}
    for src in ("human", "robot"):
        for control in ("wrong", "blank"):
            paired = [
                (v["correct"]["success"], v[control]["success"])
                for k, v in groups.items()
                if k[0] == src and control in v and "correct" in v
            ]
            if paired:
                effects[src + "_vs_" + control] = {
                    "n": len(paired),
                    "wins": sum(x and not y for x, y in paired),
                    "losses": sum(y and not x for x, y in paired),
                    "delta_pp": 100 * sum(int(x) - int(y) for x, y in paired) / len(paired),
                }
    return {"conditions": summaries, "paired": effects}


def compare(records, ref):
    left = {sample_key(x): x for x in records}
    right = {sample_key(x): x for x in ref}
    require(
        len(left) == len(records) == len(right) == len(ref) and left.keys() == right.keys(), "paired coverage"
    )
    for k, row in left.items():
        for field in ("support_sha", "first_seed", "reset_seed", "scene_sha", "noise_sha", "norm_sha"):
            require(row[field] == right[k][field], "identity mismatch " + field)
    return {
        "n": len(left),
        "first5_equal": sum(row["first_sha"] == right[k]["first_sha"] for k, row in left.items()),
        "success_equal": sum(row["success"] == right[k]["success"] for k, row in left.items()),
        "first5_max_abs": max(
            float(np.abs(np.array(row["first5"]) - right[k]["first5"]).max()) for k, row in left.items()
        ),
    }
