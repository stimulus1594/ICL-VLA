"""Frozen sampling protocol for E51-H temporal ablations. No model imports."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREV = Path(os.environ.get("FH_PREV", HERE.parent / "failure_history_45")).resolve()
sys.path.insert(0, str(PREV))
from summary import TASKS, digest, save_csv, save_json

LENGTHS = dict(A1=25, A2=50, A3=75, A4=100, A5=150)
TEST = ["empty", *LENGTHS, "A6", "B1", "B2", "B3", "B4"]
MASKS = {f"M{n}": n for n in (25, 50, 75, 100)}
VAL = ["empty", "A1", "A2", "A3", "A4", "A6", *MASKS]
PRIMARY = [("A4", "A1"), ("B2", "B4"), ("B3", "A1")]
CHECKS = ("goal07", "spatial04")
ANGLES = (25, 28, 31)
BASE = dict(empty="empty", A1="same", A6="own")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def version():
    h = hashlib.sha256()
    for folder, names in [
        (HERE, ("protocol.py", "worker.py", "analyze.py", "launch.py", "run.sh")),
        (PREV, ("experiment.py", "summary.py", "h20.py", "server_env.sh")),
    ]:
        for name in names:
            h.update((folder / name).read_bytes())
    return h.hexdigest()[:20]


def indices(phase):
    return range(30, 35) if phase == "val" else range(35, 37 if phase == "replica" else 50)


def jobs(phase):
    if phase == "val":
        return [(key, theta, "val") for theta in ANGLES for key in TASKS]
    require(phase == "test", phase)
    return [(key, 45, "test") for key in TASKS] + [(key, 45, "replica") for key in CHECKS]


def path(out, job):
    key, theta, phase = job
    return out / phase / f"{key}_{theta}.json"


def uniform(total, n):
    # As in contextflow.data.uniform_indices. The endpoints are both included.
    import numpy as np

    return np.rint(np.linspace(0, total - 1, n)).astype(int).tolist()


def mask_slots(n):
    """128 positions, one active representative per physical vector step."""
    valid = uniform(128, n)
    repeat = uniform(n, 128)
    require([repeat[i] for i in valid] == list(range(n)), "invalid time mask")
    return valid


def windows(task, initial, total, close, phase):
    require(total >= 150, "unexpectedly short first failure")
    require(close is None or 0 <= close < total, "invalid gripper event")
    prefix = lambda n: list(range(n))
    w = {"empty": [], "A6": prefix(total)}
    if phase == "val":
        for name, n in MASKS.items():
            w[name] = prefix(n)
        for name, n in LENGTHS.items():
            if n < 128:
                w[name] = prefix(n)
        return {k: w[k] for k in VAL}
    for name, n in LENGTHS.items():
        w[name] = prefix(n)
    w["B1"] = list(range(total - 25, total))
    if close is not None:
        left = max(0, min(close - 12, total - 25))
        w["B2"] = list(range(left, left + 25))
    w["B3"] = uniform(total, 25)
    import numpy as np

    rng = np.random.default_rng([20261215, list(TASKS).index(task), initial, 4])
    left = int(rng.integers(0, total - 25 + 1))
    w["B4"] = list(range(left, left + 25))
    return {k: w[k] for k in TEST if k in w}


def window_spec(key, ids):
    """Original timeline coordinates of every position reaching the two compressors."""
    if not ids:
        return dict(indices=[], camera=[], vector=[], valid_slots=[])
    n = len(ids)
    cam = [ids[i] for i in uniform(n, 8)]
    vec = [ids[i] for i in uniform(n, 128)]
    slots = mask_slots(n) if key in MASKS else list(range(128))
    return dict(indices=ids, camera=cam, vector=[vec[i] for i in slots], valid_slots=slots)


def reference(out):
    """Preflight against the verified public run. Uses only the initial event to construct windows."""
    rows = []
    refs = {}
    for task in TASKS:
        d = load(PREV / "results8_verified" / (task + ".json"))
        require(
            d["task"] == task
            and not d["replica"]
            and [r["init"] for r in d["trials"]] == list(indices("test")),
            task,
        )
        for row in d["trials"]:
            i = row["init"]
            a = row["first"]
            ref = {"first": digest(a)}
            refs[f"{task}-{i}"] = ref
            if a["success"]:
                continue
            close = (a["first_close"] or {}).get("step")
            ws = windows(task, i, a["steps"], close, "test")
            for k, v in BASE.items():
                r = row["arms"][v]
                ref[k] = digest(r)
                ref[k + "_ok"] = int(r["success"])
            rowout = dict(
                task=task,
                initial=i,
                first_steps=a["steps"],
                first_close=close,
                B2_start=ws["B2"][0] if "B2" in ws else None,
                B4_start=ws["B4"][0],
                B4_contains_close=close in ws["B4"],
                B3_indices=" ".join(map(str, ws["B3"])),
            )
            rows.append(rowout)
    require(
        (len(refs), len(rows), sum(r["first_close"] is not None for r in rows)) == (90, 77, 70),
        "Use the archived run from 71cde6a, not a new experiment.",
    )
    require(
        [sum(r.get(k + "_ok", 0) for r in refs.values()) for k in BASE] == [6, 5, 28],
        "unexpected baseline",
    )
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / "planned_windows.csv", rows)
    save_json(out / "reference.json", refs)


if __name__ == "__main__":
    reference(Path(sys.argv[1]))
