"""Frozen protocol for the E51-H switch and history modality experiment."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREV = Path(os.environ.get("FH_PREV", HERE.parent / "failure_history_45")).resolve()
sys.path.insert(0, str(PREV))
from summary import TASKS, digest, save_json

SWITCH = 25
REPLAN = 5
# Modes F and P use the exact previous A6 and B3 samplers. V=images, Q=state, U=commands.
CORE = {"empty": ("E", "E"), "S1": ("F", "F"), "S2": ("P", "P"), "S3": ("P", "F"), "S4": ("F", "P")}
MODES = {
    "E": ("none", "none", ""),
    "F": ("full", "full", "VQU"),
    "P": ("sparse", "sparse", "VQU"),
    "X1": ("full", "sparse", "VQU"),
    "X2": ("sparse", "full", "VQU"),
    **{x: ("full", "full", x) for x in ("V", "Q", "U", "VQ", "VU", "QU")},
}
MAIN = {**CORE, **{k: (k, k) for k in MODES if k not in ("E", "F", "P")}}
PREFIX_PAIRS = (("S3", "S2"), ("S1", "S4"))
CONTROLS = {"empty": "empty", "S1": "A6", "S2": "B3"}
REPLICAS = ("goal07", "spatial04")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def version():
    h = hashlib.sha256()
    for folder, names in [
        (HERE, ("protocol.py", "worker.py", "analyze.py", "launch.py", "run.sh", "reference.json")),
        (PREV, ("experiment.py", "summary.py", "h20.py", "server_env.sh")),
    ]:
        for name in names:
            h.update((folder / name).read_bytes())
    return h.hexdigest()[:20]


def indices(phase):
    return range(35, 37 if phase == "replica" else 50)


def arms(phase):
    return CORE if phase == "mirror" else MAIN


def jobs(split):
    require(split in ("test", "mirror"), split)
    if split == "mirror":
        return [(k, -45, "mirror") for k in TASKS]
    return [(k, 45, "test") for k in TASKS] + [(k, 45, "replica") for k in REPLICAS]


def path(out, job):
    key, _, phase = job
    return out / phase / (key + ".json")


def order(seed, phase):
    import numpy as np

    names = list(arms(phase))
    np.random.default_rng([20261215, seed, 25, 1 if phase == "mirror" else 0]).shuffle(names)
    return names


def token_mask(code):
    names = MODES[code][2]
    return [part in names for part, n in (("V", 64), ("Q", 32), ("U", 32)) for _ in range(n)]


def grids(steps):
    import numpy as np

    require(steps >= 25, "first failure shorter than sampled history")

    def draw(n, k):
        return np.rint(np.linspace(0, n - 1, k)).astype(int)

    sparse = draw(steps, 25)
    return dict(
        sparse25=sparse.tolist(),
        camera_full=draw(steps, 8).tolist(),
        vector_full=draw(steps, 128).tolist(),
        camera_sparse=sparse[draw(25, 8)].tolist(),
        vector_sparse=sparse[draw(25, 128)].tolist(),
    )


def freeze(root, out):
    """Only old controls, never any switch outcome. Rebuild from 324d0c7."""
    result = {}
    totals = {name: 0 for name in CONTROLS}
    for key in TASKS:
        d = load(root / "test" / f"{key}_45.json")
        require(
            d["task"] == key and d["phase"] == "test" and d["version"] == "448c3ce336835d5cee28",
            "unexpected source",
        )
        require([r["init"] for r in d["trials"]] == list(indices("test")), "old split")
        for r in d["trials"]:
            ref = {"first": digest(r["first"])}
            if not r["first"]["success"]:
                targets = grids(r["first"]["steps"])
                for label, arm in CONTROLS.items():
                    a = r["arms"][arm]
                    totals[label] += int(a["success"])
                    ref[label] = digest(a)
                    if label != "empty":
                        kind = "full" if label == "S1" else "sparse"
                        for part in ("vector", "camera"):
                            require(
                                a["window"][part] == targets[part + "_" + kind], "old indexing mismatch"
                            )
                ref["source_sha256"] = r["source_sha256"]
            result[f"{key}-{r['init']}"] = ref
    require(len(result) == 90 and totals == {"empty": 6, "S1": 28, "S2": 19}, "archive totals")
    save_json(out, result)


if __name__ == "__main__":
    freeze(Path(sys.argv[1]), Path(sys.argv[2]))
