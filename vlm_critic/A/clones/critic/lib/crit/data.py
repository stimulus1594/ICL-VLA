"""Paths, task registry, held-out split and raw readers for the three robot data sources (all read-only).

Sources and episode ids (the feature cache uses the same ids, outputs/features/<source>/<suite>/<task>/<episode>.npz):
  hdf5    LIBERO original demos, 130 tasks x 50, 20 Hz, 128x128.          episode = "demo_<k>"
  gxllll  pi0 failure rollouts (LeRobot v2.0), 4 suites x 300, 256x256.    episode = "ep<episode_index:06d>"
  minhao  libero_spatial branch rollouts, 10 tasks x 50 demos x 3 points:  episode = "demo_<k>_b<t>_<rung>" (continuation)
                                                                                  or "demo_<k>_h<t>" (shared history)

Frame / action alignment
  hdf5, gxllll: frame t is the observation before action t (T frames, T actions).
  minhao: frames are rendered after each env.step, so history_<t>[j] is the observation after demo action j and
  continuation[i] the observation after continuation action i. The branch-point observation (before continuation
  action 0) is history_<t>[t - 1].
"""

from __future__ import annotations

import functools
import glob
import importlib.util
import io
import json
import os
import re

import numpy as np

ZW = "/high_perf_store3/users/fuhu/zero-wam"
CR = f"{ZW}/critic"
SHARED = "/high_perf_store3/users/fuhu/shared"
HDF5_ROOT = f"{SHARED}/datasets/libero_original_hdf5"
SUBTASK_ROOT = f"{ZW}/embodied_icl/outputs/subtasks/libero_raw"
JD = "/high_perf_store3/evad-autolabeling/junjie_data"
GX_ROOT = f"{JD}/gxllll/libero_failure"
MH_ROOT = f"{JD}/Minhao-VWM-metrics/libero-branch-rollouts/c2_branches"
LIBERO_TASK_MAP = f"{SHARED}/libero/LIBERO/libero/libero/benchmark/libero_suite_task_map.py"
FEAT_ROOT = f"{CR}/outputs/features"

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")
GX_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SOURCES = ("hdf5", "gxllll", "minhao")
FPS = 20

# Held-out tasks (GOAL.md section 1): benchmark index within the suite.
HELDOUT_IDX = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
HELDOUT_DEMOS = tuple(range(45, 50))  # demo 45-49 of every training task are test data ("seen tasks")
# Pseudo-unseen tasks: four *training* tasks that a separate selection model leaves out, so that readout choices for
# unseen tasks can be made without looking at S1, S2, O1, O2 (only used with Bank(pu=True)).
PU_IDX = {"P1": ("libero_spatial", 1), "P2": ("libero_spatial", 6), "P3": ("libero_object", 0), "P4": ("libero_object", 9)}
N_DEMOS = 50

MH_RUNGS = ("anchor", "noise_sigma_0.05", "noise_sigma_0.15", "noise_sigma_0.35", "single_dim_freeze", "cross_demo")


@functools.lru_cache(maxsize=1)
def task_map() -> dict[str, list[str]]:
    """LIBERO's own benchmark order (libero_suite_task_map.libero_task_map), loaded from the file without importing
    the libero package (which would read or create a config file)."""
    spec = importlib.util.spec_from_file_location("_libero_suite_task_map", LIBERO_TASK_MAP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {s: list(mod.libero_task_map[s]) for s in SUITES}


@functools.lru_cache(maxsize=1)
def heldout_tasks() -> dict[tuple[str, str], str]:
    """(suite, task) -> S1 / S2 / O1 / O2."""
    tm = task_map()
    return {(suite, tm[suite][i]): name for name, (suite, i) in HELDOUT_IDX.items()}


def is_heldout_task(suite: str, task: str) -> bool:
    return (suite, task) in heldout_tasks()


@functools.lru_cache(maxsize=1)
def pu_tasks() -> dict[tuple[str, str], str]:
    tm = task_map()
    return {(suite, tm[suite][i]): name for name, (suite, i) in PU_IDX.items()}


def demo_index(episode: str) -> int:
    """Demo number of an hdf5 / minhao episode id ("demo_12", "demo_12_b29_anchor", "demo_12_h29")."""
    m = re.match(r"demo_(\d+)", episode)
    if not m:
        raise ValueError(episode)
    return int(m.group(1))


def gx_heldout(rank: int) -> bool:
    """gxllll failures of a training task have no demo or init-state number. Every 5th episode (rank % 5 == 0 in
    episode_index order within the task) is kept out of training and used as the failure class of the seen-task AUC."""
    return rank % 5 == 0


VAL_DEMOS = tuple(range(40, 45))  # inside 'train': demos 40-44 of training tasks are kept for calibration


def is_val(source: str, demo: int | None = None, gx_rank: int | None = None) -> bool:
    """Calibration / model-selection subset of the 'train' split (never used for gradient steps): hdf5 and minhao demos
    40-44, gxllll failures with rank % 5 == 1. Thresholds 'calibrated on training tasks' come from this subset."""
    if source in ("hdf5", "minhao"):
        return demo in VAL_DEMOS
    return gx_rank is not None and gx_rank % 5 == 1


def split_of(source: str, suite: str, task: str, episode: str, gx_rank: int | None = None) -> str:
    """'train', 'test_seen' (held-out demos 45-49 / every 5th gxllll failure of a training task) or 'test_unseen'
    (anything of S1, S2, O1, O2). Nothing outside 'train' may enter training."""
    if is_heldout_task(suite, task):
        return "test_unseen"
    if source in ("hdf5", "minhao"):
        return "test_seen" if demo_index(episode) in HELDOUT_DEMOS else "train"
    if source == "gxllll":
        if gx_rank is None:
            raise ValueError("gx_rank is needed for gxllll episodes")
        return "test_seen" if gx_heldout(gx_rank) else "train"
    raise ValueError(source)


# ---------------------------------------------------------------------------------------------------------------------
# task registry


@functools.lru_cache(maxsize=1)
def hdf5_tasks() -> list[tuple[str, str]]:
    """(suite, task) for the 130 hdf5 files, in benchmark order."""
    out = []
    for suite in SUITES:
        for task in task_map()[suite]:
            path = hdf5_path(suite, task)
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            out.append((suite, task))
    return out


def hdf5_path(suite: str, task: str) -> str:
    return f"{HDF5_ROOT}/{suite}/{task}_demo.hdf5"


def subtask_path(suite: str, task: str) -> str:
    return f"{SUBTASK_ROOT}/{suite}/{task}.json"


@functools.lru_cache(maxsize=None)
def subtask_labels(suite: str, task: str) -> dict:
    with open(subtask_path(suite, task)) as f:
        return json.load(f)


def subtask_bounds(suite: str, task: str, k: int) -> tuple[list[int], list[str], int]:
    """End frames and names of the subtasks of demo k, and the demo length T from the labels."""
    d = subtask_labels(suite, task)["demos"][f"demo_{k}"]
    return [int(s["end"]) for s in d["subtasks"]], [s["name"] for s in d["subtasks"]], int(d["T"])


def progress_from_subtasks(T: int, ends: list[int]) -> np.ndarray:
    """Ground-truth progress in [0, 1] (same definition as embodied_icl/eicl/libero_subtasks.progress_from_subtasks):
    k completed subtasks plus the time-normalized phase inside the current one, divided by M; 1 after the last end."""
    p = np.zeros(T, dtype=np.float32)
    M = len(ends)
    if M == 0:
        return p
    start = 0
    for k, e in enumerate(ends):
        if e > start:
            p[start:e] = (k + (np.arange(start, e) - start) / (e - start)) / M
        start = e
    p[ends[-1]:] = 1.0
    return p


@functools.lru_cache(maxsize=1)
def language_to_task() -> dict[tuple[str, str], str]:
    """(suite, language instruction) -> task, from each hdf5 file's problem_info."""
    import h5py

    out = {}
    for suite, task in hdf5_tasks():
        with h5py.File(hdf5_path(suite, task), "r") as h:
            lang = json.loads(h["data"].attrs["problem_info"])["language_instruction"]
        out[(suite, lang.strip().lower())] = task
    return out


# ---------------------------------------------------------------------------------------------------------------------
# hdf5


def read_hdf5_demo(suite: str, task: str, k: int) -> dict:
    """Images (raw robosuite orientation, 128x128), 8-d state (ee_states 6 + gripper_states 2), actions."""
    import h5py

    with h5py.File(hdf5_path(suite, task), "r") as h:
        g = h[f"data/demo_{k}"]
        agent = g["obs/agentview_rgb"][()]
        wrist = g["obs/eye_in_hand_rgb"][()]
        state = np.concatenate([g["obs/ee_states"][()], g["obs/gripper_states"][()]], axis=1).astype(np.float32)
        actions = g["actions"][()].astype(np.float32)
    return {"agent": agent, "wrist": wrist, "state": state, "actions": actions}


def hdf5_demo_lengths(suite: str, task: str) -> dict[int, int]:
    import h5py

    with h5py.File(hdf5_path(suite, task), "r") as h:
        return {int(k.split("_")[1]): int(h[f"data/{k}"].attrs["num_samples"]) for k in h["data"].keys()}


# ---------------------------------------------------------------------------------------------------------------------
# gxllll


@functools.lru_cache(maxsize=None)
def gx_episodes(suite: str) -> list[dict]:
    """[{episode_index, task, length, rank}] with rank = position among the task's episodes (episode_index order)."""
    l2t = language_to_task()
    eps = []
    with open(f"{GX_ROOT}/{suite}/meta/episodes.jsonl") as f:
        for line in f:
            d = json.loads(line)
            lang = d["tasks"][0].strip().lower()
            eps.append({"episode_index": int(d["episode_index"]), "task": l2t[(suite, lang)], "length": int(d["length"])})
    eps.sort(key=lambda e: e["episode_index"])
    counts: dict[str, int] = {}
    for e in eps:
        e["rank"] = counts.get(e["task"], 0)
        counts[e["task"]] = e["rank"] + 1
    return eps


def gx_path(suite: str, episode_index: int) -> str:
    return f"{GX_ROOT}/{suite}/data/chunk-{episode_index // 1000:03d}/episode_{episode_index:06d}.parquet"


def read_gx_episode(suite: str, episode_index: int, decode: bool = True) -> dict:
    """256x256 images as stored (openpi env orientation), 8-d state, actions."""
    import pyarrow.parquet as pq

    t = pq.read_table(gx_path(suite, episode_index), columns=["image", "wrist_image", "state", "actions", "frame_index"])
    fi = np.asarray(t.column("frame_index").to_pylist())
    if not np.array_equal(fi, np.arange(len(fi))):
        raise ValueError(f"frame_index not 0..T-1 in {gx_path(suite, episode_index)}")
    out = {
        "state": np.asarray(t.column("state").to_pylist(), dtype=np.float32),
        "actions": np.asarray(t.column("actions").to_pylist(), dtype=np.float32),
    }
    for key, col in (("agent", "image"), ("wrist", "wrist_image")):
        raw = [x["bytes"] for x in t.column(col).to_pylist()]
        out[key] = np.stack([decode_png(b) for b in raw]) if decode else raw
    return out


def decode_png(b: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


# ---------------------------------------------------------------------------------------------------------------------
# minhao


@functools.lru_cache(maxsize=1)
def mh_tasks() -> list[str]:
    tasks = sorted(os.path.basename(p)[: -len("_demo")] for p in glob.glob(f"{MH_ROOT}/*_demo"))
    for t in tasks:
        if t not in task_map()["libero_spatial"]:
            raise ValueError(f"unknown minhao task {t}")
    return tasks


def mh_demo_dir(task: str, k: int) -> str:
    return f"{MH_ROOT}/{task}_demo/demo_{k}"


def mh_result(task: str, k: int) -> dict:
    with open(f"{mh_demo_dir(task, k)}/_result.json") as f:
        return json.load(f)


def read_mh_history(task: str, k: int, t: int) -> dict:
    z = np.load(f"{mh_demo_dir(task, k)}/history_{t}.npz")
    return {"agent": z["history_agentview"], "wrist": z["history_eye_in_hand"]}


def read_mh_branch(task: str, k: int, t: int, rung: str) -> dict:
    z = np.load(f"{mh_demo_dir(task, k)}/branch_{t}_{rung}.npz")
    return {"agent": z["continuation_agentview"], "wrist": z["continuation_eye_in_hand"],
            "actions": z["actions"].astype(np.float32), "final_state": z["final_state"]}


# ---------------------------------------------------------------------------------------------------------------------
# feature cache


def feat_path(source: str, suite: str, task: str, episode: str) -> str:
    return f"{FEAT_ROOT}/{source}/{suite}/{task}/{episode}.npz"
