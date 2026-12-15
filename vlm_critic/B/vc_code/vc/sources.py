"""Readers of every source, returning unified frames (vc.frames): the only way frames are read (GOAL.md 3.3).

Episode ids (data/episodes.jsonl)
  hdf5:<suite>:<task>:demo_<k>                       LIBERO original demo k (128 x 128, raw orientation), frame f = obs[f]
  gxllll:<suite>:ep<episode_index:06d>               gxllll pi0 failure (256 x 256, upright), frame f = parquet row f
  minhao:<task>:demo_<k>:b<t>:<rung>                 minhao branch: the first t frames of history_<t> (frames after demo
                                                     actions 0..t-1), then the continuation (after continuation actions)
  rollout:<model>:<step>:<instr>:<suite>:<tid>:init_<i>   new rollout (vcrec.record_eval; JPEG bytes stored)

read_jpeg(ep, cam, frames) -> JPEG bytes of the unified frames (cam 'top' = agentview, 'wrist' = eye in hand); the frame
cache data/frames/<id with ':' -> '/'>.npz is used when it has the frame (written by scripts/cache_frames.py from these
same readers, so every method and both sessions read identical bytes). read_frames(...) decodes them.
"""

from __future__ import annotations

import functools
import io
import json
import os

import numpy as np

from vc import frames as VF
from vc import paths as P
from vc import tasks as T

CAMS = ("top", "wrist")
HDF5_KEY = {"top": "obs/agentview_rgb", "wrist": "obs/eye_in_hand_rgb"}
GX_KEY = {"top": "image", "wrist": "wrist_image"}
MH_HIST_KEY = {"top": "history_agentview", "wrist": "history_eye_in_hand"}
MH_CONT_KEY = {"top": "continuation_agentview", "wrist": "continuation_eye_in_hand"}


def parse_id(eid: str) -> dict:
    p = eid.split(":")
    if p[0] == "hdf5":
        return {"source": "hdf5", "suite": p[1], "task": p[2], "demo": int(p[3].split("_")[1])}
    if p[0] == "gxllll":
        return {"source": "gxllll", "suite": p[1], "episode_index": int(p[2][2:])}
    if p[0] == "minhao":
        return {"source": "minhao", "suite": "libero_spatial", "task": p[1], "demo": int(p[2].split("_")[1]),
                "branch_index": int(p[3][1:]), "rung": p[4]}
    if p[0] == "rollout":
        return {"source": "rollout", "model": p[1], "step": int(p[2]), "instruction": p[3], "suite": p[4],
                "task_id": int(p[5]), "init_state": int(p[6].split("_")[1])}
    raise ValueError(eid)


def hdf5_id(suite, task, demo) -> str:
    return f"hdf5:{suite}:{task}:demo_{demo}"


def gx_id(suite, episode_index) -> str:
    return f"gxllll:{suite}:ep{episode_index:06d}"


def mh_id(task, demo, t, rung) -> str:
    return f"minhao:{task}:demo_{demo}:b{t}:{rung}"


def rollout_id(model, step, instr, suite, tid, init) -> str:
    return f"rollout:{model}:{step}:{instr}:{suite}:{tid:02d}:init_{init:02d}"


def rollout_cell_dir(model, step, instr, suite) -> str:
    return f"{P.ROLLOUTS}/{model}/{step}/{instr}/{suite}"


def rollout_path(model, step, instr, suite, tid, init) -> str:
    return f"{rollout_cell_dir(model, step, instr, suite)}/task_{tid:02d}/init_{init:02d}.npz"


def cache_path(eid: str) -> str:
    return f"{P.FRAMES}/{eid.replace(':', '/')}.npz"


# ---------------------------------------------------------------------------------------------------------------------
# raw readers (source orientation and size)

def _uniq(frames):
    u = sorted(set(int(f) for f in frames))
    return u, [u.index(int(f)) for f in frames]


def raw_hdf5(suite, task, demo, cam, frames) -> list[np.ndarray]:
    import h5py

    u, inv = _uniq(frames)
    with h5py.File(T.hdf5_path(suite, task), "r") as h:
        x = h[f"data/demo_{demo}/{HDF5_KEY[cam]}"][u]
    return [x[i] for i in inv]


def gx_path(suite, episode_index) -> str:
    return f"{P.GX_ROOT}/{suite}/data/chunk-{episode_index // 1000:03d}/episode_{episode_index:06d}.parquet"


@functools.lru_cache(maxsize=4)
def _gx_table(suite, episode_index):
    import pyarrow.parquet as pq

    t = pq.read_table(gx_path(suite, episode_index), columns=["image", "wrist_image", "frame_index"])
    fi = np.asarray(t.column("frame_index").to_pylist())
    if not np.array_equal(fi, np.arange(len(fi))):
        raise ValueError(f"frame_index is not 0..T-1 in {gx_path(suite, episode_index)}")
    return {cam: [x["bytes"] for x in t.column(GX_KEY[cam]).to_pylist()] for cam in CAMS}


def raw_gx(suite, episode_index, cam, frames) -> list[np.ndarray]:
    from PIL import Image

    rows = _gx_table(suite, episode_index)[cam]
    return [np.asarray(Image.open(io.BytesIO(rows[int(f)])).convert("RGB")) for f in frames]


def mh_dir(task, demo) -> str:
    return f"{P.MH_ROOT}/{task}_demo/demo_{demo}"


@functools.lru_cache(maxsize=8)
def _mh_arrays(task, demo, t, rung):
    h = np.load(f"{mh_dir(task, demo)}/history_{t}.npz")
    b = np.load(f"{mh_dir(task, demo)}/branch_{t}_{rung}.npz")
    out = {}
    for cam in CAMS:
        hist = h[MH_HIST_KEY[cam]]
        if len(hist) != t:
            raise ValueError(f"history_{t} of {task} demo {demo} has {len(hist)} frames")
        out[cam] = (hist, b[MH_CONT_KEY[cam]])
    return out


def raw_mh(task, demo, t, rung, cam, frames) -> list[np.ndarray]:
    hist, cont = _mh_arrays(task, demo, t, rung)[cam]
    return [hist[f] if f < t else cont[f - t] for f in (int(x) for x in frames)]


@functools.lru_cache(maxsize=16)
def rollout_npz(path: str) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def rollout_meta(path: str) -> dict:
    return json.loads(bytes(rollout_npz(path)["meta_json"]))


# ---------------------------------------------------------------------------------------------------------------------
# unified frames

@functools.lru_cache(maxsize=64)
def _cache(eid: str):
    p = cache_path(eid)
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {cam: (dict(zip(z[f"{cam}_idx"].tolist(), range(len(z[f"{cam}_idx"])))), z[f"{cam}_jpeg"], z[f"{cam}_off"])
            for cam in CAMS}


def _compute_jpeg(eid: str, cam: str, frames: list[int]) -> list[bytes]:
    e = parse_id(eid)
    s = e["source"]
    if s == "rollout":
        z = rollout_npz(rollout_path(e["model"], e["step"], e["instruction"], e["suite"], e["task_id"], e["init_state"]))
        buf, off = z[f"{cam}_jpeg"], z[f"{cam}_off"]
        n = len(off) - 1
        for f in frames:
            if not 0 <= f < n:
                raise IndexError(f"frame {f} outside {eid} ({n} frames)")
        return [VF.unpack(buf, off, int(f)) for f in frames]
    if s == "hdf5":
        raw = raw_hdf5(e["suite"], e["task"], e["demo"], cam, frames)
    elif s == "gxllll":
        raw = raw_gx(e["suite"], e["episode_index"], cam, frames)
    else:
        raw = raw_mh(e["task"], e["demo"], e["branch_index"], e["rung"], cam, frames)
    return [VF.unify_bytes(x, s) for x in raw]


def read_jpeg(eid: str, cam: str, frames, use_cache: bool = True) -> list[bytes]:
    frames = [int(f) for f in frames]
    if cam not in CAMS:
        raise ValueError(cam)
    c = _cache(eid) if use_cache and not eid.startswith("rollout:") else None
    if c is not None:
        pos, buf, off = c[cam]
        if all(f in pos for f in frames):
            return [VF.unpack(buf, off, pos[f]) for f in frames]
    return _compute_jpeg(eid, cam, frames)


def read_frames(eid: str, cam: str, frames, use_cache: bool = True) -> list[np.ndarray]:
    return [VF.decode(b) for b in read_jpeg(eid, cam, frames, use_cache)]


def write_cache(eid: str, frames_by_cam: dict[str, list[int]]) -> str:
    """Store the unified JPEG bytes of the given frames of an episode in the frame cache (computed from the source)."""
    arrays = {}
    for cam in CAMS:
        idx = sorted(set(int(f) for f in frames_by_cam.get(cam, [])))
        jp = _compute_jpeg(eid, cam, idx) if idx else []
        buf, off = VF.pack(jp)
        arrays.update({f"{cam}_idx": np.asarray(idx, np.int64), f"{cam}_jpeg": buf, f"{cam}_off": off})
    p = cache_path(eid)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, p)
    _cache.cache_clear()
    return p
