"""Data access and critic recomputation for the report (CPU only; every input is read only).

critic: the model of critic/outputs/models/critic (code: vendor clone of critic at 92526ba), applied exactly as
crit.evaluate.Scorer does for the readouts of progress, boundaries and AUC: SigLIP features of both cameras, the
action input masked ('no action' flag), goals = subtask end frames of the reference demo (demo 0 of the task) plus
its last frame; success head goal = the reference demo's last subtask end frame (goals[-2]).
"""

from __future__ import annotations

import functools
import io
import json

import numpy as np

from common import CR, GX_ROOT, HDF5_ROOT, VA

BANK = f"{CR}/outputs/features/bank"


@functools.lru_cache(maxsize=1)
def bank_eps() -> list[dict]:
    with open(f"{BANK}/episodes.json") as f:
        return json.load(f)


@functools.lru_cache(maxsize=1)
def _feat():
    return np.load(f"{BANK}/feat.npy", mmap_mode="r")  # fp16 [N, 2, 1152]


def bank_row(source: str, suite: str, task: str, episode: str) -> int:
    for i, e in enumerate(bank_eps()):
        if e["source"] == source and e["suite"] == suite and e["task"] == task and e["episode"] == episode:
            return i
    raise KeyError((source, suite, task, episode))


def bank_feat(row: int) -> np.ndarray:
    e = bank_eps()[row]
    return np.asarray(_feat()[e["start"]:e["start"] + e["length"]], dtype=np.float32).reshape(e["length"], -1)


def bank_frame_feat(row: int, t: int) -> np.ndarray:
    e = bank_eps()[row]
    return np.asarray(_feat()[e["start"] + t], dtype=np.float32).reshape(1, -1)


@functools.lru_cache(maxsize=4)
def critic_model(name: str = "critic"):
    import torch
    from crit.train import load_model

    torch.set_num_threads(8)
    m, cfg = load_model(name, models_dir=f"{CR}/outputs/models", device="cpu")
    return m, cfg


def critic_scores(feat: np.ndarray, goals: np.ndarray, final_goal: np.ndarray, name: str = "critic"):
    """feat [T, 2304], goals [M + 1, 2304] (subgoal frames then the end frame), final_goal [1, 2304].
    Returns S [T, M + 1] (goal scores f) and V [T] (success head at every frame), both without the action input."""
    import torch

    m, cfg = critic_model(name)
    with torch.no_grad():
        img = torch.from_numpy(feat)
        T = len(img)
        st = torch.zeros(T, 8)
        hs = torch.zeros(T, dtype=torch.bool)
        ch = torch.zeros(T, cfg.H, 7)
        na = torch.ones(T)
        h, zphi = m.phi(img, st, hs, ch, na)
        _, zpsi = m.psi(torch.from_numpy(goals))
        S = m.f(zphi, zpsi).numpy()
        hg, _ = m.psi(torch.from_numpy(final_goal))
        V = m.value(h, hg.expand(T, -1)).numpy()
    return S.astype(np.float64), V.astype(np.float64)


def readout(S: np.ndarray, theta: float, gate: float):
    from crit import readout as R

    det = R.detect_handover(S, theta, gate)
    p = R.progress_handover(S, theta, det)
    return det, p


def reference_goals(ref_row: int):
    """Goal features of the reference demo: subtask end frames + last frame; final goal = last subtask end."""
    e = bank_eps()[ref_row]
    idx = [int(x) for x in e["sub_end"]] + [e["length"] - 1]
    f = bank_feat(ref_row)
    return f[idx], f[[int(e["sub_end"][-1])]], idx


@functools.lru_cache(maxsize=1)
def critic_curves() -> dict:
    with open(f"{CR}/outputs/eval/curves/critic.json") as f:
        return json.load(f)


@functools.lru_cache(maxsize=1)
def critic_metrics() -> dict:
    with open(f"{CR}/outputs/eval/metrics.json") as f:
        return json.load(f)


# ----------------------------------------------------------------------------------------------------------------------
# frames


def hdf5_frames(suite: str, task: str, demo: int, idx: list[int]):
    """Upright (rotated 180 degrees) 128x128 agentview and wrist frames obs[t] of an hdf5 demo."""
    import h5py

    with h5py.File(f"{HDF5_ROOT}/{suite}/{task}_demo.hdf5", "r") as h:
        g = h[f"data/demo_{demo}"]
        a = g["obs/agentview_rgb"][()]
        w = g["obs/eye_in_hand_rgb"][()]
    return [a[t][::-1, ::-1].copy() for t in idx], [w[t][::-1, ::-1].copy() for t in idx]


def gx_frames(suite: str, episode_index: int, idx: list[int]):
    """256x256 frames of a gxllll failure as stored (openpi orientation, already upright)."""
    import pyarrow.parquet as pq
    from PIL import Image

    path = f"{GX_ROOT}/{suite}/data/chunk-{episode_index // 1000:03d}/episode_{episode_index:06d}.parquet"
    t = pq.read_table(path, columns=["image", "wrist_image"])
    im = t.column("image").to_pylist()
    wr = t.column("wrist_image").to_pylist()
    dec = lambda b: np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB"))
    return [dec(im[i]) for i in idx], [dec(wr[i]) for i in idx]


def rollout_frames(path: str, idx: list[int]):
    """Frames of a new rollout (vlm_critic A recording: per-frame JPEG, 256x256, upright)."""
    from PIL import Image

    z = np.load(path)
    out = []
    for cam in ("top", "wrist"):
        buf, off = z[f"{cam}_jpeg"], z[f"{cam}_off"]
        out.append([np.asarray(Image.open(io.BytesIO(buf[off[i]:off[i + 1]].tobytes())).convert("RGB")) for i in idx])
    return out[0], out[1]


# ----------------------------------------------------------------------------------------------------------------------
# vlm_critic A: episodes, critic features of rollouts, queries, predictions, metrics


@functools.lru_cache(maxsize=1)
def a_episodes() -> dict:
    out = {}
    with open(f"{VA}/data/episodes.jsonl") as f:
        for line in f:
            d = json.loads(line)
            out[d["id"]] = d
    return out


def rollout_feat(eid: str) -> np.ndarray:
    _, model, step, instr, suite, tid, init = eid.split(":")
    p = f"{VA}/data/critic_feats/{model}/{step}/{instr}/{suite}/task_{tid}/{init}.npy"
    a = np.load(p)
    return a.astype(np.float32).reshape(len(a), -1)


@functools.lru_cache(maxsize=8)
def a_queries(name: str) -> dict:
    out = {}
    with open(f"{VA}/data/queries/{name}.jsonl") as f:
        for line in f:
            d = json.loads(line)
            out[d["qid"]] = d
    return out


@functools.lru_cache(maxsize=16)
def a_predictions(method: str, name: str) -> dict:
    out = {}
    with open(f"{VA}/outputs/predictions/{method}/{name}.jsonl") as f:
        for line in f:
            d = json.loads(line)
            out[d["qid"]] = float(d["score"])
    return out


@functools.lru_cache(maxsize=32)
def a_metrics(method: str) -> dict:
    with open(f"{VA}/outputs/metrics/{method}.json") as f:
        return json.load(f)


def a_readout(method: str = "critic") -> dict:
    with open(f"{VA}/outputs/predictions/{method}/rollout_readout.json") as f:
        return json.load(f)


def episode_scores_at_queries(method: str, name: str, eid: str) -> dict[int, float]:
    """{t: score} of the done queries of one episode."""
    q, p = a_queries(name), a_predictions(method, name)
    return {q[k]["t"]: p[k] for k in q if q[k]["episode"] == eid and k in p}


def last_frame_scores(method: str, name: str) -> list[tuple[str, float]]:
    """(episode id, score of the done query at the last frame) for every episode of a query file."""
    q, p = a_queries(name), a_predictions(method, name)
    return [(d["episode"], p[k]) for k, d in q.items() if d.get("is_last") and k in p]
