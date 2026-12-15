"""Actions and states as integer text (GOAL.md 3.2, 4.3), after VLA-0 (rv_train/models/qwen/model.py).

Every dimension is mapped linearly from [lo, hi] (the min / max of the training data, VLA-0's dataset_stats) to an
integer 0..NUM_BINS: round((x - lo) / (hi - lo) * NUM_BINS), clipped to [0, NUM_BINS] (VLA-0 asserts that training
actions are inside [min, max]; states of other tasks can fall outside, so the clip is ours). Decoding:
b / NUM_BINS * (hi - lo) + lo. Numbers are written in decimal and separated by single spaces (Qwen's tokenizer turns
every digit and every space into one token).

Readout of a generated action text (GOAL.md 4.3): the first K * ACT_DIM integers, each clipped to [0, NUM_BINS];
with fewer, the missing steps repeat the last complete step; with no complete step, every value is the middle of its
range (VLA-0's fallback for unparsable text). The returned info says what was repaired.
"""

from __future__ import annotations

import re

import numpy as np

from iv.consts import ACT_DIM, K, NUM_BINS

_INT = re.compile(r"\d+")


def to_bins(x, lo, hi) -> np.ndarray:
    x, lo, hi = (np.asarray(v, dtype=np.float64) for v in (x, lo, hi))
    b = np.rint((x - lo) / (hi - lo) * NUM_BINS)
    return np.clip(b, 0, NUM_BINS).astype(np.int64)


def from_bins(b, lo, hi) -> np.ndarray:
    b, lo, hi = (np.asarray(v, dtype=np.float64) for v in (b, lo, hi))
    return b / NUM_BINS * (hi - lo) + lo


def ints_to_text(b) -> str:
    return " ".join(str(int(v)) for v in np.asarray(b).reshape(-1))


def actions_to_text(actions, stats: dict) -> str:
    """actions [K, ACT_DIM] (float) -> 'a0 a1 ... a174'."""
    actions = np.asarray(actions)
    assert actions.shape == (K, ACT_DIM), actions.shape
    return ints_to_text(to_bins(actions, stats["actions_min"], stats["actions_max"]))


def state_to_text(state, stats: dict) -> str:
    return ints_to_text(to_bins(np.asarray(state).reshape(-1), stats["state_min"], stats["state_max"]))


def parse_action_ints(text: str, k: int = K, d: int = ACT_DIM) -> tuple[np.ndarray, dict]:
    """Generated text -> bins [k, d] (int64) and info {n_ints, n_steps_complete, padded_steps, clipped, fallback}."""
    vals = [int(m) for m in _INT.findall(text or "")]
    n_ints = len(vals)
    vals = vals[: k * d]
    arr = np.asarray(vals, dtype=np.int64)
    clipped = int(((arr < 0) | (arr > NUM_BINS)).sum()) if arr.size else 0
    arr = np.clip(arr, 0, NUM_BINS)
    n_complete = arr.size // d
    info = {"n_ints": n_ints, "n_steps_complete": n_complete, "padded_steps": 0, "clipped": clipped,
            "fallback": False}
    if n_complete == 0:
        out = np.full((k, d), NUM_BINS // 2, dtype=np.int64)
        info.update(padded_steps=k, fallback=True)
    else:
        out = arr[: n_complete * d].reshape(n_complete, d)
        if n_complete < k:
            out = np.concatenate([out, np.repeat(out[-1:], k - n_complete, axis=0)], axis=0)
            info["padded_steps"] = k - n_complete
    info["repaired"] = bool(info["padded_steps"] or info["fallback"])
    return out, info


def parse_actions(text: str, stats: dict, k: int = K, d: int = ACT_DIM) -> tuple[np.ndarray, dict]:
    bins, info = parse_action_ints(text, k, d)
    return from_bins(bins, stats["actions_min"], stats["actions_max"]).astype(np.float32), info
