"""Candidate selection rules shared by the offline precompute (psr.retrieve) and the closed-loop retriever service
(psr.rd_server); numpy only (GOAL.md 5.3).

  candidates(...)  allowed entries (library condition) with the query's stage_type (hard filter), or all allowed
                   entries when the filter is off (diagnostic only)
  top_k(...)       K: cosine similarity descending, ties by ascending segment_id; fewer than k candidates -> the
                   rest of the slots are -1 (empty, masked)
  random_k(...)    R: k distinct candidates drawn without replacement with np.random.default_rng([seed, key])
Neither rule looks at the query's episode, frame, target actions, future states or object positions.
"""

from __future__ import annotations

import numpy as np

R_SEED = 20261210   # R draws of the policy queries: default_rng([R_SEED, query_index])
G_SEED = 20261211   # G episode of the policy queries: default_rng([G_SEED, query_index])
R_EVAL_SEED = 20261212  # R draws in closed loop: default_rng([R_EVAL_SEED, task_index, init_state, query count])


def candidates(stage_type: np.ndarray, allowed: np.ndarray, query_stage: int, stage_filter: bool = True) -> np.ndarray:
    """stage_type [M] of every entry, allowed [M] bool -> sorted segment ids."""
    m = allowed if not stage_filter else (allowed & (stage_type == query_stage))
    return np.flatnonzero(m)


def top_k(sims: np.ndarray, cand: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """sims [len(cand)] cosine of the query with each candidate (cand sorted ascending) -> (ids [k], sims [k])."""
    ids = np.full(k, -1, np.int64)
    vals = np.full(k, np.nan, np.float32)
    if len(cand) == 0:
        return ids, vals
    order = np.lexsort((cand, -sims.astype(np.float64)))[:k]
    ids[:len(order)] = cand[order]
    vals[:len(order)] = sims[order]
    return ids, vals


def random_k(cand: np.ndarray, rng: np.random.Generator, k: int = 3) -> np.ndarray:
    ids = np.full(k, -1, np.int64)
    if len(cand) == 0:
        return ids
    pick = rng.choice(len(cand), size=min(k, len(cand)), replace=False)
    ids[:len(pick)] = cand[pick]
    return ids
