"""Readout of per-frame goal scores into subgoal detections, progress and 'stuck' (GOAL.md 4.2).

scores s[t, k] (k = 1..M subgoal frames of the reference demo, in order) and thresholds thr[k]:
  detection   sequential: d_k = first t after the previous detection with s[t, k] > thr[k]; an undetected subgoal
              produces no boundary and the search for the next one starts after the last detection.
  progress    p_t = (m_t + phase_t) / M, m_t = 1 + index of the highest subgoal detected at or before t (reaching
              subgoal k implies the earlier ones), phase_t = running max within the segment of
              clip((s[t, m] - s[seg_start, m]) / (thr[m] - s[seg_start, m]), 0, 1); p = 1 once the last one is detected.
  stuck       at t >= W, the running max of p did not increase during the last W steps (and p < 1).
thresholds  'abs': thr[k] = theta; 'rel': thr[k] = lo_k + alpha * (hi_k - lo_k) from the reference demo's own scores,
            lo_k = s_ref[e_{k-1}, k] (segment start, e_0 = 0), hi_k = max of s_ref[t, k] for |t - e_k| <= 3.

handover readout (used for the critic, see REPORT): the contrastive critic scores a subgoal high while it is still
ahead, i.e. during its whole segment, and the score falls once it has been passed. A single threshold on s[t, k] therefore
fires when the segment starts, not when the subgoal is reached. The handover readout appends the reference demo's last
frame as an end goal (column M) and declares subgoal k reached when the score of the next goal exceeds the scores of all
goals up to k by theta: d_k(t) = s[t, k+1] - max_{j <= k} s[t, j] > theta, searched sequentially after the previous
detection. The last subgoal (task completion) additionally has to pass the threshold readout itself: the running max of
s[t, M-1] must have reached `gate` (absolute, or lo + alpha * (hi - lo) from the reference demo's own scores), otherwise
a failure that merely moves on (e.g. retracts without the object) would look like a completed task. The phase inside a
segment is the running max of clip((d_m(t) - d_m(seg_start)) / (theta - d_m(seg_start)), 0, 1).
"""

from __future__ import annotations

import numpy as np


def ref_levels(s_ref: np.ndarray, ref_ends: list[int]) -> tuple[np.ndarray, np.ndarray]:
    M = len(ref_ends)
    lo, hi = np.zeros(M), np.zeros(M)
    T = len(s_ref)
    for k, e in enumerate(ref_ends):
        start = 0 if k == 0 else ref_ends[k - 1]
        lo[k] = s_ref[min(start, T - 1), k]
        a, b = max(0, e - 3), min(T, e + 4)
        hi[k] = s_ref[a:b, k].max()
    return lo, hi


def thresholds(mode: str, param: float, s_ref: np.ndarray | None = None, ref_ends: list[int] | None = None,
               M: int | None = None) -> np.ndarray:
    if mode == "abs":
        return np.full(M if M is not None else len(ref_ends), float(param))
    lo, hi = ref_levels(s_ref, ref_ends)
    return lo + param * (hi - lo)


def detect(s: np.ndarray, thr: np.ndarray) -> list[int | None]:
    T, M = s.shape
    det: list[int | None] = [None] * M
    prev = -1
    for k in range(M):
        above = np.where(s[prev + 1:, k] > thr[k])[0]
        if len(above):
            det[k] = prev + 1 + int(above[0])
            prev = det[k]
    return det


def progress(s: np.ndarray, thr: np.ndarray, det: list[int | None]) -> np.ndarray:
    T, M = s.shape
    m = np.zeros(T, np.int64)
    for k, d in enumerate(det):
        if d is not None:
            m[d:] = np.maximum(m[d:], k + 1)
    p = np.zeros(T)
    seg_start = 0
    run = 0.0
    for t in range(T):
        if t > 0 and m[t] != m[t - 1]:
            seg_start, run = t, 0.0
        if m[t] >= M:
            p[t] = 1.0
            continue
        j = m[t]
        lo = s[seg_start, j]
        den = thr[j] - lo
        ph = 0.0 if den <= 1e-9 else float(np.clip((s[t, j] - lo) / den, 0.0, 1.0))
        run = max(run, ph)
        p[t] = (m[t] + min(run, 0.999)) / M
    return p


def _margin(s: np.ndarray, k: int) -> np.ndarray:
    return s[:, k + 1] - s[:, :k + 1].max(axis=1)


def detect_handover(s: np.ndarray, theta: float, gate: float | None = None) -> list[int | None]:
    """s: [T, M + 1] (subgoals then the end goal)."""
    T, M1 = s.shape
    M = M1 - 1
    det: list[int | None] = [None] * M
    prev = -1
    for k in range(M):
        seg = s[prev + 1:]
        ok = _margin(seg, k) > theta
        if gate is not None and k == M - 1:
            ok &= np.maximum.accumulate(seg[:, k]) >= gate
        above = np.where(ok)[0]
        if len(above):
            det[k] = prev + 1 + int(above[0])
            prev = det[k]
    return det


def detect_handover_thr(s: np.ndarray, theta: float, thr_last: float) -> list[int | None]:
    """Handover for the intermediate subgoals, the threshold readout for the last one (no end goal): the task is
    complete at the first t after the previous detection with s[t, M-1] > thr_last. s: [T, M + 1], the end column is
    ignored."""
    T, M1 = s.shape
    M = M1 - 1
    det: list[int | None] = [None] * M
    prev = -1
    for k in range(M):
        seg = s[prev + 1:]
        ok = (seg[:, M - 1] > thr_last) if k == M - 1 else (_margin(seg, k) > theta)
        above = np.where(ok)[0]
        if len(above):
            det[k] = prev + 1 + int(above[0])
            prev = det[k]
    return det


def progress_handover(s: np.ndarray, theta: float, det: list[int | None], final_only: bool = False):
    """Progress curve [T] (or only its last value with final_only)."""
    T, M1 = s.shape
    M = M1 - 1
    m = np.zeros(T, np.int64)
    for k, d in enumerate(det):
        if d is not None:
            m[d:] = np.maximum(m[d:], k + 1)
    if final_only:
        j = int(m[-1])
        if j >= M:
            return 1.0
        start = max([d for d in det if d is not None and d <= T - 1], default=0)
        mg = _margin(s[start:], j)
        den = theta - mg[0]
        ph = 0.0 if den <= 1e-9 else float(np.clip((mg - mg[0]) / den, 0.0, 1.0).max())
        return (j + min(ph, 0.999)) / M
    p = np.zeros(T)
    seg_start, run = 0, 0.0
    for t in range(T):
        if t > 0 and m[t] != m[t - 1]:
            seg_start, run = t, 0.0
        if m[t] >= M:
            p[t] = 1.0
            continue
        j = m[t]
        d0 = s[seg_start, j + 1] - s[seg_start, :j + 1].max()
        den = theta - d0
        dt = s[t, j + 1] - s[t, :j + 1].max()
        ph = 0.0 if den <= 1e-9 else float(np.clip((dt - d0) / den, 0.0, 1.0))
        run = max(run, ph)
        p[t] = (m[t] + min(run, 0.999)) / M
    return p


def stuck(p: np.ndarray, W: int = 40) -> np.ndarray:
    run = np.maximum.accumulate(p)
    out = np.zeros(len(p), bool)
    for t in range(W, len(p)):
        out[t] = run[t] <= run[t - W] + 1e-9 and run[t] < 1.0
    return out


def time_boundaries(ref_ends: list[int], T_ref: int, T: int) -> list[int]:
    """t/T baseline: the reference demo's boundaries at the same fraction of this episode's length."""
    return [int(round(e / T_ref * T)) for e in ref_ends]
