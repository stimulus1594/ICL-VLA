"""Demonstration indices and gripper-phase alignment (ctx_index GOAL.md section 3).

Which frames / steps of the demonstration go into the context. Four indices (section 3.1), L = demonstration length,
j = alignment position (section 3.2), c(x) = min(max(x, 0), L - 1):

  U   frames round(linspace(0, L-1, 8)), steps round(linspace(0, L-1, 128))          (ContextFlow; static)
  K   8 gripper key frames (key_frames below), steps as U                             (static)
  L   frames c(j + 8m), m = -2..5; steps c(j + n), n = -16..111                        (re-taken at every inference)
  GL  U's 8 frames + c(j + 8m), m = -1..2; U's 128 steps + c(j + n), n = -8..55       (12 frames / 192 steps)

Images and states outside the demonstration repeat its end points (c(.)); actions outside it are zero motion with the
gripper command of the nearest end (as replay_open after the end of the demonstration).

Alignment (section 3.2), one function for training and test (rollout_phase):
  1. switch: a new gripper sign (sign of action[6]; > 0 close, else open; the arm starts open) held for SWITCH_HOLD (3)
     consecutive steps; the switch time is the first step of the new sign;
  2. transport: from a close c to the next open o, the horizontal end-effector displacement |xy(o) - xy(c)| (state[0:2])
     is at least TRANSPORT_MIN_XY (6 cm). The rollout uses the states on the inference grid (t = 0, 5, 10, ...): the
     first grid point >= c + 3 and the first grid point >= o + 3 (the first inference after each switch is confirmed),
     judged at the latter; the demonstration uses the states of steps c and o;
  3. phase: 0 before the first transport; after the close of transport k (from 0) phase 2k + 1, after its open 2k + 2.
     Between a close and its judgment the phase is 2k + 1; a close-open that is not a transport (missed grasp) returns
     to phase 2k, whose start time is unchanged;
  4. demonstration segments: the same rule on the demonstration (every step's actions and states), boundaries
     B = [0, c_0, o_0, c_1, o_1, ..., L]; a missed grasp of the demonstration stays in its approach phase; a last close
     that is never opened (never judged) stays in phase 2K + 1, so it is a boundary (not a transport);
  5. j = min(B_q + (t - tau_q), B_{q+1} - 1) for the current phase q entered at tau_q; j = L - 1 past the last segment.
Training: the target episode's first s gripper commands and its states on the grid (frames 0, 5, 10, ... <= s), plus a
jitter uniform in {-8, ..., 8}, clipped to [0, L - 1] (align_jitter).
"""

from __future__ import annotations

import dataclasses

import numpy as np

INDICES = ("U", "K", "L", "GL")
ALIGNS = ("phase", "time", "state", "vis")
SWITCH_HOLD = 3  # steps a new gripper sign has to be held (section 1.4, set on the training tasks only)
TRANSPORT_MIN_XY = 0.06  # m, horizontal EE displacement from close to open of a transport (section 1.4)
GRID = 5  # inference grid (replan_steps of the evaluation)
START_SIGN = -1  # the arm starts open (the 10 settle steps of the evaluation command -1; every training episode too)
KEY_OFFSET = 8  # K: frames 8 steps before / after each close and open
STATE_WINDOW = 20  # `state` alignment: relayout.replay_policy's window [j_prev, j_prev + 20]
STATE_GRIP_WEIGHT = 1.0  # `state` alignment: m per m of finger opening (relayout.replay_policy)

# frames / steps per index: (frames, steps)
SIZES = {"U": (8, 128), "K": (8, 128), "L": (8, 128), "GL": (12, 192)}
L_FRAME_OFFSETS = tuple(8 * m for m in range(-2, 6))  # -16, -8, 0, ..., 40
L_STEP_OFFSETS = tuple(range(-16, 112))  # 128 steps
GL_FRAME_OFFSETS = tuple(8 * m for m in range(-1, 3))  # -8, 0, 8, 16
GL_STEP_OFFSETS = tuple(range(-8, 56))  # 64 steps


def uniform_indices(length: int, n: int) -> np.ndarray:
    """Same as contextflow.data.uniform_indices (copied so that this module imports nothing of the model code)."""
    return np.round(np.linspace(0, length - 1, n)).astype(np.int64)


def needs_alignment(index: str) -> bool:
    return index in ("L", "GL")


# ---------------------------------------------------------------------------------------------------------------------
# switches, transports, phases


def gripper_signs(g) -> np.ndarray:
    """+1 (close) where the gripper command is > 0, else -1 (open)."""
    return np.where(np.asarray(g, dtype=np.float64) > 0, 1, -1).astype(np.int8)


def switches(signs, hold: int = SWITCH_HOLD, start: int = START_SIGN) -> list[tuple[int, int]]:
    """Debounced switches of a sign sequence: [(time, new sign)], the new sign held for `hold` consecutive steps from
    `time`. Only switches whose `hold` steps are all in the sequence are returned, so for the history g_0..g_{t-1} these
    are exactly the switches confirmed by step t."""
    g = np.asarray(signs)
    out, cur, n = [], start, len(g)
    i = 0
    while i < n:
        if g[i] != cur and i + hold <= n and np.all(g[i:i + hold] == g[i]):
            cur = int(g[i])
            out.append((i, cur))
            i += hold
            continue
        i += 1
    return out


def grid_ceil(x: int, grid: int = GRID) -> int:
    """First grid point (multiple of `grid`) >= x."""
    return -(-int(x) // grid) * grid


@dataclasses.dataclass(frozen=True)
class Segments:
    """Gripper segmentation of a demonstration (section 3.2 rule 4)."""

    length: int
    bounds: tuple[int, ...]  # B = (0, c_0, o_0, ..., L)
    transports: tuple[tuple[int, int], ...]  # (c_k, o_k)
    missed: tuple[tuple[int, int], ...]  # close-open pairs that are not transports
    trailing_close: int | None  # a last close that is never opened

    @property
    def num_phases(self) -> int:
        return len(self.bounds) - 1

    def to_json(self) -> dict:
        return {"length": self.length, "bounds": list(self.bounds), "transports": [list(x) for x in self.transports],
                "missed": [list(x) for x in self.missed], "trailing_close": self.trailing_close}


def segment_demo(actions, state) -> Segments:
    """Segments of a demonstration from every step's gripper command (actions[:, 6]) and EE xy (state[:, 0:2])."""
    actions, state = np.asarray(actions), np.asarray(state)
    L = len(actions)
    sw = switches(gripper_signs(actions[:, 6]))
    bounds, transports, missed = [0], [], []
    close = None
    for x, s in sw:
        if s > 0:
            close = x
            continue
        if close is None:  # cannot happen (the sequence starts open and switches alternate)
            continue
        if float(np.linalg.norm(state[x, :2] - state[close, :2])) >= TRANSPORT_MIN_XY:
            transports.append((close, x))
            bounds += [close, x]
        else:
            missed.append((close, x))
        close = None
    if close is not None:
        bounds.append(close)
    bounds.append(L)
    return Segments(L, tuple(int(b) for b in bounds), tuple(transports), tuple(missed), close)


@dataclasses.dataclass(frozen=True)
class Phase:
    q: int  # current phase
    tau: int  # step at which the rollout entered it
    transports: tuple[tuple[int, int], ...]  # judged transports (c, o)
    missed: tuple[tuple[int, int], ...]  # judged missed grasps (c, o)
    pending_close: int | None  # a close whose open has not been judged yet


def rollout_phase(signs, grid_state, t: int, grid: int = GRID) -> Phase:
    """Phase of a rollout at step t (section 3.2 rules 1-3), causal.

    signs: the gripper signs g_0..g_{t-1} executed so far (len t); grid_state(x) -> state at grid step x (x <= t, a
    multiple of `grid`). Used by the training data (target episode, frame t) and by the policy (inference at step t)."""
    assert len(signs) == t, (len(signs), t)
    q, tau, k = 0, 0, 0
    tau_even = 0  # start of the current even phase (kept when a missed grasp returns to it)
    close = None
    transports, missed = [], []
    for x, s in switches(signs):
        if s > 0:
            close = x
            q, tau = 2 * k + 1, x
            continue
        if close is None:
            continue
        go = grid_ceil(x + SWITCH_HOLD, grid)
        if go > t:  # confirmed, but no inference since: not judged yet (training frames between grid points)
            break
        gc = grid_ceil(close + SWITCH_HOLD, grid)
        d = float(np.linalg.norm(np.asarray(grid_state(go))[:2] - np.asarray(grid_state(gc))[:2]))
        if d >= TRANSPORT_MIN_XY:
            transports.append((close, x))
            k += 1
            q, tau, tau_even = 2 * k, x, x
        else:
            missed.append((close, x))
            q, tau = 2 * k, tau_even
        close = None
    return Phase(q, tau, tuple(transports), tuple(missed), close)


def phase_position(seg: Segments, q: int, tau: int, t: int) -> int:
    """Rule 5: j = min(B_q + (t - tau_q), B_{q+1} - 1); j = L - 1 past the last segment."""
    if q >= seg.num_phases:
        return seg.length - 1
    return int(min(seg.bounds[q] + (t - tau), seg.bounds[q + 1] - 1))


def train_alignment(seg: Segments, target_actions, target_state, s: int, grid: int = GRID) -> tuple[Phase, int]:
    """Alignment of the demonstration `seg` to frame s of a training episode (without jitter): the episode's first s
    gripper commands and its states on the grid (frames 0, 5, ... <= s)."""
    signs = gripper_signs(np.asarray(target_actions)[:s, 6])
    st = np.asarray(target_state)

    def grid_state(x):
        assert x % grid == 0 and x <= s, (x, s)
        return st[x]

    ph = rollout_phase(signs, grid_state, s, grid)
    return ph, phase_position(seg, ph.q, ph.tau, s)


def jitter(j: int, length: int, rng: np.random.Generator, width: int) -> int:
    """j + uniform{-width..width}, clipped to [0, length - 1] (no draw for width 0)."""
    if width <= 0:
        return int(j)
    return int(min(max(j + int(rng.integers(-width, width + 1)), 0), length - 1))


class PhaseTracker:
    """Test-time history of one trial (section 3.2 'test'): the gripper commands actually executed (the first
    replan_steps actions of every returned chunk) and the states seen at the inferences (t = 0, replan, 2 * replan, ...
    from the first inference)."""

    def __init__(self, replan_steps: int = GRID):
        self.replan_steps = replan_steps
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.signs: list[int] = []
        self.states: dict[int, np.ndarray] = {}
        self.last_chunk = None
        self.n_infer = 0

    def observe(self, state) -> int:
        """Called at the start of every inference with the current state: books the executed part of the previous
        chunk and returns the current step t."""
        if self.last_chunk is not None:
            ex = np.asarray(self.last_chunk)[: self.replan_steps]
            assert len(ex) == self.replan_steps, ex.shape
            self.signs += [int(v) for v in gripper_signs(ex[:, 6])]
            self.t += self.replan_steps
        assert len(self.signs) == self.t
        self.states[self.t] = np.asarray(state, dtype=np.float64).copy()
        self.n_infer += 1
        return self.t

    def returned(self, chunk) -> None:
        self.last_chunk = np.asarray(chunk)

    def phase(self) -> Phase:
        return rollout_phase(np.asarray(self.signs, dtype=np.int8), lambda x: self.states[x], self.t, self.replan_steps)


def map_phase(seg: Segments, q: int, tau: int, t: int) -> int:
    """Swapped demonstration parts (section 3.4): the same (q, t - tau_q) mapped onto that episode's own segments."""
    return phase_position(seg, q, tau, t)


def state_position(demo_state, state, j_prev: int) -> tuple[int, float]:
    """`state` alignment (relayout.replay_policy, mode state): the demonstration step in [j_prev, j_prev + 20] nearest
    to the current state (EE position distance + 1.0 x finger-opening difference)."""
    ds = np.asarray(demo_state, dtype=np.float64)
    s = np.asarray(state, dtype=np.float64)
    lo, hi = j_prev, min(len(ds), j_prev + STATE_WINDOW + 1)
    cand = ds[lo:hi]
    d = np.linalg.norm(cand[:, :3] - s[:3], axis=1) + STATE_GRIP_WEIGHT * np.abs((cand[:, 6] - cand[:, 7]) - (s[6] - s[7]))
    i = int(np.argmin(d))
    return lo + i, float(d[i])


# ---------------------------------------------------------------------------------------------------------------------
# indices


def key_frames(seg: Segments, n: int = 8) -> np.ndarray:
    """K (section 3.1): candidates by priority 0, L-1; every transport's c_k, o_k; every transport's c_k-8, c_k+8,
    o_k-8, o_k+8 (in time order); clipped, de-duplicated, the first n kept and sorted; while fewer than n, a frame is
    inserted at the (half-up rounded) midpoint of the largest gap (the earliest of equal gaps). Without transports: U."""
    L = seg.length
    if not seg.transports:
        return uniform_indices(L, n)
    cand = [0, L - 1]
    for c, o in seg.transports:
        cand += [c, o]
    cand += sorted(x for c, o in seg.transports for x in (c - KEY_OFFSET, c + KEY_OFFSET, o - KEY_OFFSET, o + KEY_OFFSET))
    out = []
    for x in cand:
        x = min(max(int(x), 0), L - 1)
        if x not in out:
            out.append(x)
    out = sorted(out[:n])
    while len(out) < n:
        gaps = [out[i + 1] - out[i] for i in range(len(out) - 1)]
        i = int(np.argmax(gaps))  # first of the largest gaps
        out.insert(i + 1, (out[i] + out[i + 1] + 1) // 2)
    return np.asarray(out, dtype=np.int64)


def frame_indices(index: str, length: int, *, j: int | None = None, seg: Segments | None = None) -> np.ndarray:
    """Raw frame indices (may lie outside [0, L-1] for L / GL; clipped when gathered)."""
    if index == "U":
        return uniform_indices(length, SIZES["U"][0])
    if index == "K":
        assert seg is not None and seg.length == length
        return key_frames(seg, SIZES["K"][0])
    assert j is not None and 0 <= j < length, (j, length)
    if index == "L":
        return np.asarray([j + o for o in L_FRAME_OFFSETS], dtype=np.int64)
    if index == "GL":
        return np.concatenate([uniform_indices(length, 8), np.asarray([j + o for o in GL_FRAME_OFFSETS], dtype=np.int64)])
    raise ValueError(index)


def step_indices(index: str, length: int, *, j: int | None = None) -> np.ndarray:
    """Raw step indices of the state and action sequences."""
    if index in ("U", "K"):
        return uniform_indices(length, SIZES[index][1])
    assert j is not None and 0 <= j < length, (j, length)
    if index == "L":
        return np.asarray([j + o for o in L_STEP_OFFSETS], dtype=np.int64)
    if index == "GL":
        return np.concatenate([uniform_indices(length, 128), np.asarray([j + o for o in GL_STEP_OFFSETS], dtype=np.int64)])
    raise ValueError(index)


def clip(idx, length: int) -> np.ndarray:
    return np.clip(np.asarray(idx, dtype=np.int64), 0, length - 1)


def gather_actions(actions, idx) -> np.ndarray:
    """actions[idx][:, :7]; outside the demonstration zero motion with the nearest end's gripper command."""
    a = np.asarray(actions)
    L = len(a)
    idx = np.asarray(idx, dtype=np.int64)
    out = a[clip(idx, L)][:, :7].copy()
    lo, hi = idx < 0, idx > L - 1
    out[lo, :6] = 0
    out[lo, 6] = a[0, 6]
    out[hi, :6] = 0
    out[hi, 6] = a[L - 1, 6]
    return out


def index_arrays(src: dict, index: str, *, j: int | None = None, seg: Segments | None = None) -> dict:
    """Raw (un-normalised) demonstration arrays of an index: src has 'top_image', 'wrist_image', 'state', 'actions'
    (arrays or memory maps of one episode). -> {'top_image', 'wrist_image' [F, ...], 'state' [T, 8], 'actions' [T, 7],
    'frames' (raw frame indices), 'steps' (raw step indices)}."""
    L = len(src["actions"])
    fi = frame_indices(index, L, j=j, seg=seg)
    si = step_indices(index, L, j=j)
    fc = clip(fi, L)
    return {
        "top_image": np.asarray(src["top_image"][fc]),
        "wrist_image": np.asarray(src["wrist_image"][fc]),
        "state": np.asarray(src["state"])[clip(si, L)],
        "actions": gather_actions(src["actions"], si),
        "frames": fi, "steps": si,
    }
