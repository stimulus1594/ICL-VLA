"""Training samples of the four policies (GOAL.md 5.4, 6, 8.1). JAX environment, no RD-Encoder (everything the
context needs is precomputed in data/retrieval by psr.retrieve).

One sample = policy query i (data/queries/policy_queries.npy, same array and sha256 for B / G / R / K):
  current observation: top / wrist frame f, state f (continuous state token), prompt
      "Task: <instruction>\nSubtask: <subtask_text of frame f>" (the tokenizer turns the newline into a space);
  target: actions f .. f + 49 (zero motion and the last gripper command past the end), quantile-normalised;
  context, by model:
      B  micro-demonstration layout, every slot empty, demo_mask False (no demonstration);
      G  CF*'s global demonstration: the library episode G[i] of the query's task (drawn once per query with a fixed
         seed), 8 uniform frames x 2 cameras, 128 uniform states / actions;
      R  3 micro-demonstrations R[i] (drawn without replacement from the same-stage library entries, fixed seed);
      K  3 micro-demonstrations K[i] (top-3 cosine of the frozen RD-Encoder among the same-stage library entries).
Micro-demonstration slot k: top / wrist image and state of the entry's start frame, the entry's 25 actions (padded
like the targets), quantile-normalised with the same statistics (data/norm/norm_stats.json); an id < 0 is an empty
slot (zeros, slot mask False).

Order: StepSampler gives step s the positions s * B .. (s + 1) * B - 1 of a stream of per-epoch permutations
(np.random.default_rng([seed, epoch])), so the target frames, actions and (through the step-indexed JAX key) the noise
of a step are the same for all four models with one seed, and a resumed run continues at its step.
"""

from __future__ import annotations

import functools
import json

import numpy as np
import torch

from psr import consts as C

MODELS = ("B", "G", "R", "K")
CAMS = {"base_0_rgb": "top_image", "left_wrist_0_rgb": "wrist_image"}


def prompt_of(instruction: str, subtask: str) -> str:
    return f"Task: {instruction}\nSubtask: {subtask}"


@functools.lru_cache(maxsize=1)
def episode_dirs() -> dict[int, str]:
    from psr import episodes as E

    return {r["lerobot_episode"]: r["dir"] for r in E.load()}


@functools.lru_cache(maxsize=1)
def entry_table() -> dict[str, np.ndarray]:
    return dict(np.load(C.PSR_DATA / "library" / "entries.npz"))


class EpisodeStore:
    """Memory-mapped per-episode arrays (opened lazily in every data worker)."""

    def __init__(self):
        self._mm = {}
        self._dirs = episode_dirs()

    def get(self, le: int, key: str) -> np.ndarray:
        k = (le, key)
        if k not in self._mm:
            mm = key in ("top_image", "wrist_image")
            self._mm[k] = np.load(f"{self._dirs[le]}/{key}.npy", mmap_mode="r" if mm else None)
        return self._mm[k]


def micro_demo(store: EpisodeStore, ids, norm_stats, slots: int = C.NUM_SEGS, seg: int = C.SEG_LEN) -> dict:
    """Model inputs of micro-demonstration entries (segment ids; < 0 = empty slot)."""
    from contextflow.data import quantile_normalize
    from psr.library import seg_actions

    ent = entry_table()
    top = np.zeros((slots, 224, 224, 3), np.uint8)
    wrist = np.zeros((slots, 224, 224, 3), np.uint8)
    state = np.zeros((slots, C.STATE_DIM), np.float32)
    actions = np.zeros((slots, seg, C.ACT_DIM), np.float32)
    mask = np.zeros((slots,), bool)
    for k, sid in enumerate(list(ids)[:slots]):
        sid = int(sid)
        if sid < 0:
            continue
        assert int(ent["segment_id"][sid]) == sid
        le, s = int(ent["lerobot_episode"][sid]), int(ent["start_frame"][sid])
        top[k] = store.get(le, "top_image")[s]
        wrist[k] = store.get(le, "wrist_image")[s]
        state[k] = quantile_normalize(np.asarray(store.get(le, "state")[s], np.float32), norm_stats["state"])
        a, _ = seg_actions(store.get(le, "actions"), s, seg)
        actions[k] = quantile_normalize(a, norm_stats["actions"])
        mask[k] = True
    return {"demo_images": {"base_0_rgb": top, "left_wrist_0_rgb": wrist}, "demo_state": state,
            "demo_actions": actions, "demo_slot_mask": mask, "demo_mask": np.bool_(mask.any())}


def global_demo(store: EpisodeStore, le: int | None, norm_stats, frames: int = 8, steps: int = 128) -> dict:
    """CF*'s uniform whole-demonstration context of episode le (contextflow.data.demo_arrays, index U); None = masked."""
    from contextflow.data import quantile_normalize, uniform_indices

    if le is None or le < 0:
        return {"demo_images": {c: np.zeros((frames, 224, 224, 3), np.uint8) for c in CAMS},
                "demo_state": np.zeros((steps, C.STATE_DIM), np.float32),
                "demo_actions": np.zeros((steps, C.ACT_DIM), np.float32), "demo_mask": np.bool_(False)}
    length = len(store.get(le, "state"))
    fi, si = uniform_indices(length, frames), uniform_indices(length, steps)
    return {"demo_images": {c: np.asarray(store.get(le, f)[fi]) for c, f in CAMS.items()},
            "demo_state": quantile_normalize(np.asarray(store.get(le, "state"))[si].astype(np.float32), norm_stats["state"]),
            "demo_actions": quantile_normalize(np.asarray(store.get(le, "actions"))[si][:, :7].astype(np.float32),
                                               norm_stats["actions"]),
            "demo_mask": np.bool_(True)}


class PSRDataset:
    def __init__(self, model: str, transform, horizon: int, *, retrieval_dir=None, limit_tasks: tuple[int, ...] | None = None):
        assert model in MODELS, model
        self.model, self.transform, self.horizon = model, transform, horizon
        qd = C.PSR_DATA / "queries"
        rd = C.PSR_DATA / "retrieval" if retrieval_dir is None else retrieval_dir
        self.queries = np.load(qd / "policy_queries.npy")
        qmeta = json.load(open(qd / "policy_queries.json"))
        self.texts = qmeta["texts"]
        self.queries_sha256 = qmeta["queries_sha256"]
        self.rmeta = json.load(open(rd / "policy_retrieval.json"))
        assert self.rmeta["queries_sha256"] == self.queries_sha256, "retrieval file does not belong to this query array"
        self.ctx = None
        if model == "K":
            self.ctx = np.load(rd / "policy_K.npy")
        elif model == "R":
            self.ctx = np.load(rd / "policy_R.npy")
        elif model == "G":
            self.ctx = np.load(rd / "policy_G.npy")
        if self.ctx is not None:
            assert len(self.ctx) == len(self.queries)
        from psr import episodes as E

        self.instr = {r["task_index"]: r["instruction"] for r in E.load()}
        self.index = np.arange(len(self.queries))
        if limit_tasks is not None:  # smoke tests only
            self.index = np.flatnonzero(np.isin(self.queries[:, 1], np.asarray(limit_tasks)))
        self._store = None

    def __len__(self) -> int:
        return len(self.index)

    @property
    def store(self) -> EpisodeStore:
        if self._store is None:
            self._store = EpisodeStore()
        return self._store

    def __getitem__(self, j) -> dict:
        from libero_icl.episodes import action_chunk

        i = int(self.index[int(j)])
        _, ti, le, f = (int(x) for x in self.queries[i])
        st = self.store
        out = self.transform.current(st.get(le, "top_image")[f], st.get(le, "wrist_image")[f], st.get(le, "state")[f],
                                     prompt_of(self.instr[ti], self.texts[i]))
        out["actions"] = self.transform.actions(action_chunk(st.get(le, "actions"), f, self.horizon)[:, :7])
        ns = self.transform.norm_stats
        if self.model == "B":
            out.update(micro_demo(st, [-1] * C.NUM_SEGS, ns))
        elif self.model == "G":
            out.update(global_demo(st, int(self.ctx[i]), ns))
        else:
            out.update(micro_demo(st, self.ctx[i], ns))
        out["query_index"] = np.int32(i)
        return out


class StepSampler(torch.utils.data.Sampler):
    """Indices for steps start_step .. num_steps - 1 (batch_size each) of a stream of per-epoch permutations."""

    def __init__(self, n: int, batch_size: int, seed: int, start_step: int, num_steps: int):
        self.n, self.b, self.seed, self.start, self.end = n, batch_size, seed, start_step, num_steps

    def positions(self, step: int) -> np.ndarray:
        p = np.arange(step * self.b, (step + 1) * self.b)
        out = np.empty(len(p), np.int64)
        for ep in np.unique(p // self.n):
            sel = (p // self.n) == ep
            out[sel] = self.perm(int(ep))[p[sel] % self.n]
        return out

    @functools.lru_cache(maxsize=4)
    def perm(self, epoch: int) -> np.ndarray:
        return np.random.default_rng([self.seed, epoch]).permutation(self.n)

    def __iter__(self):
        for s in range(self.start, self.end):
            yield from (int(x) for x in self.positions(s))

    def __len__(self) -> int:
        return max(0, self.end - self.start) * self.b
