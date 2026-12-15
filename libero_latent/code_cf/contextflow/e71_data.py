"""E7.1 training data (libero_latent GOAL_e71.md sections 1.1 and 1.3).

On disk (written by libero_latent/lib/e71_data.py): <e71_dir>/index.json and per attempt of the E0.4 LIBERO-90 scenes
<e71_dir>/task_XX/init_YY/aK/ with meta.json and
  kind "target"  (successful attempt)  top_image.npy, wrist_image.npy [T, 224, 224, 3] uint8, state.npy [T, 8],
                                        actions.npy [T, 7] (executed), the format of contextflow_pi05/data/libero4
  kind "context" (failed attempt)       top_image.npy, wrist_image.npy [8, ...] at meta["frame_index"] =
                                        uniform_indices(T, 8), state.npy [T, 8], actions.npy [T, 7]
index.json lists every scene (task, init state, split, class always_fail / mixed / always_success) and its attempts.

One sample = one target frame (current observation, instruction, 50-step action chunk, as CFDataset) plus a context.
Sample i is drawn with np.random.default_rng([seed, i]) (the target) and np.random.default_rng([seed, i, 1]) (the
context), so H (history=True) and NH (history=False) draw exactly the same targets; only the context differs:

  type 0 "history"  share 0.5  frame of a successful attempt of a training-split mixed scene; H: one failed attempt of
                               the same scene (uniform), NH: empty
  type 1 "e04"      share 0.2  frame of any successful attempt of a training-split scene; empty context
  type 2 "libero4"  share 0.3  frame of the 36 libero4 training tasks (B0's training data); empty context

Frames are uniform within each type (every frame of the type's episodes equally likely, as CFDataset). Only scenes of
the training split (init states 0-26 of the 10 E0.4 tasks) are used; the validation (27-29) and test (30-49) scenes and
the held-out tasks (S1, S2, O1, O2) never are (checked here and in the tests). len() is a virtual length (the number of
samples of the run), so that every sample of the run has its own index.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from contextflow import data as _data
from contextflow.history import attempt_context

TYPES = ("history", "e04", "libero4")
DEFAULT_SHARES = (0.5, 0.2, 0.3)
TRAIN_INITS = range(0, 27)
# libero4 ids of the held-out tasks S1, S2, O1, O2 (data/splits.json); never in training
HELD_OUT_CF_IDS = {135, 136, 125, 128}


def load_index(e71_dir) -> dict:
    return json.loads((pathlib.Path(e71_dir) / "index.json").read_text())


def load_attempt(e71_dir, rec: dict, *, mmap: bool = True) -> dict:
    """An attempt directory as the attempt dict of contextflow.history (images memory-mapped)."""
    d = pathlib.Path(e71_dir) / rec["dir"]
    meta = json.loads((d / "meta.json").read_text())
    mode = "r" if mmap else None
    out = {"top": np.load(d / "top_image.npy", mmap_mode=mode), "wrist": np.load(d / "wrist_image.npy", mmap_mode=mode),
           "state": np.load(d / "state.npy"), "actions": np.load(d / "actions.npy"),
           "success": bool(meta["success"]), "attempt": int(meta["attempt"]), "meta": meta}
    if meta["kind"] == "context":
        out["frame_index"] = np.asarray(meta["frame_index"], dtype=np.int64)
    return out


class E71Dataset:
    def __init__(self, e71_dir: str, cf_data_dir: str, cf_task_ids: list[int], horizon: int, transform, *, history: bool,
                 length: int, seed: int = 42, shares=DEFAULT_SHARES, demo_frames: int = 8, demo_steps: int = 128,
                 splits=("train",)):
        from libero_icl.episodes import list_episodes

        if abs(sum(shares) - 1.0) > 1e-9 or len(shares) != 3:
            raise ValueError(f"shares {shares}")
        if set(splits) != {"train"}:
            raise ValueError("E7.1 trains on the training split only")
        bad = HELD_OUT_CF_IDS & set(cf_task_ids)
        if bad:
            raise ValueError(f"held-out tasks {sorted(bad)} in the libero4 task list")
        self.e71_dir, self.horizon, self.transform, self.history = str(e71_dir), horizon, transform, history
        self.length, self.seed, self.shares = int(length), int(seed), tuple(float(s) for s in shares)
        self.demo_frames, self.demo_steps = demo_frames, demo_steps
        idx = load_index(e71_dir)
        self.index_tasks = list(idx["tasks"])
        self.targets: list[dict] = []  # successful attempts of the training scenes
        self.failures: dict[tuple[int, int], list[dict]] = {}  # (task, init) -> failed attempts
        self.scene_class: dict[tuple[int, int], str] = {}
        for sc in idx["scenes"]:
            if sc["split"] not in splits:
                continue
            key = (int(sc["task"]), int(sc["init_state"]))
            if key[1] not in TRAIN_INITS or key[0] not in self.index_tasks:
                raise ValueError(f"scene {key} is not a training scene")
            self.scene_class[key] = sc["class"]
            for a in sc["attempts"]:
                rec = {"task": key[0], "init_state": key[1], "attempt": int(a["attempt"]), "dir": a["dir"],
                       "length": int(a["length"]), "class": sc["class"], "prompt": sc["prompt"]}
                if a["success"]:
                    if a["kind"] != "target":
                        raise ValueError(f"success stored as {a['kind']}: {a['dir']}")
                    self.targets.append(rec)
                else:
                    if a["kind"] != "context":
                        raise ValueError(f"failure stored as {a['kind']}: {a['dir']}")
                    self.failures.setdefault(key, []).append(rec)
        self.hist_frames = np.array([(j, s) for j, r in enumerate(self.targets) if r["class"] == "mixed"
                                     for s in range(r["length"])], dtype=np.int64).reshape(-1, 2)
        self.succ_frames = np.array([(j, s) for j, r in enumerate(self.targets) for s in range(r["length"])],
                                    dtype=np.int64).reshape(-1, 2)
        for j, r in enumerate(self.targets):
            if r["class"] == "mixed" and not self.failures.get((r["task"], r["init_state"])):
                raise ValueError(f"mixed scene {(r['task'], r['init_state'])} without a stored failure")
        self.cf_eps = list_episodes(cf_data_dir, cf_task_ids)
        if HELD_OUT_CF_IDS & {e.task_id for e in self.cf_eps}:
            raise ValueError("held-out task in the libero4 episodes")
        self.cf_frames = np.array([(j, s) for j, e in enumerate(self.cf_eps) for s in range(e.length)],
                                  dtype=np.int64).reshape(-1, 2)
        # state / actions in memory (small); images memory-mapped at every access
        self.t_state = [np.load(pathlib.Path(e71_dir) / r["dir"] / "state.npy") for r in self.targets]
        self.t_actions = [np.load(pathlib.Path(e71_dir) / r["dir"] / "actions.npy") for r in self.targets]
        self.cf_state = [e.load("state", mmap=False) for e in self.cf_eps]
        self.cf_actions = [e.load("actions", mmap=False) for e in self.cf_eps]
        for j, r in enumerate(self.targets):
            if len(self.t_state[j]) != r["length"] or len(self.t_actions[j]) != r["length"]:
                raise ValueError(f"{r['dir']}: length {r['length']} != stored arrays")

    def __len__(self) -> int:
        return self.length

    # -- sampling (no file access; exposed for the tests and the training log)
    def draw(self, i: int) -> dict:
        """Sample i: type, target (list position, frame) and, for H history samples, the context failure."""
        rng = np.random.default_rng([self.seed, int(i)])
        u = rng.random()
        typ = 0 if u < self.shares[0] else (1 if u < self.shares[0] + self.shares[1] else 2)
        frames = (self.hist_frames, self.succ_frames, self.cf_frames)[typ]
        k = int(rng.integers(len(frames)))
        j, s = (int(x) for x in frames[k])
        out = {"type": typ, "pos": k, "target": j, "step": s, "context": None}
        if typ == 0 and self.history:
            r = self.targets[j]
            fails = self.failures[(r["task"], r["init_state"])]
            crng = np.random.default_rng([self.seed, int(i), 1])
            out["context"] = fails[int(crng.integers(len(fails)))]
        return out

    def target_id(self, d: dict) -> int:
        """Identifier of the drawn target frame: type * 1e8 + position in the type's frame list (fits in int32)."""
        return d["type"] * 100_000_000 + d["pos"]

    def __getitem__(self, i) -> dict:
        from libero_icl.episodes import action_chunk

        d = self.draw(int(i))
        j, s = d["target"], d["step"]
        if d["type"] == 2:
            ep = self.cf_eps[j]
            top, wrist = ep.load("top_image")[s], ep.load("wrist_image")[s]
            state, acts, prompt = self.cf_state[j][s], self.cf_actions[j], ep.prompt
        else:
            r = self.targets[j]
            p = pathlib.Path(self.e71_dir) / r["dir"]
            top = np.load(p / "top_image.npy", mmap_mode="r")[s]
            wrist = np.load(p / "wrist_image.npy", mmap_mode="r")[s]
            state, acts, prompt = self.t_state[j][s], self.t_actions[j], r["prompt"]
        out = self.transform.current(top, wrist, state, prompt)
        out["actions"] = self.transform.actions(action_chunk(acts, s, self.horizon)[:, :7])
        if d["context"] is not None:
            out.update(attempt_context(load_attempt(self.e71_dir, d["context"]), self.transform.norm_stats,
                                       frames=self.demo_frames, steps=self.demo_steps))
        else:
            out.update(_data.empty_demo(self.demo_frames, self.demo_steps))
        out["e71_type"] = np.int32(d["type"])
        out["e71_target"] = np.int32(self.target_id(d))
        return out

    def type_counts(self, n: int | None = None) -> list[int]:
        """Number of samples of each type among indices 0..n-1 (default: all)."""
        n = self.length if n is None else n
        c = [0, 0, 0]
        for i in range(n):
            u = np.random.default_rng([self.seed, i]).random()
            c[0 if u < self.shares[0] else (1 if u < self.shares[0] + self.shares[1] else 2)] += 1
        return c

    def summary(self) -> dict:
        mixed = {k for k, v in self.scene_class.items() if v == "mixed"}
        return {
            "history": self.history, "shares": list(self.shares), "seed": self.seed, "length": self.length,
            "tasks": self.index_tasks, "train_scenes": len(self.scene_class),
            "classes": {c: sum(v == c for v in self.scene_class.values()) for c in ("always_fail", "mixed", "always_success")},
            "init_states": sorted({k[1] for k in self.scene_class}),
            "targets": len(self.targets), "targets_mixed": sum(r["class"] == "mixed" for r in self.targets),
            "history_frames": int(len(self.hist_frames)), "e04_frames": int(len(self.succ_frames)),
            "failures_mixed": sum(len(self.failures.get(k, [])) for k in mixed),
            "failures_all": sum(len(v) for v in self.failures.values()),
            "libero4_tasks": sorted({e.task_id for e in self.cf_eps}), "libero4_episodes": len(self.cf_eps),
            "libero4_frames": int(len(self.cf_frames)),
        }
