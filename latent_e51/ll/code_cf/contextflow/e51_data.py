"""E5.1 training data (latent_e51/GOAL_train.md section 1.3): DPT relabelling on LIBERO-Latent.

On disk (written by latent_e51/ll/lib/e51_data.py, E7.1's format): <e51_dir>/index.json and per written attempt
<e51_dir>/<cell>/init_YY/aK/ with meta.json and
  kind "target"   top_image.npy, wrist_image.npy [T, 224, 224, 3] uint8, state.npy [T, 8], actions.npy [T, 7]: every
                  L1 expert success and every success of the L2 compensated expert
  kind "context"  the same with the 8 frames at meta["frame_index"] = uniform_indices(T, 8) only: the failures of L2
                  B0 without compensation and the L1 attempts that completed no candidate
The actions are the commands the policy side handed to env.step (L2: before the env's rotation; the compensated
expert's = R_z(-theta) of B0's output), the targets of a policy that knows the latent variable.
index.json lists every scene: L1 (group, init state) with hidden.<g>.targets (attempt positions: g's expert
successes) and hidden.<g>.failures (attempts that never satisfied g: other candidates' expert successes, "completed,
wrong goal", and attempts that completed nothing); L2 (task, init state, signed theta) with targets (compensated
expert successes) and failures (B0 without compensation).

One sample = one target frame (current observation, instruction, 50-step action chunk, as CFDataset) plus a context.
Sample i: type and target frame from np.random.default_rng([seed, i]), the context of H from
np.random.default_rng([seed, i, 1]), so H (history=True) and NH (history=False) draw exactly the same targets:

  type 0 "l1_history"  share 0.25  frame of an L1 expert success under hidden goal g (training scenes with a failure
                                   under g); H: a failure of the same scene under g (uniform), NH: empty; instruction ""
  type 1 "l2_history"  share 0.25  frame of a compensated expert success of a training scene (task, init, theta) with
                                   a B0 failure; H: one of the scene's B0 failures (uniform), NH: empty; task instruction
  type 2 "l1_nohist"   share 0.10  as type 0, empty context
  type 3 "l2_nohist"   share 0.10  frame of any compensated expert success of a training scene; empty context
  type 4 "libero4"     share 0.30  frame of the 36 libero4 training tasks (B0's training data); empty context

Frames are uniform within each type (every frame of the type's attempts equally likely, as CFDataset). Only the
training split (init states 0-29) is read; validation (30-34) and test (35-49) scenes never are (checked here and in
the tests). len() is the number of samples of the run (virtual length).
"""

from __future__ import annotations

import pathlib

import numpy as np

from contextflow import data as _data
from contextflow.e71_data import HELD_OUT_CF_IDS, load_attempt, load_index
from contextflow.history import attempt_context

TYPES = ("l1_history", "l2_history", "l1_nohist", "l2_nohist", "libero4")
DEFAULT_SHARES = (0.25, 0.25, 0.10, 0.10, 0.30)
TRAIN_INITS = range(0, 30)
L1_PROMPT = ""  # L1 trains (and is tested) with the empty instruction


class E51Dataset:
    def __init__(self, e51_dir: str, cf_data_dir: str, cf_task_ids: list[int], horizon: int, transform, *, history: bool,
                 length: int, seed: int = 42, shares=DEFAULT_SHARES, demo_frames: int = 8, demo_steps: int = 128,
                 splits=("train",)):
        from libero_icl.episodes import list_episodes

        if abs(sum(shares) - 1.0) > 1e-9 or len(shares) != len(TYPES):
            raise ValueError(f"shares {shares}")
        if set(splits) != {"train"}:
            raise ValueError("E5.1 trains on the training split only")
        bad = HELD_OUT_CF_IDS & set(cf_task_ids)
        if bad:
            raise ValueError(f"held-out tasks {sorted(bad)} in the libero4 task list")
        self.e51_dir, self.horizon, self.transform, self.history = str(e51_dir), horizon, transform, history
        self.length, self.seed, self.shares = int(length), int(seed), tuple(float(s) for s in shares)
        self.edges = np.cumsum(self.shares)[:-1]
        self.demo_frames, self.demo_steps = demo_frames, demo_steps
        idx = load_index(e51_dir)
        self.targets: list[dict] = []  # target attempts (L1 and L2) of the training scenes
        self.failures: dict[tuple, list[dict]] = {}  # (scene_id, hidden goal or None) -> failed attempts (contexts)
        self.scenes: dict[str, dict] = {}
        for sc in idx["scenes"]:
            if sc["split"] not in splits:
                continue
            if sc["init_state"] not in TRAIN_INITS or sc["split"] != "train":
                raise ValueError(f"scene {sc['scene_id']} is not a training scene")
            self.scenes[sc["scene_id"]] = {k: sc[k] for k in ("scene_id", "kind", "init_state", "split")}
            att = sc["attempts"]

            def rec(j: int, role: str, hidden=None) -> dict:
                a = att[j]
                if a["dir"] is None:
                    raise ValueError(f"{sc['scene_id']} attempt {j} ({role}) has no stored files")
                if role == "target" and (a["kind"] != "target" or not a["success"]):
                    raise ValueError(f"{sc['scene_id']} attempt {j}: target stored as {a['kind']}")
                return {"scene_id": sc["scene_id"], "kind": sc["kind"], "init_state": sc["init_state"], "pos": j,
                        "attempt": a["attempt"], "cell": a["cell"], "dir": a["dir"], "length": int(a["length"]),
                        "hidden": hidden, "prompt": L1_PROMPT if sc["kind"] == "l1" else sc["prompt"]}

            if sc["kind"] == "l1":
                for g, r in sc["hidden"].items():
                    self.failures[(sc["scene_id"], g)] = [rec(f["attempt"], "failure", g) for f in r["failures"]]
                    self.targets += [rec(j, "target", g) for j in r["targets"]]
            elif sc["kind"] == "l2":
                # contexts: B0 without compensation only; targets: the compensated expert only
                if any(att[j]["compensate"] for j in sc["failures"]) or not all(att[j]["compensate"] for j in sc["targets"]):
                    raise ValueError(f"{sc['scene_id']}: L2 roles do not follow B0 failures / compensated successes")
                self.failures[(sc["scene_id"], None)] = [rec(j, "failure") for j in sc["failures"]]
                self.targets += [rec(j, "target") for j in sc["targets"]]
            else:
                raise ValueError(f"scene kind {sc['kind']}")
        frames = {t: [] for t in range(4)}
        for j, r in enumerate(self.targets):
            has_fail = bool(self.failures.get((r["scene_id"], r["hidden"])))
            steps = [(j, s) for s in range(r["length"])]
            if r["kind"] == "l1":
                frames[2] += steps
                if has_fail:
                    frames[0] += steps
            else:
                frames[3] += steps
                if has_fail:
                    frames[1] += steps
        self.cf_eps = list_episodes(cf_data_dir, cf_task_ids)
        if HELD_OUT_CF_IDS & {e.task_id for e in self.cf_eps}:
            raise ValueError("held-out task in the libero4 episodes")
        cf = [(j, s) for j, e in enumerate(self.cf_eps) for s in range(e.length)]
        self.frames = [np.array(frames[t], dtype=np.int64).reshape(-1, 2) for t in range(4)] + [
            np.array(cf, dtype=np.int64).reshape(-1, 2)]
        for t, f in enumerate(self.frames):
            if self.shares[t] > 0 and len(f) == 0:
                raise ValueError(f"type {TYPES[t]} has share {self.shares[t]} but no frames")
        # state / actions in memory (small); images memory-mapped at every access
        root = pathlib.Path(e51_dir)
        self.t_state = [np.load(root / r["dir"] / "state.npy") for r in self.targets]
        self.t_actions = [np.load(root / r["dir"] / "actions.npy") for r in self.targets]
        self.cf_state = [e.load("state", mmap=False) for e in self.cf_eps]
        self.cf_actions = [e.load("actions", mmap=False) for e in self.cf_eps]
        for j, r in enumerate(self.targets):
            if len(self.t_state[j]) != r["length"] or len(self.t_actions[j]) != r["length"]:
                raise ValueError(f"{r['dir']}: length {r['length']} != stored arrays")

    def __len__(self) -> int:
        return self.length

    def type_of(self, u: float) -> int:
        return int(np.searchsorted(self.edges, u, side="right"))

    # -- sampling (no file access; exposed for the tests and the training log)
    def draw(self, i: int) -> dict:
        """Sample i: type, target (list position, frame) and, for H history samples, the context failure."""
        rng = np.random.default_rng([self.seed, int(i)])
        typ = self.type_of(rng.random())
        frames = self.frames[typ]
        k = int(rng.integers(len(frames)))
        j, s = (int(x) for x in frames[k])
        out = {"type": typ, "pos": k, "target": j, "step": s, "context": None}
        if typ in (0, 1) and self.history:
            r = self.targets[j]
            fails = self.failures[(r["scene_id"], r["hidden"])]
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
        if d["type"] == 4:
            ep = self.cf_eps[j]
            top, wrist = ep.load("top_image")[s], ep.load("wrist_image")[s]
            state, acts, prompt = self.cf_state[j][s], self.cf_actions[j], ep.prompt
        else:
            r = self.targets[j]
            p = pathlib.Path(self.e51_dir) / r["dir"]
            top = np.load(p / "top_image.npy", mmap_mode="r")[s]
            wrist = np.load(p / "wrist_image.npy", mmap_mode="r")[s]
            state, acts, prompt = self.t_state[j][s], self.t_actions[j], r["prompt"]
        out = self.transform.current(top, wrist, state, prompt)
        out["actions"] = self.transform.actions(action_chunk(acts, s, self.horizon)[:, :7])
        if d["context"] is not None:
            out.update(attempt_context(load_attempt(self.e51_dir, d["context"]), self.transform.norm_stats,
                                       frames=self.demo_frames, steps=self.demo_steps))
        else:
            out.update(_data.empty_demo(self.demo_frames, self.demo_steps))
        out["e51_type"] = np.int32(d["type"])
        out["e51_target"] = np.int32(self.target_id(d))
        return out

    def type_counts(self, n: int | None = None) -> list[int]:
        """Number of samples of each type among indices 0..n-1 (default: all)."""
        n = self.length if n is None else n
        c = [0] * len(TYPES)
        for i in range(n):
            c[self.type_of(np.random.default_rng([self.seed, i]).random())] += 1
        return c

    def summary(self) -> dict:
        l1 = [r for r in self.targets if r["kind"] == "l1"]
        l2 = [r for r in self.targets if r["kind"] == "l2"]
        fl1 = {a["dir"] for k, v in self.failures.items() if k[1] is not None for a in v}
        fl2 = {a["dir"] for k, v in self.failures.items() if k[1] is None for a in v}
        return {
            "history": self.history, "types": list(TYPES), "shares": list(self.shares), "seed": self.seed,
            "length": self.length, "train_scenes": {k: sum(v["kind"] == k for v in self.scenes.values()) for k in ("l1", "l2")},
            "init_states": sorted({v["init_state"] for v in self.scenes.values()}),
            "l1_targets": len(l1), "l2_targets": len(l2),
            "frames": {t: int(len(f)) for t, f in zip(TYPES, self.frames)},
            "l2_scenes_with_failure": sum(1 for k, v in self.failures.items() if k[1] is None and v),
            "l1_failure_attempts": len(fl1), "l2_failure_attempts": len(fl2),
            "libero4_tasks": sorted({e.task_id for e in self.cf_eps}), "libero4_episodes": len(self.cf_eps),
        }
