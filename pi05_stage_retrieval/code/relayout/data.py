"""Layout-aware context pairing for ContextFlow-pi0.5 training.

Episodes: the native LIBERO demos of the training tasks (contextflow_pi05/data/libero4, layout 0) plus the re-arranged
demos of relayout.gen (data/relayout_v1/task_<id>/mode_<k>/ep_s<src>, layout k = 1..K) for the 16 Spatial / Object
training tasks.

Target frame: drawn uniformly from the native frames of all training tasks, exactly as CFDataset does (so every task
keeps its CF* share of the samples); if the task has re-arranged demos, with probability `relayout_share` the target is
replaced by a frame drawn uniformly from the task's re-arranged episodes.

Context (demonstration) for a target from episode e with layout L of task t:
  native     another native episode of t (CF*; re-arranged data unused)
  coupled    another episode of t with the same layout L (L = 0: CF*'s pairing)
  decoupled  an episode of t with a different layout: for a native target a re-arranged episode (uniform over t's
             modes, then over the mode's episodes); for a re-arranged target a native episode with probability
             `native_context`, else an episode of another mode. Tasks without re-arranged demos keep CF*'s pairing.
coupled and decoupled see the same targets; only the context differs.

Appearance groups (relayout.gen_app, optional): with probability `appearance_share` the target of a task with such data
comes from a random appearance group instead (a random layout of the group, a random frame), its context is the group's
episode in another layout (same objects, same random look), and the instruction is replaced by `appearance_prompt`
(default: empty), so that the demonstration is the only source of the target's identity; appearance_prompt=None keeps
the task's instruction (which then names the object but no longer tells what it looks like).

Instruction dropout (optional): with probability `prompt_drop` the instruction of any target is replaced by an empty
string (after the choice above), so that the policy also meets natural-looking scenes without an instruction.

Shuffled-scene groups (relayout.gen_shuffle, optional): if the target was not drawn from an appearance group, with
probability `shuffle_share` the target of a task with such data comes from a random shuffled-scene group (natural look,
the distractors replaced by other objects, so that the scene's objects no longer say which task it is), its context is
the group's episode in another layout, and the instruction is kept. Without shuffle_dir the draws are unchanged.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from contextflow import data as _cfdata

PAIRINGS = ("native", "coupled", "decoupled")


def list_relayout(relayout_dir, task_ids) -> dict[int, dict[int, list]]:
    """{task_id: {layout: [Episode]}} of the re-arranged demos (only modes with at least 2 episodes)."""
    from libero_icl.episodes import Episode

    out: dict[int, dict[int, list]] = {}
    root = pathlib.Path(relayout_dir)
    n = 0
    for tid in task_ids:
        tdir = root / f"task_{tid}"
        if not (tdir / "plan.json").exists():
            continue
        modes = {}
        for mdir in sorted(tdir.glob("mode_*")):
            if not (mdir / "summary.json").exists():
                continue  # unfinished generation
            k = int(mdir.name.split("_")[1])
            eps = []
            for ep_dir in sorted(mdir.glob("ep_s*")):
                meta = json.loads((ep_dir / "meta.json").read_text())
                eps.append(Episode(index=n, task_id=tid, ep=1000 * k + int(ep_dir.name[4:]), path=ep_dir,
                                   prompt=meta["prompt"], length=int(meta["length"])))
                n += 1
            if len(eps) >= 2:
                modes[k] = eps
        if modes:
            out[tid] = modes
    return out


def list_appearance(app_dir, task_ids) -> dict[int, dict[int, dict[int, object]]]:
    """{task_id: {group: {layout: Episode}}} of relayout.gen_app (groups with at least 2 layouts)."""
    from libero_icl.episodes import Episode

    out: dict[int, dict[int, dict[int, object]]] = {}
    root = pathlib.Path(app_dir)
    n = 0
    for tid in task_ids:
        tdir = root / f"task_{tid}"
        if not (tdir / "summary.json").exists():
            continue
        groups = {}
        for gdir in sorted(tdir.glob("g*")):
            lay = {}
            for ep_dir in sorted(gdir.glob("m*_s*")):
                meta = json.loads((ep_dir / "meta.json").read_text())
                lay[int(meta["layout"])] = Episode(index=n, task_id=tid, ep=100000 + 100 * int(meta["group"]) + int(meta["layout"]),
                                                   path=ep_dir, prompt=meta["prompt"], length=int(meta["length"]))
                n += 1
            if len(lay) >= 2:
                groups[int(gdir.name[1:])] = lay
        if groups:
            out[tid] = groups
    return out


class LayoutPairDataset:
    def __init__(self, data_dir: str, relayout_dir: str | None, task_ids: list[int], horizon: int, transform, *,
                 pairing: str, relayout_share: float = 0.5, native_context: float = 0.5, demo_frames: int = 8,
                 demo_steps: int = 128, seed: int | None = None, appearance_dir: str | None = None,
                 appearance_share: float = 0.0, appearance_prompt: str | None = "", prompt_drop: float = 0.0,
                 shuffle_dir: str | None = None, shuffle_share: float = 0.0, demo_index: str = "U",
                 align_jitter: int = 0):
        from libero_icl.episodes import list_episodes

        assert pairing in PAIRINGS, pairing
        self.horizon, self.transform, self.pairing = horizon, transform, pairing
        self.relayout_share, self.native_context = relayout_share, native_context
        self.demo_frames, self.demo_steps = demo_frames, demo_steps
        self.seed = seed
        self.native: dict[int, list] = {}
        for e in list_episodes(data_dir, task_ids):
            self.native.setdefault(e.task_id, []).append(e)
        self.relayout = {} if (pairing == "native" or relayout_dir is None) else list_relayout(relayout_dir, task_ids)
        assert appearance_dir is None or pairing == "decoupled", "appearance groups are only paired across layouts"
        self.appearance = {} if appearance_dir is None else list_appearance(appearance_dir, task_ids)
        self.appearance_share, self.appearance_prompt = appearance_share, appearance_prompt
        self.prompt_drop = prompt_drop
        assert shuffle_dir is None or pairing == "decoupled", "shuffled-scene groups are only paired across layouts"
        self.shuffle = {} if shuffle_dir is None else list_appearance(shuffle_dir, task_ids)
        self.shuffle_share = shuffle_share
        # every episode's state / actions in memory (small); images stay memory-mapped
        self.state, self.actions = {}, {}
        app_eps = [list(g.values()) for d in (self.appearance, self.shuffle) for t in d.values() for g in t.values()]
        for eps in list(self.native.values()) + [e for m in self.relayout.values() for e in m.values()] + app_eps:
            for e in eps:
                self.state[e.path] = e.load("state", mmap=False)
                self.actions[e.path] = e.load("actions", mmap=False)
        # ctx_index (GOAL.md section 3): gripper segments of every episode that can be a context (computed once)
        self.demo_index, self.align_jitter = demo_index, align_jitter
        self.segments = {}
        if demo_index != "U":
            from contextflow import ctx_index as _ci

            self.segments = {p: _ci.segment_demo(self.actions[p], self.state[p]) for p in self.state}
        # native frame index (the CF* target distribution) and per-task re-arranged frame index
        self.index = np.array([(t, i, s) for t, eps in self.native.items() for i, e in enumerate(eps) for s in range(e.length)],
                              dtype=np.int32)
        self.rel_frames = {t: [(k, i, s) for k, eps in modes.items() for i, e in enumerate(eps) for s in range(e.length)]
                           for t, modes in self.relayout.items()}

    def __len__(self) -> int:
        return len(self.index)

    def summary(self) -> dict:
        return {
            "pairing": self.pairing, "relayout_share": self.relayout_share, "native_context": self.native_context,
            "native_tasks": len(self.native), "native_episodes": sum(len(v) for v in self.native.values()),
            "native_frames": int(len(self.index)), "relayout_tasks": sorted(self.relayout),
            "relayout_modes": {t: {k: len(v) for k, v in m.items()} for t, m in self.relayout.items()},
            "relayout_episodes": sum(len(v) for m in self.relayout.values() for v in m.values()),
            "relayout_frames": int(sum(len(v) for v in self.rel_frames.values())),
            "appearance_share": self.appearance_share, "appearance_tasks": sorted(self.appearance),
            "appearance_groups": {t: len(g) for t, g in self.appearance.items()},
            "appearance_episodes": sum(len(l) for g in self.appearance.values() for l in g.values()),
            "appearance_prompt": self.appearance_prompt, "prompt_drop": self.prompt_drop,
            "shuffle_share": self.shuffle_share, "shuffle_tasks": sorted(self.shuffle),
            "shuffle_groups": {t: len(g) for t, g in self.shuffle.items()},
            "shuffle_episodes": sum(len(l) for g in self.shuffle.values() for l in g.values()),
        }

    # -- sampling (exposed for the tests)
    def draw_appearance(self, t: int, rng: np.random.Generator, groups_of: dict | None = None, tag: str = "app"):
        groups = (self.appearance if groups_of is None else groups_of)[t]
        g = sorted(groups)[int(rng.integers(len(groups)))]
        lay = groups[g]
        layouts = sorted(lay)
        k = layouts[int(rng.integers(len(layouts)))]
        ep = lay[k]
        s = int(rng.integers(ep.length))
        other = [x for x in layouts if x != k]
        ck = other[int(rng.integers(len(other)))]
        return t, (tag, g, k), ep, s, (tag, g, ck), lay[ck]

    def draw(self, i: int, rng: np.random.Generator):
        """-> (task, target layout, target episode, frame, context layout, context episode); appearance-group targets
        have layouts ('app', group, mode), shuffled-scene targets ('shf', group, mode)."""
        t, ei, s = (int(x) for x in self.index[int(i)])
        if t in self.appearance and rng.random() < self.appearance_share:
            return self.draw_appearance(t, rng)
        if t in self.shuffle and rng.random() < self.shuffle_share:
            return self.draw_appearance(t, rng, self.shuffle, "shf")
        layout, ep = 0, self.native[t][ei]
        if t in self.relayout and rng.random() < self.relayout_share:
            frames = self.rel_frames[t]
            k, ei, s = frames[int(rng.integers(len(frames)))]
            layout, ep = k, self.relayout[t][k][ei]
        c_layout, c_ep = self.context(t, layout, ep, rng)
        return t, layout, ep, s, c_layout, c_ep

    def context(self, t: int, layout: int, ep, rng: np.random.Generator):
        modes = self.relayout.get(t, {})

        def pick(eps):
            others = [e for e in eps if e.path != ep.path]
            return others[int(rng.integers(len(others)))]

        if self.pairing == "native" or not modes:
            return 0, pick(self.native[t])
        if self.pairing == "coupled":
            return layout, pick(self.native[t] if layout == 0 else modes[layout])
        # decoupled
        if layout == 0:
            k = sorted(modes)[int(rng.integers(len(modes)))]
            return k, pick(modes[k])
        other = [k for k in sorted(modes) if k != layout]
        if not other or rng.random() < self.native_context:
            return 0, pick(self.native[t])
        k = other[int(rng.integers(len(other)))]
        return k, pick(modes[k])

    def prompt_of(self, layout, ep, rng: np.random.Generator) -> str:
        """The instruction of a drawn target (exposed for the tests): appearance-group targets get appearance_prompt
        (unless it is None), shuffled-scene targets and all others keep the task's instruction."""
        app = isinstance(layout, tuple) and layout[0] == "app"
        prompt = self.appearance_prompt if (app and self.appearance_prompt is not None) else ep.prompt
        if self.prompt_drop > 0 and rng.random() < self.prompt_drop:
            prompt = ""
        return prompt

    def __getitem__(self, i) -> dict:
        from libero_icl.episodes import action_chunk

        rng = np.random.default_rng() if self.seed is None else np.random.default_rng([self.seed, int(i)])
        t, layout, ep, s, c_layout, c_ep = self.draw(int(i), rng)
        prompt = self.prompt_of(layout, ep, rng)
        out = self.transform.current(ep.load("top_image")[s], ep.load("wrist_image")[s], self.state[ep.path][s], prompt)
        out["actions"] = self.transform.actions(action_chunk(self.actions[ep.path], s, self.horizon)[:, :7])
        if self.demo_index == "U":
            out.update(_cfdata.demo_arrays(c_ep, self.transform.norm_stats, frames=self.demo_frames, steps=self.demo_steps))
        else:
            out.update(self.indexed_demo(c_ep, ep, s, rng))
        return out

    def indexed_demo(self, c_ep, ep, s: int, rng: np.random.Generator) -> dict:
        """ctx_index: the context episode with the configured index; for L / GL aligned to frame s of the target episode
        (causal gripper phase, contextflow.ctx_index.train_alignment) plus the jitter, drawn from the same rng."""
        from contextflow import ctx_index as _ci

        seg = self.segments[c_ep.path]
        j = None
        if _ci.needs_alignment(self.demo_index):
            _, j = _ci.train_alignment(seg, self.actions[ep.path], self.state[ep.path], s)
            j = _ci.jitter(j, seg.length, rng, self.align_jitter)
        return _cfdata.demo_arrays(c_ep, self.transform.norm_stats, frames=self.demo_frames, steps=self.demo_steps,
                                   index=self.demo_index, j=j, seg=seg)


class SingleEpisodeDataset:
    """Every frame of one episode directory in the training-data format (top_image, wrist_image, state, actions,
    meta.json with prompt and length), without a demonstration: B1-style fine-tuning on a demonstration of relayout's
    R8 / R9 tasks, the counterpart of CFDataset(episodes={the A8 demonstration}, use_demo=False)."""

    def __init__(self, ep_dir: str, horizon: int, transform):
        from libero_icl.episodes import Episode

        d = pathlib.Path(ep_dir)
        meta = json.loads((d / "meta.json").read_text())
        self.ep = Episode(index=0, task_id=-1, ep=0, path=d, prompt=meta["prompt"], length=int(meta["length"]))
        self.horizon, self.transform = horizon, transform
        self.state, self.actions = self.ep.load("state", mmap=False), self.ep.load("actions", mmap=False)

    def __len__(self) -> int:
        return self.ep.length

    def __getitem__(self, i) -> dict:
        from libero_icl.episodes import action_chunk

        s = int(i) % self.ep.length
        out = self.transform.current(self.ep.load("top_image")[s], self.ep.load("wrist_image")[s], self.state[s], self.ep.prompt)
        out["actions"] = self.transform.actions(action_chunk(self.actions, s, self.horizon)[:, :7])
        return out
