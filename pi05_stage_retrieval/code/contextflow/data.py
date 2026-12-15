"""Data pipeline for ContextFlow-pi0.5 / the pi0.5 baselines on the converted LIBERO demos (data/libero4).

One training sample = a frame of an episode (current observation, 50-step action chunk) plus, for ContextFlow, a demo:
another episode of the same task, drawn uniformly (A7), resampled to 8 frames x 2 cameras, 128 states, 128 actions (A4).
Everything is quantile-normalised with the training-task statistics (data/norm_stats.json).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

CAMERA_FILES = {"base_0_rgb": "top_image", "left_wrist_0_rgb": "wrist_image"}


def load_norm_stats(path) -> dict[str, dict[str, np.ndarray]]:
    stats = json.load(open(path))["norm_stats"]
    return {k: {kk: np.asarray(vv, dtype=np.float32) for kk, vv in v.items()} for k, v in stats.items()}


def quantile_normalize(x: np.ndarray, s: dict[str, np.ndarray]) -> np.ndarray:
    q01, q99 = s["q01"][..., : x.shape[-1]], s["q99"][..., : x.shape[-1]]
    return ((x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0).astype(np.float32)


def quantile_unnormalize(x: np.ndarray, s: dict[str, np.ndarray]) -> np.ndarray:
    q01, q99 = s["q01"][..., : x.shape[-1]], s["q99"][..., : x.shape[-1]]
    return (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


def uniform_indices(length: int, n: int) -> np.ndarray:
    """n indices spread uniformly over [0, length-1] including both ends; nearest-neighbour repeats if n > length."""
    return np.round(np.linspace(0, length - 1, n)).astype(np.int64)


def demo_arrays(ep, norm_stats, *, frames: int = 8, steps: int = 128, full: bool = False, index: str = "U",
                j: int | None = None, seg=None) -> dict:
    """Demo inputs of an Episode. full=True keeps every frame / step (the 'full demo' inference condition).

    ctx_index (GOAL.md section 3.1): `index` U (uniform, the code below, unchanged), K (gripper key frames; seg = the
    episode's contextflow.ctx_index.Segments, computed if None), L / GL (local window around the alignment position j)."""
    if index != "U" and not full:
        from contextflow import ctx_index as _ci

        assert (frames, steps) == _ci.SIZES[index], (index, frames, steps)
        src = {k: ep.load(k) for k in ("top_image", "wrist_image", "state", "actions")}
        if index == "K" and seg is None:
            seg = _ci.segment_demo(src["actions"], src["state"])
        return index_demo(_ci.index_arrays(src, index, j=j, seg=seg), norm_stats)
    length = ep.length
    fi = np.arange(length) if full else uniform_indices(length, frames)
    si = np.arange(length) if full else uniform_indices(length, steps)
    state = np.asarray(ep.load("state"))[si]
    actions = np.asarray(ep.load("actions"))[si][:, :7]
    return {
        "demo_images": {cam: np.asarray(ep.load(f)[fi]) for cam, f in CAMERA_FILES.items()},
        "demo_state": quantile_normalize(state, norm_stats["state"]),
        "demo_actions": quantile_normalize(actions, norm_stats["actions"]),
        "demo_mask": np.bool_(True),
    }


def index_demo(a: dict, norm_stats) -> dict:
    """ctx_index: model demo inputs from contextflow.ctx_index.index_arrays (normalised like demo_arrays)."""
    return {
        "demo_images": {"base_0_rgb": a["top_image"], "left_wrist_0_rgb": a["wrist_image"]},
        "demo_state": quantile_normalize(a["state"], norm_stats["state"]),
        "demo_actions": quantile_normalize(a["actions"], norm_stats["actions"]),
        "demo_mask": np.bool_(True),
    }


def empty_demo(frames: int = 8, steps: int = 128, state_dim: int = 8, action_dim: int = 7) -> dict:
    """Placeholder content for the no-demo condition (it is masked, so values are irrelevant)."""
    return {
        "demo_images": {cam: np.zeros((frames, 224, 224, 3), np.uint8) for cam in CAMERA_FILES},
        "demo_state": np.zeros((steps, state_dim), np.float32),
        "demo_actions": np.zeros((steps, action_dim), np.float32),
        "demo_mask": np.bool_(False),
    }


def find_episode(data_dir, lerobot_episode_index: int):
    """The converted Episode whose LeRobot episode_index is the given one (summary.json lists src_episodes per task)."""
    from libero_icl.episodes import list_episodes

    data_dir = pathlib.Path(data_dir)
    for task_dir in sorted(data_dir.glob("task_*")):
        src = json.loads((task_dir / "summary.json").read_text())["src_episodes"]
        if lerobot_episode_index in src:
            tid = int(task_dir.name.split("_")[1])
            eps = list_episodes(data_dir, [tid])
            return eps[src.index(lerobot_episode_index)]
    raise KeyError(lerobot_episode_index)


class CFTransform:
    """Current observation -> model inputs (tokenised prompt with the discretised state, pi0.5 format)."""

    def __init__(self, norm_stats, max_token_len: int = 128, action_dim: int = 32, continuous_state: bool = False):
        from openpi.models import tokenizer as _tokenizer

        self.tok = _tokenizer.PaligemmaTokenizer(max_token_len)
        self.norm_stats = norm_stats
        self.action_dim = action_dim
        self.continuous_state = continuous_state

    def current(self, image, wrist, state, prompt: str) -> dict:
        state_n = quantile_normalize(np.asarray(state, np.float32), self.norm_stats["state"])
        tokens, mask = self.tok.tokenize(prompt, None if self.continuous_state else state_n)
        out = {
            "image": {"base_0_rgb": np.asarray(image), "left_wrist_0_rgb": np.asarray(wrist)},
            "image_mask": {"base_0_rgb": np.bool_(True), "left_wrist_0_rgb": np.bool_(True)},
            "tokens": tokens.astype(np.int32),
            "token_mask": mask.astype(bool),
        }
        if self.continuous_state:
            out["state"] = np.pad(state_n, (0, self.action_dim - state_n.shape[-1])).astype(np.float32)
        return out

    def actions(self, chunk: np.ndarray) -> np.ndarray:
        a = quantile_normalize(np.asarray(chunk, np.float32), self.norm_stats["actions"])
        return np.pad(a, ((0, 0), (0, self.action_dim - a.shape[-1]))).astype(np.float32)


class CFDataset:
    """Every frame of the selected episodes is a sample.

    episodes: optional set of (task_id, ep) to keep (used by the B1 fine-tuning on one demonstration).
    use_demo: attach a demo (another episode of the same task, uniform at random)."""

    def __init__(self, data_dir: str, task_ids: list[int], horizon: int, transform: CFTransform, *, use_demo: bool,
                 episodes: set[tuple[int, int]] | None = None, demo_frames: int = 8, demo_steps: int = 128,
                 empty_prompt: bool = False, demo_index: str = "U", align_jitter: int = 0):
        from libero_icl.episodes import list_episodes

        self.horizon, self.transform, self.use_demo = horizon, transform, use_demo
        self.demo_frames, self.demo_steps, self.empty_prompt = demo_frames, demo_steps, empty_prompt
        self.demo_index, self.align_jitter = demo_index, align_jitter
        all_eps = {(e.task_id, e.ep): e for e in list_episodes(data_dir, task_ids)}
        self.by_task: dict[int, list[int]] = {}
        for t, e in all_eps:
            self.by_task.setdefault(t, []).append(e)
        self.episodes = {k: v for k, v in all_eps.items() if episodes is None or k in episodes}
        self.all_episodes = all_eps
        self.state = {k: e.load("state", mmap=False) for k, e in self.episodes.items()}
        self.actions = {k: e.load("actions", mmap=False) for k, e in self.episodes.items()}
        self.index = np.array([(t, e, s) for (t, e), ep in self.episodes.items() for s in range(ep.length)], dtype=np.int32)
        # ctx_index: gripper segments of every episode that can be a demonstration (computed once)
        self.segments = {}
        if use_demo and demo_index != "U":
            from contextflow import ctx_index as _ci

            self.segments = {k: _ci.segment_demo(e.load("actions", mmap=False), e.load("state", mmap=False))
                             for k, e in all_eps.items()}

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i) -> dict:
        from libero_icl.episodes import action_chunk

        t, e, s = (int(x) for x in self.index[int(i)])
        ep = self.episodes[(t, e)]
        out = self.transform.current(ep.load("top_image")[s], ep.load("wrist_image")[s], self.state[(t, e)][s],
                                     "" if self.empty_prompt else ep.prompt)
        out["actions"] = self.transform.actions(action_chunk(self.actions[(t, e)], s, self.horizon)[:, :7])
        if self.use_demo:
            rng = np.random.default_rng()
            others = [x for x in self.by_task[t] if x != e]
            d = self.all_episodes[(t, int(rng.choice(others)))]
            if self.demo_index == "U":
                out.update(demo_arrays(d, self.transform.norm_stats, frames=self.demo_frames, steps=self.demo_steps))
            else:
                out.update(self.indexed_demo(d, (t, e), s, rng))
        return out

    def indexed_demo(self, d, target: tuple[int, int], s: int, rng: np.random.Generator) -> dict:
        """ctx_index: the demonstration d with the configured index; for L / GL aligned to frame s of the target episode
        (causal gripper phase, contextflow.ctx_index.train_alignment) plus the jitter, drawn from the same rng."""
        from contextflow import ctx_index as _ci

        seg = self.segments[(d.task_id, d.ep)]
        j = None
        if _ci.needs_alignment(self.demo_index):
            _, j = _ci.train_alignment(seg, self.actions[target], self.state[target], s)
            j = _ci.jitter(j, seg.length, rng, self.align_jitter)
        return demo_arrays(d, self.transform.norm_stats, frames=self.demo_frames, steps=self.demo_steps,
                           index=self.demo_index, j=j, seg=seg)
