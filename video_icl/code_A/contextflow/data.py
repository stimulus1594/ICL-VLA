"""Data pipeline for ContextFlow-pi0.5 / the pi0.5 baselines on the converted LIBERO demos (data/libero4).

One training sample = a frame of an episode (current observation, 50-step action chunk) plus, for ContextFlow, a demo:
another episode of the same task, drawn uniformly (A7), resampled to 8 frames x 2 cameras, 128 states, 128 actions (A4).
Everything is quantile-normalised with the training-task statistics (data/norm_stats.json).

Demo sources (CFDataset.demo_source):
  robot        another robot episode of the same task: 2 cameras x demo_frames frames, states, actions (CF)
  human        one of the task's 50 LIBERO-Ego first-person videos, uniform at random, its pre-extracted frames
               (contextflow.prep_ego; video_icl GOAL.md 5.2): only pixels, one stream
  robot_video  another robot episode of the same task, demo_frames frames of the top camera only (video_icl machine C)
The random choices (demo, instruction dropout) come from np.random.default_rng([seed, epoch, frame index]): reproducible,
different for another seed and in every epoch (EpochSampler passes the epoch inside the index).
"""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np

CAMERA_FILES = {"base_0_rgb": "top_image", "left_wrist_0_rgb": "wrist_image"}
VIDEO_CAMERA = "video"  # = model.VIDEO_CAMERA (not imported, so that this module does not need jax)
DEMO_SOURCES = ("robot", "human", "robot_video")
CF_ROOT = os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
VID_ROOT = os.environ.get("VID_ROOT", "/high_perf_store3/users/fuhu/zero-wam/video_icl")
EGO_FRAMES_DIR = f"{VID_ROOT}/data/ego_frames"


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


def demo_arrays(ep, norm_stats, *, frames: int = 8, steps: int = 128, full: bool = False) -> dict:
    """Demo inputs of an Episode. full=True keeps every frame / step (the 'full demo' inference condition)."""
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


def empty_demo(frames: int = 8, steps: int = 128, state_dim: int = 8, action_dim: int = 7, *,
               cameras: tuple[str, ...] = tuple(CAMERA_FILES), modalities: tuple[str, ...] = ("image", "state", "action")) -> dict:
    """Placeholder content for the no-demo condition (it is masked, so values are irrelevant)."""
    out = {"demo_mask": np.bool_(False)}
    if "image" in modalities:
        out["demo_images"] = {cam: np.zeros((frames, 224, 224, 3), np.uint8) for cam in cameras}
    if "state" in modalities:
        out["demo_state"] = np.zeros((steps, state_dim), np.float32)
    if "action" in modalities:
        out["demo_actions"] = np.zeros((steps, action_dim), np.float32)
    return out


def select_frames(stored: np.ndarray, n: int) -> np.ndarray:
    """n of the stored frames (which are spread uniformly over the video), spread uniformly; all of them if n matches."""
    return stored if len(stored) == n else stored[uniform_indices(len(stored), n)]


def human_demo_arrays(path, frames: int = 16) -> dict:
    """Demo inputs from a pre-extracted LIBERO-Ego video (.npz of contextflow.prep_ego): pixels only."""
    with np.load(path) as z:
        key = f"frames{frames}" if f"frames{frames}" in z.files else "frames32"
        images = select_frames(z[key], frames)
    return {"demo_images": {VIDEO_CAMERA: images}, "demo_mask": np.bool_(True)}


def robot_video_demo_arrays(ep, frames: int = 16) -> dict:
    """Demo inputs from a robot episode's top camera only, frames at round(linspace(0, n-1, frames))."""
    return {"demo_images": {VIDEO_CAMERA: np.asarray(ep.load("top_image")[uniform_indices(ep.length, frames)])},
            "demo_mask": np.bool_(True)}


def ego_task_dirs(data_dir) -> dict[int, str]:
    """Converted-data task id (100 + LeRobot task_index) -> LIBERO-Ego directory <suite>/task<NN>. LIBERO-Ego's
    (suite, task_id) is libero4's (suite, suite_task_id); the 40 instructions are identical (checked in prep_ego)."""
    suite_map = json.load(open(pathlib.Path(data_dir) / "suite_map.json"))
    return {o["cf_task_id"]: f"{o['suite']}/task{o['suite_task_id']:02d}" for o in suite_map}


def held_out_task_ids(cf_root: str = CF_ROOT) -> set[int]:
    """Converted-data task ids of the 4 held-out tasks (S1, S2, O1, O2)."""
    return {v["cf_task_id"] for v in json.load(open(f"{cf_root}/data/splits.json"))["held_out"].values()}


class EpochSampler:
    """Shuffled frame indices for torch's DataLoader, tagged with the epoch: yields epoch * n + i, so that
    CFDataset.__getitem__ can seed its random choices with (seed, epoch, i). The order is a permutation drawn from
    (seed, epoch), so it is reproducible and changes with the seed."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch = n, seed, 0

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        e = self.epoch
        self.epoch += 1
        perm = np.random.default_rng([self.seed, e]).permutation(self.n)
        return iter((e * self.n + perm).tolist())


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
    use_demo: attach a demo of the same task, uniform at random, from demo_source (see the module docstring).
    prompt_dropout: probability of replacing the instruction by "" (the same input as the evaluation's --no_prompt).
    seed: seeds the per-sample random choices (np.random.default_rng([seed, epoch, frame index]))."""

    def __init__(self, data_dir: str, task_ids: list[int], horizon: int, transform: CFTransform, *, use_demo: bool,
                 episodes: set[tuple[int, int]] | None = None, demo_frames: int = 8, demo_steps: int = 128,
                 empty_prompt: bool = False, demo_source: str = "robot", prompt_dropout: float = 0.0, seed: int = 0,
                 ego_frames_dir: str = EGO_FRAMES_DIR):
        from libero_icl.episodes import list_episodes

        assert demo_source in DEMO_SOURCES, demo_source
        self.horizon, self.transform, self.use_demo = horizon, transform, use_demo
        self.demo_frames, self.demo_steps, self.empty_prompt = demo_frames, demo_steps, empty_prompt
        self.demo_source, self.prompt_dropout, self.seed = demo_source, prompt_dropout, seed
        all_eps = {(e.task_id, e.ep): e for e in list_episodes(data_dir, task_ids)}
        self.by_task: dict[int, list[int]] = {}
        for t, e in all_eps:
            self.by_task.setdefault(t, []).append(e)
        self.episodes = {k: v for k, v in all_eps.items() if episodes is None or k in episodes}
        self.all_episodes = all_eps
        self.state = {k: e.load("state", mmap=False) for k, e in self.episodes.items()}
        self.actions = {k: e.load("actions", mmap=False) for k, e in self.episodes.items()}
        self.index = np.array([(t, e, s) for (t, e), ep in self.episodes.items() for s in range(ep.length)], dtype=np.int32)
        if use_demo and demo_source != "robot":
            # video_icl rule: held-out tasks never provide training samples or demos
            held = held_out_task_ids()
            assert not set(self.by_task) & held, f"held-out tasks {set(self.by_task) & held} in the training data"
        self.ego_videos: dict[int, list[pathlib.Path]] = {}
        if use_demo and demo_source == "human":
            dirs = ego_task_dirs(data_dir)
            for t in self.by_task:
                self.ego_videos[t] = sorted(pathlib.Path(ego_frames_dir, dirs[t]).glob("demo_*.npz"))
                assert self.ego_videos[t], f"no LIBERO-Ego frames for task {t} in {ego_frames_dir}/{dirs[t]}"

    def __len__(self) -> int:
        return len(self.index)

    def rng(self, i: int) -> tuple[np.random.Generator, int]:
        """Generator of sample i (an index from EpochSampler: epoch * len + frame index) and the frame index."""
        epoch, j = divmod(int(i), len(self.index))
        return np.random.default_rng([self.seed, epoch, j]), j

    def demo_choice(self, t: int, e: int, rng: np.random.Generator):
        """The demo of a sample of episode (t, e): a LIBERO-Ego .npz path (human) or a robot Episode."""
        if self.demo_source == "human":
            videos = self.ego_videos[t]
            return videos[int(rng.integers(len(videos)))]
        others = [x for x in self.by_task[t] if x != e]
        return self.all_episodes[(t, int(rng.choice(others)))]

    def __getitem__(self, i) -> dict:
        from libero_icl.episodes import action_chunk

        rng, j = self.rng(i)
        t, e, s = (int(x) for x in self.index[j])
        ep = self.episodes[(t, e)]
        drop = rng.random() < self.prompt_dropout
        out = self.transform.current(ep.load("top_image")[s], ep.load("wrist_image")[s], self.state[(t, e)][s],
                                     "" if (self.empty_prompt or drop) else ep.prompt)
        out["actions"] = self.transform.actions(action_chunk(self.actions[(t, e)], s, self.horizon)[:, :7])
        if self.use_demo:
            d = self.demo_choice(t, e, rng)
            if self.demo_source == "human":
                out.update(human_demo_arrays(d, self.demo_frames))
            elif self.demo_source == "robot_video":
                out.update(robot_video_demo_arrays(d, self.demo_frames))
            else:
                out.update(demo_arrays(d, self.transform.norm_stats, frames=self.demo_frames, steps=self.demo_steps))
        return out
