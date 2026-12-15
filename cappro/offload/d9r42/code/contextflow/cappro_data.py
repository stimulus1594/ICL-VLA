"""Training data for CapPro and its LoRA baseline on libero4 (cappro GOAL.md 6, "样本").

Robot frames are drawn exactly as for B0 (contextflow.data.CFDataset): every frame of every episode of the 36 training
tasks is a sample, in the same index order, shuffled per epoch by contextflow.data.EpochSampler(len, seed); the
current observation is B0's (top + wrist 224x224 uint8, quantile-normalised 8-dim state discretised into the pi0.5
prompt, 50-step action chunk of the 7 normalised dims zero-padded to 32), in openpi's Observation format
(contextflow.cappro_model.robot_observation). CapPro and the baseline therefore see identical robot samples in
identical order.

CapPro adds, per sample:
  human video  one of the task's 50 LIBERO-Ego videos from the support bank, uniformly at random from
               np.random.default_rng([seed, epoch, frame index]) (the generator of CFDataset; its first draw, the
               instruction-dropout coin, is drawn and ignored, so with the same seed the video equals video_icl's
               choice for the same sample): support_images (8, 224, 224, 3) uint8, support_image_mask all True,
               support_frame_progress j_i / (n - 1), chunk_progress t / (T - 1) (never read by the model)
  caption      the phase of frame t (progress t / (T - 1) against the episode's boundaries, data/phases) captioned
               from data/captions, tokenised with the released tokenize_caption_teacher_forcing (max 96 tokens):
               caption_input_tokens / _mask, caption_target_tokens, caption_loss_mask, caption_hand_side_mask
Held-out tasks (S1, S2, O1, O2) are asserted absent from the robot data and from the video pool.
"""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np

from contextflow import data as _cfdata

CP_ROOT = os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro")
CF_ROOT = os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
CAPTION_FIELDS = ("caption_input_tokens", "caption_input_mask", "caption_target_tokens", "caption_loss_mask",
                  "caption_hand_side_mask")
SUPPORT_FIELDS = ("support_images", "support_image_mask", "support_frame_progress", "chunk_progress")


def held_out_task_ids() -> set[int]:
    return _cfdata.held_out_task_ids(CF_ROOT)


def held_out_ego_tasks() -> set[str]:
    """Support-bank task names (<suite>_task<NN>) of the held-out tasks."""
    sp = json.load(open(f"{CF_ROOT}/data/splits.json"))["held_out"]
    return {f"{v['suite']}_task{v['suite_task_id']:02d}" for v in sp.values()}


def ego_task_of(data_dir: str) -> dict[int, str]:
    """cf_task_id -> support-bank task name; LIBERO-Ego (suite, task_id) = libero4 (suite, suite_task_id)."""
    suite_map = json.load(open(pathlib.Path(data_dir) / "suite_map.json"))
    return {o["cf_task_id"]: f"{o['suite']}_task{o['suite_task_id']:02d}" for o in suite_map}


class CaptionTable:
    """Phase captions per (task, episode, frame): data/captions/<ego task>.json and data/phases/phases.json."""

    def __init__(self, caption_dir: str | None = None, phases_path: str | None = None, max_len: int = 96,
                 data_dir: str = f"{CF_ROOT}/data/libero4"):
        from contextflow import cappro_phases
        from openpi.models import tokenizer as _tokenizer

        caption_dir = pathlib.Path(caption_dir or f"{CP_ROOT}/data/captions")
        phases = json.loads(pathlib.Path(phases_path or f"{CP_ROOT}/data/phases/phases.json").read_text())
        self.phase_of = cappro_phases.phase_of
        self.episodes = phases["episodes"]
        tok = _tokenizer.PaligemmaTokenizer(max_len)
        self.text: dict[int, dict[str, str]] = {}
        self.fields: dict[tuple[int, str], dict[str, np.ndarray]] = {}
        for tid, ego in ego_task_of(data_dir).items():
            p = caption_dir / f"{ego}.json"
            if not p.exists():
                continue  # held-out tasks have no captions
            cap = json.loads(p.read_text())
            self.text[tid] = {ph["subtask"]: ph["caption"] for ph in cap["phases"]}
            for name, text in self.text[tid].items():
                self.fields[(tid, name)] = dict(zip(CAPTION_FIELDS, tok.tokenize_caption_teacher_forcing(text)))

    def phase(self, task_id: int, ep: int, frame: int) -> tuple[int, str]:
        e = self.episodes[f"{task_id}/{ep}"]
        k = int(self.phase_of(frame / (e["T_l4"] - 1), [p["b"] for p in e["phases"]]))
        return k, e["phases"][k]["subtask"]

    def caption_text(self, task_id: int, ep: int, frame: int) -> str:
        return self.text[task_id][self.phase(task_id, ep, frame)[1]]

    def sample_fields(self, task_id: int, ep: int, frame: int) -> dict[str, np.ndarray]:
        return dict(self.fields[(task_id, self.phase(task_id, ep, frame)[1])])


class CapproDataset:
    """Every frame of the training episodes is a sample (B0's index); see the module docstring."""

    def __init__(self, data_dir: str, task_ids: list[int], horizon: int, norm_stats: dict, *, use_video: bool,
                 use_captions: bool, seed: int, max_token_len: int = 128, action_dim: int = 32, num_frames: int = 8,
                 bank_root: str = f"{CP_ROOT}/data/support_bank", caption_dir: str | None = None,
                 phases_path: str | None = None, caption_max_len: int = 96):
        from libero_icl.episodes import list_episodes
        from openpi.models import tokenizer as _tokenizer

        held = held_out_task_ids()
        assert not set(task_ids) & held, f"held-out tasks {set(task_ids) & held} in the training data"
        assert not use_captions or use_video, "captions need the video"
        self.horizon, self.norm_stats, self.seed = horizon, norm_stats, seed
        self.use_video, self.use_captions, self.action_dim, self.num_frames = use_video, use_captions, action_dim, num_frames
        self.tok = _tokenizer.PaligemmaTokenizer(max_token_len)
        self.episodes = {(e.task_id, e.ep): e for e in list_episodes(data_dir, task_ids)}
        assert not {t for t, _ in self.episodes} & held
        self.state = {k: e.load("state", mmap=False) for k, e in self.episodes.items()}
        self.actions = {k: e.load("actions", mmap=False) for k, e in self.episodes.items()}
        self.index = np.array([(t, e, s) for (t, e), ep in self.episodes.items() for s in range(ep.length)], dtype=np.int32)
        self.videos: dict[int, list[pathlib.Path]] = {}
        if use_video:
            ego = ego_task_of(data_dir)
            held_ego = held_out_ego_tasks()
            for t in sorted({t for t, _ in self.episodes}):
                assert ego[t] not in held_ego, (t, ego[t])
                self.videos[t] = sorted(pathlib.Path(bank_root, "human", ego[t], "libero").glob("demo_*/ego"))
                assert len(self.videos[t]) == 50, (t, ego[t], len(self.videos[t]))
            pool = {p.parts[-4] for v in self.videos.values() for p in v}
            assert not pool & held_ego, f"held-out videos {pool & held_ego} in the training pool"
        self.captions = CaptionTable(caption_dir, phases_path, caption_max_len, data_dir) if use_captions else None

    def __len__(self) -> int:
        return len(self.index)

    def rng(self, i: int) -> tuple[np.random.Generator, int]:
        epoch, j = divmod(int(i), len(self.index))
        return np.random.default_rng([self.seed, epoch, j]), j

    def sample_key(self, i: int) -> tuple[int, int, int, pathlib.Path | None]:
        """(task, episode, frame, support video dir or None) of sample i, with the draws of __getitem__."""
        rng, j = self.rng(i)
        t, e, s = (int(x) for x in self.index[j])
        rng.random()  # CFDataset's instruction-dropout coin (CapPro always gets the instruction)
        video = self.videos[t][int(rng.integers(len(self.videos[t])))] if self.use_video else None
        return t, e, s, video

    def __getitem__(self, i) -> dict:
        from contextflow.cappro_model import robot_observation
        from libero_icl.episodes import action_chunk

        t, e, s, video = self.sample_key(i)
        ep = self.episodes[(t, e)]
        state_n = _cfdata.quantile_normalize(np.asarray(self.state[(t, e)][s], np.float32), self.norm_stats["state"])
        tokens, mask = self.tok.tokenize(ep.prompt, state_n)
        out = robot_observation(ep.load("top_image")[s], ep.load("wrist_image")[s], state_n, tokens, mask, self.action_dim)
        a = _cfdata.quantile_normalize(action_chunk(self.actions[(t, e)], s, self.horizon)[:, :7], self.norm_stats["actions"])
        out["actions"] = np.pad(a, ((0, 0), (0, self.action_dim - a.shape[-1]))).astype(np.float32)
        if self.use_video:
            frames = np.load(video / "frames.npy")
            meta = json.loads((video / "meta.json").read_text())
            assert frames.shape == (self.num_frames, 224, 224, 3) and frames.dtype == np.uint8, (video, frames.shape)
            out["support_images"] = frames
            out["support_image_mask"] = np.ones((self.num_frames,), bool)
            out["support_frame_progress"] = np.asarray(meta["progress"], np.float32)
            out["chunk_progress"] = np.asarray([s / (ep.length - 1)], np.float32)
        if self.use_captions:
            out.update(self.captions.sample_fields(t, e, s))
        return out
