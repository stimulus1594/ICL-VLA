"""Record and summarise repeated attempts on the same RoboTwin scene.

``eval_multi_attempt.py`` runs the policy several times on one seed and stores
every attempt with :class:`AttemptRecorder`.  This module has no RoboTwin or
SAPIEN imports so it can be unit-tested in either conda environment.

Layout written for each attempt::

    <save_root>/<task>/seed_<seed>/attempt_<k>/
        meta.json            outcome, instruction, ICL prompt, policy label, ...
        trajectory.npz       states (key frames), actions and raw policy outputs (env steps)
        <camera>.mp4         key frames fed to the policy (12.5 fps, every 4 env steps)
        first_frame.png      first head-camera frame, used to check scene reproducibility

Summary::

    python -m evaluation.robotwin.attempt_record <save_root> [--json out.json]
"""

import argparse
import importlib.util
import json
import os
import shutil
import time
from itertools import combinations
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
KEY_FRAME_FPS = 12.5  # one key frame every 4 env steps; matches the latent frame_ids stride
TRAJ_POINTS = 50  # resampling length for comparing end-effector paths


def endpose_vector(observation):
    """16-d state used by the released data: left/right EE pose (7) + gripper (1)."""
    endpose = observation["endpose"]
    return np.asarray(
        list(endpose["left_endpose"]) + [endpose["left_gripper"]]
        + list(endpose["right_endpose"]) + [endpose["right_gripper"]],
        dtype=np.float32,
    )


def load_fixed_video_map(path):
    """ROBOTWIN_ICL_HUMAN_VIDEOS from a map module such as robotwin_icl_human_videos.py."""
    spec = importlib.util.spec_from_file_location("robotwin_icl_human_videos", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {task: list(videos) for task, videos in module.ROBOTWIN_ICL_HUMAN_VIDEOS.items()}


def build_icl_video_map(manifest_path, human_data_root, fixed_map_path=None):
    """task -> human video paths.

    Tasks in ``fixed_map_path`` (the seven unseen tasks) keep their fixed evaluation
    prompt; every other task gets all of its HumanGen RoboTwin human videos.
    """
    mapping = load_fixed_video_map(fixed_map_path) if fixed_map_path else {}
    fixed = set(mapping)
    with open(manifest_path, encoding="utf-8") as handle:
        samples = json.load(handle)["samples"]
    for sample in samples:
        task = sample["status_info"]["video_rel_path"].split("/")[0].split("-")[0]
        if task in fixed:
            continue
        parts = Path(sample["human_video_path"]).parts
        rel = parts[parts.index("human_data") + 1:]
        mapping.setdefault(task, []).append(str(Path(human_data_root).joinpath(*rel)))
    return mapping


def attempt_dir(save_root, task_name, seed, attempt):
    return Path(save_root) / task_name / f"seed_{int(seed)}" / f"attempt_{int(attempt)}"


def load_attempt_meta(save_root, task_name, seed, attempt):
    path = attempt_dir(save_root, task_name, seed, attempt) / "meta.json"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


class AttemptRecorder:
    """Accumulates one attempt in memory and writes it atomically on ``save``."""

    def __init__(self, save_root, task_name, seed, attempt, meta=None):
        self.task_name = task_name
        self.seed = int(seed)
        self.attempt = int(attempt)
        self.out_dir = attempt_dir(save_root, task_name, seed, attempt)
        self.meta = dict(meta or {})
        self.frames = {key: [] for key in CAMERA_KEYS}
        self.states = []
        self.qpos = []
        self.actions = []
        self.raw_actions = []
        self.start_time = time.time()

    def add_frame(self, formatted_obs, state, qpos=None):
        for key in CAMERA_KEYS:
            self.frames[key].append(np.ascontiguousarray(formatted_obs[key], dtype=np.uint8))
        self.states.append(np.asarray(state, dtype=np.float32))
        if qpos is not None:
            self.qpos.append(np.asarray(qpos, dtype=np.float32))

    def add_action(self, executed, raw):
        self.actions.append(np.asarray(executed, dtype=np.float32))
        self.raw_actions.append(np.asarray(raw, dtype=np.float32).reshape(-1))

    def save(self, success, env_steps, step_limit, extra=None):
        if not self.states:
            raise ValueError("an attempt needs at least one recorded frame")
        tmp_dir = self.out_dir.with_name(self.out_dir.name + ".partial")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)

        for key, frames in self.frames.items():
            writer = imageio.get_writer(
                tmp_dir / f"{key.rsplit('.', 1)[-1]}.mp4",
                fps=KEY_FRAME_FPS,
                codec="libx264",
                quality=9,
                macro_block_size=1,
                ffmpeg_log_level="error",
            )
            for frame in frames:
                writer.append_data(frame)
            writer.close()
        imageio.imwrite(tmp_dir / "first_frame.png", self.frames[CAMERA_KEYS[0]][0])

        arrays = {
            "states": np.stack(self.states),
            "actions": (np.stack(self.actions) if self.actions
                        else np.zeros((0, 16), np.float32)),
            "raw_actions": (np.stack(self.raw_actions) if self.raw_actions
                            else np.zeros((0, 0), np.float32)),
        }
        if self.qpos:
            arrays["qpos"] = np.stack(self.qpos)
        np.savez_compressed(tmp_dir / "trajectory.npz", **arrays)

        meta = dict(self.meta)
        meta.update(
            task_name=self.task_name,
            seed=self.seed,
            attempt=self.attempt,
            success=bool(success),
            env_steps=int(env_steps),
            step_limit=int(step_limit),
            num_key_frames=len(self.states),
            key_frame_fps=KEY_FRAME_FPS,
            frame_size=list(self.frames[CAMERA_KEYS[0]][0].shape[:2]),
            wall_time_sec=round(time.time() - self.start_time, 1),
        )
        meta.update(extra or {})
        with (tmp_dir / "meta.json").open("w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2, ensure_ascii=False)

        if self.out_dir.exists():
            shutil.rmtree(self.out_dir)
        os.replace(tmp_dir, self.out_dir)
        return meta


# --------------------------------------------------------------------------- summary


def _resample_path(states, points=TRAJ_POINTS):
    """Both arms' xyz along the attempt, resampled to a fixed number of points."""
    xyz = np.concatenate([states[:, 0:3], states[:, 8:11]], axis=1)
    if len(xyz) == 1:
        return np.repeat(xyz, points, axis=0)
    src = np.linspace(0.0, 1.0, len(xyz))
    dst = np.linspace(0.0, 1.0, points)
    return np.stack([np.interp(dst, src, xyz[:, d]) for d in range(xyz.shape[1])], axis=1)


def path_distance(states_a, states_b):
    """Mean per-time-step distance (metres) between two attempts' EE paths."""
    a, b = _resample_path(states_a), _resample_path(states_b)
    return float(np.mean(np.linalg.norm(a[:, 0:3] - b[:, 0:3], axis=1)
                         + np.linalg.norm(a[:, 3:6] - b[:, 3:6], axis=1)) / 2.0)


def _first_frame_diff(path_a, path_b):
    a = imageio.imread(path_a).astype(np.float32)
    b = imageio.imread(path_b).astype(np.float32)
    return float(np.abs(a - b).mean())


def collect_attempts(save_root):
    """{task: {seed: [meta, ...] sorted by attempt}} for every saved attempt."""
    result = {}
    for meta_path in sorted(Path(save_root).glob("*/seed_*/attempt_*/meta.json")):
        with meta_path.open(encoding="utf-8") as handle:
            meta = json.load(handle)
        meta["_dir"] = str(meta_path.parent)
        result.setdefault(meta["task_name"], {}).setdefault(int(meta["seed"]), []).append(meta)
    for scenes in result.values():
        for attempts in scenes.values():
            attempts.sort(key=lambda m: m["attempt"])
    return result


def summarize_task(scenes, max_pairs=200):
    """Statistics that decide whether interaction history carries information.

    * success@1 vs resample@k: what independent retries already buy (the baseline).
    * scene outcome mix: always-fail / mixed / always-succeed scenes.
    * failure consistency: EE-path distance between failed attempts of the same scene
      vs failed attempts of different scenes (ratio < 1 means scene-specific, repeatable
      failures, which history could help correct).
    * first-frame difference within a seed vs across seeds (scene reproducibility).
    """
    attempts_per_scene = [len(a) for a in scenes.values()]
    k_max = min(attempts_per_scene) if attempts_per_scene else 0
    resample = []
    for k in range(1, k_max + 1):
        hits = [any(m["success"] for m in attempts[:k]) for attempts in scenes.values()]
        resample.append(float(np.mean(hits)))
    mix = {"always_fail": 0, "mixed": 0, "always_success": 0}
    for attempts in scenes.values():
        wins = sum(m["success"] for m in attempts)
        key = "always_fail" if wins == 0 else ("always_success" if wins == len(attempts) else "mixed")
        mix[key] += 1

    failures = {}
    for seed, attempts in scenes.items():
        for meta in attempts:
            if not meta["success"]:
                states = np.load(Path(meta["_dir"]) / "trajectory.npz")["states"]
                failures.setdefault(seed, []).append(states)
    within, across = [], []
    for paths in failures.values():
        within += [path_distance(a, b) for a, b in combinations(paths, 2)]
    seeds = sorted(failures)
    rng = np.random.default_rng(0)
    pairs = [(s, t) for s, t in combinations(seeds, 2)]
    if len(pairs) > max_pairs:
        pairs = [pairs[i] for i in rng.choice(len(pairs), max_pairs, replace=False)]
    for s, t in pairs:
        across.append(path_distance(failures[s][0], failures[t][0]))

    same_scene, other_scene = [], []
    for attempts in scenes.values():
        frames = [Path(m["_dir"]) / "first_frame.png" for m in attempts]
        same_scene += [_first_frame_diff(a, b) for a, b in combinations(frames[:3], 2)]
    first_frames = [Path(a[0]["_dir"]) / "first_frame.png" for a in scenes.values()]
    other_scene += [_first_frame_diff(a, b) for a, b in combinations(first_frames[:6], 2)]

    def mean_or_none(values):
        return round(float(np.mean(values)), 4) if values else None

    within_mean, across_mean = mean_or_none(within), mean_or_none(across)
    return {
        "scenes": len(scenes),
        "attempts_per_scene": k_max,
        "success_at_1": round(resample[0], 4) if resample else None,
        "resample_at_k": [round(v, 4) for v in resample],
        "scene_outcomes": mix,
        "failed_attempts": int(sum(len(v) for v in failures.values())),
        "failure_path_dist_same_scene_m": within_mean,
        "failure_path_dist_other_scene_m": across_mean,
        "failure_consistency_ratio": (
            round(within_mean / across_mean, 3)
            if within_mean is not None and across_mean else None
        ),
        "first_frame_mad_same_seed": mean_or_none(same_scene),
        "first_frame_mad_other_seed": mean_or_none(other_scene),
        "mean_env_steps": mean_or_none([m["env_steps"] for a in scenes.values() for m in a]),
    }


def summarize(save_root):
    return {task: summarize_task(scenes) for task, scenes in collect_attempts(save_root).items()}


def _format_table(summary):
    header = (
        f"{'task':28s} {'scenes':>6s} {'succ@1':>7s}  {'resample@k':<24s} {'fail/mixed/succ':<16s}"
        f" {'fail-path dist same/other (ratio)':<36s} first-frame MAD same/other"
    )
    lines = [header]
    for task, s in sorted(summary.items()):
        mix = s["scene_outcomes"]
        resample = " ".join(f"{v:.2f}" for v in s["resample_at_k"])
        outcomes = f"{mix['always_fail']}/{mix['mixed']}/{mix['always_success']}"
        ratio = s["failure_consistency_ratio"]
        dist = (f"{s['failure_path_dist_same_scene_m']}/{s['failure_path_dist_other_scene_m']}"
                f" ({ratio if ratio is not None else '-'})")
        frames = f"{s['first_frame_mad_same_seed']}/{s['first_frame_mad_other_seed']}"
        lines.append(
            f"{task:28s} {s['scenes']:6d} {str(s['success_at_1']):>7s}  {resample:<24s} "
            f"{outcomes:<16s} {dist:<36s} {frames}"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("save_root")
    parser.add_argument("--json", default=None, help="also write the summary to this file")
    args = parser.parse_args()
    summary = summarize(args.save_root)
    print(_format_table(summary))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
