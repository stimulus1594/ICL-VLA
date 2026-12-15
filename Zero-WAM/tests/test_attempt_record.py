import json

import imageio.v2 as imageio
import numpy as np
import pytest

from evaluation.robotwin.attempt_record import (
    CAMERA_KEYS,
    AttemptRecorder,
    attempt_dir,
    collect_attempts,
    endpose_vector,
    load_attempt_meta,
    path_distance,
    summarize_task,
)


def _obs(value=0):
    return {key: np.full((240, 320, 3), value, dtype=np.uint8) for key in CAMERA_KEYS}


def _states(n, offset=0.0, slope=0.01):
    states = np.zeros((n, 16), dtype=np.float32)
    t = np.arange(n, dtype=np.float32)
    states[:, 0] = offset + slope * t
    states[:, 8] = -offset - slope * t
    states[:, 6] = states[:, 14] = 1.0
    return states


def _save_attempt(root, task, seed, attempt, success, states, frame_value=0):
    rec = AttemptRecorder(root, task, seed, attempt, meta={"instruction": "do it"})
    for state in states:
        rec.add_frame(_obs(frame_value), state)
    for _ in range(4 * len(states)):
        rec.add_action(np.zeros(16), np.zeros((16, 1)))
    return rec.save(success=success, env_steps=4 * len(states), step_limit=500)


def test_endpose_vector_follows_released_state_layout():
    obs = {"endpose": {
        "left_endpose": [1, 2, 3, 4, 5, 6, 7], "left_gripper": 0.5,
        "right_endpose": [8, 9, 10, 11, 12, 13, 14], "right_gripper": 1.0,
    }}
    vec = endpose_vector(obs)
    assert vec.shape == (16,)
    np.testing.assert_array_equal(vec[:8], [1, 2, 3, 4, 5, 6, 7, 0.5])
    np.testing.assert_array_equal(vec[8:], [8, 9, 10, 11, 12, 13, 14, 1.0])


def test_recorder_writes_complete_attempt(tmp_path):
    meta = _save_attempt(tmp_path, "adjust_bottle", 50000, 1, True, _states(6), frame_value=7)
    out = attempt_dir(tmp_path, "adjust_bottle", 50000, 1)
    assert not out.with_name(out.name + ".partial").exists()
    assert meta["success"] is True and meta["num_key_frames"] == 6
    assert load_attempt_meta(tmp_path, "adjust_bottle", 50000, 1)["instruction"] == "do it"
    traj = np.load(out / "trajectory.npz")
    assert traj["states"].shape == (6, 16) and traj["actions"].shape == (24, 16)
    for key in CAMERA_KEYS:
        frames = imageio.mimread(out / f"{key.rsplit('.', 1)[-1]}.mp4")
        assert len(frames) == 6 and frames[0].shape == (240, 320, 3)
    assert imageio.imread(out / "first_frame.png").shape == (240, 320, 3)


def test_recorder_rejects_empty_attempt(tmp_path):
    with pytest.raises(ValueError):
        AttemptRecorder(tmp_path, "t", 1, 0).save(False, 0, 500)


def test_path_distance_is_zero_for_identical_and_grows_with_offset():
    a = _states(20)
    assert path_distance(a, a) == pytest.approx(0.0, abs=1e-7)
    assert path_distance(a, _states(20, offset=0.1)) == pytest.approx(0.1, rel=1e-4)
    # Same path recorded at a different rate: compared on normalized time.
    assert path_distance(a, _states(39, slope=0.005)) == pytest.approx(0.0, abs=1e-6)


def test_summary_reports_retry_baseline_and_failure_consistency(tmp_path):
    # seed 1: fails twice along the same path, then succeeds.
    # seed 2: always fails along a different path.
    for k, success in enumerate([False, False, True]):
        _save_attempt(tmp_path, "task", 1, k, success, _states(10, offset=0.0), frame_value=10)
    for k in range(3):
        _save_attempt(tmp_path, "task", 2, k, False, _states(10, offset=0.5), frame_value=90)
    summary = summarize_task(collect_attempts(tmp_path)["task"])
    assert summary["scenes"] == 2 and summary["attempts_per_scene"] == 3
    assert summary["success_at_1"] == 0.0
    assert summary["resample_at_k"] == [0.0, 0.0, 0.5]
    assert summary["scene_outcomes"] == {"always_fail": 1, "mixed": 1, "always_success": 0}
    assert summary["failed_attempts"] == 5
    assert summary["failure_path_dist_same_scene_m"] == pytest.approx(0.0, abs=1e-6)
    assert summary["failure_consistency_ratio"] == pytest.approx(0.0, abs=1e-6)
    assert summary["first_frame_mad_same_seed"] == pytest.approx(0.0, abs=0.5)
    assert summary["first_frame_mad_other_seed"] > 50


REPO = __import__("pathlib").Path(__file__).resolve().parents[1]
MANIFEST = REPO / "data/HumanGen/icl_configs/ICL_config_robotwin.json"
FIXED_MAP = REPO / "evaluation/robotwin/robotwin_icl_human_videos.py"


@pytest.mark.skipif(not MANIFEST.is_file(), reason="HumanGen RoboTwin manifest not downloaded")
def test_icl_video_map_covers_all_tasks_and_keeps_fixed_eval_prompts():
    from evaluation.robotwin.attempt_record import build_icl_video_map, load_fixed_video_map

    human_root = REPO / "data/HumanGen/human_data"
    latent_root = REPO / "data/HumanGen/human_latents/robotwin"
    mapping = build_icl_video_map(MANIFEST, human_root, FIXED_MAP)
    fixed = load_fixed_video_map(FIXED_MAP)
    assert len(mapping) == 50 and len(fixed) == 7
    for task, videos in fixed.items():
        assert mapping[task] == videos
    for task, videos in mapping.items():
        assert videos, task
        # every prompt has a precomputed latent at the path the eval client resolves
        rel = __import__("pathlib").Path(videos[0]).relative_to(human_root / "robotwin")
        assert (latent_root / rel).with_suffix(".pth").is_file(), (task, videos[0])
