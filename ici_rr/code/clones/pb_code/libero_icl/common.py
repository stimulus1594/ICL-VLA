"""Shared LIBERO helpers: environment creation and the observation conventions used by openpi.

openpi's LIBERO client (examples/libero/main.py) feeds the policy
  image       = agentview_image[::-1, ::-1]           (rotated 180 degrees), resized with pad to 224
  wrist_image = robot0_eye_in_hand_image[::-1, ::-1]  (rotated 180 degrees), resized with pad to 224
  state       = [eef_pos (3), quat2axisangle(eef_quat) (3), gripper_qpos (2)]
The regenerated demos use exactly the same conversion so that training data, retrieval buffers and
evaluation observations match.
"""

from __future__ import annotations

import math
import pathlib

import numpy as np

LIBERO_ENV_RESOLUTION = 256  # resolution used to render (same as openpi / OpenVLA)
MODEL_RESOLUTION = 224
DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
NUM_STEPS_WAIT = 10  # dummy steps after reset so objects settle (openpi and OpenVLA)

# Max episode lengths used by openpi's LIBERO client.
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Copied from robosuite (same as openpi's examples/libero/main.py)."""
    quat = np.array(quat, dtype=np.float64)
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def obs_to_state(obs: dict) -> np.ndarray:
    return np.concatenate(
        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    ).astype(np.float32)


def obs_to_images(obs: dict, size: int = MODEL_RESOLUTION) -> tuple[np.ndarray, np.ndarray]:
    from openpi_client import image_tools

    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, size, size))
    wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, size, size))
    return img, wrist


def get_suite(suite_name: str):
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()[suite_name]()


def make_env(task, resolution: int = LIBERO_ENV_RESOLUTION, seed: int = 0):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)  # the seed changes object placement even with a fixed init state
    return env
