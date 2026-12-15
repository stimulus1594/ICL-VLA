"""M0 (GOAL.md section 8): real observations for the GPU load check and the rendering-consistency check.

  python m0_render.py request <out.npz>          # our client env: S1 (libero_spatial 3) init state 0, texture colour
                                                 # fix, 10 settle steps -> the request main_incontext.py would send
  python m0_render.py frames <mode> <out_dir>    # O2 (libero_object 5) init state 0, top view (agentview rotated 180
                                                 # degrees, 256x256) right after set_init_state (t0) and after the 10
                                                 # settle steps (t10); mode official_default (official LIBERO
                                                 # submodule, env_official_client.sh), ours_default / ours_colorspace
                                                 # (shared LIBERO, env_client.sh)
  python m0_render.py compare <out_dir>          # mean |frame - LeRobot episode 821 frame 0| / 255 for every mode

The environment is built as main_incontext.py's _get_libero_env does (OffScreenRenderEnv, 256x256 cameras, env.seed(7)),
then reset() and set_init_state(init_states[0]); the settle steps use the official dummy action.
"""

from __future__ import annotations

import json
import math
import pathlib
import socket
import sys
import time

import numpy as np

DUMMY = [0.0] * 6 + [-1.0]
LEROBOT_DATA = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official/.cache/lerobot/physical-intelligence/libero")


def quat2axisangle(quat):
    """main_incontext.py's _quat2axisangle (on a copy)."""
    quat = np.array(quat, dtype=np.float64)
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def make_env(suite_name: str, task_id: int):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    env.seed(7)
    return env, task, suite.get_task_init_states(task_id)


def request(out: str) -> None:
    from eicl.cf_colorspace_eval import patch_texture_colorspace
    from openpi_client import image_tools

    patch_texture_colorspace()
    env, task, init = make_env("libero_spatial", 3)
    env.reset()
    obs = env.set_init_state(init[0])
    for _ in range(10):
        obs, _, _, _ = env.step(DUMMY)
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, 224, 224))
    state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
    np.savez(out, image=img, wrist_image=wrist, state=state, prompt=np.asarray(task.language), task_index=35)
    env.close()
    print(f"RESULT request {task.language!r} state {state.tolist()} image std {img.std():.2f}", flush=True)


def frames(mode: str, out_dir: str) -> None:
    from PIL import Image

    if mode == "ours_colorspace":
        from eicl.cf_colorspace_eval import patch_texture_colorspace

        patch_texture_colorspace()
    import libero.libero as ll

    env, task, init = make_env("libero_object", 5)
    env.reset()
    obs = env.set_init_state(init[0])
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {"mode": mode, "libero": ll.__file__, "task": task.language,
           "tex_colorspace": np.unique(np.asarray(env.env.sim.model._model.tex_colorspace), return_counts=True)[1].tolist()}
    for t in range(11):
        if t in (0, 10):
            top = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            Image.fromarray(top).save(out / f"{mode}_t{t}.png")
            res[f"t{t}_mean_rgb"] = [round(float(v), 2) for v in top.reshape(-1, 3).mean(0)]
        if t < 10:
            obs, _, _, _ = env.step(DUMMY)
    env.close()
    (out / f"{mode}.json").write_text(json.dumps(res, indent=1))
    print("RESULT " + json.dumps(res), flush=True)


def dataset_frame(episode: int, frame: int) -> np.ndarray:
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    info = json.loads((LEROBOT_DATA / "meta" / "info.json").read_text())
    chunk = episode // info["chunks_size"]
    path = LEROBOT_DATA / info["data_path"].format(episode_chunk=chunk, episode_index=episode)
    tab = pq.read_table(path, columns=["image", "frame_index"])
    fi = tab.column("frame_index").to_pylist()
    row = fi.index(frame)
    img = tab.column("image")[row].as_py()
    return np.asarray(Image.open(io.BytesIO(img["bytes"])).convert("RGB"))


def compare(out_dir: str) -> None:
    from PIL import Image

    out = pathlib.Path(out_dir)
    ref = dataset_frame(821, 0)
    Image.fromarray(ref).save(out / "lerobot_ep821_f0.png")
    res = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()),
           "reference": "LeRobot physical-intelligence/libero episode 821 (O2 demo) frame 0, image column (256x256)",
           "scene": "libero_object task 5 (O2) init state 0, env.seed(7), agentview rotated 180 degrees, 256x256",
           "metric": "mean over pixels and channels of |render - reference| / 255",
           "reference_mean_rgb": [round(float(v), 2) for v in ref.reshape(-1, 3).mean(0)], "modes": {}}
    for mode in ("official_default", "ours_default", "ours_colorspace"):
        meta = json.loads((out / f"{mode}.json").read_text())
        r = {"libero": meta["libero"], "tex_colorspace_counts": meta["tex_colorspace"]}
        for t in (0, 10):
            img = np.asarray(Image.open(out / f"{mode}_t{t}.png").convert("RGB"))
            assert img.shape == ref.shape, (img.shape, ref.shape)
            r[f"t{t}_mean_abs_diff"] = round(float(np.abs(img.astype(np.float64) - ref).mean() / 255.0), 5)
            r[f"t{t}_mean_rgb"] = meta[f"t{t}_mean_rgb"]
        res["modes"][mode] = r
    a = np.asarray(Image.open(out / "official_default_t0.png"))
    b = np.asarray(Image.open(out / "ours_default_t0.png"))
    res["official_default_equals_ours_default_t0"] = bool(np.array_equal(a, b))
    (out / "render_consistency_m0.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "request":
        request(sys.argv[2])
    elif cmd == "frames":
        frames(sys.argv[2], sys.argv[3])
    elif cmd == "compare":
        compare(sys.argv[2])
    else:
        raise SystemExit(f"unknown command {cmd}")
