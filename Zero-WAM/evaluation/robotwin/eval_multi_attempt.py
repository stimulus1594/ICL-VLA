"""Repeated attempts on the same RoboTwin scene (data for the DPT-style study).

For every solvable scene (the expert planner succeeds on the seed) the Zero-WAM
policy is run ``--attempts`` times on exactly the same seed.  The policy server is
reset before each attempt and no history is passed between attempts, so attempts
differ only by sampling noise; this is the "retry without history" baseline and
the source of failed attempts for training.

Per scene this optionally records the expert demonstration during the
solvability check (``--record_expert``), so expert targets and failed attempts
share the seed.  Everything is written by ``attempt_record.AttemptRecorder``::

    <save_root>/<task>/seed_<seed>/attempt_<k>/...     policy attempts
    <save_root>/<task>/seed_<seed>/expert/data/episode<idx>.hdf5   expert (RoboTwin format)
    <save_root>/<task>/scenes.jsonl                    one line per finished scene
    <save_root>/<task>/summary.json                    attempt_record.summarize_task

Runs in the robotwin environment from the RoboTwin root, like
``eval_policy_client_openpi.py`` (see scripts/run_multi_attempt.sh).  Finished
attempts are skipped, so an interrupted run can be restarted with the same
arguments.
"""

import argparse
import json
import shutil
import traceback
from pathlib import Path

import numpy as np
import yaml

import evaluation.robotwin.eval_policy_client_openpi as base
from evaluation.robotwin.attempt_record import (
    AttemptRecorder,
    _format_table,
    build_icl_video_map,
    collect_attempts,
    endpose_vector,
    load_attempt_meta,
    summarize_task,
)

ZERO_WAM_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ZERO_WAM_ROOT / "data/HumanGen/icl_configs/ICL_config_robotwin.json"
DEFAULT_HUMAN_DATA = ZERO_WAM_ROOT / "data/HumanGen/human_data"
DEFAULT_LATENT_ROOT = ZERO_WAM_ROOT / "data/HumanGen/human_latents/robotwin"
DEFAULT_FIXED_MAP = ZERO_WAM_ROOT / "evaluation/robotwin/robotwin_icl_human_videos.py"


def build_task(usr):
    """Task env and RoboTwin args, as in eval_policy_client_openpi.main."""
    task_name, task_config = usr["task_name"], usr["task_config"]
    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as handle:
        args = yaml.load(handle.read(), Loader=yaml.FullLoader)
    args.update(task_name=task_name, task_config=task_config,
                ckpt_setting=usr.get("ckpt_setting", 0), policy_name=usr["policy_name"])
    with open(Path(base.CONFIGS_PATH) / "_embodiment_config.yml", "r", encoding="utf-8") as handle:
        embodiment_types = yaml.load(handle.read(), Loader=yaml.FullLoader)

    def robot_file(name):
        path = embodiment_types[name]["file_path"]
        if path is None:
            raise ValueError(f"no embodiment files for {name}")
        return path

    with open(Path(base.CONFIGS_PATH) / "_camera_config.yml", "r", encoding="utf-8") as handle:
        camera_config = yaml.load(handle.read(), Loader=yaml.FullLoader)
    head = args["camera"]["head_camera_type"]
    args["head_camera_h"], args["head_camera_w"] = camera_config[head]["h"], camera_config[head]["w"]

    embodiment = args.get("embodiment")
    if len(embodiment) == 1:
        args["left_robot_file"] = args["right_robot_file"] = robot_file(embodiment[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment) == 3:
        args["left_robot_file"] = robot_file(embodiment[0])
        args["right_robot_file"] = robot_file(embodiment[1])
        args["embodiment_dis"] = embodiment[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError("embodiment items should be 1 or 3")
    args["left_embodiment_config"] = base.get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = base.get_embodiment_config(args["right_robot_file"])

    # Attempts keep their own key frames, so RoboTwin's per-episode ffmpeg log is off.
    args["eval_video_log"] = False
    args["eval_mode"] = True
    args["render_freq"] = 0
    return args, base.class_decorator(task_name)


def expert_check(task_env, args, seed, scene_idx, record_dir=None):
    """Run the expert planner on the seed; optionally record it in RoboTwin's HDF5 format.

    Returns ``(solvable, episode_info, recorded)``.  A failed recording does not make
    the scene unsolvable: the attempts still run, just without an expert HDF5.
    """
    check_args = dict(args)
    if record_dir is not None:
        check_args.update(save_data=True, save_path=str(record_dir))
        # RoboTwin sets folder_path on the first saved frame; drop the previous seed's.
        task_env.folder_path = None
    episode_info, ok = None, False
    try:
        task_env.setup_demo(now_ep_num=scene_idx, seed=seed, is_test=True, **check_args)
        episode_info = task_env.play_once()
        ok = bool(task_env.plan_success and task_env.check_success())
    except base.UnStableError:
        ok = False
    except Exception as error:  # noqa: BLE001 - keep scanning seeds, like the original client
        print(f"expert check error on seed {seed}: {error}")
        traceback.print_exc()
        ok = False
    finally:
        task_env.close_env()

    recorded = False
    if record_dir is not None:
        try:
            if ok and task_env.folder_path:
                task_env.merge_pkl_to_hdf5_video()
                recorded = True
        except Exception as error:  # noqa: BLE001 - the scene is still usable for attempts
            print(f"expert recording failed on seed {seed}: {error}")
            traceback.print_exc()
        finally:
            if task_env.folder_path:
                task_env.remove_data_cache()
            if not recorded:
                shutil.rmtree(record_dir, ignore_errors=True)
    return ok, episode_info, recorded


def run_attempt(task_env, args, model, usr, seed, scene_idx, attempt, instruction,
                icl_video_path, icl_latent_path, extra_meta):
    task_env.setup_demo(now_ep_num=scene_idx, seed=seed, is_test=True, **args)
    task_env.set_instruction(instruction=instruction)
    prompt = task_env.get_instruction()
    model.infer(dict(
        reset=True,
        prompt=prompt,
        save_visualization=False,
        use_icl=True,
        icl_video_path=icl_video_path,
        icl_latent_path=icl_latent_path,
        video_guidance_scale=usr["video_guidance_scale"],
        icl_guidance_scale=usr["icl_guidance_scale"],
    ))

    recorder = AttemptRecorder(usr["save_root"], usr["task_name"], seed, attempt, meta=extra_meta)
    initial_obs = task_env.get_obs()
    init_eef = endpose_vector(initial_obs).astype(np.float64)
    recorder.add_frame(base.format_obs(initial_obs, prompt), init_eef,
                       initial_obs["joint_action"].get("vector"))

    first, first_obs, success = True, None, False
    while task_env.take_action_cnt < task_env.step_lim:
        if first:
            first_obs = base.format_obs(task_env.get_obs(), prompt)
        ret = model.infer(dict(
            obs=first_obs, prompt=prompt, save_visualization=False,
            video_guidance_scale=usr["video_guidance_scale"],
            action_guidance_scale=usr["action_guidance_scale"],
        ))
        action = ret["action"]
        assert action.shape[2] % 4 == 0
        action_per_frame = action.shape[2] // 4
        key_frames = []
        for i in range(1 if first else 0, action.shape[1]):
            for j in range(action.shape[2]):
                raw = action[:, i, j].flatten()
                ee_action = action[:, i, j]
                if action.shape[0] == 14:
                    ee_action = np.concatenate([
                        ee_action[:3], base.euler2quat(ee_action[3], ee_action[4], ee_action[5]),
                        ee_action[6:10], base.euler2quat(ee_action[10], ee_action[11], ee_action[12]),
                        ee_action[13:14],
                    ])
                elif action.shape[0] == 16:
                    ee_action = base.add_init_pose(ee_action, init_eef)
                    ee_action = np.concatenate([
                        ee_action[:3], ee_action[3:7] / np.linalg.norm(ee_action[3:7]),
                        ee_action[7:11], ee_action[11:15] / np.linalg.norm(ee_action[11:15]),
                        ee_action[15:16],
                    ])
                else:
                    raise NotImplementedError(f"action dim {action.shape[0]}")
                task_env.take_action(ee_action, action_type="ee")
                recorder.add_action(ee_action, raw)
                if (j + 1) % action_per_frame == 0:
                    raw_obs = task_env.get_obs()
                    obs = base.format_obs(raw_obs, prompt)
                    key_frames.append(obs)
                    recorder.add_frame(obs, endpose_vector(raw_obs),
                                       raw_obs["joint_action"].get("vector"))
        first = False
        model.infer(dict(obs=key_frames, compute_kv_cache=True, imagine=False,
                         save_visualization=False, state=action))
        if task_env.eval_success:
            success = True
            break

    steps, step_lim = task_env.take_action_cnt, task_env.step_lim
    task_env.close_env(clear_cache=((scene_idx + 1) % args["clear_cache_freq"] == 0))
    return recorder.save(success=success, env_steps=steps, step_limit=step_lim)


def choose_instruction(task_name, episode_info, seed, instruction_type="seen"):
    results = base.generate_episode_descriptions(task_name, [episode_info["info"]], 1)
    return str(np.random.default_rng(seed).choice(results[0][instruction_type]))


def run(usr):
    save_root = Path(usr["save_root"])
    task = usr["task_name"]
    task_root = save_root / task
    task_root.mkdir(parents=True, exist_ok=True)
    args, task_env = build_task(usr)
    icl_map = build_icl_video_map(usr["icl_manifest"], usr["human_data_root"], usr["icl_fixed_map"])
    if not icl_map.get(task):
        raise SystemExit(f"no human video prompt for task {task}")
    model = base.WebsocketClientPolicy(port=usr["port"])

    attempts, scenes_done, scene_idx = usr["attempts"], 0, 0
    seed, last_seed = usr["start_seed"], usr["start_seed"] + usr["max_seed_tries"]
    while scenes_done < usr["num_scenes"] and seed < last_seed:
        existing = [load_attempt_meta(save_root, task, seed, k) for k in range(attempts)]
        done = all(m is not None for m in existing) or (
            usr["stop_on_success"] and any(m and m["success"] for m in existing)
        )
        if done:
            scenes_done, scene_idx, seed = scenes_done + 1, scene_idx + 1, seed + 1
            continue

        record_dir = task_root / f"seed_{seed}" / "expert" if usr["record_expert"] else None
        if record_dir is not None and record_dir.exists():
            shutil.rmtree(record_dir)
        ok, episode_info, recorded = expert_check(task_env, args, seed, scene_idx, record_dir)
        if not ok:
            seed += 1
            continue

        instruction = choose_instruction(task, episode_info, seed)
        icl_video = base.select_icl_video(icl_map, task, usr["icl_seed"], seed)
        icl_latent = base.resolve_icl_latent_path(icl_video, usr["icl_latent_root"])
        expert_hdf5 = str(record_dir / "data" / f"episode{scene_idx}.hdf5") if recorded else None
        meta = dict(
            scene_idx=scene_idx, instruction=instruction, icl_video_path=icl_video,
            icl_latent_path=icl_latent, expert_hdf5=expert_hdf5,
            policy_label=usr["policy_label"], task_config=usr["task_config"],
            icl_guidance_scale=usr["icl_guidance_scale"],
            video_guidance_scale=usr["video_guidance_scale"],
        )
        results = []
        for k in range(attempts):
            if existing[k] is None:
                existing[k] = run_attempt(task_env, args, model, usr, seed, scene_idx, k,
                                          instruction, icl_video, icl_latent, meta)
            results.append(bool(existing[k]["success"]))
            print(f"[{task}] seed {seed} attempt {k}: "
                  f"{'success' if results[-1] else 'fail'} ({existing[k]['env_steps']} steps)",
                  flush=True)
            if results[-1] and usr["stop_on_success"]:
                break
        with (task_root / "scenes.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(meta, seed=seed, results=results)) + "\n")
        scenes_done, scene_idx, seed = scenes_done + 1, scene_idx + 1, seed + 1

    scenes = collect_attempts(save_root).get(task, {})
    if scenes:
        summary = summarize_task(scenes)
        with (task_root / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(_format_table({task: summary}))
    if scenes_done < usr["num_scenes"]:
        print(f"[{task}] only {scenes_done} solvable scenes in seeds "
              f"{usr['start_seed']}..{last_seed - 1}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="RoboTwin deploy_policy.yml")
    parser.add_argument("--task_name", required=True)
    parser.add_argument("--task_config", default="demo_clean")
    parser.add_argument("--policy_name", default="ACT")
    parser.add_argument("--port", type=int, default=29056)
    parser.add_argument("--save_root", required=True)
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--num_scenes", type=int, default=10)
    parser.add_argument("--start_seed", type=int, default=50000,
                        help="data seeds; evaluation uses 100000*(1+SEED) and above")
    parser.add_argument("--max_seed_tries", type=int, default=1000)
    parser.add_argument("--stop_on_success", action="store_true")
    parser.add_argument("--record_expert", type=int, default=1)
    parser.add_argument("--policy_label", default="", help="recorded in meta, e.g. checkpoint path")
    parser.add_argument("--video_guidance_scale", type=float, default=-1.0)
    parser.add_argument("--action_guidance_scale", type=float, default=1.0)
    parser.add_argument("--icl_guidance_scale", type=float, default=5.0)
    parser.add_argument("--icl_seed", type=int, default=0)
    parser.add_argument("--icl_manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--human_data_root", default=str(DEFAULT_HUMAN_DATA))
    parser.add_argument("--icl_latent_root", default=str(DEFAULT_LATENT_ROOT))
    parser.add_argument("--icl_fixed_map", default=str(DEFAULT_FIXED_MAP))
    usr = vars(parser.parse_args())
    with open(usr["config"], "r", encoding="utf-8") as handle:
        usr = {**yaml.safe_load(handle), **usr}
    usr["record_expert"] = bool(usr["record_expert"])
    return usr


if __name__ == "__main__":
    base.Sapien_TEST()
    run(parse_args())
