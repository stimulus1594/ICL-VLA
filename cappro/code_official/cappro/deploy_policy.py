"""RoboTwin adapter for the CapPro joint-action policy."""

import numpy as np

from .pi_model import PI0


ACTION_CHUNK_SIZE = 50


def encode_obs(observation):
    images = [
        observation["observation"]["head_camera"]["rgb"],
        observation["observation"]["right_camera"]["rgb"],
        observation["observation"]["left_camera"]["rgb"],
    ]
    state = observation["joint_action"]["vector"]
    return images, state


def get_chunk_progress(task_env):
    current_step = getattr(task_env, "take_action_cnt", None)
    if current_step is None:
        current_step = getattr(task_env, "step_count", 0)
    step_limit = getattr(task_env, "step_lim", None)
    if step_limit is None or step_limit <= 1:
        return 0.0
    return float(np.clip(float(current_step) / max(float(step_limit) - 1.0, 1.0), 0.0, 1.0))


def get_model(usr_args):
    global ACTION_CHUNK_SIZE
    control_mode = str(usr_args.get("control_mode", "")).lower()
    if "ee" in control_mode or usr_args.get("left_arm_dim", 6) == 7:
        raise ValueError("This checkpoint uses 14-D joint actions, not EE control")
    pi0_step = int(usr_args["pi0_step"])
    ACTION_CHUNK_SIZE = int(usr_args.get("action_chunk_size", 50))
    if not 1 <= ACTION_CHUNK_SIZE <= pi0_step:
        raise ValueError(f"action_chunk_size must be in [1, {pi0_step}]")
    return PI0(
        usr_args["train_config_name"],
        usr_args["model_name"],
        usr_args["checkpoint_id"],
        pi0_step,
        usr_args=usr_args,
    )


def eval(TASK_ENV, model, observation):
    if model.observation_window is None:
        model.set_language(TASK_ENV.get_instruction())

    images, state = encode_obs(observation)
    model.update_observation_window(
        images, state, chunk_progress=get_chunk_progress(TASK_ENV)
    )
    actions = model.get_action()[:ACTION_CHUNK_SIZE]
    for action in actions:
        TASK_ENV.take_action(action)
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        observation = TASK_ENV.get_obs()
        images, state = encode_obs(observation)
        model.update_observation_window(
            images, state, chunk_progress=get_chunk_progress(TASK_ENV)
        )


def reset_model(model):
    model.reset_obsrvationwindows()
