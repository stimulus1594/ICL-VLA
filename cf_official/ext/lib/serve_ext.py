"""Extension policy server (GOAL_EXT.md section 5): the main task's serve_official.DemoServer ($EXT/core at tag
official_m1, imported read-only) with two more request fields, added through its extension points (ext_fields,
build_demo; DemoServer.demo_key already puts every extension field into the demo cache key).

  python -m serve_ext --run run1 --port <port>          (server env: env_server.sh, PYTHONPATH $EXT/lib:$EXT/core/lib:...)

  demo_arrays  {"states": (T, 8), "actions": (T, 7)}: full-length state and action sequences that replace the dataset's
               rows of the demo episode (the task's own demo, T = its length) before the official
               load_incontext_demonstration takes its 128 steps; Normalize then normalises them as usual. The demo
               images are the episode's frames, untouched.
  demo_off     true: every demo mask is set to False right after CustomLeRobotLiberoIncontextInputs
               (dem_prompt_images_mask of every camera, dem_prompt_all_states_mask, dem_prompt_all_actions_mask), which
               become the incontext_*_masks the model's compressors and attention read.
Requests without these two fields go to the main task's build_demo unchanged. demo_arrays cannot be combined with
demo_parts (not needed by any condition). The response's demo_source gains "arrays_sha1" / "demo_off".
"""

from __future__ import annotations

import hashlib
import logging

import numpy as np

logger = logging.getLogger("serve_ext")
EXT_FIELDS = ("demo_arrays", "demo_off")


def arrays_sha1(states: np.ndarray, actions: np.ndarray) -> str:
    h = hashlib.sha1()
    for a in (states, actions):
        a = np.ascontiguousarray(a)
        h.update(f"{a.shape}:{a.dtype}:".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def mask_off(data: dict) -> dict:
    """post_inputs of demo_off: every demo mask False (shapes and dtypes kept)."""
    data = dict(data)
    data["dem_prompt_images_mask"] = {k: np.zeros_like(v) for k, v in data["dem_prompt_images_mask"].items()}
    data["dem_prompt_all_states_mask"] = np.zeros_like(data["dem_prompt_all_states_mask"])
    data["dem_prompt_all_actions_mask"] = np.zeros_like(data["dem_prompt_all_actions_mask"])
    return data


def load_with_arrays(srv, episode: int, states: np.ndarray, actions: np.ndarray) -> dict:
    """The official demo of `episode` with its state / action rows replaced (the dataset's cached columns are swapped
    for copies for the duration of the call; srv.load_episode = the official load_incontext_demonstration)."""
    ds = srv.dataset
    start, end = int(ds._ep_starts_np[episode]), int(ds._ep_ends_np[episode])
    n = end - start
    states = np.asarray(states, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if states.shape != (n, ds._states_np.shape[1]) or actions.shape != (n, ds._raw_actions_np.shape[1]):
        raise ValueError(f"demo_arrays: states {states.shape} / actions {actions.shape}, episode {episode} has {n} "
                         f"rows of {ds._states_np.shape[1]} / {ds._raw_actions_np.shape[1]}")
    orig_s, orig_a = ds._states_np, ds._raw_actions_np
    s2, a2 = orig_s.copy(), orig_a.copy()
    s2[start:end], a2[start:end] = states, actions
    ds._states_np, ds._raw_actions_np = s2, a2
    try:
        return srv.load_episode(episode)
    finally:
        ds._states_np, ds._raw_actions_np = orig_s, orig_a


def setup(srv) -> None:
    """Install the two fields on a serve_official.DemoServer (serve_official.main calls this before serving)."""
    base = srv.build_demo
    srv.ext_fields |= set(EXT_FIELDS)
    srv.info["extension"] = {"module": "serve_ext", "fields": list(EXT_FIELDS)}

    def build_demo(task_index: int, request: dict) -> dict:
        arrays, off = request.get("demo_arrays"), bool(request.get("demo_off", False))
        if arrays is None and not off:
            return base(task_index, request)
        if arrays is not None:
            if request.get("demo_parts") is not None:
                raise ValueError("demo_arrays cannot be combined with demo_parts")
            own = srv.task_episodes(task_index)[0]
            st, ac = np.asarray(arrays["states"]), np.asarray(arrays["actions"])
            demo = load_with_arrays(srv, own, st, ac)
            src = {"task_index": task_index, "images": own, "states": "arrays", "actions": "arrays", "official": False,
                   "arrays_episode": own, "arrays_sha1": arrays_sha1(st.astype(np.float32), ac.astype(np.float32))}
            demo = {**demo, "source": src, "post_inputs": None}
        else:
            demo = base(task_index, request)
        if off:
            demo = {**demo, "source": {**demo["source"], "demo_off": True}, "post_inputs": mask_off}
        return demo

    srv.build_demo = build_demo
    logger.info("[serve_ext] extension fields %s installed", sorted(srv.ext_fields))


def main(argv=None) -> None:
    import serve_official

    serve_official.main(argv, setup=setup)


if __name__ == "__main__":
    main()
