"""LIBERO closed-loop evaluation, same protocol as openpi's examples/libero/main.py.

Per task: env.seed(7); for trial i: reset, set_init_state(init_states[i]), 10 dummy steps, then query the policy
every `replan_steps` (5) steps and execute the first 5 actions of each chunk, up to MAX_STEPS[suite] steps
(400 for libero_90). Success is the environment's `done`.

Results go to <out_dir>/task_XX.json (one file per task, skipped if it exists, so runs resume); trial 0 of every task
is also saved as an agentview video.

demo_swap additions: --demo_images/--demo_state/--demo_actions (contextflow policy, see contextflow/policy.py), and per
trial on the four held-out tasks (OTHER_TASK): other_success (the paired task's goal held at some step),
other_success_step, max_lift_target / max_lift_other (metres above the height at the first policy step; max_lift_objects
for every object of the scene). `success` is unchanged. Each result also records the render mode (texture colour fix of
eicl.cf_colorspace_eval or not) and the git describe of the code.

Examples
  # pi0_fast_libero baseline (upstream openpi code base)
  source icl/env.sh openpi
  python -m libero_icl.eval_libero --policy openpi --config pi0_fast_libero --checkpoint $ICL_ROOT/checkpoints/pi0_fast_libero \
      --task_ids 20-69 --exclude 51 --out_dir $ICL_ROOT/outputs/eval/pi0_fast_libero
  # RICL (RICL code base), retrieval buffer = the evaluated task's 20 demos
  source icl/env.sh
  python -m libero_icl.eval_libero --policy ricl --checkpoint <ckpt>/9999 --buffer task --task_ids 20-69 --exclude 51 ...
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import time

import numpy as np


def build_policy(args, task_id: int | None):
    from libero_icl import policies

    if args.policy == "openpi":
        return policies.OpenpiPolicy(args.config, args.checkpoint, norm=args.norm)
    if args.policy == "contextflow":
        from contextflow.policy import ContextFlowPolicy

        if args.demo == "history":  # E7.1: the context is an earlier attempt of the scene (contextflow/history.py)
            from contextflow.history import HistoryPolicy

            return HistoryPolicy(args.config, args.checkpoint, no_prompt=bool(args.no_prompt), seed=args.seed)
        return ContextFlowPolicy(args.config, args.checkpoint, demo=args.demo, no_prompt=bool(args.no_prompt), seed=args.seed,
                                 demo_images=args.demo_images, demo_state=args.demo_state, demo_actions=args.demo_actions)
    buffer_ids = buffer_task_ids(args, task_id)
    interp = None if args.interp == "default" else args.interp == "on"
    if args.policy == "ricl":
        return policies.RiclPolicy(args.checkpoint, buffer_ids, args.buffer_eps, interp, retrieval=args.retrieval,
                                   config_name=args.config or "pi0_fast_libero_ricl")
    if args.policy == "pi05_icl":
        return policies.Pi05IclPolicy(args.checkpoint, buffer_ids, args.buffer_eps, interp, retrieval=args.retrieval,
                                      config_name=args.config or "pi05_libero_ricl", num_retrieved=args.num_retrieved)
    if args.policy == "knn_copy":
        return policies.KnnCopyPolicy(buffer_ids, args.buffer_eps, retrieval=args.retrieval)
    raise ValueError(args.policy)


def buffer_task_ids(args, task_id: int | None) -> list[int]:
    from libero_icl.regenerate import parse_ids

    if args.buffer == "task":
        return [task_id]
    excluded = set(parse_ids(args.exclude)) if args.exclude else set()
    return [t for t in parse_ids(args.buffer_task_ids or args.task_ids) if t not in excluded]


# demo_swap (GOAL.md section 4): in each held-out scene, the goal of the paired held-out task (S1<->S2, O1<->O2) as a
# LIBERO predicate (the bddl parser lower-cases predicate names), the evaluated task's target object and the paired
# task's object ("other": the other bowl in S1/S2, the tomato sauce in O1, the milk in O2).
OTHER_TASK = {
    ("libero_spatial", 3): {"goal": ["on", "akita_black_bowl_2", "plate_1"], "target": "akita_black_bowl_1",
                            "other": "akita_black_bowl_2"},
    ("libero_spatial", 8): {"goal": ["on", "akita_black_bowl_2", "plate_1"], "target": "akita_black_bowl_1",
                            "other": "akita_black_bowl_2"},
    ("libero_object", 7): {"goal": ["in", "tomato_sauce_1", "basket_1_contain_region"], "target": "milk_1",
                           "other": "tomato_sauce_1"},
    ("libero_object", 5): {"goal": ["in", "milk_1", "basket_1_contain_region"], "target": "tomato_sauce_1",
                           "other": "milk_1"},
}


def object_height(env, name: str) -> float:
    """World z of an object's body (what LIBERO's predicates read)."""
    e = env.env
    return float(e.sim.data.body_xpos[e.obj_body_id[name]][2])


def render_mode() -> str:
    """'colorspace_linear' while eicl.cf_colorspace_eval's texture patch is active, else 'default'."""
    import robosuite.utils.binding_utils as bu

    f = getattr(bu.MjSim.from_xml_string, "__func__", None)
    return "colorspace_linear" if f is not None and "patch_texture_colorspace" in f.__qualname__ else "default"


def code_version() -> str:
    """git describe of the code this module was imported from."""
    import subprocess

    try:
        r = subprocess.run(["git", "-C", str(pathlib.Path(__file__).resolve().parent), "describe", "--tags", "--always",
                            "--dirty"], capture_output=True, text=True, timeout=60)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def run_task(policy, args, task_id: int, out_path: pathlib.Path) -> dict:
    import imageio

    from libero_icl import common

    suite = common.get_suite(args.suite)
    task = suite.get_task(task_id)
    init_states = suite.get_task_init_states(task_id)
    env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=args.seed)
    if hasattr(policy, "set_task"):  # contextflow: select the demonstration and cache its KV
        policy.set_task(args.suite, task_id)
    max_steps = common.MAX_STEPS[args.suite]
    other = OTHER_TASK.get((args.suite, task_id))
    trials = []
    t_task = time.time()
    for trial in range(args.num_trials):
        env.reset()
        obs = env.set_init_state(init_states[args.init_offset + trial])
        plan = collections.deque()
        frames, infos = [], []
        done = False
        t = 0
        t0 = time.time()
        n_infer = 0
        # demo_swap records: first step at which the paired task's goal holds, and how far each object of the scene
        # (target, other and the rest) rose above its height at the first policy step (after the settle steps)
        other_step, z0, lift = None, None, None
        while t < max_steps + common.NUM_STEPS_WAIT:
            if t < common.NUM_STEPS_WAIT:
                obs, _, done, _ = env.step(common.DUMMY_ACTION)
                t += 1
                continue
            if other is not None and z0 is None:
                z0 = {k: object_height(env, k) for k in env.env.objects_dict}
                lift = dict.fromkeys(z0, 0.0)
            image, wrist = common.obs_to_images(obs)
            if t == common.NUM_STEPS_WAIT and min(image.std(), wrist.std()) < 2.0:
                # seen on GPU 4 of t-20261126001552-4l4g9 and GPUs 3-6 of t-20261126001611-qr25b: EGL returns blank/corrupted frames while sim works
                raise RuntimeError(f"blank camera image (std {image.std():.1f}, wrist {wrist.std():.1f}): broken EGL rendering")
            if trial == 0 and args.video:
                frames.append(image)
            if not plan:
                actions, info = policy.infer(image, wrist, common.obs_to_state(obs), task.language)
                assert len(actions) >= args.replan_steps, actions.shape
                plan.extend(actions[: args.replan_steps])
                n_infer += 1
                if info:
                    infos.append({"t": t - common.NUM_STEPS_WAIT, **info})
            obs, _, done, _ = env.step(plan.popleft().tolist())
            if other is not None:
                for k in lift:
                    lift[k] = max(lift[k], object_height(env, k) - z0[k])
                if other_step is None and env.env._eval_predicate(other["goal"]):
                    other_step = t - common.NUM_STEPS_WAIT  # same convention as "steps"
            if done:
                break
            t += 1
        trials.append({
            "trial": trial,
            "init_state": args.init_offset + trial,
            "success": bool(done),
            "steps": t - common.NUM_STEPS_WAIT,
            "num_inferences": n_infer,
            "seconds": round(time.time() - t0, 1),
            "retrieval": infos if args.save_retrieval else None,
            "other_success": None if other is None else other_step is not None,
            "other_success_step": other_step,
            "max_lift_target": None if lift is None else round(lift[other["target"]], 5),
            "max_lift_other": None if lift is None else round(lift[other["other"]], 5),
            "max_lift_objects": None if lift is None else {k: round(v, 5) for k, v in lift.items()},
        })
        print(f"task {task_id:02d} trial {trial} success={done} steps={t - common.NUM_STEPS_WAIT} "
              f"({time.time() - t0:.0f}s, {n_infer} inferences)"
              + ("" if other is None else f" other_success={other_step is not None} lift target "
                 f"{lift[other['target']]:.3f} other {lift[other['other']]:.3f}"), flush=True)
        if frames:
            video_dir = out_path.parent / "videos"
            video_dir.mkdir(exist_ok=True)
            imageio.mimwrite(video_dir / f"task_{task_id:02d}_trial_0_{'success' if done else 'failure'}.mp4",
                             frames, fps=10, macro_block_size=1)
    env.close()
    result = {
        "suite": args.suite,
        "task_id": task_id,
        "task_name": task.name,
        "prompt": task.language,
        "num_trials": len(trials),
        "num_success": sum(tr["success"] for tr in trials),
        "seconds": round(time.time() - t_task, 1),
        "trials": trials,
        "demo": getattr(policy, "demo_info", None),
        "other_task": other,
        "render": render_mode(),
        "code_version": code_version(),
        "args": vars(args),
    }
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.rename(out_path)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["openpi", "ricl", "pi05_icl", "knn_copy", "contextflow"], required=True)
    p.add_argument("--config", default=None, help="openpi config name (openpi policy) or ICL config name")
    p.add_argument("--checkpoint", default=None, help="model checkpoint (not used by knn_copy)")
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task_ids", default="20-69")
    p.add_argument("--exclude", default="51", help="task ids to skip (51 has no replayable demos)")
    p.add_argument("--num_trials", type=int, default=10)
    p.add_argument("--init_offset", type=int, default=0)
    p.add_argument("--replan_steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--buffer", choices=["task", "shared"], default="task",
                   help="retrieval buffer: the evaluated task's demos (RICL) or all evaluated tasks' demos (arXiv:2610.05492)")
    p.add_argument("--buffer_task_ids", default=None, help="task ids of the shared buffer (default: --task_ids)")
    p.add_argument("--buffer_eps", type=int, default=20)
    p.add_argument("--retrieval", choices=["knn", "random"], default="knn")
    p.add_argument("--interp", choices=["default", "on", "off"], default="default")
    p.add_argument("--num_retrieved", type=int, default=None)
    p.add_argument("--demo", choices=["task", "none", "mismatch", "full", "other", "history"], default="task",
                   help="contextflow policy: which demonstration to condition on (see contextflow/policy.py); history: "
                        "the most recent failed earlier attempt of the scene, set by the libero_latent runner")
    for part in ("images", "state", "actions"):
        p.add_argument(f"--demo_{part}", choices=["task", "mismatch"], default="task",
                       help=f"contextflow policy, --demo task only: take the demo {part} from the evaluated task's "
                            "demonstration or from the paired held-out task's")
    p.add_argument("--no_prompt", type=int, default=0, help="contextflow policy: empty instruction")
    p.add_argument("--norm", choices=["config", "zscore", "quantile"], default="config",
                   help="openpi policy only: override the normalization type (pi0_fast_libero needs zscore)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--video", type=int, default=1)
    p.add_argument("--save_retrieval", type=int, default=1)
    p.add_argument("--shard", default="0/1", help="i/n: evaluate every n-th task starting at i")
    p.add_argument("--reclaim_hours", type=float, default=6.0,
                   help="a task claim older than this without a result is treated as stale (crashed process)")
    args = p.parse_args()

    from libero_icl.regenerate import parse_ids

    np.random.seed(args.seed)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    excluded = set(parse_ids(args.exclude)) if args.exclude else set()
    ids = [t for t in parse_ids(args.task_ids) if t not in excluded]
    i, n = (int(x) for x in args.shard.split("/"))
    ids = ids[i::n]
    todo = [t for t in ids if not (out_dir / f"task_{t:02d}.json").exists()]
    print(f"shard {args.shard}: {len(ids)} tasks, {len(todo)} to do: {todo}", flush=True)
    if not todo:
        return

    policy = None
    for tid in todo:
        out_path = out_dir / f"task_{tid:02d}.json"
        if out_path.exists() or not claim(out_dir / f"task_{tid:02d}.claim", args.reclaim_hours):
            print(f"task {tid:02d} done or claimed by another process, skipping", flush=True)
            continue
        # One policy for all tasks unless the retrieval buffer depends on the task.
        if policy is None or (args.policy not in ("openpi", "contextflow") and args.buffer == "task"):
            if policy is not None and hasattr(policy, "_policy") and hasattr(policy._policy, "set_buffer"):
                policy._policy.set_buffer(buffer_task_ids(args, tid), args.buffer_eps)
            else:
                policy = build_policy(args, tid)
        r = run_task(policy, args, tid, out_path)
        print(f"== task {tid:02d} {r['num_success']}/{r['num_trials']} ({r['seconds']}s) {r['task_name']}", flush=True)


def claim(path: pathlib.Path, reclaim_hours: float) -> bool:
    """Atomically claim a task so that several machines/processes can share one output directory."""
    import socket

    if path.exists() and time.time() - path.stat().st_mtime > reclaim_hours * 3600:
        path.unlink(missing_ok=True)  # stale claim of a crashed process
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(f"{socket.gethostname()} {os.getpid()} {time.strftime('%F %T')}\n")
    return True


if __name__ == "__main__":
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
    main()
