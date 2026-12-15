"""LIBERO closed-loop evaluation, same protocol as openpi's examples/libero/main.py.

Per task: env.seed(7); for trial i: reset, set_init_state(init_states[i]), 10 dummy steps, then query the policy
every `replan_steps` (5) steps and execute the first 5 actions of each chunk, up to MAX_STEPS[suite] steps
(400 for libero_90). Success is the environment's `done`.

Results go to <out_dir>/task_XX.json (one file per task, skipped if it exists, so runs resume); trial 0 of every task
is also saved as an agentview video.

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

DEMO_MODES = ("task", "none", "mismatch", "full", "other")


def _demo_mode(s: str) -> str:
    """--demo: one of DEMO_MODES, or from:<suite>:<suite_task_id> (the A8 demonstration of another task)."""
    if s in DEMO_MODES:
        return s
    parts = s.split(":")
    if len(parts) == 3 and parts[0] == "from" and parts[1].startswith("libero_") and parts[2].isdigit():
        return s
    raise argparse.ArgumentTypeError(f"--demo must be one of {DEMO_MODES} or from:<suite>:<id>, got {s!r}")


def build_policy(args, task_id: int | None):
    from libero_icl import policies

    if args.policy == "openpi":
        return policies.OpenpiPolicy(args.config, args.checkpoint, norm=args.norm)
    if args.policy == "contextflow":
        from contextflow.policy import ContextFlowPolicy

        return ContextFlowPolicy(args.config, args.checkpoint, demo=args.demo, no_prompt=bool(args.no_prompt), seed=args.seed)
    if args.policy == "ctxindex":  # ctx_index: the config's demonstration index and a test-time alignment signal
        from contextflow.policy import CtxIndexPolicy

        return CtxIndexPolicy(args.config, args.checkpoint, demo=args.demo, no_prompt=bool(args.no_prompt), seed=args.seed,
                              align=args.align, replan_steps=args.replan_steps,
                              force_recompute=bool(args.force_recompute), demo_images=args.demo_images,
                              demo_state=args.demo_state, demo_actions=args.demo_actions)
    if args.policy == "psr":  # pi05_stage_retrieval: B / G / R / K with the simulator-assisted known stage
        from psr.policy import PSRPolicy

        return PSRPolicy(args.config, args.checkpoint, library=args.psr_library, stage_filter=args.psr_filter == "stage",
                         demo=args.psr_demo, rd_port=args.rd_port, seed=args.seed)
    if args.policy == "replay":  # relayout R3: model-free replay of the task's demonstration
        from relayout.replay_policy import ReplayPolicy

        return ReplayPolicy(args.replay_mode, replan_steps=args.replan_steps)
    if args.policy == "retarget":  # relayout R7: ContextFlow policy with the demonstration translated to the objects
        from relayout.retarget import RetargetPolicy

        return RetargetPolicy(args.config, args.checkpoint, no_prompt=bool(args.no_prompt), seed=args.seed)
    if args.policy == "retarget_replay":  # relayout R7 check: open-loop replay of the re-targeted demonstration
        from relayout.retarget import RetargetReplayPolicy

        return RetargetReplayPolicy(replan_steps=args.replan_steps)
    if args.policy == "track":  # relayout: non-learned trajectory transfer (oracle or DINOv2 object displacements)
        from relayout.retarget import TrackPolicy

        return TrackPolicy(locate=args.locate, replan_steps=args.replan_steps)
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


def code_version() -> str:
    """git describe of the code this module was imported from (ctx_index; as demo_swap's eval_libero)."""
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
    if hasattr(policy, "attach_env"):  # relayout R7 (oracle re-targeting reads object positions); no other policy has it
        policy.attach_env(env)
    if hasattr(policy, "set_task"):  # contextflow: select the demonstration and cache its KV
        policy.set_task(args.suite, task_id)
    max_steps = common.MAX_STEPS[args.suite]
    trials = []
    t_task = time.time()
    for trial in range(args.num_trials):
        env.reset()
        if hasattr(policy, "reset"):  # per-trial state of the replay policies (relayout); no other policy has reset()
            policy.reset()
        obs = env.set_init_state(init_states[args.init_offset + trial])
        plan = collections.deque()
        frames, infos = [], []
        done = False
        t = 0
        t0 = time.time()
        n_infer = 0
        while t < max_steps + common.NUM_STEPS_WAIT:
            if t < common.NUM_STEPS_WAIT:
                obs, _, done, _ = env.step(common.DUMMY_ACTION)
                t += 1
                continue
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
        })
        print(f"task {task_id:02d} trial {trial} success={done} steps={t - common.NUM_STEPS_WAIT} "
              f"({time.time() - t0:.0f}s, {n_infer} inferences)", flush=True)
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
        "code_version": code_version(),
        "args": vars(args),
    }
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.rename(out_path)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["openpi", "ricl", "pi05_icl", "knn_copy", "contextflow", "ctxindex", "replay", "retarget", "retarget_replay", "track", "psr"], required=True)
    p.add_argument("--psr_library", choices=["train", "L0", "L1", "L10", "support_only"], default="train",
                   help="psr policy: demonstration library condition (pi05_stage_retrieval GOAL.md 5.2)")
    p.add_argument("--psr_filter", choices=["stage", "none"], default="stage", help="psr policy: stage_type hard filter")
    p.add_argument("--psr_demo", choices=["on", "none"], default="on", help="psr policy: none = every slot empty")
    p.add_argument("--rd_port", type=int, default=None, help="psr policy, K: port of the 127.0.0.1 retriever service")
    p.add_argument("--replay_mode", choices=["open", "state", "phase"], default="state",
                   help="replay policy (relayout R3; phase: ctx_index's gripper-phase alignment)")
    p.add_argument("--align", choices=["phase", "time", "state", "vis"], default="phase",
                   help="ctxindex policy: test-time alignment signal (ctx_index GOAL.md section 3.3)")
    p.add_argument("--force_recompute", type=int, default=0,
                   help="ctxindex policy, static index: re-take the demonstration and recompute its cache at every inference")
    for part in ("images", "state", "actions"):
        p.add_argument(f"--demo_{part}", choices=["task", "mismatch"], default="task",
                       help=f"ctxindex policy, --demo task only: take the demo {part} from the evaluated task's "
                            "demonstration or from the paired held-out task's")
    p.add_argument("--locate", choices=["oracle", "dino"], default="oracle", help="track policy: how object displacements are found")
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
    p.add_argument("--demo", type=_demo_mode, default="task",
                   help="contextflow policy: which demonstration to condition on (see contextflow/policy.py); "
                        "from:<suite>:<id> = the A8 demonstration of another task")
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
        if policy is None or (args.policy not in ("openpi", "contextflow", "ctxindex", "replay", "retarget", "retarget_replay", "track", "psr") and args.buffer == "task"):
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
