"""Closed-loop LIBERO evaluation of an ici_vla policy server with our evaluation loop (GOAL.md 1.3, 4.3, 5):

  python -m iv.eval_main --perturb none --instruction true --render colorspace_linear --port <port>
      --model <vla0|r1|r2|r3|fake> --library <none|train|L0|L1|L_all> --planner <none|vlm|gt> [--send_raw_256 1]
      <arguments of libero_icl.eval_libero: --suite --task_ids --exclude --num_trials --init_offset --seed
       --replan_steps --out_dir ...>

Copied from $PA/lib/pc_eval.py (pi0_check A 149cd9c, clone $IV/clones/pa) and changed for ici_vla:
IvPolicy (iv/client.py) instead of PcPolicy; the cell (--model, --library, --planner) instead of --instruction
butter / empty (only "true": the task's own language); the version fields below; and two more patches:
  1. --render colorspace_linear: eicl.cf_colorspace_eval.patch_texture_colorspace() (the training data's texture
     colours, GOAL.md 1.3); default: the original rendering;
  2. layout_eval.install(--perturb, ...) (layout_test at layout_m1): per-trial records, task_XX.layout.json
     (--perturb none: no change to the scene);
  3. libero_icl.common.obs_to_state is replaced by obs_to_state_f64, the float64 state main.py sends;
  4. per-trial reset (GOAL.md 4.3): libero_icl.common.make_env (already wrapped by layout_eval) is wrapped once more;
     the returned env's set_init_state calls policy.new_episode(init_state number, env) after the original (and
     after layout_eval's record of the trial), its step calls policy.on_step after the original, and its close
     calls policy.end_task (before layout_eval writes task_XX.layout.json). eval_libero's
     run_task calls set_task once per task and infer between, so this is where every trial starts afresh;
  5. --send_raw_256 1 (VLA-0 check, GOAL.md 4.4): libero_icl.common.obs_to_images is wrapped so the rotated 256x256
     renders (before resize_with_pad) of the latest observation are kept for the request; the 224 images it returns
     are unchanged;
  6. libero_icl.eval_libero.run_task (pc_b_m1, unchanged) with IvPolicy, task by task, with the task claims and the
     skip-if-done logic of eval_libero.main.
task_XX.json additionally names (under "args"): perturb, layout_eval, instruction, instruction_prompt, render, port,
the cell (model, library, planner), the server's metadata (checkpoint, step, versions, threshold), this client's
$IV version, layout_lib's and pb_code's versions; "demo" is IvPolicy.demo_info.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

import numpy as np

IV = pathlib.Path(__file__).resolve().parents[1]
RENDERS = ("colorspace_linear", "default")
MODELS = ("vla0", "r1", "r2", "r3", "fake")
LIBRARIES = ("none", "train", "L0", "L1", "L_all")
PLANNERS = ("none", "vlm", "gt")


def git_describe(path) -> str:
    try:
        r = subprocess.run(["git", "--no-optional-locks", "-C", str(path), "describe", "--tags", "--always", "--dirty"],
                           capture_output=True, text=True, timeout=60)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def obs_to_state_f64(obs: dict) -> np.ndarray:
    """main.py's observation/state: eef position, axis-angle of the eef quaternion, finger positions, float64."""
    from libero_icl import common

    return np.concatenate((obs["robot0_eef_pos"], common.quat2axisangle(obs["robot0_eef_quat"]),
                           obs["robot0_gripper_qpos"]))


def eval_parser() -> argparse.ArgumentParser:
    """The options of libero_icl.eval_libero.main that its run_task / task loop read (same names and defaults)."""
    p = argparse.ArgumentParser(prog="iv.eval_main")
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task_ids", default="20-69")
    p.add_argument("--exclude", default="51")
    p.add_argument("--num_trials", type=int, default=10)
    p.add_argument("--init_offset", type=int, default=0)
    p.add_argument("--replan_steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--video", type=int, default=1)
    p.add_argument("--save_retrieval", type=int, default=1)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--reclaim_hours", type=float, default=6.0)
    return p


def parse(argv: list[str]):
    p = argparse.ArgumentParser(prog="iv.eval_main", add_help=False)
    p.add_argument("--perturb", choices=["none"], required=True)
    p.add_argument("--instruction", choices=["true"], required=True)
    p.add_argument("--render", choices=RENDERS, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--library", choices=LIBRARIES, required=True)
    p.add_argument("--planner", choices=PLANNERS, required=True)
    p.add_argument("--send_raw_256", type=int, default=0)
    known, rest = p.parse_known_args(argv)
    return known, eval_parser().parse_args(rest)


def install_episode_hook(common, get_policy) -> None:
    orig_make_env = common.make_env

    def make_env(task, *a, **k):
        env = orig_make_env(task, *a, **k)
        orig_set, orig_step, orig_close = env.set_init_state, env.step, env.close

        def set_init_state(init_state):
            obs = orig_set(init_state)
            rec = getattr(env, "layout_recorder", None)
            idx = rec.cur["init_state"] if rec is not None and rec.cur is not None else -1
            get_policy().new_episode(idx, env)
            return obs

        def step(action):
            ret = orig_step(action)
            get_policy().on_step(env, action, ret)
            return ret

        def close(*a, **k):
            pol = get_policy()
            if hasattr(pol, "end_task"):
                pol.end_task()
            return orig_close(*a, **k)

        env.set_init_state, env.step, env.close = set_init_state, step, close
        return env

    common.make_env = make_env


def install_raw_capture(common) -> None:
    from iv import client

    orig = common.obs_to_images

    def obs_to_images(obs, *a, **k):
        client.RAW["image"] = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        client.RAW["wrist"] = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        return orig(obs, *a, **k)

    common.obs_to_images = obs_to_images


def main(argv: list[str] | None = None, make_policy=None) -> None:
    """make_policy(known, args) -> policy (default IvPolicy)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    known, args = parse(argv)
    if known.render == "colorspace_linear":
        from eicl.cf_colorspace_eval import patch_texture_colorspace

        patch_texture_colorspace()
    import layout_eval
    from libero_icl import common, eval_libero
    from libero_icl.regenerate import parse_ids

    layout_eval.install(known.perturb, common, eval_libero, ["iv.eval_main"] + argv)
    common.obs_to_state = obs_to_state_f64
    holder: dict = {}
    install_episode_hook(common, lambda: holder["policy"])
    if known.send_raw_256:
        install_raw_capture(common)

    np.random.seed(args.seed)  # as eval_libero.main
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
    cell = {"model": known.model, "library": known.library, "planner": known.planner}
    for tid in todo:
        out_path = out_dir / f"task_{tid:02d}.json"
        if out_path.exists() or not eval_libero.claim(out_dir / f"task_{tid:02d}.claim", args.reclaim_hours):
            print(f"task {tid:02d} done or claimed by another process, skipping", flush=True)
            continue
        if policy is None:
            if make_policy is None:
                from iv.client import IvPolicy

                policy = IvPolicy(known.port, known.host, cell=cell, replan_steps=args.replan_steps,
                                  send_raw_256=bool(known.send_raw_256))
            else:
                policy = make_policy(known, args)
            holder["policy"] = policy
            args.instruction, args.render, args.port = known.instruction, known.render, known.port
            args.model, args.library, args.planner = known.model, known.library, known.planner
            args.send_raw_256 = bool(known.send_raw_256)
            srv = policy.server
            args.server = srv
            args.checkpoint = srv.get("checkpoint")
            args.server_iv_version = srv.get("iv_version")
            args.iv_version = git_describe(IV)
            args.layout_lib_version = git_describe(IV / "clones" / "layout_lib")
            args.pb_code_version = git_describe(IV / "clones" / "pb_code")
            args.client = "iv.eval_main (IvPolicy)"
            args.state_dtype = "float64 (obs_to_state_f64)"
            args.host_name = os.uname().nodename
        from iv.client import task_language

        args.instruction_prompt = task_language(args.suite, tid)
        r = eval_libero.run_task(policy, args, tid, out_path)
        print(f"== task {tid:02d} {r['num_success']}/{r['num_trials']} ({r['seconds']}s) {r['task_name']} "
              f"[cell {cell}]", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.18")
    main()
