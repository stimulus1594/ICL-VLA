"""Closed-loop LIBERO evaluation of an official ContextFlow policy server with our evaluation loop (GOAL.md 4.2, 5):

  python -m official_eval --perturb <none|shift5|shift10|swap> --demo_parts <task|images|states|actions|states_actions|all>
      --render <colorspace_linear|default> --port <port> [--run <run1|run2|run3>] <arguments of libero_icl.eval_libero>

Runs in our client environment (env_client.sh) against a serve_official.py server on the given port:
  1. --render colorspace_linear: eicl.cf_colorspace_eval.patch_texture_colorspace() (the training data's texture
     colours); default: the original rendering;
  2. layout_eval.install(--perturb, ...) (layout_test at layout_m1): the perturbation at set_init_state and the per-trial
     records, task_XX.layout.json;
  3. libero_icl.common.obs_to_state is replaced by obs_to_state_f64, the float64 state main_incontext.py sends
     (the same numbers before eval_libero's cast to float32);
  4. libero_icl.eval_libero.run_task (demo_swap_m1, unchanged) with OfficialPolicy, task by task, with the task claims
     and the skip-if-done logic of eval_libero.main.
task_XX.json additionally names (under "args"): perturb, layout_eval, demo_parts, render, port, run, official_commit,
checkpoint, checkpoint_manifest_sha256, the server's and this client's $CO version, layout_lib's version; "demo" is
OfficialPolicy.demo_info (the demo part episodes the server reported for every inference).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

import numpy as np

CO = pathlib.Path(__file__).resolve().parents[1]
RENDERS = ("colorspace_linear", "default")


def git_describe(path) -> str:
    try:
        r = subprocess.run(["git", "-C", str(path), "describe", "--tags", "--always", "--dirty"], capture_output=True,
                           text=True, timeout=60)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def obs_to_state_f64(obs: dict) -> np.ndarray:
    """main_incontext.py's observation/state: eef position, axis-angle of the eef quaternion, finger positions, float64
    (libero_icl.common.quat2axisangle computes the same as main_incontext's _quat2axisangle, on a copy)."""
    from libero_icl import common

    return np.concatenate((obs["robot0_eef_pos"], common.quat2axisangle(obs["robot0_eef_quat"]),
                           obs["robot0_gripper_qpos"]))


def eval_parser() -> argparse.ArgumentParser:
    """The options of libero_icl.eval_libero.main that its run_task / task loop read (same names and defaults)."""
    p = argparse.ArgumentParser(prog="official_eval")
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
    p = argparse.ArgumentParser(prog="official_eval", add_help=False)
    p.add_argument("--perturb", choices=["none", "shift5", "shift10", "swap"], required=True)
    p.add_argument("--demo_parts", default="task",
                   choices=["task", "images", "states", "actions", "states_actions", "all"])
    p.add_argument("--render", choices=RENDERS, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--run", choices=["run1", "run2", "run3"], default=None)
    known, rest = p.parse_known_args(argv)
    return known, eval_parser().parse_args(rest)


def main(argv: list[str] | None = None, make_policy=None) -> None:
    """make_policy(known, args) -> policy (default OfficialPolicy); the extension task passes its own."""
    argv = list(sys.argv[1:] if argv is None else argv)
    known, args = parse(argv)
    if known.render == "colorspace_linear":
        from eicl.cf_colorspace_eval import patch_texture_colorspace

        patch_texture_colorspace()
    import layout_eval
    from libero_icl import common, eval_libero
    from libero_icl.regenerate import parse_ids

    layout_eval.install(known.perturb, common, eval_libero, ["official_eval"] + argv)
    common.obs_to_state = obs_to_state_f64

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
    for tid in todo:
        out_path = out_dir / f"task_{tid:02d}.json"
        if out_path.exists() or not eval_libero.claim(out_dir / f"task_{tid:02d}.claim", args.reclaim_hours):
            print(f"task {tid:02d} done or claimed by another process, skipping", flush=True)
            continue
        if policy is None:
            if make_policy is None:
                from official_client import OfficialPolicy

                policy = OfficialPolicy(known.port, known.host, demo_parts=known.demo_parts, run=known.run)
            else:
                policy = make_policy(known, args)
            srv = policy.server
            args.demo_parts, args.render, args.port = known.demo_parts, known.render, known.port
            args.run = srv.get("run", known.run)
            args.official_commit = srv.get("official_commit")
            args.checkpoint = srv.get("checkpoint")
            args.checkpoint_manifest_sha256 = srv.get("manifest_sha256")
            args.server_co_version = srv.get("co_version")
            args.co_version = git_describe(CO)
            args.layout_lib_version = git_describe(CO / "layout_lib")
            args.client = "official_eval (OfficialPolicy)"
            args.state_dtype = "float64 (obs_to_state_f64)"
            if known.run is not None and args.run != known.run:
                raise RuntimeError(f"server serves {args.run}, --run says {known.run}")
        r = eval_libero.run_task(policy, args, tid, out_path)
        print(f"== task {tid:02d} {r['num_success']}/{r['num_trials']} ({r['seconds']}s) {r['task_name']}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.18")
    main()
