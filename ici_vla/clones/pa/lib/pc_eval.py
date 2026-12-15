"""Closed-loop LIBERO evaluation of an A policy server with our evaluation loop (pi0_check GOAL.md 3.6, 5):

  python -m pc_eval --perturb none --instruction <true|butter|empty> --render <colorspace_linear|default>
      --port <port> [--model a32|a40] [--step N] <arguments of libero_icl.eval_libero>

Copied from $PA/cfo/lib/official_eval.py (cf_official official_m1 = 176de5b); changes: PcPolicy (lib/pc_client.py)
instead of OfficialPolicy, --instruction instead of --demo_parts, --model / --step (checked against the server)
instead of --run, and the version fields below. Runs in env_client.sh against a lib/pc_serve.py server:
  1. --render colorspace_linear: eicl.cf_colorspace_eval.patch_texture_colorspace() (the training data's texture
     colours, GOAL.md 1.3); default: the original rendering;
  2. layout_eval.install(--perturb, ...) (layout_test at layout_m1): per-trial records, task_XX.layout.json
     (--perturb none: no change to the scene);
  3. libero_icl.common.obs_to_state is replaced by obs_to_state_f64, the float64 state main.py sends (the same numbers
     before eval_libero's cast to float32);
  4. libero_icl.eval_libero.run_task (demo_swap_m1, unchanged) with PcPolicy, task by task, with the task claims and
     the skip-if-done logic of eval_libero.main.
task_XX.json additionally names (under "args"): perturb, layout_eval, instruction, instruction_prompt, render, port,
model, config, step, checkpoint, official_commit, norm_stats_sha256, the server's and this client's $PA version,
layout_lib's and code_cf's versions; "demo" is PcPolicy.demo_info (prompt sent, prompts and steps the server reported).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

import numpy as np

PA = pathlib.Path(__file__).resolve().parents[1]
RENDERS = ("colorspace_linear", "default")


def git_describe(path) -> str:
    try:
        r = subprocess.run(["git", "--no-optional-locks", "-C", str(path), "describe", "--tags", "--always", "--dirty"],
                           capture_output=True, text=True, timeout=60)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def obs_to_state_f64(obs: dict) -> np.ndarray:
    """main.py's observation/state: eef position, axis-angle of the eef quaternion, finger positions, float64
    (libero_icl.common.quat2axisangle computes the same as main.py's _quat2axisangle, on a copy)."""
    from libero_icl import common

    return np.concatenate((obs["robot0_eef_pos"], common.quat2axisangle(obs["robot0_eef_quat"]),
                           obs["robot0_gripper_qpos"]))


def eval_parser() -> argparse.ArgumentParser:
    """The options of libero_icl.eval_libero.main that its run_task / task loop read (same names and defaults)."""
    p = argparse.ArgumentParser(prog="pc_eval")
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
    p = argparse.ArgumentParser(prog="pc_eval", add_help=False)
    p.add_argument("--perturb", choices=["none", "shift5", "shift10", "swap"], required=True)
    p.add_argument("--instruction", choices=["true", "butter", "empty"], required=True)
    p.add_argument("--render", choices=RENDERS, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--model", choices=["a32", "a40"], default=None)
    p.add_argument("--step", type=int, default=None)
    known, rest = p.parse_known_args(argv)
    return known, eval_parser().parse_args(rest)


def main(argv: list[str] | None = None, make_policy=None) -> None:
    """make_policy(known, args) -> policy (default PcPolicy)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    known, args = parse(argv)
    if known.render == "colorspace_linear":
        from eicl.cf_colorspace_eval import patch_texture_colorspace

        patch_texture_colorspace()
    import layout_eval
    from libero_icl import common, eval_libero
    from libero_icl.regenerate import parse_ids

    layout_eval.install(known.perturb, common, eval_libero, ["pc_eval"] + argv)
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
                from pc_client import PcPolicy

                policy = PcPolicy(known.port, known.host, instruction=known.instruction, model=known.model,
                                  step=known.step)
            else:
                policy = make_policy(known, args)
            srv = policy.server
            args.instruction, args.render, args.port = known.instruction, known.render, known.port
            args.model = srv.get("model", known.model)
            args.config = srv.get("config")
            args.step = srv.get("step", known.step)
            args.checkpoint = srv.get("checkpoint")
            args.official_commit = srv.get("official_commit")
            args.norm_stats_sha256 = srv.get("norm_stats_sha256")
            args.server_pa_version = srv.get("pa_version")
            args.pa_version = git_describe(PA)
            args.layout_lib_version = git_describe(PA / "layout_lib")
            args.code_cf_version = git_describe(PA / "code_cf")
            args.client = "pc_eval (PcPolicy)"
            args.state_dtype = "float64 (obs_to_state_f64)"
            if known.model is not None and args.model != known.model:
                raise RuntimeError(f"server serves {args.model}, --model says {known.model}")
        from pc_client import prompt_for, task_language

        args.instruction_prompt = prompt_for(known.instruction, task_language(args.suite, tid))
        r = eval_libero.run_task(policy, args, tid, out_path)
        print(f"== task {tid:02d} {r['num_success']}/{r['num_trials']} ({r['seconds']}s) {r['task_name']} "
              f"[instruction {known.instruction}: {args.instruction_prompt!r}]", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.18")
    main()
