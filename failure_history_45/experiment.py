"""Frozen E5.1 policy. All environmental interventions are LIBERO simulation only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from summary import TASKS, ARMS, PREFIX, save_json, summarize, verify_rows, package_id


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def estimate_deg(commands, states):
    """Fit one planar rotation, using only pre-action observations and commands seen in the prefix."""
    xy = np.asarray(states, dtype=float)[:, :2]
    cmd = np.asarray(commands, dtype=float)[:-1, :2]
    dp = np.diff(xy, axis=0)
    check(
        len(cmd) == len(dp) and np.isfinite(dp).all() and np.isfinite(cmd).all(),
        "bad calibration inputs",
    )
    dot = float(np.sum(cmd * dp))
    cross = float(np.sum(cmd[:, 0] * dp[:, 1] - cmd[:, 1] * dp[:, 0]))
    if math.hypot(dot, cross) < 1e-10:
        return 0.0, True
    return math.degrees(math.atan2(cross, dot)), False


class Probe:
    """Record the first replan's commands. Only the explicit control applies a rotation."""

    def __init__(self, policy, m, correction=0.0):
        self.base = policy
        self.m = m
        self.correction = correction
        self.first5 = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def reseed(self, key):
        self.m.policy_reseed(self.base, key)

    def infer(self, *args):
        cmds, info = self.base.infer(*args)
        if self.correction:
            import latent

            cmds = np.array(cmds, dtype=float, copy=True)
            cmds[:, :3] = cmds[:, :3] @ latent.rot_z(self.correction).T
        if self.first5 is None:
            self.first5 = np.asarray(cmds[:5, :2], dtype=float).tolist()
        return cmds, info


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def replay_prefix(m, task, idx, raw, ref, sign, rewind):
    """Replay the exact same unrotated commands in a reset simulator. Never expose sign to the policy."""
    rewind()
    env, cm = task.env, task.common
    env.reset()
    obs = env.set_init_state(task.init_states[idx])
    check(m.scene_digest(env) == ref["scene"], "replay scene changed")
    angle = ref["l2"]["theta_deg"]
    task.l2.begin(idx)
    check(task.l2.theta == angle, "initial angle changed")
    for _ in range(cm.NUM_STEPS_WAIT):
        obs, _, done, _ = env.step(cm.DUMMY_ACTION)
        check(not done, "replay ended during settling")
    commands = np.array(raw["actions"][:PREFIX], dtype=np.float64, copy=True)
    check(len(commands) == PREFIX, "failed trial too short for prefix")
    buf = {"top": [], "wrist": [], "state": []}
    task.l2.theta = sign * angle
    try:
        for cmd in commands:
            im, wrist = cm.obs_to_images(obs)
            buf["top"].append(im.copy())
            buf["wrist"].append(wrist.copy())
            buf["state"].append(cm.obs_to_state(obs).copy())
            obs, _, done, _ = env.step(cmd.tolist())
            check(not done, "a replay terminated in the fixed prefix, do not compare unequal lengths")
    finally:
        task.l2.begin(idx)
    prefix = {k: np.stack(v) for k, v in buf.items()}
    for k in buf:
        check(np.array_equal(prefix[k][0], raw[k][0]), f"{k} changed on reset")
        if sign == 1:
            check(np.array_equal(prefix[k], raw[k][:PREFIX]), f"same-sign replay drift in {k}")
    # Only tensors and standard context fields reach HistoryPolicy.set_context_arrays.
    return dict(prefix, actions=commands, attempt=1, branch=None, success=None)


def trial(m, t, idx):
    """One shared first attempt; independent reset, same policy noise for all retries."""
    p = t.policy
    before = np.random.get_state()
    nprops = m.n_property_initializers(t.env)
    first = m.run_attempt(t, idx, 1, None, [], None, None, [])
    after, key_after = np.random.get_state(), m.policy_rng_get(p)
    row = dict(init=idx, first=first, arms={})
    if first["success"]:
        return row
    raw = t.last_arrays
    check(raw is not None and len(raw["actions"]) == first["steps"], "first context missing")

    def rewind():
        np.random.set_state(before)
        m.truncate_property_initializers(t.env, nprops)

    try:
        same = replay_prefix(m, t, idx, raw, first, 1, rewind)
        opp = replay_prefix(m, t, idx, raw, first, -1, rewind)
        check(np.array_equal(same["actions"], opp["actions"]), "commands differ")
        check(
            not np.array_equal(same["state"], opp["state"]),
            "perturbation produced no change in response",
        )
        estimated, fallback = estimate_deg(same["actions"], same["state"])
        row.update(
            theta_est=estimated,
            estimate_fallback=fallback,
            commands_sha256=array_hash(same["actions"]),
            same_state_sha256=array_hash(same["state"]),
            opposite_state_sha256=array_hash(opp["state"]),
        )
        seed = m.attempt_seed(t.suite, t.task_id, idx, 2)
        order = list(ARMS)
        np.random.default_rng([20261215, seed]).shuffle(order)
        row["order"] = order
        for arm in order:
            rewind()
            probe = Probe(p, m, -estimated if arm == "fit" else 0.0)
            t.policy = probe
            own = arm == "own"
            bank = None
            if arm in ("same", "opposite"):
                bank = {
                    "entry": {"attempt": 1, "source": "prefix"},
                    "arrays": same if arm == "same" else opp,
                }
            retry = m.run_attempt(
                t, idx, 2, seed, [first] if own else [], arm, None, [raw] if own else [], bank
            )
            check(
                retry["scene"] == first["scene"]
                and retry["l2"]["theta_deg"] == first["l2"]["theta_deg"],
                "query environment changed",
            )
            check(retry["eef_path"][0] == first["eef_path"][0], "query start pose changed")
            check(retry["np_rng_before_reset"] == first["np_rng_before_reset"], "reset stream changed")
            steps = retry["context"]["context_steps"]
            expect = first["steps"] if own else PREFIX if bank else None
            check(steps == expect, f"wrong history length {steps} in {arm}")
            check(probe.first5 is not None, "no first action chunk")
            retry["first5_cmd_xy"] = probe.first5
            row["arms"][arm] = retry
    finally:
        t.policy = p
        np.random.set_state(after)
        m.policy_rng_set(p, key_after)
    return row


def ll_root():
    name = os.getenv("LL_ROOT")
    check(name, "LL_ROOT is unset. Use the original latent_e51/ll/env.sh.")
    return Path(name).resolve()


def preflight():
    ll = ll_root()
    cf = Path(os.environ.get("CF_ROOT", str(ll.parents[1] / "contextflow_pi05")))
    paths = [
        ll / "lib/multi_attempt.py",
        ll / "lib/latent.py",
        ll / "code_cf/contextflow/history.py",
        ll / "outputs/checkpoints/e51_h/run/9999/params",
        cf / "data/norm_stats.json",
        cf / "data/libero4/suite_map.json",
        cf / "data/splits.json",
    ]
    missing = [str(path) for path in paths if not path.exists()]
    check(not missing, "Required paths missing:\n" + "\n".join(missing))
    import multi_attempt as m
    import latent

    check(
        Path(m.__file__).resolve() == (ll / "lib/multi_attempt.py").resolve(),
        "wrong multi_attempt module",
    )
    check(Path(latent.__file__).resolve() == (ll / "lib/latent.py").resolve(), "wrong latent module")
    from eicl.cf_colorspace_eval import patch_texture_colorspace

    patch_texture_colorspace()
    from libero_icl import common, eval_libero

    check(eval_libero.render_mode() == "colorspace_linear", "renderer patch is inactive")
    check(
        Path(common.__file__).resolve() == (ll / "code_cf/libero_icl/common.py").resolve(),
        "wrong model code",
    )
    return m, common, eval_libero


def source_hashes(ll):
    files = [
        "lib/multi_attempt.py",
        "lib/latent.py",
        "code_cf/contextflow/history.py",
        "code_cf/contextflow/policy.py",
        "code_cf/libero_icl/common.py",
    ]
    return {f: hashlib.sha256((ll / f).read_bytes()).hexdigest() for f in files}


def run_one(name, out, replica=False):
    m, cm, ev = preflight()
    ll = ll_root()
    s, tid = TASKS[name]
    path = out / (name + ".json")
    ck = ll / "outputs/checkpoints/e51_h/run/9999"
    if path.exists():
        d = json.loads(path.read_text())
        check(
            d["version"] == package_id()
            and d["checkpoint"] == str(ck)
            and d["task"] == name
            and d["code"] == source_hashes(ll),
            "Mismatched run. Choose another OUT directory.",
        )
        verify_rows(d, replica=replica)
        print("Verified previous output", path)
        return
    out.mkdir(parents=True, exist_ok=True)
    a = SimpleNamespace(
        policy="contextflow",
        config="e51_h",
        demo="history",
        seed=7,
        no_prompt=0,
        checkpoint=str(ck),
        suite=s,
        replan_steps=5,
    )
    np.random.seed(a.seed)
    # TaskInfo's original module default predates the shared volume migration.
    # Override this path in the worker process only, before TaskInfo opens the metadata.
    if os.environ.get("FH_LEROBOT"):
        from contextflow import policy as cf_policy

        cf_policy.ROOT = os.environ["FH_LEROBOT"]
    policy = ev.build_policy(a, tid)
    suite = cm.get_suite(s)
    task = suite.get_task(tid)
    states = suite.get_task_init_states(tid)
    env = cm.make_env(task, cm.LIBERO_ENV_RESOLUTION, seed=a.seed)
    try:
        policy.set_task(s, tid)
        opts = m.Options(attempts=2, theta=45.0)
        l1, l2 = m.build_latent(opts, env, s, tid)
        t = m.Task(env, policy, a, opts, s, tid, task, states, l1, l2)
        rows = []
        for idx in range(35, 37 if replica else 50):
            row = trial(m, t, idx)
            rows.append(row)
            print(
                name,
                idx,
                "first",
                row["first"]["success"],
                {k: int(v["success"]) for k, v in row["arms"].items()},
                flush=True,
            )
        result = {
            "version": package_id(),
            "task": name,
            "name": task.name,
            "suite": s,
            "tid": tid,
            "checkpoint": str(ck),
            "seed": 7,
            "prefix": PREFIX,
            "replan_steps": 5,
            "render": ev.render_mode(),
            "code": source_hashes(ll),
            "replica": replica,
            "host": socket.gethostname(),
            "cuda": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "egl": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
            "trials": rows,
        }
        verify_rows(result, replica=replica)
        save_json(path, result)
    finally:
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "score", *TASKS])
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--replica",
        action="store_true",
        help="Run just initial states 35 and 36 in a separate directory.",
    )
    args = ap.parse_args()
    output = args.output.resolve()
    if args.mode == "score":
        summarize(output)
    elif args.mode == "check":
        preflight()
        print("Paths, code and renderer patch OK. Pilot still needed to test the model and EGL.")
    else:
        run_one(args.mode, output / "replicas" if args.replica else output, replica=args.replica)
