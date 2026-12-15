"""libero_latent D5 (GOAL.md section 4.1): K attempts from the same LIBERO init state.

  python -m multi_attempt --attempts K [--save_states 1] [--branches 1] [--history previous|none]
      [--stop_hook module:function] [--l1_group G --l1_instruction KEY|empty [--l1_judge J] [--l1_hidden RULE]]
      [--theta DEG [--compensate 1]]  <the arguments of libero_icl.eval_libero>

Like layout_test/lib/layout_eval.py this wraps the unchanged eval script of the model code on PYTHONPATH
(libero_latent/code_cf, a clone of contextflow_pi05/code at demo_swap_m1; nothing of it is modified):
  1. eicl.cf_colorspace_eval.patch_texture_colorspace(): every task is rendered with the training data's texture colours;
  2. libero_icl.eval_libero.run_task is replaced by run_task below (module attribute, looked up at call time);
  3. libero_icl.eval_libero.main() with the remaining arguments: argument parsing, np.random.seed(args.seed), task list,
     claims and resuming, build_policy, one run_task call per task.

Attempts (run_scene). The init states are run in order. For init state i:
  - attempt 1 is the standard evaluation's trial i, step for step the loop of libero_icl.eval_libero.run_task: reset,
    set_init_state, 10 settle steps with the dummy action, one policy query every --replan_steps steps, the env's `done`
    (or the L1 judge) ends it, at most MAX_STEPS[suite] policy steps. The policy's random numbers are not re-seeded: it
    draws from the same stream as in the standard evaluation;
  - attempts k >= 2: before each one the policy's random key is set to jax.random.key(attempt_seed(suite, task, i, k))
    and the global numpy generator (env.seed / LIBERO's reset placement sampling, which also places the fixtures, which
    the init state does not contain) is set back to its state before attempt 1's reset, so every attempt starts from
    exactly the same scene; only the sampling noise differs;
  - after the last attempt both generators are set back to their state after attempt 1, so attempt 1 of init state i+1
    sees exactly what trial i+1 of the standard evaluation sees.
  attempt_seed = 10_000_000 * SUITE_CODE[suite] + 100_000 * task_id + 100 * init_state + attempt,
  SUITE_CODE = libero_spatial 1, libero_object 2, libero_goal 3, libero_10 4, libero_90 5 (task_id is the env's task).

Interfaces for later (written and tested, not used by B0):
  - history: before every attempt, a policy with set_history(records) gets the records of the earlier attempts of this
    init state (--history previous, default) or an empty list (--history none); attempt 1 always gets [];
  - shared first attempt (--branches 1): attempt 1 runs once; from it two branches run attempts 2..K, "history" (earlier
    attempts of the branch given) and "no_history" (always []); both branches use the same attempt seeds;
  - early end (--stop_hook module:function): fn(info) -> bool after every policy step, info has step, obs, env, attempt,
    init_state and the record so far; True ends the attempt (ended_by "stop_hook", not a success).
  - E7.1 (GOAL_e71.md section 4): a policy with set_history_arrays(arrays) (contextflow.history.HistoryPolicy, --demo
    history) gets before every attempt, next to set_history, the arrays of the same earlier attempts: per attempt the
    policy's inputs at every policy step (224 x 224 top and wrist image, 8-dim state), the executed actions, attempt,
    branch, success. They are kept in memory only (not in the result file); the record gets "context" (which attempt
    the policy used). Attempt 1 and the no_history branch always get []. Policies without the method: unchanged.

Records per attempt: success, steps (eval_libero's convention), number of policy queries, ended_by, the policy seed,
the end effector at the first gripper-close command, the end-effector path (after the settle steps and after every
policy step), a hash of the scene after set_init_state (model body poses and the simulation state), L1 goal steps /
selection, L2 angle and compensation error; with --save_states 1 the simulation state before every policy step (and
after the last), the policy's and the executed actions, the model XML and the numpy generator state before the reset,
in <out_dir>/task_XX_states/init_YY.npz.
Result: <out_dir>/task_XX.json, header (checkpoint, config, seed formula, render mode = texture colour fix, git
versions of libero_latent and of the model code, argv, host, GPU) and "trials": one line per init state with its
attempts.
"""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import importlib
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

import numpy as np

SUITE_CODE = {"libero_spatial": 1, "libero_object": 2, "libero_goal": 3, "libero_10": 4, "libero_90": 5}
SEED_FORMULA = ("attempt 1: the evaluation's own policy random stream (not re-seeded); attempt k >= 2: "
                "jax.random.key(10_000_000 * SUITE_CODE[suite] + 100_000 * task_id + 100 * init_state + k), "
                "SUITE_CODE libero_spatial 1, libero_object 2, libero_goal 3, libero_10 4, libero_90 5")


def git_describe(path) -> str:
    try:
        r = subprocess.run(["git", "-C", str(path), "describe", "--tags", "--always", "--dirty"], capture_output=True,
                           text=True, timeout=60)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


LL_DIR = pathlib.Path(__file__).resolve().parents[1]
VERSION = git_describe(LL_DIR)


def attempt_seed(suite: str, task_id: int, init_state: int, attempt: int) -> int:
    if not (attempt >= 2 and 0 <= task_id < 100 and 0 <= init_state < 1000 and attempt < 100):
        raise ValueError(f"attempt_seed out of range: {suite} {task_id} {init_state} {attempt}")
    return 10_000_000 * SUITE_CODE[suite] + 100_000 * int(task_id) + 100 * int(init_state) + int(attempt)


# ----------------------------------------------------------------------------------------------------------------------
# policy random numbers and hooks

def policy_rng_get(policy):
    if hasattr(policy, "get_rng_state"):
        return policy.get_rng_state()
    if hasattr(policy, "_rng"):
        return policy._rng
    raise TypeError(f"{type(policy).__name__}: no random state to save (needs _rng or get_rng_state)")


def policy_rng_set(policy, state) -> None:
    if hasattr(policy, "set_rng_state"):
        policy.set_rng_state(state)
    elif hasattr(policy, "_rng"):
        policy._rng = state
    else:
        raise TypeError(f"{type(policy).__name__}: no random state to restore")


def policy_reseed(policy, seed: int) -> None:
    """ContextFlowPolicy keeps jax.random.key(seed) in _rng and splits it at every query."""
    if hasattr(policy, "reseed"):
        policy.reseed(seed)
    elif hasattr(policy, "_rng"):
        import jax

        policy._rng = jax.random.key(int(seed))
    else:
        raise TypeError(f"{type(policy).__name__}: cannot be re-seeded")


def np_state_digest(state) -> str:
    """Short hash of a numpy legacy generator state (np.random.get_state())."""
    h = hashlib.sha1(np.asarray(state[1], dtype=np.uint32).tobytes())
    h.update(np.array([state[2], state[3]], dtype=np.float64).tobytes())
    h.update(np.array([state[4]], dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def scene_digest(env) -> str:
    """Hash of the scene after set_init_state: model body positions / orientations (fixture placement) and the
    flattened simulation state."""
    e = env.env
    h = hashlib.sha1(np.asarray(e.sim.model.body_pos, dtype=np.float64).tobytes())
    h.update(np.asarray(e.sim.model.body_quat, dtype=np.float64).tobytes())
    h.update(np.asarray(e.sim.get_state().flatten(), dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def n_property_initializers(env) -> int | None:
    """Length of LIBERO's object_property_initializers list (None: the env has none, e.g. the fake test env).

    LIBERO's BDDLBaseDomain appends an OpenCloseSampler / TurnOnOffSampler to this list on every hard reset
    (_load_model -> _add_placement_initializer, for every open / close / turnon / turnoff condition in the BDDL :init)
    and never clears it; _reset_internal draws once from np.random for every entry before it places the fixtures. In
    such scenes every reset makes one more draw, so setting the numpy generator back is not enough to get the same
    fixture placement again. The scenes with an open / close / turnon / turnoff condition in the BDDL :init are
    LIBERO-90 tasks 0-5 and 22-39, libero_spatial 4 and libero_10 3, 8, 9."""
    return len(env.env.object_property_initializers) if hasattr(env.env, "object_property_initializers") else None


def truncate_property_initializers(env, n: int | None) -> None:
    """Drop the entries added since the list had length n (the samplers are identical; only their number changes
    the draws). Before attempt k >= 2 this gives the reset the list attempt 1's reset had: the same scene, and after
    the last attempt the same list length as after attempt 1, as in the standard evaluation."""
    if n is not None:
        del env.env.object_property_initializers[n:]


def load_hook(spec: str | None):
    if not spec:
        return None
    mod, _, fn = spec.partition(":")
    if not fn:
        raise ValueError(f"--stop_hook must be module:function, got {spec!r}")
    return getattr(importlib.import_module(mod), fn)


def _r(x, nd: int = 5):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(v, nd) for v in np.asarray(x, dtype=float).tolist()]
    return round(float(x), nd)


# ----------------------------------------------------------------------------------------------------------------------
# options

class Options:
    """The libero_latent arguments (the rest goes to libero_icl.eval_libero)."""

    def __init__(self, attempts: int = 1, save_states: bool = False, branches: bool = False, history: str = "previous",
                 stop_hook: str | None = None, l1_group: str | None = None, l1_instruction: str | None = None,
                 l1_judge: str = "auto", l1_hidden: str = "mod", theta: float | None = None, compensate: bool = False,
                 argv: list[str] | None = None):
        if attempts < 1:
            raise ValueError("--attempts must be >= 1")
        if branches and attempts < 2:
            raise ValueError("--branches needs --attempts >= 2")
        if history not in ("previous", "none"):
            raise ValueError(f"--history {history!r}")
        if (l1_group is None) != (l1_instruction is None):
            raise ValueError("--l1_group and --l1_instruction go together")
        if compensate and theta is None:
            raise ValueError("--compensate needs --theta")
        self.attempts, self.save_states, self.branches, self.history = attempts, save_states, branches, history
        self.stop_hook, self.l1_group, self.l1_instruction = stop_hook, l1_group, l1_instruction
        self.l1_judge, self.l1_hidden, self.theta, self.compensate = l1_judge, l1_hidden, theta, compensate
        self.argv = list(argv or [])

    def as_dict(self) -> dict:
        return {k: v for k, v in vars(self).items() if k != "argv"}


def parse_options(argv: list[str]) -> tuple[Options, list[str]]:
    p = argparse.ArgumentParser(prog="multi_attempt", add_help=False, allow_abbrev=False)
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument("--save_states", type=int, default=0)
    p.add_argument("--branches", type=int, default=0)
    p.add_argument("--history", choices=["previous", "none"], default="previous")
    p.add_argument("--stop_hook", default=None)
    p.add_argument("--l1_group", default=None)
    p.add_argument("--l1_instruction", default=None)
    p.add_argument("--l1_judge", default="auto")
    p.add_argument("--l1_hidden", default="mod")
    p.add_argument("--theta", type=float, default=None)
    p.add_argument("--compensate", type=int, default=0)
    k, rest = p.parse_known_args(argv)
    o = Options(attempts=k.attempts, save_states=bool(k.save_states), branches=bool(k.branches), history=k.history,
                stop_hook=k.stop_hook, l1_group=k.l1_group, l1_instruction=k.l1_instruction, l1_judge=k.l1_judge,
                l1_hidden=k.l1_hidden, theta=k.theta, compensate=bool(k.compensate), argv=argv)
    return o, rest


# ----------------------------------------------------------------------------------------------------------------------
# one attempt

class Task:
    """What every attempt of a task needs (built once per task by run_task)."""

    def __init__(self, env, policy, args, opts: Options, suite_name: str, task_id: int, task, init_states,
                 l1=None, l2=None, stop_fn=None, out_dir: pathlib.Path | None = None):
        from libero_icl import common

        self.common = common
        self.env, self.policy, self.args, self.opts = env, policy, args, opts
        self.suite, self.task_id, self.task, self.init_states = suite_name, task_id, task, init_states
        self.l1, self.l2, self.stop_fn, self.out_dir = l1, l2, stop_fn, out_dir
        self.max_steps = common.MAX_STEPS[suite_name]
        self.prompt = l1.prompt if l1 is not None else task.language
        self.last_arrays = None  # arrays of the last attempt for set_history_arrays (E7.1), None for other policies


def eef_pos(obs) -> list[float]:
    return [float(v) for v in np.asarray(obs["robot0_eef_pos"], dtype=float)]


def run_attempt(T: Task, init_idx: int, attempt: int, seed: int | None, history: list[dict], branch: str | None,
                save: dict | None, history_arrays: list[dict] | None = None) -> dict:
    """One attempt from init state init_idx; the loop of libero_icl.eval_libero.run_task plus the records.

    E7.1: a policy with set_history_arrays gets, before the reset, the arrays of the same earlier attempts as
    set_history (history_arrays, one dict per attempt, see record_arrays); during the attempt the arrays of this one
    are kept in memory (not in the result) and left in T.last_arrays. Other policies: T.last_arrays is None and
    nothing else changes."""
    common, env, policy, args = T.common, T.env, T.policy, T.args
    if seed is not None:
        policy_reseed(policy, seed)
    if hasattr(policy, "set_history"):
        policy.set_history(list(history))
    keep = hasattr(policy, "set_history_arrays")
    if keep:
        policy.set_history_arrays(list(history_arrays or []))
    T.last_arrays = None
    tops, wrists, st_in, act_in = [], [], [], []
    rng_digest = np_state_digest(np.random.get_state())
    env.reset()
    obs = env.set_init_state(T.init_states[init_idx])
    scene = scene_digest(env)
    if T.l2 is not None:
        T.l2.begin(init_idx)
    if T.l1 is not None:
        T.l1.begin(init_idx)
    plan = collections.deque()
    done = False
    success = False
    ended_by = "max_steps"
    t = 0
    t0 = time.time()
    n_infer = 0
    path, first_close = [], None
    prev_cmd = float(common.DUMMY_ACTION[-1])
    comp_err, clip_steps = 0.0, 0
    states, act_exec, act_policy = [], [], []
    rec: dict = {}
    while t < T.max_steps + common.NUM_STEPS_WAIT:
        if t < common.NUM_STEPS_WAIT:
            obs, _, done, _ = env.step(common.DUMMY_ACTION)
            t += 1
            continue
        if t == common.NUM_STEPS_WAIT:
            path.append(eef_pos(obs))
            if T.l1 is not None:
                T.l1.at_start(env)
        image, wrist = common.obs_to_images(obs)
        if t == common.NUM_STEPS_WAIT and min(image.std(), wrist.std()) < 2.0:
            raise RuntimeError(f"blank camera image (std {image.std():.1f}, wrist {wrist.std():.1f}): broken EGL rendering")
        if keep:  # the policy's inputs at this policy step (what infer gets when it is queried)
            tops.append(image)
            wrists.append(wrist)
            st_in.append(common.obs_to_state(obs))
        if not plan:
            actions, _info = policy.infer(image, wrist, common.obs_to_state(obs), T.prompt)
            assert len(actions) >= args.replan_steps, actions.shape
            plan.extend(actions[: args.replan_steps])
            n_infer += 1
        a_policy = plan.popleft()
        a_env = a_policy if T.l2 is None else T.l2.compensate(a_policy)
        step = t - common.NUM_STEPS_WAIT  # eval_libero's "steps" convention
        cmd = float(np.asarray(a_policy, dtype=float)[-1])
        if first_close is None and cmd > 0 and prev_cmd <= 0:  # gripper command goes from open to close
            first_close = {"step": step, "eef": _r(eef_pos(obs))}
        prev_cmd = cmd
        if save is not None:
            states.append(np.array(env.env.sim.get_state().flatten(), dtype=np.float64))
            act_policy.append(np.asarray(a_policy, dtype=np.float64))
        obs, _, done, _ = env.step(a_env.tolist())
        if T.l2 is not None:
            ex = np.asarray(T.l2.last_executed, dtype=np.float64)
            if T.l2.compensating:
                comp_err = max(comp_err, float(np.max(np.abs(ex - np.asarray(a_policy, dtype=np.float64)))))
            clip_steps += int(np.any(np.abs(ex[:3]) > 1.0))
            if save is not None:
                act_exec.append(ex)
        elif save is not None:
            act_exec.append(np.asarray(a_policy, dtype=np.float64))
        if keep:  # executed action, as in the states file
            act_in.append(np.asarray(T.l2.last_executed if T.l2 is not None else a_policy, dtype=np.float64))
        path.append(eef_pos(obs))
        if T.l1 is not None:
            done, success, why = T.l1.check(env, step, bool(done))
            if done:
                ended_by = why
        elif done:
            success, ended_by = True, "success"
        if done:
            break
        if T.stop_fn is not None and T.stop_fn({"step": step, "obs": obs, "env": env, "attempt": attempt,
                                                "init_state": init_idx, "branch": branch, "path": path}):
            ended_by = "stop_hook"
            break
        t += 1
    rec.update({
        "attempt": attempt, "branch": branch, "policy_seed": seed, "history_len": len(history),
        "success": bool(success), "steps": t - common.NUM_STEPS_WAIT, "num_inferences": n_infer,
        "seconds": round(time.time() - t0, 1), "ended_by": ended_by,
        "np_rng_before_reset": rng_digest, "scene": scene, "first_close": first_close,
        "eef_path": [_r(p) for p in path],
    })
    if keep:
        rec["context"] = dict(getattr(policy, "history_info", None) or {})
        T.last_arrays = record_arrays(attempt, branch, bool(success), tops, wrists, st_in, act_in)
    if T.l1 is not None:
        rec["l1"] = T.l1.finish(env)
    if T.l2 is not None:
        rec["l2"] = {"theta_deg": T.l2.theta, "compensate": T.l2.compensating,
                     "max_compensation_error": comp_err if T.l2.compensating else None, "clipped_steps": clip_steps}
    if save is not None:
        tag = f"a{attempt}" if branch is None else f"a{attempt}_{branch}"
        states.append(np.array(env.env.sim.get_state().flatten(), dtype=np.float64))
        save[f"{tag}_states"] = np.stack(states)
        save[f"{tag}_actions_policy"] = np.stack(act_policy) if act_policy else np.zeros((0, 7))
        save[f"{tag}_actions_executed"] = np.stack(act_exec) if act_exec else np.zeros((0, 7))
        rec["num_saved_states"] = len(states)
    return rec


def record_arrays(attempt: int, branch: str | None, success: bool, tops, wrists, states, actions) -> dict:
    """One attempt's arrays for set_history_arrays (contextflow.history's attempt dict): the policy's inputs at every
    policy step (224 x 224 camera images, 8-dim state) and the executed actions."""
    return {"attempt": attempt, "branch": branch, "success": success,
            "top": np.stack(tops) if tops else np.zeros((0, 224, 224, 3), np.uint8),
            "wrist": np.stack(wrists) if wrists else np.zeros((0, 224, 224, 3), np.uint8),
            "state": np.stack(states) if states else np.zeros((0, 8), np.float32),
            "actions": np.stack(actions) if actions else np.zeros((0, 7), np.float64)}


def run_scene(T: Task, init_idx: int) -> dict:
    """All attempts from one init state (see the module docstring for the random-number rules)."""
    K, policy = T.opts.attempts, T.policy
    save = {} if T.opts.save_states else None
    np_before = np.random.get_state()
    n_props = n_property_initializers(T.env)
    if save is not None:
        save["np_rng_before_reset"] = np.asarray(np_before[1], dtype=np.uint32)
        save["np_rng_pos_gauss"] = np.array([np_before[2], np_before[3], np_before[4]], dtype=np.float64)
        save["init_state"] = np.asarray(T.init_states[init_idx], dtype=np.float64)
    a1 = run_attempt(T, init_idx, 1, None, [], None, save, [])
    arr1 = T.last_arrays
    if save is not None:
        save["model_xml"] = np.frombuffer(T.env.env.sim.model.get_xml().encode(), dtype=np.uint8)
    entry = {"init_state": init_idx, "attempts": [a1]}
    if K > 1:
        np_after, rng_after = np.random.get_state(), policy_rng_get(policy)

        def chain(branch, use_history):
            done_attempts, done_arrays = [a1], [arr1]
            for k in range(2, K + 1):
                np.random.set_state(np_before)
                truncate_property_initializers(T.env, n_props)
                hist = done_attempts if use_history else []
                harr = [x for x in done_arrays if x is not None] if use_history else []
                done_attempts.append(run_attempt(T, init_idx, k, attempt_seed(T.suite, T.task_id, init_idx, k), hist,
                                                 branch, save, harr))
                done_arrays.append(T.last_arrays)
            return done_attempts[1:]

        if T.opts.branches:
            entry["branches"] = {"history": chain("history", True), "no_history": chain("no_history", False)}
        else:
            entry["attempts"] += chain(None, T.opts.history == "previous")
        np.random.set_state(np_after)
        policy_rng_set(policy, rng_after)
    if save is not None:
        rel = f"task_{T.task_id:02d}_states/init_{init_idx:02d}.npz"
        path = T.out_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **save)
        tmp.rename(path)
        entry["states_file"] = rel
    return entry


def summary_line(entry: dict) -> str:
    def s(a):
        return "S" if a["success"] else "F"

    out = "".join(s(a) for a in entry["attempts"])
    for b, lst in entry.get("branches", {}).items():
        out += f" {b}:" + "".join(s(a) for a in lst)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# task (replaces libero_icl.eval_libero.run_task)

def build_latent(opts: Options, env, suite_name: str, task_id: int):
    import latent

    l1 = l2 = None
    if opts.l1_group is not None:
        g = latent.resolve_group(opts.l1_group)
        if suite_name != g["suite"] or task_id != g["scene_task_id"]:
            raise ValueError(f"L1 group {g['group']} is evaluated on {g['suite']} task {g['scene_task_id']} "
                             f"({g['scene_task_name']}), not {suite_name} {task_id}")
        l1 = latent.L1Judge(g, opts.l1_instruction, opts.l1_judge, opts.l1_hidden)
    if opts.theta is not None:
        l2 = latent.RotatedActions(env, opts.theta, opts.compensate)
    return l1, l2


def texture_colorspaces(env) -> dict:
    cs = np.asarray(env.env.sim.model._model.tex_colorspace)
    names = {0: "auto", 1: "linear", 2: "srgb"}
    return {names.get(int(k), str(int(k))): int((cs == k).sum()) for k in np.unique(cs)}


def write_result(path: pathlib.Path, header: dict, trials: list[dict]) -> None:
    """JSON with the header indented and one line per init state."""
    head = json.dumps({**header, "trials": None}, indent=1)
    assert head.endswith('"trials": null\n}')
    body = ",\n".join(json.dumps(tr, separators=(",", ":")) for tr in trials)
    text = head[: -len('null\n}')] + "[\n" + body + "\n]\n}\n"
    json.loads(text)  # well-formed
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.rename(path)


def run_task(policy, args, task_id: int, out_path, *, opts: Options, make_env=None, meta: dict | None = None) -> dict:
    from libero_icl import common, eval_libero

    out_path = pathlib.Path(out_path)
    suite = common.get_suite(args.suite)
    task = suite.get_task(task_id)
    init_states = suite.get_task_init_states(task_id)
    env = (make_env or common.make_env)(task, common.LIBERO_ENV_RESOLUTION, seed=args.seed)
    if hasattr(policy, "set_task"):
        policy.set_task(args.suite, task_id)
    l1, l2 = build_latent(opts, env, args.suite, task_id)
    stop_fn = load_hook(opts.stop_hook)
    T = Task(env, policy, args, opts, args.suite, task_id, task, init_states, l1, l2, stop_fn, out_dir=out_path.parent)
    trials = []
    t_task = time.time()
    colorspace = None
    for trial in range(args.num_trials):
        idx = args.init_offset + trial
        entry = run_scene(T, idx)
        cs = texture_colorspaces(env)
        if colorspace is None:
            colorspace = cs
        elif cs != colorspace:
            raise RuntimeError(f"texture colorspaces changed between init states: {colorspace} -> {cs}")
        trials.append(entry)
        a = entry["attempts"]
        print(f"task {task_id:02d} init {idx} {summary_line(entry)} steps={[x['steps'] for x in a]} "
              f"({sum(x['seconds'] for x in a):.0f}s)", flush=True)
    env.close()
    K = opts.attempts
    first = [tr["attempts"][0]["success"] for tr in trials]
    by_k = [sum(tr["attempts"][k]["success"] for tr in trials) for k in range(len(trials[0]["attempts"]))] if trials else []
    render = eval_libero.render_mode() if hasattr(eval_libero, "render_mode") else "unknown"
    header = {
        "suite": args.suite, "task_id": task_id, "task_name": task.name, "task_language": task.language,
        "prompt": T.prompt, "num_trials": len(trials), "init_states": [tr["init_state"] for tr in trials],
        "attempts": K, "num_success": sum(first), "num_success_by_attempt": by_k,
        "num_success_within_k": sum(any(a["success"] for a in tr["attempts"]) for tr in trials),
        "branch_success_by_attempt": None if not opts.branches else {
            b: [sum(tr["branches"][b][k]["success"] for tr in trials) for k in range(K - 1)]
            for b in ("history", "no_history")},
        "seconds": round(time.time() - t_task, 1),
        "policy": args.policy, "config": args.config, "checkpoint": args.checkpoint, "env_seed": args.seed,
        "replan_steps": args.replan_steps, "max_steps": T.max_steps, "num_steps_wait": common.NUM_STEPS_WAIT,
        "seed_formula": SEED_FORMULA, "render": render, "texture_colorspace": colorspace,
        "multi_attempt": opts.as_dict(), "latent_l1": None if l1 is None else l1.info(),
        "latent_l2": None if l2 is None else l2.info(),
        "libero_latent_version": VERSION,
        "model_code": str(pathlib.Path(eval_libero.__file__).resolve().parents[1]),
        "model_code_version": git_describe(pathlib.Path(eval_libero.__file__).resolve().parent),
        "time_utc": time.strftime("%F %T", time.gmtime()), **(meta or {}),
        "args": {k: v for k, v in vars(args).items()},
    }
    write_result(out_path, header, trials)
    return {"num_success": sum(first), "num_trials": len(trials), "seconds": header["seconds"], "task_name": task.name}


# ----------------------------------------------------------------------------------------------------------------------
# patches and entry point

def install(opts: Options, eval_libero, argv: list[str]) -> None:
    meta = {"argv": list(argv), "host": socket.gethostname(),
            "gpu": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID",
                                                   "XLA_PYTHON_CLIENT_MEM_FRACTION")}}
    eval_libero.run_task = functools.partial(run_task, opts=opts, meta=meta)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    opts, rest = parse_options(argv)
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.18")
    from eicl.cf_colorspace_eval import patch_texture_colorspace

    patch_texture_colorspace()
    from libero_icl import eval_libero

    install(opts, eval_libero, ["multi_attempt"] + argv)
    sys.argv = ["multi_attempt"] + rest
    eval_libero.main()


if __name__ == "__main__":
    main()
