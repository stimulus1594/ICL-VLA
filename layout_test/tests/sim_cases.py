"""Simulation cases for tests/test_layout_eval.py, run in worker processes (CPU, no rendering, no model).

Every case builds the LIBERO env of one task the way libero_icl.common.make_env does (bddl file, env.seed(7)), but
without cameras or offscreen renderer (the physics is the same), and replays the eval loop's trial structure:
reset, set_init_state(init_states[i]), 10 settle steps with the dummy action, then (some cases) policy-like steps.
"""

from __future__ import annotations

import pathlib

import numpy as np

NUM_STEPS_WAIT = 10
DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
SEED = 7


def task_and_inits(key: str):
    import layout_eval as L
    from libero.libero import benchmark

    spec = L.SPECS[key]
    suite = benchmark.get_benchmark_dict()[spec["suite"]]()
    return spec, suite.get_task(spec["task_id"]), np.asarray(suite.get_task_init_states(spec["task_id"]))


def make_env(key: str):
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    spec, task, inits = task_and_inits(key)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = ControlEnv(bddl_file_name=str(bddl), has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(SEED)
    return env, spec, inits


def sim_state(env) -> dict:
    e = env.env
    return {"flat": np.array(e.sim.get_state().flatten()), "qpos": np.array(e.sim.data.qpos),
            "qvel": np.array(e.sim.data.qvel), "body_pos": np.array(e.sim.model.body_pos),
            "rng": np.random.get_state()[1].copy(), "rng_pos": np.array([np.random.get_state()[2]])}


def policy_like_actions(trial: int, n: int) -> np.ndarray:
    """Deterministic actions with an open / close gripper pattern (independent generator: no global np.random)."""
    g = np.random.default_rng([99, trial])
    a = np.concatenate([g.uniform(-0.4, 0.4, size=(n, 6)), np.ones((n, 1))], axis=1)
    a[: n // 3, 6], a[n // 3: 2 * n // 3, 6], a[2 * n // 3:, 6] = -1.0, 0.8, -0.7
    return a


def case_bitwise(key: str, wrapped: bool, n_trials: int = 50, n_stepped: int = 4, n_steps: int = 30) -> dict:
    """Run the eval loop's trial structure with or without the --perturb none wrapper; return the simulation state
    after every set_init_state, and after every step of the first n_stepped trials, plus the returned observations."""
    import layout_eval as L

    env, spec, inits = make_env(key)
    rec = L.LayoutRecorder(env, "none", spec["suite"], spec["task_id"], None, init_states=inits) if wrapped else None
    after_set, after_step, obs_set, step_ret = [], [], [], []
    for trial in range(n_trials):
        env.reset()
        obs = env.set_init_state(inits[trial])
        after_set.append(sim_state(env))
        obs_set.append({k: np.array(v) for k, v in obs.items()})
        if trial < n_stepped:
            seq = [DUMMY_ACTION] * NUM_STEPS_WAIT + list(policy_like_actions(trial, n_steps))
            for a in seq:
                o, r, d, _ = env.step(list(a))
                after_step.append(sim_state(env))
                step_ret.append(({k: np.array(v) for k, v in o.items()}, float(r), bool(d)))
    trials = None
    if rec is not None:
        rec.finish_trial()
        trials = rec.trials
    env.close()
    return {"after_set": after_set, "after_step": after_step, "obs_set": obs_set, "step_ret": step_ret,
            "trials": trials}


def case_plans(key: str) -> dict:
    """Scenes of all init states (raw env, no wrapper) and the plans of every perturbation of the task."""
    import layout_eval as L

    env, spec, inits = make_env(key)
    perturbs = ["shift5", "shift10"] + (["swap"] if spec["swap"] else [])
    out = {"perturbs": perturbs, "plans": {p: [] for p in perturbs}, "scenes": []}
    for i in range(len(inits)):
        env.reset()
        env.set_init_state(inits[i])
        sc = L.scene(env)
        out["scenes"].append({"pos": sc["pos"], "quat": sc["quat"], "foot": sc["foot"], "region": sc["region"],
                              "table": sc["table"]})
        for p in perturbs:
            out["plans"][p].append(L.plan(spec, p, i, sc, lambda mv: L.settle(env, mv, NUM_STEPS_WAIT)))
    env.close()
    return out


def case_settle(key: str, perturb: str) -> dict:
    """Perturb through LayoutRecorder at set_init_state, then the 10 settle steps; positions / orientations of every
    movable object before (unperturbed init state), right after the perturbation and after settling, and the goal
    predicates of the suite after settling (On bowl cookies for S1)."""
    import layout_eval as L

    env, spec, inits = make_env(key)
    rec = L.LayoutRecorder(env, perturb, spec["suite"], spec["task_id"], None, init_states=inits)
    out = []
    for i in range(len(inits)):
        env.reset()
        env.set_init_state(inits[i])
        names = L.movable_names(env)
        after_set = {n: L.body_pos(env, n) for n in names}
        for _ in range(NUM_STEPS_WAIT):
            env.step(DUMMY_ACTION)
        r = {"trial": dict(rec.cur), "after_set": after_set,
             "settled": {n: L.body_pos(env, n) for n in names}, "quat_settled": {n: L.body_quat(env, n) for n in names}}
        if key == "S1":
            r["bowl_on_cookies"] = bool(env.env._eval_predicate(["on", "akita_black_bowl_1", "cookies_1"]))
        out.append(r)
    rec.finish_trial()
    env.close()
    return {"key": key, "perturb": perturb, "trials": out}


def case_predicates(key: str) -> dict:
    """The goal predicates the recorder uses, evaluated on the init state, and after putting another object where the
    goal holds: the swap partner (Object) dropped above the basket, the other bowl (Spatial) above the plate."""
    import layout_eval as L

    env, spec, inits = make_env(key)
    rec = L.LayoutRecorder(env, "none", spec["suite"], spec["task_id"], None, init_states=inits)
    env.reset()
    env.set_init_state(inits[0])
    preds = rec._predicates()
    before = {n: bool(env.env._eval_predicate(p)) for n, p in preds.items()}
    mover = spec["swap"] or "akita_black_bowl_2"
    dest = "basket_1" if spec["swap"] else "plate_1"
    e = env.env
    j = e.objects_dict[mover].joints[-1]
    q = np.array(e.sim.data.get_joint_qpos(j))
    q[:3] = L.body_pos(env, dest) + np.array([0.0, 0.0, 0.12])
    e.sim.data.set_joint_qpos(j, q)
    e.sim.data.set_joint_qvel(j, np.zeros(6))
    e.sim.forward()
    for _ in range(60):
        env.step(DUMMY_ACTION)
    after = {n: bool(env.env._eval_predicate(p)) for n, p in preds.items()}
    rec.finish_trial()
    env.close()
    return {"preds": preds, "before": before, "after": after, "mover": mover}


def case_gripper(key: str) -> dict:
    """Finger opening under the dummy action, then +1 (close) and -1 (open) commands; the recorder's close record for
    a sequence with a known open -> close switch."""
    import layout_eval as L

    env, spec, inits = make_env(key)
    rec = L.LayoutRecorder(env, "none", spec["suite"], spec["task_id"], None, init_states=inits)
    env.reset()
    env.set_init_state(inits[0])
    for _ in range(NUM_STEPS_WAIT):
        env.step(DUMMY_ACTION)
    seq = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]] * 7 + [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * 10 + \
          [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]] * 10 + [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * 3
    opening, eef = [], []
    for a in seq:
        eef.append(np.array(env.env.sim.data.site_xpos[env.env.robots[0].eef_site_id]))
        env.step(a)
        opening.append(rec._finger_opening())
    rec.finish_trial()
    env.close()
    return {"opening": opening, "eef_before_step": eef, "trial": rec.trials[-1], "seq": seq}
