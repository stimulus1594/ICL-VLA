"""layout_test (GOAL.md sections 4 and 5): LIBERO closed-loop evaluation with the evaluated task's objects moved.

  python -m layout_eval --perturb <none|shift5|shift10|swap> <the arguments of libero_icl.eval_libero>

Like eicl.cf_colorspace_eval this wraps the unchanged eval script of the model code on PYTHONPATH (layout_test/code_cf
at demo_swap_m1 or layout_test/code_vid at video_icl_m2; nothing of it is modified):
  1. eicl.cf_colorspace_eval.patch_texture_colorspace(): every task is rendered with the training data's texture colours;
  2. libero_icl.common.make_env is replaced by a function that wraps the env it returns (instance attributes):
     - set_init_state(state): the original, then the perturbation (env.env.sim.data.set_joint_qpos of the moved objects'
       free joints, sim.forward(), and the observation regenerated the way LIBERO's regenerate_obs_from_state does);
       with --perturb none the simulation is not touched;
     - step(action): the original; around it the records of section 4 are read from the simulation (read only);
     - reset() / close(): finish the trial record; close() writes <out_dir>/task_XX.layout.json (before the original
       script writes task_XX.json);
  3. libero_icl.eval_libero.run_task gets args.perturb and args.layout_eval (git describe of this repository) before it
     runs, so the task_XX.json written by the original script names both under "args";
  4. libero_icl.eval_libero.main() with the remaining arguments.

Perturbations (section 4). Object tasks: the target object is moved 5 / 10 cm, or swaps its xy with a named object (each
keeps its own height and orientation). Spatial tasks: the target bowl and its reference object (S1 cookie box, S2 plate)
are moved together 5 / 10 cm; no swap. The direction is one of 8 (every 45 degrees): the start direction comes from a
fixed random generator seeded with the init-state number (np.random.default_rng([DIRECTION_SEED, init_state]), never the
global np.random, which LIBERO's reset uses), then the directions are tried counter-clockwise and the first one that
meets the spacing rule is used:
  - every moved object's centre is at least MIN_CENTER_DIST (8 cm) from every other movable object's centre;
  - size adjustment: the footprint boxes (world xy bounding boxes of the collision geoms) of the moved objects keep at
    least MIN_FOOTPRINT_GAP (1 cm) from those of every other movable object and fixture (8 cm between centres is not
    enough for the plate, bowls, cookie box or basket, which are 6-17 cm wide);
  - every moved object's centre stays inside the bounding box of the bddl placement regions on the workspace (table /
    floor), without the regions that place fixtures (cabinet, stove), and (tabletop) its footprint stays on the table.
  - settle check (dry run of the 10 settle steps on a copy of the simulation data, robot held still): every moved
    object ends within 1 cm of where it settles without the perturbation plus the displacement, at the same height,
    turned less than 30 degrees, and the other objects end where they settle anyway (in S2 the plate pushes the bowl
    up to 10 cm during the settle steps of some init states; a displacement must not change that push).
If no direction meets the rule, the one with the largest spacing margin is used and condition_met is false.
The target's "old" place is where it settles without the perturbation (the dry run), its "new" place where it settled.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import socket
import subprocess
import sys
import time

import numpy as np

PERTURBS = {"none": None, "shift5": 0.05, "shift10": 0.10, "swap": None}
MIN_CENTER_DIST = 0.08  # m, GOAL.md section 4
MIN_FOOTPRINT_GAP = 0.01  # m, size adjustment of the 8 cm rule (see module docstring)
LIFT_THRESHOLD = 0.05  # m, "lifted" (section 4)
SETTLE_TOL = 0.01  # m, settle check: moved objects end within 1 cm of (unperturbed settled place + displacement)
MAX_ROTATION_DEG = 30.0  # settle check: no moved object turns more than this from its init-state orientation
DIRECTION_SEED = 0
N_DIRECTIONS = 8

# The six tasks of GOAL.md section 1. group: objects moved by shift5 / shift10; swap: the object the target swaps with.
SPECS = {
    "S1": {"suite": "libero_spatial", "task_id": 3, "target": "akita_black_bowl_1",
           "group": ["akita_black_bowl_1", "cookies_1"], "reference": "cookies_1", "swap": None},
    "S2": {"suite": "libero_spatial", "task_id": 8, "target": "akita_black_bowl_1",
           "group": ["akita_black_bowl_1", "plate_1"], "reference": "plate_1", "swap": None},
    "O1": {"suite": "libero_object", "task_id": 7, "target": "milk_1", "group": ["milk_1"], "reference": None,
           "swap": "tomato_sauce_1"},
    "O2": {"suite": "libero_object", "task_id": 5, "target": "tomato_sauce_1", "group": ["tomato_sauce_1"],
           "reference": None, "swap": "milk_1"},
    "TO1": {"suite": "libero_object", "task_id": 9, "target": "orange_juice_1", "group": ["orange_juice_1"],
            "reference": None, "swap": "ketchup_1"},
    "TO2": {"suite": "libero_object", "task_id": 4, "target": "ketchup_1", "group": ["ketchup_1"], "reference": None,
            "swap": "milk_1"},
}
TASK_KEY = {(v["suite"], v["task_id"]): k for k, v in SPECS.items()}
BASKET_REGION = "basket_1_contain_region"


def git_describe(path) -> str:
    try:
        r = subprocess.run(["git", "-C", str(path), "describe", "--tags", "--always", "--dirty"], capture_output=True,
                           text=True, timeout=60)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


VERSION = git_describe(pathlib.Path(__file__).resolve().parent)


def _r(x, nd: int = 5):
    """JSON-friendly rounding of floats / arrays."""
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(v, nd) for v in np.asarray(x, dtype=float).tolist()]
    return round(float(x), nd)


# ----------------------------------------------------------------------------------------------------------------------
# scene geometry (read only)

def movable_names(env) -> list[str]:
    return list(env.env.objects_dict)


def body_pos(env, name: str) -> np.ndarray:
    e = env.env
    return np.array(e.sim.data.body_xpos[e.obj_body_id[name]], dtype=float)


def body_quat(env, name: str) -> np.ndarray:
    e = env.env
    return np.array(e.sim.data.body_xquat[e.obj_body_id[name]], dtype=float)


def footprints(env, names, data=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """World xy bounding box (lo, hi) of the collision geoms of each named object / fixture (its root body and every
    body below it), from the env's simulation data or the given MjData."""
    e = env.env
    m, d = e.sim.model._model, (e.sim.data._data if data is None else data)
    roots = {}
    for n in names:
        obj = e.objects_dict.get(n) or e.fixtures_dict.get(n)
        roots[int(m.body(obj.root_body).id)] = n
    owner = [None] * m.nbody  # MuJoCo numbers a body after its parent
    for b in range(1, m.nbody):
        owner[b] = roots.get(b, owner[m.body_parentid[b]])
    coll = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    lo, hi = {}, {}
    for g in np.nonzero(coll)[0]:
        n = owner[m.geom_bodyid[g]]
        if n is None:
            continue
        R = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
        h = np.abs(R) @ m.geom_aabb[g, 3:]
        lo[n] = np.minimum(lo.get(n, c - h), c - h)
        hi[n] = np.maximum(hi.get(n, c + h), c + h)
    missing = [n for n in names if n not in lo]
    assert not missing, f"no collision geoms for {missing}"
    return {n: (lo[n][:2].copy(), hi[n][:2].copy()) for n in names}


def box_gap(a, b) -> float:
    """Distance between two xy boxes (lo, hi); negative = overlap depth along the less-overlapping axis."""
    dx = max(b[0][0] - a[1][0], a[0][0] - b[1][0])
    dy = max(b[0][1] - a[1][1], a[0][1] - b[1][1])
    if dx < 0 and dy < 0:
        return float(max(dx, dy))
    return float(math.hypot(max(dx, 0.0), max(dy, 0.0)))


def region_box(env) -> tuple[float, float, float, float]:
    """(x_min, y_min, x_max, y_max) of the bddl placement regions on the workspace, without fixture placements."""
    e = env.env
    pp = e.parsed_problem
    fixture_regions = {st[2] for st in pp["initial_state"] if st[0] == "on" and st[1] in e.fixtures_dict}
    rs = np.array([v["ranges"][0] for k, v in pp["regions"].items()
                   if v["ranges"] and v["target"] == e.workspace_name and k not in fixture_regions], dtype=float)
    return (float(rs[:, 0].min()), float(rs[:, 1].min()), float(rs[:, 2].max()), float(rs[:, 3].max()))


def table_box(env):
    """(x_min, y_min, x_max, y_max) of the table top, or None for the floor scenes (LIBERO-Object has no table)."""
    e = env.env
    size, off = getattr(e, "table_full_size", None), getattr(e, "table_offset", None)
    if size is None or off is None:
        return None
    return (off[0] - size[0] / 2, off[1] - size[1] / 2, off[0] + size[0] / 2, off[1] + size[1] / 2)


def scene(env) -> dict:
    names = movable_names(env)
    fixtures = list(env.env.fixtures_dict)
    return {"names": names, "fixtures": fixtures, "pos": {n: body_pos(env, n) for n in names},
            "quat": {n: body_quat(env, n) for n in names}, "foot": footprints(env, names + fixtures),
            "region": region_box(env), "table": table_box(env)}


def quat_angle_deg(q1, q2) -> float:
    """Rotation angle between two unit quaternions (any convention), degrees."""
    c = abs(float(np.dot(q1, q2)) / (np.linalg.norm(q1) * np.linalg.norm(q2)))
    return math.degrees(2 * math.acos(min(1.0, c)))


def quat_to_mat(q) -> np.ndarray:
    """Rotation matrix of a (w, x, y, z) quaternion (MuJoCo's convention)."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def tilt_deg(q1, q2) -> float:
    """How far the object tipped between two orientations: angle between the world up axis seen in the body frame
    before and after (a pure yaw gives 0), degrees."""
    u1, u2 = quat_to_mat(q1).T[:, 2], quat_to_mat(q2).T[:, 2]
    return math.degrees(math.acos(float(np.clip(np.dot(u1, u2), -1.0, 1.0))))


# ----------------------------------------------------------------------------------------------------------------------
# perturbation planning (pure: only the scene dict and the init-state number)

def start_direction(init_state: int) -> int:
    return int(np.random.default_rng([DIRECTION_SEED, int(init_state)]).integers(N_DIRECTIONS))


def spacing(sc: dict, moves: dict[str, np.ndarray]) -> dict:
    """Spacing of the moved objects at their new places: min centre distance to the other movable objects, min
    footprint gap to the other movable objects and fixtures, inside the region box / on the table."""
    moved = list(moves)
    others = [n for n in sc["names"] if n not in moves]
    cd, cd_who, gap, gap_who = math.inf, None, math.inf, None
    for a in moved:
        p = sc["pos"][a][:2] + moves[a]
        lo, hi = sc["foot"][a][0] + moves[a], sc["foot"][a][1] + moves[a]
        for b in others:
            dist = float(np.linalg.norm(p - sc["pos"][b][:2]))
            if dist < cd:
                cd, cd_who = dist, b
        for b in others + sc["fixtures"]:
            g = box_gap((lo, hi), sc["foot"][b])
            if g < gap:
                gap, gap_who = g, b
    rx0, ry0, rx1, ry1 = sc["region"]
    in_range = all(rx0 <= sc["pos"][a][0] + moves[a][0] <= rx1 and ry0 <= sc["pos"][a][1] + moves[a][1] <= ry1
                   for a in moved)
    on_table = None
    if sc["table"] is not None:
        tx0, ty0, tx1, ty1 = sc["table"]
        on_table = all(tx0 <= sc["foot"][a][0][0] + moves[a][0] and sc["foot"][a][1][0] + moves[a][0] <= tx1
                       and ty0 <= sc["foot"][a][0][1] + moves[a][1] and sc["foot"][a][1][1] + moves[a][1] <= ty1
                       for a in moved)
    ok = in_range and on_table is not False and cd >= MIN_CENTER_DIST and gap >= MIN_FOOTPRINT_GAP
    return {"min_center_dist": cd, "min_center_dist_object": cd_who, "min_footprint_gap": gap,
            "min_footprint_gap_object": gap_who, "in_range": in_range, "on_table": on_table, "ok": ok}


def plan(spec: dict, perturb: str, init_state: int, sc: dict, settle_fn=None) -> dict:
    """The displacement of every moved object for this perturbation and init state, with the spacing it leaves.
    settle_fn(moves) -> settled {object: (position, quaternion)} (a dry run, see settle()); with it a direction also has
    to pass settle_check, and the unperturbed scene's settled places are returned (base_settled_xy)."""
    if perturb not in PERTURBS:
        raise ValueError(f"unknown perturbation {perturb!r}")
    out = {"perturb": perturb, "moves": {}, "direction_start": None, "direction": None, "angle_deg": None,
           "distance_m": None, "directions_tried": 0, "condition_met": None, "fallback": False, "swap": None,
           "settle": None, "tried": [], "base_settled_xy": None}
    if perturb == "none":
        out["spacing"] = spacing(sc, {spec["target"]: np.zeros(2)})  # how much room the target has in place
        return out
    base = settle_fn({}) if settle_fn is not None else None
    if base is not None:
        out["base_settled_xy"] = {n: v[0][:2].copy() for n, v in base.items()}

    def judge(k, moves):
        sp = spacing(sc, moves)
        st = settle_check(sc, base, settle_fn(moves), moves) if sp["ok"] and settle_fn is not None else None
        ok = sp["ok"] and (st is None or st["ok"])
        out["tried"].append({"direction": k, "spacing_ok": sp["ok"], "settle_ok": None if st is None else st["ok"],
                             "min_center_dist": sp["min_center_dist"], "min_footprint_gap": sp["min_footprint_gap"],
                             "settle_err_xy": None if st is None else st["err_xy"],
                             "settle_err_unmoved": None if st is None else st["err_unmoved"]})
        return ok, sp, st

    if perturb == "swap":
        if spec["swap"] is None:
            raise ValueError(f"swap is not defined for {spec['suite']} task {spec['task_id']}")
        t, o = spec["target"], spec["swap"]
        d = sc["pos"][o][:2] - sc["pos"][t][:2]
        moves = {t: d, o: -d}
        ok, sp, st = judge(None, moves)
        out.update(moves=moves, swap=[t, o], distance_m=float(np.linalg.norm(d)), spacing=sp, settle=st,
                   condition_met=ok, directions_tried=1)
        return out
    dist = PERTURBS[perturb]
    s = start_direction(init_state)
    cands = []
    for i in range(N_DIRECTIONS):
        k = (s + i) % N_DIRECTIONS
        a = 2 * math.pi * k / N_DIRECTIONS
        dv = dist * np.array([math.cos(a), math.sin(a)])
        moves = {n: dv for n in spec["group"]}
        ok, sp, st = judge(k, moves)
        cands.append((k, moves, sp, st, ok))
        if ok:
            break
    k, moves, sp, st, ok = cands[-1]
    if not ok:  # fallback: largest spacing margin, preferring directions inside the region box / on the table
        def margin(c):
            q = c[2]
            inside = q["in_range"] and q["on_table"] is not False
            return (inside, min(q["min_center_dist"] - MIN_CENTER_DIST, q["min_footprint_gap"] - MIN_FOOTPRINT_GAP))
        k, moves, sp, st, ok = max(cands, key=margin)
        if st is None and settle_fn is not None:
            st = settle_check(sc, base, settle_fn(moves), moves)
        out["fallback"] = True
    out.update(moves=moves, direction_start=s, direction=k, angle_deg=360.0 * k / N_DIRECTIONS, distance_m=dist,
               directions_tried=len(cands), spacing=sp, settle=st, condition_met=ok)
    return out


def apply_moves(env, moves: dict[str, np.ndarray]) -> None:
    """Move objects horizontally by the given xy displacements (height and orientation kept) with set_joint_qpos on
    their free joints, the way LIBERO places movable objects, then sim.forward()."""
    e = env.env
    for n, d in moves.items():
        j = e.objects_dict[n].joints[-1]
        q = np.array(e.sim.data.get_joint_qpos(j), dtype=float)
        q[:2] += d
        e.sim.data.set_joint_qpos(j, q)
    e.sim.forward()


def settle(env, moves: dict[str, np.ndarray], n_steps: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Dry run on a copy of the simulation data (the env's own data is not touched): the moved objects shifted as
    apply_moves would, then the physics of n_steps control steps (the eval loop's settle steps) with the robot's arm
    and finger joints held still (they are far from the objects). -> {movable object: (position, quaternion)}."""
    import mujoco

    e = env.env
    m = e.sim.model._model
    d = mujoco.MjData(m)
    mujoco.mj_copyData(d, m, e.sim.data._data)
    for n, dv in moves.items():
        adr = int(m.jnt_qposadr[m.joint(e.objects_dict[n].joints[-1]).id])
        d.qpos[adr:adr + 2] += dv
    mujoco.mj_forward(m, d)
    r = e.robots[0]
    joints = [m.joint(j).id for j in list(r.robot_joints) + list(r.gripper.joints)]
    qa, va = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
    hold = d.qpos[qa].copy()
    for _ in range(int(round(e.control_timestep / e.model_timestep)) * n_steps):
        d.qpos[qa] = hold
        d.qvel[va] = 0.0
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    return {n: (d.xpos[e.obj_body_id[n]].copy(), d.xquat[e.obj_body_id[n]].copy()) for n in e.objects_dict}


def settle_check(sc: dict, base: dict, res: dict, moves: dict[str, np.ndarray]) -> dict:
    """Did the dry run of the perturbed scene (res) end where the perturbation says, compared with the dry run of the
    unperturbed scene (base): moved objects at their unperturbed settled xy + displacement and height, turned less than
    MAX_ROTATION_DEG from the init state; the other objects where they settle anyway."""
    err_xy = max(float(np.linalg.norm(res[n][0][:2] - (base[n][0][:2] + moves[n]))) for n in moves)
    err_z = max(abs(float(res[n][0][2] - base[n][0][2])) for n in moves)
    rot = max(quat_angle_deg(sc["quat"][n], res[n][1]) for n in moves)
    others = [n for n in res if n not in moves]
    err_other = max((float(np.linalg.norm(res[n][0] - base[n][0])) for n in others), default=0.0)
    ok = err_xy < SETTLE_TOL and err_z < SETTLE_TOL and rot < MAX_ROTATION_DEG and err_other < SETTLE_TOL
    return {"ok": ok, "err_xy": err_xy, "err_z": err_z, "rotation_deg": rot, "err_unmoved": err_other,
            "predicted_xy": {n: res[n][0][:2].copy() for n in moves}}


# ----------------------------------------------------------------------------------------------------------------------
# per-trial records

class LayoutRecorder:
    """Wraps one LIBERO env: perturbs at set_init_state, records each trial (section 4), writes task_XX.layout.json."""

    def __init__(self, env, perturb: str, suite: str, task_id: int, out_path=None, *, num_steps_wait: int = 10,
                 dummy_gripper: float = -1.0, init_states=None, meta: dict | None = None):
        self.env, self.perturb, self.suite, self.task_id = env, perturb, suite, task_id
        self.key = TASK_KEY.get((suite, task_id))
        if self.key is None and perturb != "none":
            raise ValueError(f"no perturbation spec for {suite} task {task_id}")
        self.spec = SPECS.get(self.key)
        self.out_path = None if out_path is None else pathlib.Path(out_path)
        self.num_steps_wait, self.dummy_gripper = num_steps_wait, dummy_gripper
        if init_states is None:
            from libero.libero import benchmark

            init_states = benchmark.get_benchmark_dict()[suite]().get_task_init_states(task_id)
        self.init_states = np.asarray(init_states)
        self.meta = dict(meta or {})
        self.trials: list[dict] = []
        self.cur: dict | None = None
        self.texture_colorspace = None
        self._orig = {k: getattr(env, k) for k in ("set_init_state", "step", "reset", "close")}
        env.set_init_state, env.step, env.reset, env.close = self.set_init_state, self.step, self.reset, self.close
        env.layout_recorder = self

    # -- the four wrapped methods
    def set_init_state(self, init_state):
        self.finish_trial()
        obs = self._orig["set_init_state"](init_state)
        idx = [i for i, s in enumerate(self.init_states) if np.array_equal(s, np.asarray(init_state))]
        if len(idx) != 1:
            raise RuntimeError(f"init state not found once among the task's {len(self.init_states)} init states")
        idx = idx[0]
        self._check_render()
        sc = scene(self.env)
        settle_fn = None if self.perturb == "none" else (lambda mv: settle(self.env, mv, self.num_steps_wait))
        p = plan(self.spec, self.perturb, idx, sc, settle_fn) if self.spec else {"perturb": "none", "moves": {}}
        if p["moves"]:
            apply_moves(self.env, p["moves"])
            e = self.env
            e.check_success()  # the rest of LIBERO's regenerate_obs_from_state after its sim.forward()
            e._post_process()
            e._update_observables(force=True)
            obs = e.env._get_observations()
        self.cur = self._new_trial(idx, sc, p)
        return obs

    def step(self, action):
        self._before_step(action)
        ret = self._orig["step"](action)
        self._after_step(ret)
        return ret

    def reset(self, *a, **k):
        self.finish_trial()
        return self._orig["reset"](*a, **k)

    def close(self, *a, **k):
        self.finish_trial()
        if self.out_path is not None:
            self.write()
        return self._orig["close"](*a, **k)

    # -- records
    def _check_render(self):
        cs = np.asarray(self.env.env.sim.model._model.tex_colorspace)
        names = {0: "auto", 1: "linear", 2: "srgb"}
        hist = {names.get(int(k), str(int(k))): int((cs == k).sum()) for k in np.unique(cs)}
        if self.texture_colorspace is None:
            self.texture_colorspace = hist
        elif hist != self.texture_colorspace:
            raise RuntimeError(f"texture colorspaces changed between trials: {self.texture_colorspace} -> {hist}")

    def _new_trial(self, idx: int, sc: dict, p: dict) -> dict:
        spec = self.spec or {}
        moved = {n: {"xy_before": _r(sc["pos"][n][:2]), "xy_set": _r(sc["pos"][n][:2] + d), "displacement": _r(d)}
                 for n, d in p["moves"].items()}

        def rnd(dct):
            return None if dct is None else {k: (_r(v) if isinstance(v, (float, np.ndarray)) else v) for k, v in dct.items()}

        st = p.get("settle")
        base = p.get("base_settled_xy")
        return {
            "init_state": idx, "perturb": self.perturb,
            "direction_start": p.get("direction_start"), "direction": p.get("direction"), "angle_deg": p.get("angle_deg"),
            "distance_m": _r(p.get("distance_m")), "directions_tried": p.get("directions_tried"),
            "condition_met": p.get("condition_met"), "fallback": p.get("fallback"), "swap": p.get("swap"),
            "spacing": rnd(p.get("spacing")),
            "settle_check": None if st is None else {**rnd({k: v for k, v in st.items() if k != "predicted_xy"}),
                                                     "predicted_xy": {n: _r(v) for n, v in st["predicted_xy"].items()}},
            "tried": [rnd(t) for t in p.get("tried", [])],
            "moved": moved,
            "target": spec.get("target"), "reference": spec.get("reference"),
            "partner": p["swap"][1] if p.get("swap") else None,
            "pos_before": {n: _r(v) for n, v in sc["pos"].items()},
            "quat_before": {n: _r(v) for n, v in sc["quat"].items()},
            # where every object settles without the perturbation (dry run); for none: the settled places themselves
            "unperturbed_settled_xy": None if base is None else {n: _r(v) for n, v in base.items()},
            # filled in by the step records
            "pos_settled": None, "quat_settled": None, "rotation_deg": None, "tilt_deg": None,
            "target_xy_old": None, "target_xy_new": None,
            "first_close": None, "num_close_events": 0, "max_lift": None, "lifted": None,
            "goal_predicates": None, "policy_steps": 0, "done": False,
            "_n": 0, "_prev_cmd": self.dummy_gripper, "_z0": None, "_close_watch": 0,
        }

    def _predicates(self) -> dict[str, list]:
        """Per object, the goal of this suite applied to it: in the basket (Object), on the plate (Spatial bowls)."""
        names = movable_names(self.env)
        if "basket_1" in names:
            return {n: ["in", n, BASKET_REGION] for n in names if n != "basket_1"}
        if "plate_1" in names:
            return {n: ["on", n, "plate_1"] for n in names if n.startswith("akita_black_bowl")}
        return {}

    def _before_step(self, action):
        c = self.cur
        if c is None:
            return
        c["_n"] += 1
        if c["_n"] <= self.num_steps_wait:
            return
        env = self.env
        names = movable_names(env)
        if c["_z0"] is None:  # first policy step: positions after the settle steps
            pos = {n: body_pos(env, n) for n in names}
            quat = {n: body_quat(env, n) for n in names}
            c["_z0"] = {n: float(pos[n][2]) for n in names}
            c["pos_settled"] = {n: _r(v) for n, v in pos.items()}
            c["quat_settled"] = {n: _r(v) for n, v in quat.items()}
            qb = {n: np.asarray(v) for n, v in c["quat_before"].items()}
            c["rotation_deg"] = {n: round(quat_angle_deg(qb[n], quat[n]), 3) for n in names}
            c["tilt_deg"] = {n: round(tilt_deg(qb[n], quat[n]), 3) for n in names}
            c["max_lift"] = dict.fromkeys(names, 0.0)
            c["goal_predicates"] = {n: {"predicate": p, "first_step": None, "at_end": None}
                                    for n, p in self._predicates().items()}
            c["_settled_xy"] = {n: pos[n][:2] for n in names}
            tgt = c["target"]
            if tgt:
                base = c["unperturbed_settled_xy"]
                c["_old_xy"] = np.asarray(base[tgt]) if base is not None else pos[tgt][:2].copy()
                c["target_xy_old"], c["target_xy_new"] = _r(c["_old_xy"]), _r(pos[tgt][:2])
        step = c["_n"] - self.num_steps_wait - 1  # same convention as eval_libero's "steps"
        cmd = float(np.asarray(action, dtype=float)[-1])
        if cmd > 0 and c["_prev_cmd"] <= 0:  # gripper command goes from open to close (robosuite: sign(action))
            c["num_close_events"] += 1
            if c["first_close"] is None:
                e = env.env
                eef = np.array(e.sim.data.site_xpos[e.robots[0].eef_site_id], dtype=float)
                tgt = c["target"]
                old = c["_old_xy"] if tgt else None  # where the target settles without the perturbation
                new = c["_settled_xy"][tgt] if tgt else None  # where it settled
                now = {n: body_pos(env, n)[:2] for n in names}
                d_now = {n: float(np.linalg.norm(eef[:2] - v)) for n, v in now.items()}
                c["first_close"] = {
                    "step": step, "command": round(cmd, 4), "eef_xyz": _r(eef),
                    "dist_target_old": None if old is None else _r(np.linalg.norm(eef[:2] - old)),
                    "dist_target_new": None if new is None else _r(np.linalg.norm(eef[:2] - new)),
                    "dist_objects_now": {n: _r(v) for n, v in d_now.items()},
                    "nearest_object_now": min(d_now, key=d_now.get),
                    "finger_opening": _r(self._finger_opening()), "finger_opening_min_next10": None,
                }
                c["_close_watch"] = 10
        c["_prev_cmd"] = cmd

    def _after_step(self, ret):
        c = self.cur
        if c is None or c["_n"] <= self.num_steps_wait:
            return
        env = self.env
        step = c["_n"] - self.num_steps_wait - 1
        c["policy_steps"] += 1
        c["done"] = bool(ret[2])
        for n, z0 in c["_z0"].items():
            c["max_lift"][n] = max(c["max_lift"][n], float(body_pos(env, n)[2]) - z0)
        for n, g in c["goal_predicates"].items():
            if g["first_step"] is None and env.env._eval_predicate(g["predicate"]):
                g["first_step"] = step
        if c["_close_watch"] > 0:
            f = self._finger_opening()
            fc = c["first_close"]
            fc["finger_opening_min_next10"] = _r(f if fc["finger_opening_min_next10"] is None
                                                 else min(f, fc["finger_opening_min_next10"]))
            c["_close_watch"] -= 1

    def _finger_opening(self) -> float:
        e = self.env.env
        j = e.robots[0].gripper.joints
        return float(e.sim.data.get_joint_qpos(j[0]) - e.sim.data.get_joint_qpos(j[1]))

    def finish_trial(self):
        c = self.cur
        if c is None:
            return
        self.cur = None
        if c["goal_predicates"] is not None:
            for g in c["goal_predicates"].values():
                g["at_end"] = bool(self.env.env._eval_predicate(g["predicate"]))
        if c["max_lift"] is not None:
            c["lifted"] = sorted(n for n, v in c["max_lift"].items() if v > LIFT_THRESHOLD)
            c["max_lift"] = {n: _r(v) for n, v in c["max_lift"].items()}
        if c["partner"]:
            g = (c["goal_predicates"] or {}).get(c["partner"])
            c["swap_partner_in_basket"] = None if g is None else g["first_step"] is not None
            c["swap_partner_in_basket_step"] = None if g is None else g["first_step"]
        for k in [k for k in c if k.startswith("_")]:
            del c[k]
        self.trials.append(c)

    def result(self) -> dict:
        spec = self.spec or {}
        return {
            "suite": self.suite, "task_id": self.task_id, "task_key": self.key, "perturb": self.perturb,
            "layout_eval": VERSION, "spec": spec,
            "rules": {"min_center_dist": MIN_CENTER_DIST, "min_footprint_gap": MIN_FOOTPRINT_GAP,
                      "lift_threshold": LIFT_THRESHOLD, "direction_seed": DIRECTION_SEED, "n_directions": N_DIRECTIONS,
                      "close": "first policy step whose gripper command (action[-1]) is > 0 after one <= 0",
                      "settled": f"positions at the first policy step, after the {self.num_steps_wait} settle steps",
                      "target_old": "xy where the target settles without the perturbation (dry run of the settle "
                                    "steps on a copy of the simulation data; for none the settled xy itself)",
                      "target_new": "xy where the target settled (first policy step)",
                      "settle_tol": SETTLE_TOL, "max_rotation_deg": MAX_ROTATION_DEG},
            "region_box": _r(region_box(self.env)) if hasattr(self.env, "env") else None,
            "table_box": None if not hasattr(self.env, "env") or table_box(self.env) is None else _r(table_box(self.env)),
            "texture_colorspace": self.texture_colorspace,
            "num_trials": len(self.trials), "trials": self.trials, **self.meta,
        }

    def write(self) -> pathlib.Path:
        tid = self.task_id
        path = self.out_path.parent / f"task_{tid:02d}.layout.json"
        res = self.result()
        res["time_utc"] = time.strftime("%F %T", time.gmtime())
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1))
        tmp.rename(path)
        return path


# ----------------------------------------------------------------------------------------------------------------------
# patches and entry point

CONTEXT: dict = {}


def install(perturb: str, common, eval_libero, argv: list[str]) -> None:
    """Patch libero_icl.common.make_env and libero_icl.eval_libero.run_task (module attributes, looked up at call time)."""
    orig_make_env, orig_run_task = common.make_env, eval_libero.run_task
    code_dir = pathlib.Path(eval_libero.__file__).resolve().parent
    meta = {"argv": list(argv), "host": socket.gethostname(), "model_code": str(code_dir.parent),
            "model_code_version": git_describe(code_dir),
            "gpu": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID")}}

    def run_task(policy, args, task_id, out_path):
        args.perturb, args.layout_eval = perturb, VERSION
        CONTEXT.update(suite=args.suite, task_id=task_id, out_path=pathlib.Path(out_path))
        return orig_run_task(policy, args, task_id, out_path)

    def make_env(task, *a, **k):
        env = orig_make_env(task, *a, **k)
        LayoutRecorder(env, perturb, CONTEXT["suite"], CONTEXT["task_id"], CONTEXT["out_path"],
                       num_steps_wait=common.NUM_STEPS_WAIT, dummy_gripper=float(common.DUMMY_ACTION[-1]),
                       meta={**meta, "task_name": task.name})
        return env

    common.make_env, eval_libero.run_task = make_env, run_task


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="layout_eval", add_help=False)
    p.add_argument("--perturb", choices=list(PERTURBS), required=True)
    known, rest = p.parse_known_args(argv)
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.18")
    from eicl.cf_colorspace_eval import patch_texture_colorspace

    patch_texture_colorspace()
    from libero_icl import common, eval_libero

    install(known.perturb, common, eval_libero, ["layout_eval"] + argv)
    sys.argv = ["layout_eval"] + rest
    eval_libero.main()


if __name__ == "__main__":
    main()
