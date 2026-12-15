"""layout_test M1 unit tests (GOAL.md section 5): CPU, no rendering, no model. The simulation cases (tests/sim_cases.py)
run in a pool of worker processes, all started at the beginning of the session. Run:

  source $LT/env_cf.sh; cd $LT
  PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -m pytest -s -p no:cacheprovider tests

Writes the displacement statistics of the plans to $LT/logs/m1/unit_plan_stats.json.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import pathlib
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sim_cases  # noqa: E402

import layout_eval as L  # noqa: E402

LT = pathlib.Path(__file__).resolve().parents[1]
KEYS = ["S1", "S2", "O1", "O2", "TO1", "TO2"]
OBJECT_KEYS = ["O1", "O2", "TO1", "TO2"]
SPATIAL_KEYS = ["S1", "S2"]


def perturbs(key: str) -> list[str]:
    return ["shift5", "shift10"] + (["swap"] if L.SPECS[key]["swap"] else [])


SETTLE_CASES = [(k, p) for k in KEYS for p in ["none"] + perturbs(k)]


@pytest.fixture(scope="session")
def jobs():
    """Start every simulation case at once; tests wait for the ones they need."""
    ctx = mp.get_context("spawn")
    n = 2 * len(KEYS) + len(KEYS) + len(SETTLE_CASES) + len(KEYS) + 1
    pool = ctx.Pool(min(n, max(1, (os.cpu_count() or 8) - 4)))
    j = {
        "bitwise": {(k, w): pool.apply_async(sim_cases.case_bitwise, (k, w)) for k in KEYS for w in (False, True)},
        "plans": {k: pool.apply_async(sim_cases.case_plans, (k,)) for k in KEYS},
        "settle": {c: pool.apply_async(sim_cases.case_settle, c) for c in SETTLE_CASES},
        "predicates": {k: pool.apply_async(sim_cases.case_predicates, (k,)) for k in KEYS},
        "gripper": pool.apply_async(sim_cases.case_gripper, ("O2",)),
    }
    yield j
    pool.terminate()


def get(r):
    return r.get(timeout=3600)


# ----------------------------------------------------------------------------------------------------------------------
# --perturb none changes nothing

def _same(a, b, what):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), what


@pytest.mark.parametrize("key", KEYS)
def test_none_is_bitwise_identical(jobs, key):
    """With --perturb none, the simulation state (flattened MjSim state, qpos, qvel), the model's body positions (where
    LIBERO puts the fixtures at reset), numpy's global random state and the observations after every set_init_state of
    the 50 init states, and after every settle / policy-like step of the first trials, are the same bit for bit as
    without the wrapper."""
    raw, wrapped = get(jobs["bitwise"][(key, False)]), get(jobs["bitwise"][(key, True)])
    assert len(raw["after_set"]) == len(wrapped["after_set"]) == 50
    for phase in ("after_set", "after_step"):
        assert len(raw[phase]) == len(wrapped[phase])
        for i, (a, b) in enumerate(zip(raw[phase], wrapped[phase])):
            for k in ("flat", "qpos", "qvel", "body_pos", "rng", "rng_pos"):
                _same(a[k], b[k], f"{key} {phase}[{i}] {k}")
    for i, (a, b) in enumerate(zip(raw["obs_set"], wrapped["obs_set"])):
        assert a.keys() == b.keys()
        for k in a:
            _same(a[k], b[k], f"{key} set_init_state obs[{i}] {k}")
    for i, ((oa, ra, da), (ob, rb, db)) in enumerate(zip(raw["step_ret"], wrapped["step_ret"])):
        assert ra == rb and da == db, f"{key} step {i} reward/done"
        for k in oa:
            _same(oa[k], ob[k], f"{key} step obs[{i}] {k}")
    trials = wrapped["trials"]
    assert [t["init_state"] for t in trials] == list(range(50))
    assert all(t["perturb"] == "none" and t["moved"] == {} for t in trials)
    assert all(t["policy_steps"] == 30 for t in trials[:4]) and all(t["policy_steps"] == 0 for t in trials[4:])


# ----------------------------------------------------------------------------------------------------------------------
# displacements for every init state

def test_plan_statistics(jobs):
    """shift5, shift10 (and swap on the Object tasks) give a displacement for each of the 50 init states of the 6
    tasks; the share that meets the spacing rule is reported, and must be at least 80% (GOAL.md section 9)."""
    stats = {}
    for key in KEYS:
        res = get(jobs["plans"][key])
        spec = L.SPECS[key]
        for p in perturbs(key):
            plans = res["plans"][p]
            assert len(plans) == 50
            moved_sets = {tuple(sorted(pl["moves"])) for pl in plans}
            want = tuple(sorted(spec["group"])) if p != "swap" else tuple(sorted([spec["target"], spec["swap"]]))
            assert moved_sets == {want}, (key, p, moved_sets)
            dists = []
            for i, pl in enumerate(plans):
                if p == "swap":
                    sc = res["scenes"][i]
                    d = sc["pos"][spec["swap"]][:2] - sc["pos"][spec["target"]][:2]
                    assert np.allclose(pl["moves"][spec["target"]], d) and np.allclose(pl["moves"][spec["swap"]], -d)
                    dists.append(float(np.linalg.norm(d)))
                else:
                    for n, dv in pl["moves"].items():
                        assert math.isclose(float(np.linalg.norm(dv)), L.PERTURBS[p], rel_tol=1e-12), (key, p, i, n)
                        assert np.allclose(dv, pl["moves"][spec["target"]])  # the group moves together
                    a = 2 * math.pi * pl["direction"] / 8
                    assert np.allclose(pl["moves"][spec["target"]], L.PERTURBS[p] * np.array([math.cos(a), math.sin(a)]))
                    assert pl["direction_start"] == L.start_direction(i)
                    assert pl["direction"] == (pl["direction_start"] + pl["directions_tried"] - 1) % 8 or pl["fallback"]
                    dists.append(L.PERTURBS[p])
            met = [bool(pl["condition_met"]) for pl in plans]
            sp = [pl["spacing"] for pl in plans]
            stats[f"{key}/{p}"] = {
                "n": len(plans), "condition_met": int(sum(met)), "share": sum(met) / len(met),
                "fallback": int(sum(pl["fallback"] for pl in plans)),
                "directions_rejected_by_settle_check": int(sum(t["spacing_ok"] and t["settle_ok"] is False
                                                               for pl in plans for t in pl["tried"])),
                "init_states_with_settle_rejection": int(sum(any(t["spacing_ok"] and t["settle_ok"] is False
                                                                 for t in pl["tried"]) for pl in plans)),
                "distance_m": {"min": min(dists), "mean": float(np.mean(dists)), "max": max(dists)},
                "directions": {str(k): sum(pl["direction"] == k for pl in plans) for k in range(8)} if p != "swap" else None,
                "min_center_dist_m": min(s["min_center_dist"] for s in sp),
                "min_footprint_gap_m": min(s["min_footprint_gap"] for s in sp),
            }
    out = LT / "logs" / "m1" / "unit_plan_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rules": {"min_center_dist": L.MIN_CENTER_DIST, "min_footprint_gap": L.MIN_FOOTPRINT_GAP},
                               "layout_eval": L.VERSION, "stats": stats}, indent=1))
    print()
    for k, s in stats.items():
        print(f"{k:12s} condition met {s['condition_met']}/{s['n']}, fallback {s['fallback']}, settle-check "
              f"rejections {s['directions_rejected_by_settle_check']} (in {s['init_states_with_settle_rejection']} "
              f"init states), distance "
              f"{s['distance_m']['min'] * 100:.1f}-{s['distance_m']['max'] * 100:.1f} cm, min centre distance "
              f"{s['min_center_dist_m'] * 100:.1f} cm, min footprint gap {s['min_footprint_gap_m'] * 100:.1f} cm, "
              f"directions {s['directions']}")
    bad = {k: s["share"] for k, s in stats.items() if s["share"] < 0.8}
    assert not bad, f"more than 20% of the init states have no displacement that meets the rule: {bad}"


@pytest.mark.parametrize("key", KEYS)
def test_first_valid_direction(jobs, key):
    """The direction used is the first one, counter-clockwise from the init state's start direction, that meets the
    rule (spacing and settle check): every direction tried before it fails one of them, and the spacing verdicts agree
    with spacing() recomputed here."""
    res = get(jobs["plans"][key])
    spec = L.SPECS[key]
    for p in ("shift5", "shift10"):
        for i, pl in enumerate(res["plans"][p]):
            sc = dict(res["scenes"][i], names=list(res["scenes"][i]["pos"]),
                      fixtures=[n for n in res["scenes"][i]["foot"] if n not in res["scenes"][i]["pos"]])
            tried = pl["tried"]
            assert len(tried) == pl["directions_tried"]
            for t, rec in enumerate(tried):
                k = (pl["direction_start"] + t) % 8
                assert rec["direction"] == k
                a = 2 * math.pi * k / 8
                dv = L.PERTURBS[p] * np.array([math.cos(a), math.sin(a)])
                assert L.spacing(sc, {n: dv for n in spec["group"]})["ok"] == rec["spacing_ok"], (key, p, i, k)
                good = rec["spacing_ok"] and rec["settle_ok"] is not False
                assert good == (t == len(tried) - 1 and pl["condition_met"]), (key, p, i, k, rec)


# ----------------------------------------------------------------------------------------------------------------------
# after the 10 settle steps

def _xy(v):
    return np.asarray(v, dtype=float)[:2]


@pytest.mark.parametrize("key,perturb", [c for c in SETTLE_CASES if c[1] != "none"])
def test_objects_settle_at_new_place(jobs, key, perturb):
    """After the perturbation and the 10 settle steps every moved object is within 1 cm of its new place (where it
    settles in an unperturbed run of the same init state, plus the displacement), at the height it settles to without
    the perturbation (within 1 cm: not off the table / basket floor, not on another object), turned less than 30
    degrees from its init-state orientation; the objects that were not moved stay within 1 cm of where they settle
    without the perturbation. The unperturbed run is a separate env stepped through LayoutRecorder(--perturb none), so
    this also checks the wrapper's dry run (its predicted xy must match the real settled xy within 1 mm)."""
    res, ref = get(jobs["settle"][(key, perturb)]), get(jobs["settle"][(key, "none")])
    assert len(res["trials"]) == len(ref["trials"]) == 50
    worst = {"xy": 0.0, "xy_vs_set": 0.0, "z": 0.0, "rot": 0.0, "others": 0.0, "dry_run": 0.0}
    for i, (r, r0) in enumerate(zip(res["trials"], ref["trials"])):
        tr = r["trial"]
        assert tr["init_state"] == i and tr["perturb"] == perturb and tr["condition_met"]
        assert set(tr["moved"]) == set(get(jobs["plans"][key])["plans"][perturb][i]["moves"])
        for n, m in tr["moved"].items():
            assert np.allclose(_xy(r["after_set"][n]), m["xy_set"], atol=1e-5), (key, perturb, i, n)  # applied
            new = _xy(r0["settled"][n]) + np.asarray(m["displacement"])
            e_xy = float(np.linalg.norm(_xy(r["settled"][n]) - new))
            e_set = float(np.linalg.norm(_xy(r["settled"][n]) - np.asarray(m["xy_set"])))
            e_z = abs(float(r["settled"][n][2] - r0["settled"][n][2]))
            rot = L.quat_angle_deg(np.asarray(tr["quat_before"][n]), r["quat_settled"][n])
            e_dry = float(np.linalg.norm(_xy(r["settled"][n]) - np.asarray(tr["settle_check"]["predicted_xy"][n])))
            for k, v in (("xy", e_xy), ("xy_vs_set", e_set), ("z", e_z), ("rot", rot), ("dry_run", e_dry)):
                worst[k] = max(worst[k], v)
            assert e_xy < 0.01, f"{key} {perturb} init {i} {n}: {e_xy * 100:.2f} cm from its new place after settling"
            assert e_z < 0.01, f"{key} {perturb} init {i} {n}: settles {e_z * 100:.2f} cm off its unperturbed height"
            assert rot < 30.0, f"{key} {perturb} init {i} {n}: turned {rot:.1f} degrees"
            assert e_dry < 0.001, f"{key} {perturb} init {i} {n}: dry run off by {e_dry * 1000:.2f} mm"
        for n in r["settled"]:
            if n in tr["moved"]:
                continue
            e = float(np.linalg.norm(r["settled"][n] - r0["settled"][n]))
            worst["others"] = max(worst["others"], e)
            assert e < 0.01, f"{key} {perturb} init {i}: unmoved {n} ends {e * 100:.2f} cm from its unperturbed place"
        assert np.allclose(np.asarray(tr["unperturbed_settled_xy"][tr["target"]]), _xy(r0["settled"][tr["target"]]),
                           atol=1e-4), f"{key} {perturb} init {i}: the target's old place (dry run) is off"
    print(f"\n{key} {perturb}: worst xy error {worst['xy'] * 100:.2f} cm (vs the set xy {worst['xy_vs_set'] * 100:.2f} "
          f"cm), height {worst['z'] * 100:.2f} cm, rotation {worst['rot']:.2f} deg, unmoved objects "
          f"{worst['others'] * 100:.2f} cm, dry run {worst['dry_run'] * 1000:.3f} mm")


@pytest.mark.parametrize("key", OBJECT_KEYS)
def test_swap_exchanges_places(jobs, key):
    """After swap and settling, the target and its partner are each within 1 cm of the other's original xy."""
    spec = L.SPECS[key]
    t, o = spec["target"], spec["swap"]
    for i, r in enumerate(get(jobs["settle"][(key, "swap")])["trials"]):
        before = r["trial"]["pos_before"]
        et = float(np.linalg.norm(_xy(r["settled"][t]) - _xy(before[o])))
        eo = float(np.linalg.norm(_xy(r["settled"][o]) - _xy(before[t])))
        assert et < 0.01 and eo < 0.01, f"{key} init {i}: {t} {et * 100:.2f} cm, {o} {eo * 100:.2f} cm off"
        assert r["trial"]["swap"] == [t, o] and r["trial"]["partner"] == o


@pytest.mark.parametrize("key", SPATIAL_KEYS)
@pytest.mark.parametrize("perturb", ["shift5", "shift10"])
def test_spatial_group_keeps_relation(jobs, key, perturb):
    """S1 / S2: after moving the bowl with its reference object and settling, the bowl's xy relative to the cookie box
    (S1) / plate (S2) is within 1 cm of the relative xy without the perturbation; S1's bowl is still on the cookie box
    (LIBERO On predicate) whenever it is without the perturbation."""
    spec = L.SPECS[key]
    b, ref_obj = spec["target"], spec["reference"]
    res, ref = get(jobs["settle"][(key, perturb)]), get(jobs["settle"][(key, "none")])
    worst = 0.0
    for i, (r, r0) in enumerate(zip(res["trials"], ref["trials"])):
        rel = _xy(r["settled"][b]) - _xy(r["settled"][ref_obj])
        rel0 = _xy(r0["settled"][b]) - _xy(r0["settled"][ref_obj])
        e = float(np.linalg.norm(rel - rel0))
        worst = max(worst, e)
        assert e < 0.01, f"{key} {perturb} init {i}: relative position off by {e * 100:.2f} cm"
        if key == "S1":
            assert r0["bowl_on_cookies"], f"S1 init {i}: bowl not on the cookie box even without the perturbation"
            assert r["bowl_on_cookies"], f"S1 {perturb} init {i}: bowl no longer on the cookie box"
    print(f"\n{key} {perturb}: worst change of the bowl's position relative to {ref_obj}: {worst * 100:.3f} cm")


# ----------------------------------------------------------------------------------------------------------------------
# records

@pytest.mark.parametrize("key", KEYS)
def test_goal_predicates(jobs, key):
    """The per-object goal predicates the recorder evaluates use names LIBERO knows (objects, the basket's contain
    region / the plate), are false in the init state, and turn true for the object that is dropped into the basket /
    onto the plate (the swap partner / the other bowl), while the target's stays false."""
    r = get(jobs["predicates"][key])
    spec = L.SPECS[key]
    if key in OBJECT_KEYS:
        assert set(r["preds"]) == {n for n in r["before"]} and spec["target"] in r["preds"] and spec["swap"] in r["preds"]
        assert all(p == ["in", n, L.BASKET_REGION] for n, p in r["preds"].items())
    else:
        assert r["preds"] == {"akita_black_bowl_1": ["on", "akita_black_bowl_1", "plate_1"],
                              "akita_black_bowl_2": ["on", "akita_black_bowl_2", "plate_1"]}
    assert not any(r["before"].values()), r["before"]
    assert r["after"][r["mover"]] and not r["after"][spec["target"]], r["after"]


def test_gripper_close_record(jobs):
    """robosuite's Panda gripper closes on a positive command and opens on a negative one (sign of action[-1]); the
    recorder's first close is the first policy step whose command turns from <= 0 to > 0, with the end-effector xy of
    that step, and it counts every open -> close switch."""
    r = get(jobs["gripper"])
    op = np.asarray(r["opening"])
    assert op[16] < op[6] - 0.03, f"+1 should close the fingers: {op[6]:.4f} -> {op[16]:.4f}"
    assert op[26] > op[16] + 0.03, f"-1 should open the fingers: {op[16]:.4f} -> {op[26]:.4f}"
    fc = r["trial"]["first_close"]
    assert fc["step"] == 7 and r["trial"]["num_close_events"] == 2
    assert np.allclose(fc["eef_xyz"], r["eef_before_step"][7], atol=1e-5)
    assert fc["finger_opening_min_next10"] < fc["finger_opening"] - 0.03


def test_install_patches_eval_modules(tmp_path):
    """install() wraps the env that common.make_env returns and gives run_task's args the perturbation and this
    module's git version (they end up in task_XX.json); closing the env writes task_XX.layout.json next to it."""
    env0, spec, inits = sim_cases.make_env("O2")
    common = types.SimpleNamespace(make_env=lambda task, *a, **k: env0, NUM_STEPS_WAIT=10,
                                   DUMMY_ACTION=sim_cases.DUMMY_ACTION)
    seen = {}

    def run_task(policy, args, task_id, out_path):
        env = common.make_env(types.SimpleNamespace(name="pick_up_the_tomato_sauce_and_place_it_in_the_basket"))
        seen["args"] = dict(vars(args))
        for i in range(2):
            env.reset()
            env.set_init_state(inits[i])
            for _ in range(12):
                env.step(sim_cases.DUMMY_ACTION)
        env.close()
        return {}

    eval_libero = types.SimpleNamespace(run_task=run_task, __file__=str(LT / "code_cf" / "libero_icl" / "eval_libero.py"))
    L.install("shift10", common, eval_libero, ["layout_eval", "--perturb", "shift10"])
    args = types.SimpleNamespace(suite="libero_object")
    eval_libero.run_task(None, args, 5, tmp_path / "task_05.json")
    assert seen["args"]["perturb"] == "shift10" and seen["args"]["layout_eval"] == L.VERSION
    lay = json.loads((tmp_path / "task_05.layout.json").read_text())
    assert lay["perturb"] == "shift10" and lay["layout_eval"] == L.VERSION and lay["task_key"] == "O2"
    assert lay["model_code_version"] == "demo_swap_m1" and lay["num_trials"] == 2
    assert [t["init_state"] for t in lay["trials"]] == [0, 1]
    assert all(t["policy_steps"] == 2 and t["moved"] for t in lay["trials"])
