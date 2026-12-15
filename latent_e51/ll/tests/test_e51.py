"""E5.1 data preparation (latent_e51/GOAL.md section 4), CPU only: the L2 angle rule (lib/e51_theta.py), the e51
cells and their arguments (lib/cells.py), the comparison of first attempts with E5.0 (lib/e51_checks.py) and the
index (lib/e51_index.py). E5.0's results are read from cells.LL_SRC (read only).
"""

from __future__ import annotations

import copy
import json

import pytest

import cells as C
import e51_checks as K
import e51_index as I
import e51_theta as T
import latent

# E5.0 (REPORT.md section 3): pooled successes of the 6 L2 tasks (B0, no compensation, 300 attempts per angle)
E50_POOLED = {0: 292, 15: 234, 30: 99, 45: 30, 60: 1, 90: 0}


# ----------------------------------------------------------------------------------------------------------------------
# the angle rule

def test_rule_on_the_e50_points_gives_24_28_32():
    r = T.rule({t: k / 300 for t, k in E50_POOLED.items()})
    assert r["train_thetas"] == [24, 28, 32] and r["branch"] == "a, (a + b) / 2, b"
    assert r["a_deg"] == pytest.approx(15 + 28 / 45 * 15) and r["b_deg"] == pytest.approx(30 + 3 / 23 * 15)
    assert r["test_thetas"] == [15, 45] and r["too_close"] == []


def test_e50_points_from_the_result_files():
    """The 6 points come from E5.0's result files ($LL/outputs/eval/e50, read only) as e51_theta reads them."""
    for t, k in E50_POOLED.items():
        assert sum(T.cell_count(T.e50_path(t, s, i), t)["successes"] for s, i, _ in C.L2_TASKS) == k


def test_round_half_up_and_crossing():
    assert [T.round_half_up(x) for x in (24.5, 28.5, 31.49, 31.5, 24.33)] == [25, 29, 31, 32, 24]
    pts = {0: 1.0, 10: 0.6, 20: 0.4, 30: 0.1}
    assert T.crossing(pts, 0.5) == pytest.approx(15.0)
    assert T.crossing(pts, 0.4) == pytest.approx(20.0)  # a measured point at the level
    assert T.crossing({0: 0.5, 10: 0.2}, 0.5) == 0.0
    assert T.crossing({0: 1.0, 10: 0.4, 20: 0.8, 30: 0.0}, 0.5) == pytest.approx(10 * 0.5 / 0.6)  # the first drop
    with pytest.raises(ValueError):
        T.crossing({0: 1.0, 10: 0.9}, 0.5)


def test_rule_narrow_branch():
    r = T.rule({0: 1.0, 20: 0.9, 30: 0.1, 45: 0.0})  # a = 25, b = 27.5, m = 26.25 -> 26
    assert r["a_deg"] == pytest.approx(25) and r["b_deg"] == pytest.approx(27.5)
    assert r["b_minus_a"] < 6 and r["branch"].startswith("b - a < 6") and r["train_thetas"] == [22, 26, 30]


def test_rule_training_angle_too_close_to_a_test_angle():
    with pytest.raises(T.ThetaTooClose) as e:  # a = 33.75, b = 41.25: 34, 38 (37.5 rounded up), 41 -> 4 from 45
        T.rule({0: 1.0, 30: 0.6, 45: 0.2, 60: 0.0})
    assert e.value.result["train_thetas"] == [34, 38, 41]
    assert [(c["train"], c["test"]) for c in e.value.result["too_close"]] == [(41, 45)]
    with pytest.raises(T.ThetaTooClose):  # narrow branch: a = 16, b = 20, m = 18 -> 14, 18, 22 (14 and 18 near 15)
        T.rule({0: 1.0, 15: 0.55, 20: 0.3, 45: 0.0})
    r = T.rule({0: 1.0, 20: 0.5, 25: 0.4, 30: 0.3, 45: 0.0})  # a = 20, b = 30: 20 is exactly 5 from 15, allowed
    assert r["train_thetas"] == [20, 25, 30]


# ----------------------------------------------------------------------------------------------------------------------
# cells

def kv(a: list[str]) -> dict:
    return {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}


def test_e51_cells_and_their_arguments(tmp_path, monkeypatch):
    (tmp_path / "e51_theta.json").write_text(json.dumps({"train_thetas": [24, 28, 32]}))
    monkeypatch.setattr(C, "THETA_FILE", tmp_path / "e51_theta.json")
    groups = {g: C.cells(g) for g in C.E51_GROUPS}
    assert {g: len(v) for g, v in groups.items()} == {"e51_curve": 24, "e51_repro": 6, "e51_l1": 5, "e51_l2": 36}
    assert C.cells("e51_phase1") == groups["e51_l1"] + groups["e51_repro"] + groups["e51_curve"]
    tasks = [(s, i) for s, i, _ in C.L2_TASKS]
    seen = {g: [] for g in groups}
    for g, cl in groups.items():
        for cell in cl:
            exp, cond, suite, tid = C.parse(cell)
            assert exp == g
            a = C.cell_args(cell)
            k = kv(a)
            common = {"--policy": "contextflow", "--config": "b0", "--checkpoint": str(C.CHECKPOINT), "--exclude": "",
                      "--init_offset": "0", "--seed": "7", "--replan_steps": "5", "--save_states": "1",
                      "--suite": suite, "--task_ids": str(tid), "--out_dir": str(C.LL / "outputs/eval" / exp / cond / suite)}
            assert {x: k.get(x) for x in common} == common, cell
            assert "--branches" not in k and "--history" not in k and "--stop_hook" not in k
            if g == "e51_l1":
                grp = latent.resolve_group(k["--l1_group"])
                assert (k["--num_trials"], k["--attempts"], k["--l1_judge"]) == ("35", "2", "instructed")
                assert "--theta" not in k and (suite, tid) == ("libero_goal", grp["scene_task_id"])
                judge = latent.L1Judge(grp, k["--l1_instruction"], k["--l1_judge"])
                cand = next(c for c in grp["candidates"] if c["key"] == k["--l1_instruction"])
                assert judge.judge == "instructed" and judge.prompt == cand["language"]  # the candidate's instruction
                seen[g].append((k["--l1_group"], k["--l1_instruction"]))
                continue
            assert "--l1_group" not in k and "--l1_instruction" not in k  # the task's own instruction
            assert (suite, tid) in tasks and cond == f"l2_t{int(k['--theta']):02d}" + ("c" if "--compensate" in k else "")
            comp = k.get("--compensate") == "1"
            want = {"e51_curve": ("50", "1", False), "e51_repro": ("10", "1", False),
                    "e51_l2": ("35", "2" if comp else "3", comp)}[g]
            assert (k["--num_trials"], k["--attempts"], comp) == want, cell
            seen[g].append((int(k["--theta"]), comp, suite, tid))
    assert sorted(seen["e51_l1"]) == sorted([("bowl", "stove"), ("bowl", "cabinet"), ("bowl", "plate"),
                                             ("switch", "stove"), ("switch", "drawer")])
    assert sorted(seen["e51_curve"]) == sorted((t, False, s, i) for t in (20, 25, 35, 40) for s, i in tasks)
    assert sorted(seen["e51_repro"]) == sorted((30, False, s, i) for s, i in tasks)
    assert sorted(seen["e51_l2"]) == sorted((t, c, s, i) for t in (24, 28, 32) for c in (False, True) for s, i in tasks)
    assert [x[1] for x in seen["e51_l2"]] == [False] * 18 + [True] * 18  # B0 (K = 3, the longer ones) first


def test_e51_l2_needs_the_theta_file(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "THETA_FILE", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        C.cells("e51_l2")
    with pytest.raises(FileNotFoundError):
        C.cell_args("e51_l2/l2_t24/libero_spatial/6")
    assert len(C.cells("e51_phase1")) == 35  # the other groups do not need it
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"train_thetas": [24, 28, 32]}))
    monkeypatch.setattr(C, "THETA_FILE", f)
    for bad in ("e51_l2/l2_t30/libero_spatial/6", "e51_l2/l2_t24/libero_spatial/3", "e51_curve/l2_t30/libero_spatial/6",
                "e51_l1/l1_wine_rack/libero_goal/2", "e51_repro/l2_t30c/libero_spatial/6"):
        with pytest.raises(ValueError):
            C.cell_args(bad)
    for bad in ([], [24, 24], [32, 24], [24.0], [0], ["24"]):
        f.write_text(json.dumps({"train_thetas": bad}))
        with pytest.raises(ValueError):
            C.cells("e51_l2")


# ----------------------------------------------------------------------------------------------------------------------
# comparison with E5.0

def test_repro_comparison_catches_one_changed_step_or_point():
    ref = K.first_attempts(K.load(K.e50_l1_path("bowl", "stove", 1)), 34)
    assert len(ref) == 35
    same = K.compare_first_attempts(copy.deepcopy(ref), ref)
    assert same["n"] == same["equal"] == same["extra_equal"] == 35 and not same["differ"]

    def changed(edit):
        mine = copy.deepcopy(ref)
        edit(mine)
        return K.compare_first_attempts(mine, ref)

    def steps(m):
        m[7][1]["steps"] += 1

    def point(m):
        m[20][1]["eef_path"][33][1] += 1e-5

    def scene(m):
        m[0][1]["scene"] = "0" * 16

    def queries(m):
        m[34][1]["num_inferences"] -= 1

    for edit, i, field in ((steps, 7, "steps"), (point, 20, "eef_path"), (scene, 0, "scene"), (queries, 34, "num_inferences")):
        r = changed(edit)
        assert r["equal"] == 34 and [x["init_state"] for x in r["differ"]] == [i] and r["differ"][0]["differ_fields"] == [field]
    r = K.compare_first_attempts(copy.deepcopy(ref), ref[:-1])  # init state 34 missing in the reference
    assert r["equal"] == 34 and r["differ"][0]["init_state"] == 34


# ----------------------------------------------------------------------------------------------------------------------
# index

KEYS = ["stove", "cabinet", "plate"]


def gfs(**held):
    return {k: held.get(k) for k in KEYS}


# per expert cell, attempts 1 and 2: (success, steps, goal_first_step)
BOWL = {"stove": [(True, 80, gfs(stove=80)), (False, 300, gfs())],
        "cabinet": [(True, 90, gfs(cabinet=90)), (True, 95, gfs(plate=40, cabinet=95))],
        "plate": [(False, 300, gfs(stove=50)), (True, 70, gfs(plate=70))]}


def l1_result(key: str, inits) -> dict:
    trials = []
    for i in inits:
        att = []
        for k, (ok, steps, g) in enumerate(BOWL[key], start=1):
            att.append({"attempt": k, "success": ok, "steps": steps, "scene": f"scene{i}",
                        "l1": {"goal_first_step": dict(g), "selected": key if ok else None,
                               "outcome": "success" if ok else "none"}})
        trials.append({"init_state": i, "attempts": att, "states_file": f"task_01_states/init_{i:02d}.npz"})
    return {"latent_l1": {"candidates": [{"key": k} for k in KEYS]}, "trials": trials}


def l2_result(comp: bool, inits, theta: int = 24) -> dict:
    trials = []
    for i in inits:
        pattern = [i % 2 == 0, True] if comp else [False, i % 3 == 0, False]  # successes of the attempts
        att = [{"attempt": k, "success": ok, "steps": 100 if ok else 220, "scene": f"ts1_{i}",
                "l2": {"theta_deg": I.scene_theta(theta, i), "compensate": comp}} for k, ok in enumerate(pattern, 1)]
        trials.append({"init_state": i, "attempts": att, "states_file": f"task_06_states/init_{i:02d}.npz"})
    return {"trials": trials}


def test_index_splits_and_l1_roles():
    inits = range(40)  # more than the real cells (0-34): 35-39 must not enter the index
    res = {f"e51_l1/l1_bowl_{k}/libero_goal/1": l1_result(k, inits) for k in KEYS}
    res["e51_l2/l2_t24/libero_spatial/6"] = l2_result(False, inits)
    res["e51_l2/l2_t24c/libero_spatial/6"] = l2_result(True, inits)
    idx = I.build(res, [24])
    assert idx["n_scenes_by_kind"] == {"l1": 35, "l2": 35}
    assert all(e["init_state"] < 35 and e["split"] == ("train" if e["init_state"] < 30 else "val") for e in idx["scenes"])
    assert len(idx["excluded_test_scenes"]) == 10 and all(s.endswith(tuple(f"i{i}" for i in range(35, 40)))
                                                          for s in idx["excluded_test_scenes"])
    e = next(x for x in idx["scenes"] if x["kind"] == "l1" and x["init_state"] == 3)
    att = [(a["instruction"], a["attempt"]) for a in e["attempts"]]
    assert att == [(k, n) for k in KEYS for n in (1, 2)]
    assert e["attempts"][0]["npz"] == "outputs/eval/e51_l1/l1_bowl_stove/libero_goal/task_01_states/init_03.npz"
    assert e["attempts"][3]["prefix"] == "a2" and e["attempts"][3]["first_goal"] == "plate"

    def roles(h):
        r = e["hidden"][h]
        return ([att[j] for j in r["targets"]], sorted((att[f["attempt"]], f["kind"], f["completed"]) for f in r["failures"]),
                [att[j] for j in r["other"]])

    # hidden stove: stove a1 target; stove a2 none, cabinet a1 / a2 and plate a2 completed the wrong goal; plate a1
    # reached the stove's goal on the way (another expert): not used
    assert roles("stove") == ([("stove", 1)], sorted([(("stove", 2), "none", None), (("cabinet", 1), "wrong_goal", "cabinet"),
                                                      (("cabinet", 2), "wrong_goal", "plate"),
                                                      (("plate", 2), "wrong_goal", "plate")]), [("plate", 1)])
    # hidden cabinet: cabinet a2 reached the plate's goal first, so it is not a target
    assert roles("cabinet") == ([("cabinet", 1)], sorted([(("stove", 1), "wrong_goal", "stove"), (("stove", 2), "none", None),
                                                          (("plate", 1), "wrong_goal", "stove"),
                                                          (("plate", 2), "wrong_goal", "plate")]), [("cabinet", 2)])
    assert roles("plate") == ([("plate", 2)], sorted([(("stove", 1), "wrong_goal", "stove"), (("stove", 2), "none", None),
                                                      (("cabinet", 1), "wrong_goal", "cabinet"),
                                                      (("plate", 1), "wrong_goal", "stove")]), [("cabinet", 2)])
    cnt = I.counts(idx)
    z = cnt["l1"]["train"]["bowl"]["stove"]
    assert (z["scenes"], z["with_target"], z["with_failure"], z["with_both"], z["with_2_wrong_goals"]) == (30, 30, 30, 30, 30)
    assert (z["target_attempts"], z["failure_attempts"], z["failure_wrong_goal"], z["failure_none"], z["other_attempts"]) == \
        (30, 120, 90, 30, 30)
    assert (z["target_policy_steps"], z["failure_policy_steps"]) == (30 * 81, 30 * (300 + 91 + 96 + 71))
    assert (z["targets_per_scene"], z["failures_per_scene"]) == ({"1": 30}, {"4": 30})
    assert cnt["l1"]["val"]["bowl"]["plate"]["scenes"] == 5 and cnt["attempts"]["val"]["l1"] == 5 * 6
    # where the hidden judge would have ended each failure: at the first goal that held (None: ran to the maximum)
    ends = {att[f["attempt"]]: f["end_step"] for f in e["hidden"]["stove"]["failures"]}
    assert ends == {("stove", 2): None, ("cabinet", 1): 90, ("cabinet", 2): 40, ("plate", 2): 70}
    # L2: targets = compensated successes, failures = B0 failures; theta's sign by the init state
    e = next(x for x in idx["scenes"] if x["kind"] == "l2" and x["init_state"] == 3)
    assert e["theta_deg"] == -24.0 and e["split"] == "train" and e["scene_id"] == "l2/libero_spatial_06/t24/i03"
    assert [(a["compensate"], a["attempt"], a["success"]) for a in e["attempts"]] == [
        (False, 1, False), (False, 2, True), (False, 3, False), (True, 1, False), (True, 2, True)]
    assert (e["targets"], e["failures"], e["other"]) == ([4], [0, 2], [1, 3])
    z = cnt["l2"]["train"]["24"]["pooled"]
    assert (z["scenes"], z["with_target"], z["with_failure"], z["with_both"]) == (30, 30, 30, 30)
    assert (z["target_attempts"], z["failure_attempts"]) == (15 + 30, 30 * 3 - 10)
    assert cnt["l2"]["train"]["24"]["tasks"]["TS1"] == z
    assert z["targets_per_scene"] == {"1": 15, "2": 15} and z["failures_per_scene"] == {"2": 10, "3": 20}
