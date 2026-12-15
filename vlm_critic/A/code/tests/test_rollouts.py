"""New rollouts (GOAL.md 3.2): frame numbers against task_XX.json steps and .layout.json first_step, labels, roles."""

from __future__ import annotations

import collections
import json

import pytest

from vc import episodes as E
from vc import sources as S
from vc import tasks as T


@pytest.fixture(scope="module")
def ro():
    r = [e for e in E.load() if e["source"] == "rollout"]
    if not r:
        pytest.skip("rollouts not indexed yet (stage 1)")
    return r


def test_all_cells_recorded_and_checked(ro):
    cells = E.rollout_cells()
    assert len(cells) == 336 and len(ro) == 16800
    for m, st, ins, suite, tid in cells:
        rec = json.load(open(f"{S.rollout_cell_dir(m, st, ins, suite)}/task_{tid:02d}.rec.json"))
        assert rec["check"]["ok"] and rec["check"]["num_trials"] == 50, (m, st, ins, suite, tid)
        assert rec["meta"]["vc_code_version"] == "vc_rec_v1" and rec["meta"]["model_code_version"] == "pc_b_m1"
        assert rec["meta"]["layout_eval_version"] == "layout_m1"
        assert rec["meta"]["eicl_libero_subtasks_sha256_16"] == "10941fcfd45b02f0"


def test_frames_match_steps_and_layout(ro):
    by_cell = collections.defaultdict(list)
    for e in ro:
        by_cell[(e["model"], e["step"], e["instruction_condition"], e["suite"], e["task_id"])].append(e)
    n_layout = 0
    for (m, st, ins, suite, tid), eps in by_cell.items():
        d = S.rollout_cell_dir(m, st, ins, suite)
        res = json.load(open(f"{d}/task_{tid:02d}.json"))
        lay = json.load(open(f"{d}/task_{tid:02d}.layout.json"))
        steps = {t["init_state"]: t for t in res["trials"]}
        lt = {t["init_state"]: t for t in lay["trials"]}
        target = E.goal_target(suite, res["task_name"])
        for e in eps:
            tr = steps[e["init_state"]]
            assert e["success"] == tr["success"]
            if tr["success"]:
                assert e["n_frames"] == tr["steps"] + 2 and e["success_frame"] == tr["steps"] + 1
                g = (lt[e["init_state"]].get("goal_predicates") or {}).get(target)
                if g is not None and suite in E.WRONG_OBJECT_SUITES:  # layout first_step (0-based) + 1 = frame
                    assert g["first_step"] + 1 == e["success_frame"]
                    n_layout += 1
                assert e["sub_ends"] and e["sub_ends"][-1] == e["success_frame"]
            else:
                assert e["n_frames"] == tr["steps"] + 1 and e["success_frame"] is None
    assert n_layout > 1000


def test_rollout_roles_and_instructions(ro):
    for e in ro:
        assert e["role"] == ("test_unseen" if e["held"] else
                             "train" if e["init_state"] < 40 else "val" if e["init_state"] < 45 else "test_seen")
        assert e["instruction"] == T.language(e["suite"], e["task"])
        if e["instruction_condition"] == "true":
            assert e["policy_prompt"] == e["instruction"]
    c = collections.Counter((e["role"], e["held"] is None) for e in ro)
    assert c[("test_unseen", False)] == 2400 and c[("test_seen", True)] == 1440 and c[("val", True)] == 1440


def test_wrong_object_flag_only_where_defined(ro):
    for e in ro:
        if e["suite"] not in E.WRONG_OBJECT_SUITES:
            assert e["wrong_object"] is None
    un = [e for e in ro if e["held"] and not e["success"]]
    assert len(un) == 1781 and sum(bool(e["wrong_object"]) for e in un) == 883


def test_rollout_labels_inside(ro):
    for e in ro:
        for x in e["sub_ends"]:
            assert 0 <= x < e["n_frames"]
