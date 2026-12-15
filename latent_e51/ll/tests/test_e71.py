"""E7.1 (GOAL_e71.md section 4), CPU only: the runner hands the earlier attempts' arrays to a policy with
set_history_arrays; policies without it run exactly as before; cells' e71 group; branch rows of retry_stats.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest

import helpers as H
import multi_attempt as M
import retry_stats as R
from test_multi_attempt import fake_common, run_fake  # noqa: F401  (fixture)


class ArraysPolicy(H.NoisePolicy):
    """NoisePolicy with the E7.1 interface: records every infer input and every set_history_arrays call, and (like
    HistoryPolicy) says which attempt it would use as context (the most recent failure)."""

    def __init__(self, seed: int = 7):
        super().__init__(seed=seed)
        self.calls: list[list[dict]] = []
        self.inputs: list[list[tuple]] = []  # per attempt: (image, wrist, state) of every infer call
        self.history_info = None

    def set_history_arrays(self, arrays):
        self.calls.append(list(arrays))
        self.inputs.append([])
        fail = next((a for a in reversed(arrays) if not a["success"]), None)
        self.history_info = {"context_attempt": None if fail is None else fail["attempt"],
                             "context_branch": None if fail is None else fail["branch"],
                             "context_steps": None if fail is None else len(fail["state"])}

    def infer(self, image, wrist, state, prompt):
        self.inputs[-1].append((np.array(image), np.array(wrist), np.array(state)))
        return super().infer(image, wrist, state, prompt)


def _no_seconds(x):
    if isinstance(x, dict):
        return {k: _no_seconds(v) for k, v in x.items() if k not in ("seconds", "time_utc")}
    if isinstance(x, list):
        return [_no_seconds(v) for v in x]
    return x


def test_arrays_are_the_policy_inputs_and_branches(tmp_path, fake_common):
    pol = ArraysPolicy(seed=7)
    # goal_dist 0.03: init 0 S then F F F, init 1 all F, init 2 F F F then S (every context case occurs)
    _, d, out, env, _ = run_fake(tmp_path, M.Options(attempts=4, branches=True, save_states=True), n=3, policy=pol,
                                 env=H.FakeEnv(goal_dist=0.03))
    # per init state: attempt 1, history 2..4, no_history 2..4
    assert len(pol.calls) == 3 * 7
    for i, tr in enumerate(d["trials"]):
        calls = pol.calls[7 * i: 7 * i + 7]
        inputs = pol.inputs[7 * i: 7 * i + 7]
        order = [(1, None)] + [(k, "history") for k in (2, 3, 4)] + [(k, "no_history") for k in (2, 3, 4)]
        recs = [tr["attempts"][0]] + tr["branches"]["history"] + tr["branches"]["no_history"]
        assert [(r["attempt"], r["branch"]) for r in recs] == order
        # attempt 1 and every no_history attempt get no arrays; history attempt k gets attempts 1..k-1 of its chain
        assert calls[0] == [] and all(c == [] for c in calls[4:])
        for j, k in enumerate((2, 3, 4), start=1):
            assert [(a["attempt"], a["branch"]) for a in calls[j]] == [(1, None)] + [(x, "history") for x in range(2, k)]
        z = np.load(tmp_path / tr["states_file"])
        # the arrays of each attempt (as handed to the next history attempt) are exactly the policy's inputs
        for j, rec in enumerate(recs[:3]):  # attempts 1, 2h, 3h are handed on
            arr = calls[3][j]
            T = len(rec["eef_path"]) - 1  # policy steps run
            assert arr["top"].shape == (T, 224, 224, 3) and arr["wrist"].shape == (T, 224, 224, 3)
            assert arr["state"].shape == (T, 8) and arr["actions"].shape == (T, 7) and arr["success"] == rec["success"]
            q = list(range(0, T, 5))  # query steps (--replan_steps 5)
            assert len(inputs[j]) == len(q) == rec["num_inferences"]
            for s, (img, wr, st) in zip(q, inputs[j]):
                assert np.array_equal(arr["top"][s], img) and np.array_equal(arr["wrist"][s], wr)
                assert np.array_equal(arr["state"][s], st)
            tag = f"a{rec['attempt']}" if rec["branch"] is None else f"a{rec['attempt']}_{rec['branch']}"
            np.testing.assert_array_equal(arr["actions"], z[f"{tag}_actions_executed"])
            # every recorded frame is the image of that step: fake_images of the saved state's eef position
            for s in (0, T // 2, T - 1):
                img, wr = H.fake_images({"robot0_eef_pos": z[f"{tag}_states"][s][1:4]})
                assert np.array_equal(arr["top"][s], img) and np.array_equal(arr["wrist"][s], wr)
        # the record says which attempt was the context: none for attempt 1 and the no_history branch
        assert recs[0]["context"]["context_attempt"] is None
        assert all(r["context"]["context_attempt"] is None for r in tr["branches"]["no_history"])
        for k, r in zip((2, 3, 4), tr["branches"]["history"]):
            prev = [recs[0]] + tr["branches"]["history"][: k - 2]
            fail = [p["attempt"] for p in prev if not p["success"]]
            assert r["context"]["context_attempt"] == (fail[-1] if fail else None)
    # successes and failures both occur, so the context choice was exercised
    flat = [r["success"] for tr in d["trials"] for r in [tr["attempts"][0]] + tr["branches"]["history"]]
    assert any(flat) and not all(flat)


def test_history_none_gives_empty_arrays(tmp_path, fake_common):
    pol = ArraysPolicy(seed=7)
    _, d, *_ = run_fake(tmp_path, M.Options(attempts=3, history="none"), n=2, policy=pol)
    assert pol.calls == [[]] * 6
    assert all(a["context"]["context_attempt"] is None for tr in d["trials"] for a in tr["attempts"])


def test_policy_without_arrays_unchanged(tmp_path, fake_common):
    """A policy without set_history_arrays: no "context" record, nothing kept, and the result equals the one of a policy
    with the interface (the recording does not change the run) and the one of the committed runner (latent_m1.1)."""
    _, plain, _, _, _ = run_fake(tmp_path / "plain", M.Options(attempts=3, branches=True, save_states=True), n=3)
    _, arr, _, _, _ = run_fake(tmp_path / "arr", M.Options(attempts=3, branches=True, save_states=True), n=3,
                               policy=ArraysPolicy(seed=7))
    assert all("context" not in a for tr in plain["trials"] for a in [tr["attempts"][0]] + tr["branches"]["history"])

    def strip(d):
        return [{"init": tr["init_state"],
                 "att": [{k: v for k, v in a.items() if k not in ("seconds", "context")}
                         for a in tr["attempts"] + tr["branches"]["history"] + tr["branches"]["no_history"]]}
                for tr in d["trials"]]

    assert strip(plain) == strip(arr)
    # the runner as committed before E7.1 (tag latent_m1.1), same fake run
    src = subprocess.run(["git", "-C", str(M.LL_DIR), "show", "latent_m1.1:lib/multi_attempt.py"], capture_output=True,
                         text=True, check=True).stdout
    path = tmp_path / "multi_attempt_m11.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("multi_attempt_m11", path)
    old = importlib.util.module_from_spec(spec)
    sys.modules["multi_attempt_m11"] = old
    spec.loader.exec_module(old)
    env = H.FakeEnv()
    (tmp_path / "old").mkdir()
    np.random.seed(7)
    old.run_task(H.NoisePolicy(seed=7), H.args_for("libero_object", 3), 3, tmp_path / "old" / "task_03.json",
                 opts=old.Options(attempts=3, branches=True, save_states=True),
                 make_env=lambda task, res, seed: (env.seed(seed), env)[1])
    ref = json.loads((tmp_path / "old" / "task_03.json").read_text())
    drop = ("libero_latent_version",)  # the working tree's describe differs from the tag's
    assert {k: v for k, v in _no_seconds(ref).items() if k not in drop} == \
        {k: v for k, v in _no_seconds(plain).items() if k not in drop}
    for tr in plain["trials"]:
        a, b = np.load(tmp_path / "plain" / tr["states_file"]), np.load(tmp_path / "old" / tr["states_file"])
        assert sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)


# ----------------------------------------------------------------------------------------------------------------------
# cells and statistics

def test_cells_e71_group():
    import cells as C

    tasks = C.selection()
    cl = C.cells("e71")
    assert len(cl) == 30 and len(tasks) == 10
    assert cl == [f"e71/{c}/libero_90/{t}" for c in ("h", "nh", "b0") for t in tasks]
    for c in cl:
        exp, cond, suite, tid = C.parse(c)
        a = C.cell_args(c)
        kv = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
        assert (kv["--attempts"], kv["--save_states"], kv["--init_offset"], kv["--num_trials"]) == ("4", "1", "30", "20")
        assert (kv["--seed"], kv["--replan_steps"], kv["--suite"], kv["--task_ids"]) == ("7", "5", "libero_90", str(tid))
        assert kv["--out_dir"] == str(C.LL / "outputs/eval/e71" / cond / "libero_90")
        if cond == "h":
            assert kv["--branches"] == "1" and kv["--demo"] == "history" and "--history" not in kv
            assert (kv["--config"], kv["--checkpoint"]) == ("e71_h", str(C.LL / "outputs/checkpoints/e71_h/run/9999"))
        elif cond == "nh":
            assert kv["--history"] == "none" and kv["--demo"] == "history" and "--branches" not in kv
            assert (kv["--config"], kv["--checkpoint"]) == ("e71_nh", str(C.LL / "outputs/checkpoints/e71_nh/run/9999"))
        else:
            assert kv["--history"] == "none" and "--demo" not in kv and "--branches" not in kv
            assert (kv["--config"], kv["--checkpoint"]) == ("b0", str(C.CHECKPOINT))
    # the E0.4 cells keep their arguments
    a = C.cell_args("e04/k4/libero_90/6")
    assert "--init_offset" in a and a[a.index("--init_offset") + 1] == "0" and a[a.index("--config") + 1] == "b0"
    assert C.cells("e71_repro") == ["e71_repro/k1/libero_90/6"]
    a = C.cell_args("e71_repro/k1/libero_90/6")
    assert a[a.index("--num_trials") + 1] == "5" and a[a.index("--attempts") + 1] == "1"


def test_branch_rows():
    tr = {"init_state": 30, "attempts": [{"success": False, "attempt": 1}],
          "branches": {"history": [{"success": True, "attempt": 2}, {"success": False, "attempt": 3},
                                   {"success": True, "attempt": 4}],
                       "no_history": [{"success": False, "attempt": 2}, {"success": False, "attempt": 3},
                                      {"success": True, "attempt": 4}]}}
    assert [a["success"] for a in R.chain_attempts(tr, "history")] == [False, True, False, True]
    assert [a["success"] for a in R.chain_attempts(tr, "no_history")] == [False, False, False, True]
    with pytest.raises(ValueError):
        R.chain_attempts({"init_state": 0, "attempts": [{"success": True}] * 4}, "history")
    assert len(R.chain_attempts({"init_state": 0, "attempts": [{"success": True}] * 4})) == 4


# ----------------------------------------------------------------------------------------------------------------------
# e71_checks: the per-init-state checks on runs of the fake env (h: shared attempt 1 and two branches; nh: history none
# with the arrays interface; b0: history none, no interface)

def _fake_cells(tmp_path):
    out = {}
    for cond, opts, pol in (("h", M.Options(attempts=4, branches=True, save_states=True), ArraysPolicy(seed=7)),
                            ("nh", M.Options(attempts=4, history="none", save_states=True), ArraysPolicy(seed=7)),
                            ("b0", M.Options(attempts=4, history="none", save_states=True), H.NoisePolicy(seed=7))):
        _, d, path, _, _ = run_fake(tmp_path / cond, opts, n=3, policy=pol, env=H.FakeEnv(goal_dist=0.03))
        out[cond] = (d, path)
    return out


def test_e71_trial_checks_pass_and_catch_problems(tmp_path, fake_common):
    import copy

    import e71_checks as E

    runs = _fake_cells(tmp_path)
    for cond, (d, path) in runs.items():
        for tr in d["trials"]:
            assert E.trial_problems(tr, cond, "libero_object", 3, max_steps=40) == [], cond
            assert E.states_problems(path, tr, cond, min_xml=1) == [], cond
    # the three conditions start every init state from the same scene
    scenes = {c: [tr["attempts"][0]["scene"] for tr in d["trials"]] for c, (d, _) in runs.items()}
    assert scenes["h"] == scenes["nh"] == scenes["b0"]
    d = runs["h"][0]
    tr = next(t for t in d["trials"] if any(not a["success"] for a in [t["attempts"][0]] + t["branches"]["history"][:2]))

    def problems(edit):
        t = copy.deepcopy(tr)
        edit(t)
        return E.trial_problems(t, "h", "libero_object", 3, max_steps=40)

    def bad_seed(t):
        t["branches"]["no_history"][1]["policy_seed"] += 1

    def bad_scene(t):
        t["branches"]["history"][2]["scene"] = "0" * 16

    def bad_context(t):  # the no_history branch must never have a context
        t["branches"]["no_history"][0]["context"]["context_attempt"] = 1

    def stale_context(t):  # history branch: a context that is not the most recent failure
        a = t["branches"]["history"][2]
        a["context"]["context_attempt"] = None

    def missing_branch(t):
        del t["branches"]["no_history"]

    for edit, word in ((bad_seed, "policy seeds"), (bad_scene, "different scenes"), (bad_context, "context"),
                       (stale_context, "context"), (missing_branch, "branches")):
        p = problems(edit)
        assert p and any(word in x for x in p), (edit.__name__, p)
    # H with an empty context (attempt 1 succeeded) must equal R: init 0 is S then F F F (goal_dist 0.03)
    t0 = d["trials"][0]
    assert t0["attempts"][0]["success"] and t0["branches"]["history"][0]["context"]["context_attempt"] is None
    assert E.h_equals_r_count(d)["compared"] >= 1 and E.h_equals_r_count(d)["compared"] == E.h_equals_r_count(d)["identical"]
    t = copy.deepcopy(t0)
    t["branches"]["no_history"][0]["eef_path"][-1] = [9.0, 9.0, 9.0]
    p = E.trial_problems(t, "h", "libero_object", 3, max_steps=40)
    assert any("differs from R" in x for x in p), p
    # nh: a context in any attempt is a problem; b0: a context record is a problem
    t = copy.deepcopy(runs["nh"][0]["trials"][0])
    t["attempts"][2]["context"]["context_attempt"] = 1
    assert E.trial_problems(t, "nh", "libero_object", 3, max_steps=40)
    t = copy.deepcopy(runs["b0"][0]["trials"][0])
    t["attempts"][1]["context"] = {"context_attempt": None}
    assert E.trial_problems(t, "b0", "libero_object", 3, max_steps=40)


def test_e71_analysis_stats_on_fake_cells(tmp_path, fake_common, monkeypatch):
    """e71_analysis.stats on fake h / nh / b0 runs: the four branches come from the right chains, the paired tests use
    the same scenes, and the repeated-failure pairs are counted per condition (the same attempt tag in two cells is two
    different attempts)."""
    import e71_analysis as A

    runs = _fake_cells(tmp_path)
    paths = {f"e71/{c}/libero_90/3": path for c, (d, path) in runs.items()}
    monkeypatch.setattr(A.C, "selection", lambda: [3])
    monkeypatch.setattr(A.C, "result_path", lambda cell: paths[cell])
    rep = tmp_path / "rep"
    rep.mkdir()
    monkeypatch.setattr(A, "REP", rep)
    # fake labels: in the h cell every failure stops at subtask 0; in nh and b0 at the attempt number's parity, so that
    # mixing the cells up changes the counts
    labels = {"cells": []}
    for c, (d, path) in runs.items():
        fails = []
        for tr in d["trials"]:
            for b in (["history", "no_history"] if c == "h" else [None]):
                for a in A.chain(tr, b):
                    if not a["success"]:
                        fails.append({"init_state": tr["init_state"], "tag": A.tag(a),
                                      "stop": 0 if c == "h" else a["attempt"] % 2})
        labels["cells"].append({"result": f"outputs/eval/e71/{c}/libero_90/task_03.json", "task_id": 3,
                                "sequence": {"sequence": ["grasp x", "on x y"]}, "failures": fails})
    (rep / "e71_subtasks.json").write_text(json.dumps(labels))
    out = A.stats(n_boot=50)
    d_h, d_nh, d_b0 = runs["h"][0], runs["nh"][0], runs["b0"][0]
    want = {"H": [[a["success"] for a in [tr["attempts"][0]] + tr["branches"]["history"]] for tr in d_h["trials"]],
            "R": [[a["success"] for a in [tr["attempts"][0]] + tr["branches"]["no_history"]] for tr in d_h["trials"]],
            "NH": [[a["success"] for a in tr["attempts"]] for tr in d_nh["trials"]],
            "R0": [[a["success"] for a in tr["attempts"]] for tr in d_b0["trials"]]}
    for br, rows in want.items():
        assert out["branches"][br]["per_attempt"] == R.per_attempt(rows), br
        assert out["branches"][br]["cumulative"] == R.cumulative(rows), br
    assert out["mcnemar"]["H-R"]["within_4"] == R.mcnemar(want["H"], want["R"], K=4)
    assert set(out["mcnemar"]) == {"H-R", "H-NH", "NH-R0", "H-R0", "R-NH"}
    rf = out["repeat_failures"]
    for br, rows in want.items():
        pairs = sum(1 for r in rows for x, y in zip(r[:-1], r[1:]) if not x and not y)
        assert rf[br]["pairs"] == pairs, br
    assert rf["H"]["same"] == rf["H"]["pairs"] and rf["R"]["same"] == rf["R"]["pairs"]  # h cell: always subtask 0
    assert rf["NH"]["same"] == 0 and rf["R0"]["same"] == 0  # consecutive attempts have different parity
    assert (rep / "e71_stats.json").exists()
