"""E5.1 training and evaluation (latent_e51/GOAL_train.md section 4), CPU only: the runner hands the policy's commands
(before the L2 rotation) to set_history_arrays, --save_context, --context_bank, e51_data's commands, the e51t cells, the
context banks, the Bayesian references, the evaluation checks and the statistics.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import helpers as H
import latent
import multi_attempt as M
from test_e71 import ArraysPolicy, _no_seconds
from test_multi_attempt import fake_common, run_fake  # noqa: F401  (fixture)

THETA = 25.0


def _norm():
    from contextflow import config as _config
    from contextflow import data as _data

    return _data.load_norm_stats(f"{_config.CF_ROOT}/data/norm_stats.json")


def _ctx_equal(x: dict, y: dict) -> bool:
    return all(np.array_equal(x["demo_images"][c], y["demo_images"][c]) for c in x["demo_images"]) and all(
        x[k].dtype == y[k].dtype and np.array_equal(x[k], y[k]) for k in ("demo_state", "demo_actions"))


class BankPolicy(ArraysPolicy):
    """ArraysPolicy with set_context_arrays (HistoryPolicy's E5.1 method): records what it got."""

    def __init__(self, seed: int = 7):
        super().__init__(seed=seed)
        self.bank_calls: list = []

    def set_context_arrays(self, attempt):
        self.bank_calls.append(attempt)
        self.inputs.append([])
        self.history_info = {"context_attempt": None if attempt is None else attempt["attempt"],
                             "context_branch": None if attempt is None else attempt["branch"],
                             "context_steps": None if attempt is None else len(attempt["state"]),
                             "context_source": "bank"}


# ----------------------------------------------------------------------------------------------------------------------
# runner: commands before the rotation

def test_arrays_hold_the_commands_before_the_rotation(tmp_path, fake_common):
    """theta = 25: the actions handed to set_history_arrays are the policy's outputs (aK_actions_policy), not the
    rotated aK_actions_executed; e51_data's commands from the npz give the same context as the runner's arrays."""
    from contextflow.history import attempt_context

    import e51_data

    pol = ArraysPolicy(seed=7)
    _, d, out, env, _ = run_fake(tmp_path, M.Options(attempts=3, branches=True, save_states=True, theta=THETA), n=3,
                                 policy=pol, env=H.FakeEnv(goal_dist=0.03))
    norm = _norm()
    n_checked = 0
    for i, tr in enumerate(d["trials"]):
        z = np.load(tmp_path / tr["states_file"])
        calls = pol.calls[5 * i: 5 * i + 5]  # attempt 1, history 2..3, no_history 2..3
        arr1 = calls[2][0]  # history attempt 3 gets attempts 1 and 2h; attempt 1's arrays
        th = latent.scene_theta(THETA, i)
        for arr, tag in ((arr1, "a1"), (calls[2][1], "a2_history")):
            ap, ae = z[f"{tag}_actions_policy"], z[f"{tag}_actions_executed"]
            np.testing.assert_array_equal(arr["actions"], ap)
            assert not np.allclose(arr["actions"][:, :3], ae[:, :3])  # the rotation changed the executed translation
            # e51_data's rule (B0 without compensation: the command is the policy's action)
            k = int(tag[1])
            cmd, info = e51_data.commands({f"a{k}_actions_policy": ap, f"a{k}_actions_executed": ae}, k,
                                          {"kind": "l2", "theta": int(THETA), "compensate": False}, i)
            assert info["ok"] and info["max_rotated_minus_executed"] < 1e-12 and info["theta_deg"] == th
            np.testing.assert_array_equal(cmd, arr["actions"])
            from_npz = dict(arr, actions=cmd.astype(np.float32))
            assert _ctx_equal(attempt_context(from_npz, norm), attempt_context(arr, norm))
            n_checked += 1
    assert n_checked == 6


def test_compensated_commands(tmp_path, fake_common):
    """--compensate 1: the command (the target of the compensated expert) is rotate_translation(policy, -theta) and
    rotating it by theta gives the executed action (< 1e-12); the runner's arrays hold exactly that command."""
    import e51_data

    pol = ArraysPolicy(seed=7)
    _, d, *_ = run_fake(tmp_path, M.Options(attempts=2, save_states=True, theta=THETA, compensate=True), n=2,
                        policy=pol, env=H.FakeEnv(goal_dist=0.03))
    for i, tr in enumerate(d["trials"]):
        z = np.load(tmp_path / tr["states_file"])
        arr1 = pol.calls[2 * i + 1][0]
        th = latent.scene_theta(THETA, i)
        ap, ae = z["a1_actions_policy"], z["a1_actions_executed"]
        want = np.stack([latent.rotate_translation(x, -th) for x in ap])
        np.testing.assert_array_equal(arr1["actions"], want)
        back = np.stack([latent.rotate_translation(x, th) for x in want])
        assert np.max(np.abs(back - ae)) < 1e-12 and np.max(np.abs(ae - ap)) < 1e-12
        cmd, info = e51_data.commands(z, 1, {"kind": "l2", "theta": int(THETA), "compensate": True}, i)
        np.testing.assert_array_equal(cmd, want)
        assert info["ok"] and info["source"].startswith("rotate")
        assert 0 < info["float32_rounding_max"] < 1e-6  # the compensated commands are not exactly float32
        cmd_l1, info_l1 = e51_data.commands(z, 1, {"kind": "l1"}, i)  # L1 rule: the policy's actions == executed?
        assert not info_l1["executed_equal"]  # (here the executed actions differ: theta is set)


def _old_runner(tmp_path, rev: str):
    src = subprocess.run(["git", "-C", str(M.LL_DIR), "show", f"{rev}:lib/multi_attempt.py"], capture_output=True,
                         text=True, check=True).stdout
    path = tmp_path / f"multi_attempt_{rev}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(f"multi_attempt_{rev}", path)
    old = importlib.util.module_from_spec(spec)
    sys.modules[f"multi_attempt_{rev}"] = old
    spec.loader.exec_module(old)
    return old


@pytest.mark.parametrize("case", ["plain", "arrays", "plain_theta"])
def test_runner_without_new_options_unchanged(tmp_path, fake_common, case):
    """Without --save_context / --context_bank the result and the states file equal E7.1's last runner (fc67abc):
    a policy without set_history_arrays (also with theta), and one with it without theta."""
    theta = THETA if case == "plain_theta" else None
    mk = (lambda: ArraysPolicy(seed=7)) if case == "arrays" else (lambda: H.NoisePolicy(seed=7))
    opts = dict(attempts=3, branches=True, save_states=True, theta=theta)
    _, new, *_ = run_fake(tmp_path / "new", M.Options(**opts), n=3, policy=mk(), env=H.FakeEnv(goal_dist=0.03))
    old = _old_runner(tmp_path, "fc67abc")
    env = H.FakeEnv(goal_dist=0.03)
    (tmp_path / "old").mkdir()
    np.random.seed(7)
    old.run_task(mk(), H.args_for("libero_object", 3), 3, tmp_path / "old" / "task_03.json", opts=old.Options(**opts),
                 make_env=lambda task, res, seed: (env.seed(seed), env)[1])
    ref = json.loads((tmp_path / "old" / "task_03.json").read_text())
    drop = ("libero_latent_version",)
    assert {k: v for k, v in _no_seconds(ref).items() if k not in drop} == \
        {k: v for k, v in _no_seconds(new).items() if k not in drop}
    for tr in new["trials"]:
        a, b = np.load(tmp_path / "new" / tr["states_file"]), np.load(tmp_path / "old" / tr["states_file"])
        assert sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)


# ----------------------------------------------------------------------------------------------------------------------
# --save_context and --context_bank

def test_save_context_arrays_give_the_runners_context(tmp_path, fake_common):
    from contextflow.data import uniform_indices
    from contextflow.history import attempt_context

    norm = _norm()
    for name, pol in (("arrays", ArraysPolicy(seed=7)), ("b0", H.NoisePolicy(seed=7))):
        _, d, *_ = run_fake(tmp_path / name, M.Options(attempts=2, save_states=True, save_context=True, theta=THETA),
                            n=3, policy=pol, env=H.FakeEnv(goal_dist=0.03))
        assert d["multi_attempt"]["save_context"] is True
        for i, tr in enumerate(d["trials"]):
            z = np.load(tmp_path / name / tr["states_file"])
            T = len(tr["attempts"][0]["eef_path"]) - 1
            saved = {k: z[f"a1_context_{k}"] for k in M.CONTEXT_KEYS}
            np.testing.assert_array_equal(saved["frame_index"], uniform_indices(T, 8))
            np.testing.assert_array_equal(saved["actions"], z["a1_actions_policy"])  # commands, before the rotation
            assert saved["top"].shape == (8, 224, 224, 3) and saved["state"].shape == (T, 8)
            if name == "arrays":  # the in-memory arrays that attempt 2 got
                arr1 = pol.calls[2 * i + 1][0]
                assert _ctx_equal(attempt_context(saved, norm), attempt_context(arr1, norm))
            else:  # B0: the frames are the policy's camera inputs (fake images of the saved states)
                for j, s in enumerate(saved["frame_index"]):
                    img, wr = H.fake_images({"robot0_eef_pos": z["a1_states"][s][1:4]})
                    assert np.array_equal(saved["top"][j], img) and np.array_equal(saved["wrist"][j], wr)
            assert "context" not in tr["attempts"][0] or name == "arrays"
    with pytest.raises(ValueError):
        M.Options(attempts=2, save_context=True)  # needs --save_states 1


def _bank(tmp_path, src_dir, d, entries_fn) -> pathlib.Path:
    ent = {}
    for tr in d["trials"]:
        ent[str(tr["init_state"])] = entries_fn(tr)
    p = tmp_path / "bank.json"
    p.write_text(json.dumps({"entries": ent}))
    return p


def test_context_bank_cells(tmp_path, fake_common, monkeypatch):
    """A control run: attempt 1 has the empty context (set_history_arrays([])), attempt 2 the bank's attempt (any
    outcome) through set_context_arrays, recorded; an entry without npz gives None (empty); attempt 1 equals the H
    run's attempt 1; a missing init state is an error."""
    src_pol = ArraysPolicy(seed=7)
    _, src, *_ = run_fake(tmp_path / "h", M.Options(attempts=2, branches=True, save_states=True, save_context=True,
                                                    theta=THETA), n=3, policy=src_pol, env=H.FakeEnv(goal_dist=0.03))
    monkeypatch.setenv("LL_ROOT", str(tmp_path))
    rows = {tr["init_state"]: tr for tr in src["trials"]}

    def entry(tr):  # init i -> attempt 1 of init (i + 1) % 3; init 2 gets an empty entry
        i = tr["init_state"]
        if i == 2:
            return {"npz": None, "prefix": None, "cell": "src", "init_state": 0, "attempt": 1, "branch": None,
                    "success": False}
        j = (i + 1) % 3
        return {"npz": f"h/{rows[j]['states_file']}", "prefix": "a1_context", "cell": "src", "init_state": j,
                "attempt": 1, "branch": None, "success": bool(rows[j]["attempts"][0]["success"])}

    bank = _bank(tmp_path, tmp_path / "h", src, entry)
    pol = BankPolicy(seed=7)
    _, d, *_ = run_fake(tmp_path / "ca", M.Options(attempts=2, save_states=True, theta=THETA, context_bank=str(bank)),
                        n=3, policy=pol, env=H.FakeEnv(goal_dist=0.03))
    assert d["multi_attempt"]["context_bank"] == str(bank) and len(d["context_bank_sha1"]) == 40
    assert pol.calls == [[], [], []]  # set_history_arrays only for attempt 1 (empty)
    assert len(pol.bank_calls) == 3
    for i, tr in enumerate(d["trials"]):
        a1, a2 = tr["attempts"]
        assert a1["context"]["context_attempt"] is None and "context_bank" not in a1
        assert a2["context_bank"] == entry(rows[i])
        got = pol.bank_calls[i]
        if i == 2:
            assert got is None and a2["context"]["context_attempt"] is None
        else:
            j = (i + 1) % 3
            z = np.load(tmp_path / "h" / rows[j]["states_file"])
            for k in M.CONTEXT_KEYS:
                np.testing.assert_array_equal(got[k], z[f"a1_context_{k}"])
            assert a2["context"]["context_steps"] == len(z["a1_context_state"]) and a2["context"]["context_source"] == "bank"
        # attempt 1 is the H run's attempt 1 (same model, scene, random stream, empty context)
        h1 = rows[i]["attempts"][0]
        assert {k: v for k, v in a1.items() if k != "seconds"} == {k: v for k, v in h1.items() if k != "seconds"}
        assert a2["policy_seed"] == rows[i]["branches"]["history"][0]["policy_seed"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"entries": {"0": entry(rows[0])}}))
    with pytest.raises(KeyError):
        run_fake(tmp_path / "bad", M.Options(attempts=2, save_states=True, context_bank=str(bad)), n=2, policy=BankPolicy(7))
    with pytest.raises(ValueError):
        M.Options(attempts=2, branches=True, context_bank=str(bank))
    with pytest.raises(TypeError):  # a policy without set_context_arrays
        run_fake(tmp_path / "nob", M.Options(attempts=2, save_states=True, context_bank=str(bank)), n=1,
                 policy=ArraysPolicy(7))


# ----------------------------------------------------------------------------------------------------------------------
# cells

def test_cells_e51t(tmp_path, monkeypatch):
    import cells as C

    monkeypatch.setattr(C, "BANK_DIR", tmp_path / "no_banks")  # the real outputs/bank may exist: check the error here

    th = C.e51t_thetas()
    assert th == {"train": [25, 28, 31], "test": [15, 45]}
    assert C.e51t_l2_thetas() == [15, 25, 28, 31, 45]
    n = {c: len(C.cells(f"e51t_{c}")) for c in C.E51T_CONDS}
    assert n == {"h": 37, "nh": 37, "b0": 37, "or": 37, "ca": 37, "cb": 7}
    assert len(C.cells("e51t")) == 192 and len(set(C.cells("e51t"))) == 192 and len(C.cells("e51t_repro")) == 7
    assert C.cells("e51t_main")[0].startswith("e51t_h/") and len(C.cells("e51t_main")) == 37 * 4
    attempts = 0
    for cell in C.cells("e51t") + C.cells("e51t_repro"):
        exp, cond, suite, tid = C.parse(cell)
        if exp in ("e51t_ca", "e51t_cb"):
            with pytest.raises(FileNotFoundError):  # no bank file yet: an error, never an empty context
                C.cell_args(cell)
            continue
        a = C.cell_args(cell)
        kv = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
        flags = set(x for x in a if x.startswith("--"))
        assert (kv["--seed"], kv["--replan_steps"], kv["--suite"], kv["--task_ids"]) == ("7", "5", suite, str(tid))
        assert kv["--out_dir"] == str(C.LL / "outputs/eval" / exp / cond / suite) and kv["--exclude"] == ""
        if exp == "e51t_repro":
            assert (kv["--init_offset"], kv["--num_trials"], kv["--attempts"], kv["--config"]) == ("0", "5", "1", "b0")
            assert "--save_states" not in flags and "--l1_judge" not in flags
            continue
        c = exp[len("e51t_"):]
        assert kv["--save_states"] == "1" and kv["--attempts"] == str({"h": 4, "nh": 4, "b0": 4, "or": 1}[c])
        if cond.startswith("l1h_"):
            _, g, h = cond.split("_")
            assert suite == "libero_goal" and tid == latent.resolve_group(g)["scene_task_id"]
            assert (kv["--init_offset"], kv["--num_trials"]) == (("0", "50") if g == "wine" else ("35", "15"))
            assert (kv["--l1_group"], kv["--l1_judge"], kv["--l1_hidden"]) == (g, "hidden", f"fixed:{h}")
            assert kv["--l1_instruction"] == (h if c == "or" else "empty")
            assert "--theta" not in flags
            attempts += int(kv["--num_trials"]) * {"h": 7, "nh": 4, "b0": 4, "or": 1}[c]
        else:
            assert (kv["--init_offset"], kv["--num_trials"]) == ("35", "15")
            assert kv["--theta"] == str(int(cond[4:])) and int(cond[4:]) in (15, 25, 28, 31, 45)
            assert ("--compensate" in flags) == (c == "or") and "--l1_group" not in flags
            attempts += 15 * {"h": 7, "nh": 4, "b0": 4, "or": 1}[c]
        want_model = {"h": ("e51_h", C.LL / "outputs/checkpoints/e51_h/run/9999"),
                      "nh": ("e51_nh", C.LL / "outputs/checkpoints/e51_nh/run/9999"),
                      "b0": ("b0", C.CHECKPOINT), "or": ("b0", C.CHECKPOINT)}[c]
        assert (kv["--config"], kv["--checkpoint"]) == (want_model[0], str(want_model[1]))
        assert ("--branches" in flags) == (c == "h") and ("--demo" in flags) == (c in ("h", "nh"))
        assert kv.get("--history") == {"h": None, "nh": "none", "b0": "none", "or": None}[c]
        assert ("--save_context" in flags) == (c == "h" or (c == "or" and cond.startswith("l1h_")))
        assert "--context_bank" not in flags
    # the attempts of section 1.6 without the controls (H/R 4375, NH 2500, R0 2500, oracle 625)
    assert attempts == 4375 + 2500 + 2500 + 625
    with pytest.raises(ValueError):
        C.cell_args("e51t_cb/l2_t25/libero_spatial/6")  # control b is L1 only
    with pytest.raises(ValueError):
        C.cell_args("e51t_h/l1h_bowl_drawer/libero_goal/1")


def test_cells_e51t_bank_and_theta_errors(tmp_path, monkeypatch):
    import cells as C

    cell = "e51t_ca/l2_t25/libero_spatial/6"
    monkeypatch.setattr(C, "BANK_DIR", tmp_path / "bank")
    p = C.bank_path(cell)
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    a = C.cell_args(cell)
    kv = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
    assert kv["--context_bank"] == str(p) and kv["--attempts"] == "2" and kv["--demo"] == "history"
    assert (kv["--config"], kv["--checkpoint"]) == ("e51_h", str(C.LL / "outputs/checkpoints/e51_h/run/9999"))
    assert "--branches" not in kv and "--history" not in kv and "--save_context" not in kv
    monkeypatch.setattr(C, "THETA_FILE", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        C.cells("e51t_h")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"train_thetas": [25, 28, 31], "test_thetas": [15, 28], "ok": True}))
    monkeypatch.setattr(C, "THETA_FILE", bad)
    with pytest.raises(ValueError):
        C.e51t_thetas()


# ----------------------------------------------------------------------------------------------------------------------
# context banks

def _fake_results(tmp_path, monkeypatch):
    """Fake e51t_h / e51t_or results (attempt 1 only, with states files that hold a1_context arrays) for every cell."""
    import cells as C

    root = tmp_path / "ll"
    monkeypatch.setattr(C, "BANK_DIR", root / "outputs/bank")
    paths = {}
    rng = np.random.default_rng(0)
    for cell in C.cells("e51t_h") + C.cells("e51t_or"):
        exp, cond, suite, tid = C.parse(cell)
        off, n = C.e51t_inits(cond)
        p = root / "outputs/eval" / exp / cond / suite / f"task_{tid:02d}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        trials = []
        for i in range(off, off + n):
            sf = f"task_{tid:02d}_states/init_{i:02d}.npz"
            (p.parent / sf).parent.mkdir(exist_ok=True)
            np.savez(p.parent / sf, **{f"a1_context_{k}": np.zeros(2) for k in M.CONTEXT_KEYS})
            ok = bool(rng.random() < 0.5)
            a = {"attempt": 1, "success": ok, "steps": 10, "scene": f"s{suite}{tid}{i}"}
            if cond.startswith("l1h_"):
                a["l1"] = {"selected": rng.choice(["stove", "plate", None]), "outcome": "x"}
            else:
                a["l2"] = {"theta_deg": latent.scene_theta(int(cond[4:]), i)}
            trials.append({"init_state": i, "attempts": [a], "states_file": sf})
        p.write_text(json.dumps({"trials": trials}))
        paths[cell] = p
    monkeypatch.setattr(C, "result_path", lambda cell: paths[cell])
    import e51_bank

    monkeypatch.setattr(e51_bank, "LL", root)
    monkeypatch.setattr(e51_bank, "REP", root / "outputs/report")
    return root, paths


def test_banks_follow_the_rules(tmp_path, monkeypatch):
    import cells as C
    import e51_bank as BK

    root, paths = _fake_results(tmp_path, monkeypatch)
    out = BK.build()
    files = {c: json.loads(C.bank_path(c).read_text())["entries"] for c in C.cells("e51t_ca") + C.cells("e51t_cb")}
    first = {c: C.bank_path(c).read_text() for c in files}
    BK.build()  # twice: the same files
    assert {c: C.bank_path(c).read_text() for c in files} == first
    by = {}
    for c, ent in files.items():
        exp, cond, suite, tid = C.parse(c)
        off, n = C.e51t_inits(cond)
        assert sorted(int(i) for i in ent) == list(range(off, off + n))
        for i, e in ent.items():
            if exp == "e51t_ca":
                assert e["init_state"] != int(i)  # never this scene's own init state
                assert e["cell"].startswith("e51t_h/") and e["prefix"] == "a1_context"
                if cond.startswith("l1h_"):
                    g = cond.split("_")[1]
                    assert e["cell"] == f"e51t_h/l1h_{g}_{latent.GROUPS[g]['candidates'][0][0]}/{suite}/{tid}"
                    j = int(np.random.default_rng([BK.GROUP_NUMBER[g], int(i)]).choice(
                        [x for x in range(off, off + n) if x != int(i)]))
                    assert e["init_state"] == j
                else:
                    src = json.loads(paths[e["cell"]].read_text())
                    a1 = next(t for t in src["trials"] if t["init_state"] == e["init_state"])["attempts"][0]
                    assert not a1["success"] and C.parse(e["cell"])[2:] == (suite, tid)
                by.setdefault((exp, cond.split("_")[1] if cond.startswith("l1h_") else (suite, tid), i), []).append(e)
            else:
                assert e["cell"] == f"e51t_or/{cond}/{suite}/{tid}" and e["init_state"] == int(i)
                src = json.loads(paths[e["cell"]].read_text())
                ok = next(t for t in src["trials"] if t["init_state"] == int(i))["attempts"][0]["success"]
                assert (e["npz"] is None) == (not ok)
    # L1: every hidden goal of a group gets the same entry; L2: every angle of (task, init state)
    for k, v in by.items():
        assert all(x == v[0] for x in v), k
        assert len(v) in (2, 3, 5)
    assert out["cb_empty"] and sum(out["cb_empty"].values()) > 0


# ----------------------------------------------------------------------------------------------------------------------
# Bayesian references

def test_bayes_references():
    from fractions import Fraction as F

    import e51_bayes as B

    r = B.references(2, 0.9)
    assert [round(100 * x) for x in r["posterior"]] == [45, 90, 99, 100]
    assert [round(100 * x) for x in r["independent"]] == [45, 70, 83, 91]
    assert [round(100 * x) for x in B.last_only(3, 0.9)] == [30, 60, 77, 87]
    assert B.last_only(3, F(1)) == [F(1, 3), F(2, 3), F(5, 6), F(11, 12)]
    assert B.last_only(2, F(1)) == B.posterior(2, F(1)) == [F(1, 2), F(1), F(1), F(1)]
    assert B.posterior(3, F(1)) == [F(1, 3), F(2, 3), F(1), F(1)]
    for N in (2, 3, 5):
        for q in (0.5, 0.9, 1.0):
            p, lo, ind = B.posterior(N, q), B.last_only(N, q), B.independent(N, q)
            assert all(a >= b - 1e-12 >= c - 2e-12 for a, b, c in zip(p, lo, ind)), (N, q)
            assert p[0] == pytest.approx(q / N) and lo[0] == pytest.approx(q / N) and ind[0] == pytest.approx(q / N)
    pooled = B.pooled([{"name": "bowl", "N": 3, "q": 0.9, "scenes": 45}, {"name": "switch", "N": 2, "q": 0.9, "scenes": 30}])
    assert pooled["pooled"]["posterior"][1] == pytest.approx((45 * 0.6 + 30 * 0.9) / 75)
    g = B.gaps(B.references(3, 0.9))
    assert g["K4"]["posterior_minus_last_only"] == pytest.approx(100 * (B.posterior(3, 0.9)[3] - B.last_only(3, 0.9)[3]))


# ----------------------------------------------------------------------------------------------------------------------
# evaluation checks on fake runs

def _spec(cond, K, theta=THETA):
    return {"cond": cond, "K": K, "suite": "libero_object", "task_id": 3, "l1": None, "theta": int(theta),
            "inits": [0, 1, 2]}


def test_e51t_trial_checks_catch_problems(tmp_path, fake_common, monkeypatch):
    import e51t_checks as E

    monkeypatch.setattr(E.LC, "MAX_STEPS", dict(E.LC.MAX_STEPS, libero_object=40))
    runs = {}
    for cond, opts, pol in (
            ("h", M.Options(attempts=4, branches=True, save_states=True, save_context=True, theta=THETA), ArraysPolicy(7)),
            ("nh", M.Options(attempts=4, history="none", save_states=True, theta=THETA), ArraysPolicy(7)),
            ("b0", M.Options(attempts=4, history="none", save_states=True, theta=THETA), H.NoisePolicy(7)),
            ("or", M.Options(attempts=1, save_states=True, theta=THETA, compensate=True), H.NoisePolicy(7))):
        _, d, path, _, _ = run_fake(tmp_path / cond, opts, n=3, policy=pol, env=H.FakeEnv(goal_dist=0.03))
        runs[cond] = (d, path)
    for cond, (d, path) in runs.items():
        for tr in d["trials"]:
            assert E.trial_problems(tr, _spec(cond, d["attempts"]), None, path, 40) == [], cond
    # the control run: bank from the h run
    monkeypatch.setenv("LL_ROOT", str(tmp_path))
    hd = runs["h"][0]
    ent = {str(tr["init_state"]): {"npz": f"h/{hd['trials'][(k + 1) % 3]['states_file']}", "prefix": "a1_context",
                                   "cell": "h", "init_state": (k + 1) % 3, "attempt": 1, "branch": None,
                                   "success": bool(hd["trials"][(k + 1) % 3]["attempts"][0]["success"])}
           for k, tr in enumerate(hd["trials"])}
    bank = tmp_path / "bank.json"
    bank.write_text(json.dumps({"entries": ent}))
    monkeypatch.setattr(E, "LL", tmp_path)
    _, dca, pca, _, _ = run_fake(tmp_path / "ca", M.Options(attempts=2, save_states=True, theta=THETA, context_bank=str(bank)),
                                 n=3, policy=BankPolicy(7), env=H.FakeEnv(goal_dist=0.03))
    for tr in dca["trials"]:
        assert E.trial_problems(tr, _spec("ca", 2), ent, pca, 40) == []
        assert E.identical(tr["attempts"][0], hd["trials"][tr["init_state"]]["attempts"][0])
    d, path = runs["h"]
    tr = next(t for t in d["trials"] if any(not a["success"] for a in [t["attempts"][0]] + t["branches"]["history"][:2]))

    def problems(edit, cond="h", t0=tr, bank_=None, K=4):
        t = copy.deepcopy(t0)
        edit(t)
        return E.trial_problems(t, _spec(cond, K), bank_, None, 40)

    def bad_scene(t):
        t["branches"]["history"][1]["scene"] = "0" * 16

    def bad_seed(t):
        t["branches"]["no_history"][0]["policy_seed"] += 1

    def bad_context(t):
        t["branches"]["no_history"][1]["context"]["context_attempt"] = 1

    def missing_branch(t):
        del t["branches"]["history"]

    def bad_theta(t):
        t["attempts"][0]["l2"]["theta_deg"] = -t["attempts"][0]["l2"]["theta_deg"]

    for edit, word in ((bad_scene, "different scenes"), (bad_seed, "policy seeds"), (bad_context, "context"),
                       (missing_branch, "branches"), (bad_theta, "theta")):
        p = problems(edit)
        assert p and any(word in x for x in p), (edit.__name__, p)
    # a control whose attempt 2 did not record its bank entry, or recorded another one
    tca = dca["trials"][0]

    def wrong_bank(t):
        t["attempts"][1]["context_bank"] = dict(t["attempts"][1]["context_bank"], init_state=99)

    p = problems(wrong_bank, "ca", tca, ent, K=2)
    assert any("bank" in x for x in p), p
    # a control's attempt 1 that differs from H's attempt 1 is caught by identical()
    a = copy.deepcopy(tca["attempts"][0])
    a["eef_path"][-1] = [9.0, 9.0, 9.0]
    assert not E.identical(a, hd["trials"][0]["attempts"][0])
    # cells with different hidden goals: the same trajectory may be a success in one and a wrong goal in the other
    x = {"steps": 40, "num_inferences": 8, "ended_by": "success", "scene": "s", "np_rng_before_reset": "r",
         "first_close": None, "eef_path": [[0, 0, 0]], "success": True,
         "l1": {"hidden": "plate", "outcome": "success", "selected": "plate", "goal_first_step": {"plate": 40},
                "goal_at_start": {"plate": False}, "selected_tie": None, "env_done_first_step": None,
                "satisfied_at_end": {"plate": True}}}
    y = copy.deepcopy(x)
    y.update(ended_by="wrong_goal", success=False)
    y["l1"].update(hidden="stove", outcome="wrong_goal")
    assert E.l1_same(x, y) and not E.identical(x, y)
    y["eef_path"] = [[0, 0, 1]]
    assert not E.l1_same(x, y)
    # the states file: a1_context arrays present in h, and the rotated actions are not the commands
    assert E.states_problems(path, d["trials"][0], _spec("h", 4)) == []
    assert E.states_problems(runs["nh"][1], runs["nh"][0]["trials"][0], _spec("nh", 4)) == []


# ----------------------------------------------------------------------------------------------------------------------
# statistics

def _rec(success, sel=None, attempt=1):
    return {"attempt": attempt, "success": success, "l1": {"selected": sel}, "context": {}}


def test_l1_choices_and_controls():
    import e51_analysis as A

    # one scene (group bowl, hidden plate, init 35): R branch picks stove, cabinet, stove, plate
    keys = [("l1", "bowl", "plate", 35), ("l1", "bowl", "stove", 35)]
    mk = lambda xs: [_rec(s == "plate" if k[2] == "plate" else s == "stove", s, j + 1) for j, s in enumerate(xs)]  # noqa: E731
    scs = []
    for k in keys:
        seq = {"R": ["stove", "cabinet", "stove", "plate"], "H": ["stove", "cabinet", "plate", "plate"],
               "NH": [None, "stove", "stove", "cabinet"], "R0": ["plate"] * 4}
        sc = {br: [_rec((s == k[2]), s, j + 1) for j, s in enumerate(v)] for br, v in seq.items()}
        sc["oracle"] = {"success": True}
        sc["A"] = [sc["H"][0], _rec(True, k[2], 2)]
        sc["B"] = [sc["H"][0], _rec(False, "cabinet", 2)]
        sc["bank_a"] = {"completed": "stove", "npz": "x"}
        sc["bank_b"] = {"npz": "x"}
        scs.append(sc)
    del mk
    ch = A.l1_choices(scs, keys)
    assert ch["first_attempt"]["R"]["counts"] == {"stove": 1} and ch["first_attempt"]["NH"]["counts"] == {"none": 1}
    r = ch["reselection"]["R"]
    # hidden plate: attempts 2..4 before the success at 4: 2 (cabinet; prev stove wrong), 3 (stove: earlier miss),
    # 4 (plate; prev stove: not recent, earlier {cabinet}); hidden stove: attempt 1 succeeded -> nothing
    assert (r["attempts"], r["prev_wrong"], r["recent"], r["earlier_possible"], r["earlier"]) == (3, 3, 0, 2, 1)
    nh = ch["reselection"]["NH"]  # hidden plate: 2 stove (prev none), 3 stove (recent), 4 cabinet; hidden stove: 2 ends
    assert (nh["attempts"], nh["recent"], nh["none"]) == (4, 1, 0)
    c = A.controls(scs, keys)
    # attempt 1 failed only in the plate scene (R's attempt 1 is stove)
    assert c["A"]["scenes_attempt1_failed"] == 1 and c["A"]["control_successes"] == 1 and c["A"]["R_successes"] == 0
    assert c["A"]["vs_R"]["a_only"] == 1 and c["B"]["control_successes"] == 0
    assert c["A"]["by_context"]["context_did_not_complete_hidden_goal"]["scenes"] == 1


def test_g2_reading():
    import e51_analysis as A

    def block(h4, r4, post4, ctl_p, ctl_rate, r_rate):
        def br(c4):
            return {"cumulative": [c4 / 2, c4 * 0.8, c4 * 0.9, c4]}
        b = {"branches": {"H": br(h4), "R": br(r4)},
             "bayes": {"pooled": {"posterior": [0, post4 * 0.8, 0, post4], "last_only": [0, 0, 0, post4 - 0.05]}},
             "mcnemar": {"H-R": {"within_4": {}, "within_2": {}}},
             "controls": {c: {"vs_R": {"p_exact": ctl_p}, "control_rate": ctl_rate, "R_rate": r_rate, "used": 10}
                          for c in ("A", "B")}}
        return b

    g = A.g2(block(0.80, 0.60, 0.85, 0.5, 0.3, 0.3))
    assert g["K4"]["gain_ok"] and g["K4"]["bayes_ok"] and g["K4"]["plan_7_7"] and g["K4"]["plan_10"] and g["met"]
    assert not A.g2(block(0.70, 0.60, 0.85, 0.5, 0.3, 0.3))["met"]  # +10 points only
    assert not A.g2(block(0.80, 0.60, 0.95, 0.5, 0.3, 0.3))["K4"]["bayes_ok"]  # 15 points below the reference
    g = A.g2(block(0.80, 0.60, 0.85, 0.01, 0.5, 0.3))  # a control significantly better than R
    assert not g["K4"]["plan_7_7"] and not g["K4"]["plan_10"] and not g["met"]
    g = A.g2(block(0.80, 0.60, 0.85, 0.5, 0.35, 0.3))  # a control higher than R but not significant
    assert g["K4"]["plan_7_7"] and not g["K4"]["plan_10"] and not g["met"]
