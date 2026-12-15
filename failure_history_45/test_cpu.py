"""Integration tests with the project's real multi_attempt and synthetic LIBERO helpers.
Run with python test_cpu.py /path/to/latent_e51/ll . Only NumPy is required.
"""

import contextlib
import io
import json
import math
import os
from types import SimpleNamespace
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ll = (
    Path(sys.argv.pop(1)).resolve()
    if __name__ == "__main__"
    else Path(__file__).resolve().parents[1] / "latent_e51/ll"
)
sys.path[:0] = [str(ll / p) for p in ("lib", "tests", "code_cf")]
import helpers
import multi_attempt as m
import latent
from libero_icl import common
import experiment as ex
from summary import ARMS, PREFIX, package_id, save_json, summarize, verify_rows


class Policy:
    """Non-learning probe. Exercise the actual recording, history loading, reseeding and resets."""

    def __init__(self):
        self.key = 314
        self.got = []
        self.history_info = {}
        self.h = None

    def set_task(self, *args):
        pass

    def get_rng_state(self):
        return self.key

    def set_rng_state(self, x):
        self.key = x

    def reseed(self, x):
        self.key = x

    def set_history_arrays(self, x):
        self.h = x[-1] if x else None
        self.history_info = {"context_steps": len(self.h["state"]) if self.h else None}

    def set_context_arrays(self, x):
        self.h = x
        self.got.append(x)
        self.history_info = {"context_source": "bank", "context_steps": len(x["state"])}

    def infer(self, image, wrist, state, prompt):
        cmds = np.zeros((5, 7), float)
        cmds[:, 0] = 0.1
        cmds[:, 1] = np.random.default_rng(self.key).uniform(-0.02, 0.02, 5)
        cmds[:, -1] = -1.0
        self.key += 1
        if self.h:
            angle, _ = ex.estimate_deg(self.h["actions"], self.h["state"])
            cmds[:, :3] = cmds[:, :3] @ latent.rot_z(-angle).T
        return cmds, {}


def build(goal_dist=1.0):
    env = helpers.FakeEnv(goal_dist=goal_dist)
    suite = helpers.FakeSuite(n_init=50)
    opts = m.Options(attempts=2, branches=True, theta=45.0)
    args = helpers.args_for("libero_goal", 15)
    task = m.Task(
        env,
        Policy(),
        args,
        opts,
        "libero_goal",
        7,
        suite.get_task(7),
        suite.get_task_init_states(7),
        l2=latent.RotatedActions(env, 45.0),
    )
    task.max_steps = 32
    return task


def imgs(obs):
    return helpers.fake_images(obs, size=8)


class Smoke(unittest.TestCase):
    def setUp(self):
        np.random.seed(7)
        p = patch.object(common, "obs_to_images", imgs)
        p.start()
        self.addCleanup(p.stop)

    def test_unchanged_first_and_branches(self):
        t = build()
        state = np.random.get_state()
        observed = [ex.trial(m, t, i) for i in (35, 36)]
        np.random.set_state(state)
        orig = build()
        expected = [m.run_scene(orig, i) for i in (35, 36)]
        for row, old in zip(observed, expected):
            for a, b in [
                (row["first"], old["attempts"][0]),
                (row["arms"]["own"], old["branches"]["history"][0]),
                (row["arms"]["empty"], old["branches"]["no_history"][0]),
            ]:
                for k in [
                    "scene",
                    "np_rng_before_reset",
                    "eef_path",
                    "steps",
                    "success",
                    "policy_seed",
                    "l2",
                ]:
                    self.assertEqual(a[k], b[k])

    def test_sign_and_commands(self):
        for i, angle in [(35, -45), (36, 45)]:
            t = build()
            row = ex.trial(m, t, i)
            self.assertEqual(set(ARMS), set(row["arms"]))
            self.assertEqual(len(t.policy.got), 2)
            x, y = t.policy.got
            self.assertEqual(len(x["actions"]), PREFIX)
            self.assertTrue(np.array_equal(x["actions"], y["actions"]))
            self.assertTrue(np.array_equal(x["state"][0], y["state"][0]))
            self.assertFalse(np.array_equal(x["state"], y["state"]))
            self.assertAlmostEqual(row["theta_est"], angle, places=3)
            z = row["arms"]
            self.assertTrue(all(a["l2"]["theta_deg"] == angle for a in z.values()))
            self.assertEqual(len({a["policy_seed"] for a in z.values()}), 1)
            self.assertEqual(z["same"]["eef_path"], z["fit"]["eef_path"])
            self.assertNotEqual(z["same"]["eef_path"], z["opposite"]["eef_path"])

    def test_success_skips_retry(self):
        t = build(0.001)
        row = ex.trial(m, t, 35)
        self.assertTrue(row["first"]["success"])
        self.assertEqual(row["arms"], {})

    def test_uninformative_commands(self):
        self.assertEqual(ex.estimate_deg(np.zeros((25, 7)), np.zeros((25, 8))), (0.0, True))

    def test_score_and_invalid_seed(self):
        t = build()
        rows = [ex.trial(m, t, i) for i in range(35, 50)]
        d = dict(
            task="goal07",
            suite="libero_goal",
            tid=7,
            version=package_id(),
            render="colorspace_linear",
            checkpoint="fake",
            code={},
            seed=7,
            prefix=PREFIX,
            replan_steps=5,
            trials=rows,
        )
        with tempfile.TemporaryDirectory() as out:
            p = Path(out)
            save_json(p / "goal07.json", d)
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(p)
            self.assertIn("15 个", (p / "report.md").read_text())
            self.assertEqual(len((p / "queries.csv").read_text().splitlines()), 16)
        d["trials"][0]["arms"]["same"]["policy_seed"] += 1
        self.assertRaises(ValueError, verify_rows, d)

    def test_full_entry_and_resume(self):
        ev = SimpleNamespace(build_policy=lambda a, i: Policy(), render_mode=lambda: "colorspace_linear")
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
            patch.dict(os.environ, {"LL_ROOT": str(ll), "FH_LEROBOT": ""}),
            patch.object(ex, "preflight", return_value=(m, common, ev)),
            patch.object(common, "get_suite", lambda s: helpers.FakeSuite(50)),
            patch.object(common, "make_env", lambda *args, **kw: helpers.FakeEnv(goal_dist=1.0)),
            patch.dict(common.MAX_STEPS, {"libero_goal": 32}),
        ):
            out = Path(tmp)
            ex.run_one("goal07", out)
            path = out / "goal07.json"
            first = path.read_bytes()
            ex.run_one("goal07", out)
            self.assertEqual(first, path.read_bytes())
            summarize(out)
            self.assertIn("same − opposite", (out / "report.md").read_text())

    def test_h20_plan_and_lock(self):
        import h20

        jobs = h20.plan({"CUDA_VISIBLE_DEVICES": "7,6,5,4,3,2,1,0", "FH_EGL_IDS": "3,1,0,2,4,5,6,7"})
        self.assertEqual((jobs[0]["cuda"], jobs[0]["egl"]), ("7", "3"))
        self.assertEqual(len({j["file"] for j in jobs}), 8)
        self.assertEqual(sum(len(j["indices"]) for j in jobs if not j["replica"]), 90)
        self.assertEqual(sum(len(j["indices"]) for j in jobs if j["replica"]), 4)
        self.assertRaises(ValueError, h20.plan, {"CUDA_VISIBLE_DEVICES": "0,1"})
        with tempfile.TemporaryDirectory() as tmp:
            with h20.locked(Path(tmp)):
                with self.assertRaises(RuntimeError):
                    with h20.locked(Path(tmp)):
                        pass

    def test_worker_environment_and_exit(self):
        import h20

        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)
            child = root / "experiment.py"
            child.write_text("""import os,sys
print('slot',os.environ['CUDA_VISIBLE_DEVICES'],os.environ['MUJOCO_EGL_DEVICE_ID'],sys.argv[1], '--replica' in sys.argv)
""")
            jobs = h20.plan({"CUDA_VISIBLE_DEVICES": "7,6,5,4,3,2,1,0", "FH_EGL_IDS": "3,1,0,2,4,5,6,7"})
            with patch.object(h20, "HERE", root), h20.locked(root) as fd:
                h20.run_wave(root, jobs, fd)
                for j in jobs:
                    name = ("replicas_" if j["replica"] else "") + j["task"] + ".log"
                    text = (root / "logs" / name).read_text()
                    self.assertIn(f"slot {j['cuda']} {j['egl']} {j['task']} {j['replica']}", text)
                child.write_text("raise SystemExit(2)")
                self.assertRaises(RuntimeError, h20.run_wave, root, jobs[:1], fd)

    def test_h20_merge_and_replica_failure(self):
        import h20

        ev = SimpleNamespace(build_policy=lambda a, i: Policy(), render_mode=lambda: "colorspace_linear")
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
            patch.dict(os.environ, {"LL_ROOT": str(ll), "FH_LEROBOT": ""}),
            patch.object(ex, "preflight", return_value=(m, common, ev)),
            patch.object(common, "get_suite", lambda s: helpers.FakeSuite(50)),
            patch.object(common, "make_env", lambda *a, **kw: helpers.FakeEnv(goal_dist=1.0)),
            patch.dict(common.MAX_STEPS, {s: 32 for s in common.MAX_STEPS}),
        ):
            out = Path(tmp)
            jobs = h20.plan({})
            save_json(out / "launch.json", dict(jobs=jobs, version=package_id()))
            for job in jobs:
                os.environ.update(CUDA_VISIBLE_DEVICES=job["cuda"], MUJOCO_EGL_DEVICE_ID=job["egl"])
                ex.run_one(job["task"], (out / job["file"]).parent, replica=job["replica"])
            h20.score(out)
            self.assertEqual(json.loads((out / "metrics.json").read_text())["queries"], 90)
            self.assertEqual(len(json.loads((out / "replica_check.json").read_text())["checks"]), 4)
            f = out / jobs[-1]["file"]
            r = json.loads(f.read_text())
            r["trials"][0]["arms"]["same"]["first5_cmd_xy"][1][0] += 0.25
            save_json(f, r)
            self.assertRaises(RuntimeError, h20.score, out)
            self.assertFalse(json.loads((out / "replica_check.json").read_text())["ok"])

    def test_calibration_rotations(self):
        cmd = np.random.default_rng(3).normal(size=(25, 7)) * 0.1
        for a in (-67, -31, 0, 15, 38, 45, 78):
            y = cmd[:-1, :3] @ latent.rot_z(a).T
            states = np.vstack([np.zeros(3), np.cumsum(y, axis=0)])
            v, f = ex.estimate_deg(cmd, states)
            self.assertFalse(f)
            self.assertTrue(math.isclose(v, a, abs_tol=1e-8))


if __name__ == "__main__":
    unittest.main()
