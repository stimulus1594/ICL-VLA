"""CPU checks for sampling, attention masks, the actual E5.1 runner, scheduling and scoring."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import protocol as p
import launch
import analyze
import worker

ll = Path(os.environ.get("LL_ROOT", p.HERE.parent / "latent_e51/ll")).resolve()
sys.path[:0] = [str(ll / d) for d in ("lib", "code_cf", "tests")]
import helpers
import multi_attempt as m
import latent
from libero_icl import common


class TestPolicy:
    def __init__(self):
        self.state = 7
        self.history_info = {}

    def get_rng_state(self):
        return self.state

    def set_rng_state(self, s):
        self.state = s

    def reseed(self, s):
        self.state = s

    def set_history_arrays(self, h):
        self.set_context_arrays(h[-1] if h else None)

    def set_context_arrays(self, h):
        self.history_info = {"context_steps": len(h["state"]) if h else None}

    def infer(self, im, wr, state, prompt):
        cmds = np.zeros((5, 7))
        cmds[:, 0] = 0.01
        cmds[:, 1] = np.random.default_rng(self.state).uniform(-0.015, 0.015, 5)
        cmds[:, -1] = -1 if self.state % 10 < 8 else 1
        self.state += 1
        return cmds, {}


def fake_task():
    env = helpers.FakeEnv(goal_dist=1.0)
    suite = helpers.FakeSuite(50)
    task = m.Task(
        env,
        TestPolicy(),
        helpers.args_for("libero_goal", 15),
        m.Options(attempts=2, branches=True, theta=45.0),
        "libero_goal",
        7,
        suite.get_task(7),
        suite.get_task_init_states(7),
        l2=latent.RotatedActions(env, 45.0),
    )
    task.max_steps = 161
    return task


class Temporal(unittest.TestCase):
    def test_boundaries(self):
        for length in (220, 280, 300):
            for step, left in [(None, None), (0, 0), (length - 1, length - 25), (65, 53)]:
                w = p.windows("goal07", 35, length, step, "test")
                self.assertEqual("B2" in w, step is not None)
                if step is not None:
                    self.assertEqual(w["B2"], list(range(left, left + 25)))
                self.assertEqual(w["B1"], list(range(length - 25, length)))
                self.assertEqual(w["B3"][::24], [0, length - 1])
                for k, ids in w.items():
                    self.assertEqual(ids, sorted(set(ids)))
                    if k.startswith("B"):
                        self.assertEqual(len(ids), 25)
                    spec = p.window_spec(k, ids)
                    if ids:
                        self.assertEqual((len(spec["camera"]), len(spec["vector"])), (8, 128))
        with self.assertRaises(ValueError):
            p.windows("goal07", 35, 140, None, "test")

    def test_reproducible_uniform_control(self):
        np.random.seed(42)
        s = m.np_state_digest(np.random.get_state())
        w = p.windows("object04", 41, 280, 70, "test")
        self.assertEqual(w["B4"], p.windows("object04", 41, 280, None, "test")["B4"])
        self.assertEqual(m.np_state_digest(np.random.get_state()), s)

    def test_frozen(self):
        with tempfile.TemporaryDirectory() as td:
            p.reference(Path(td))
            for name in ("planned_windows.csv", "reference.json"):
                self.assertEqual((Path(td) / name).read_bytes(), (p.HERE / "frozen" / name).read_bytes())

    def test_valid_attention(self):
        rng = np.random.default_rng(7)
        lookup = worker.position_lookup(lambda table, n: table)
        for n in p.MASKS.values():
            ids = p.mask_slots(n)
            src = np.asarray(p.uniform(n, 128))
            mask = np.zeros(128, dtype=bool)
            mask[ids] = True
            np.testing.assert_array_equal(src[mask], np.arange(n))
            table = rng.normal(size=(128, 12))
            self.assertIs(lookup(table, 128), table)
            d = {
                "demo_state": rng.normal(size=(n, 12))[src],
                "demo_actions": rng.normal(size=(n, 7))[src],
                "demo_images": object(),
                "demo_mask": True,
            }
            c = worker.compact(d, ids)
            self.assertIs(c["demo_images"], d["demo_images"])
            np.testing.assert_array_equal(c["demo_actions"], d["demo_actions"][mask])
            q = rng.normal(size=(3, 12))

            def attn(k, valid):
                z = q @ k.T
                if valid is not None:
                    z[:, ~valid] = -np.inf
                z = np.exp(z - z.max(axis=1, keepdims=True))
                return (z / z.sum(axis=1, keepdims=True)) @ k

            full = d["demo_state"] + table
            packed = c["demo_state"] + lookup(table, n)
            np.testing.assert_allclose(attn(full, mask), attn(packed, None), atol=1e-12)

    def test_mask_path(self):
        for name, n in p.MASKS.items():
            saved = []
            model = SimpleNamespace(
                norm_stats={},
                mc=SimpleNamespace(demo_steps=128, demo_frames=8),
                _set_context=lambda d, info: saved.append((d, info)),
            )
            probe = worker.TemporalProbe(model, m)
            probe.arm = name

            def ctx(h, stats, frames, steps):
                return {k: np.arange(n)[p.uniform(n, steps)] for k in ("demo_actions", "demo_state")}

            with patch.dict(sys.modules, {"contextflow.history": SimpleNamespace(attempt_context=ctx)}):
                probe.set_context_arrays({"state": np.zeros((n, 8))})
            np.testing.assert_array_equal(saved[0][0]["demo_state"], np.arange(n))
            self.assertEqual(saved[0][1]["context_source"], "mask")

    def test_matched_retries(self):
        np.random.seed(7)
        before = np.random.get_state()
        with patch.object(common, "obs_to_images", lambda obs: helpers.fake_images(obs, size=8)):
            t = fake_task()
            new = [worker.trial(m, t, "goal07", 45, "test", i) for i in (35, 36)]
            np.random.set_state(before)
            ref = fake_task()
            old = [m.run_scene(ref, i) for i in (35, 36)]
        for trial, base in zip(new, old):
            self.assertEqual(p.digest(trial["first"]), p.digest(base["attempts"][0]))
            self.assertEqual(sorted(trial["arms"]), sorted(p.TEST))
            for k, arm in (("A6", "history"), ("empty", "no_history")):
                self.assertEqual(p.digest(trial["arms"][k]), p.digest(base["branches"][arm][0]))
            self.assertEqual(len({a["policy_seed"] for a in trial["arms"].values()}), 1)

    def test_design(self):
        self.assertFalse(set(p.indices("val")) & set(p.indices("test")))
        self.assertEqual(len(p.jobs("val")), 18)
        self.assertEqual(len(p.jobs("test")), 8)
        table = p.load(p.PREV / "selected_mapping.json")
        uuids = [r["cuda_uuid"] for r in table]
        self.assertEqual(launch.mapping({}, uuids), [(r["cuda_uuid"], str(r["egl"])) for r in table])
        self.assertEqual(launch.mapping({}, ["unknown"])[0], ("0", "0"))
        self.assertRaises(ValueError, launch.mapping, {"CUDA_VISIBLE_DEVICES": "0"})

    def test_holm(self):
        rows = [dict(n=3, p_exact_nominal=x) for x in (0.03, 0.02, 0.001)]
        analyze.holm(rows)
        np.testing.assert_allclose([r["holm"] for r in rows], [0.04, 0.04, 0.003])

    def test_previous_anchor(self):
        refs = p.load(p.HERE / "frozen/reference.json")
        self.assertEqual([sum(v.get(k + "_ok", 0) for v in refs.values()) for k in p.BASE], [6, 5, 28])
        self.assertEqual(len(refs), 90)


if __name__ == "__main__":
    unittest.main()
