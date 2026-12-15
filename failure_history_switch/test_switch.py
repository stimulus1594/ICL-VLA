"""CPU integration checks with the actual LIBERO-Latent runner and synthetic policy/observations."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import protocol as proto
import analyze
import finish
import launch
import worker

ll = Path(os.environ.get("LL_ROOT", proto.HERE.parent / "latent_e51/ll")).resolve()
sys.path[:0] = [str(ll / p) for p in ("lib", "code_cf", "tests")]
import helpers
import multi_attempt as m
import latent
from libero_icl import common


class TestPolicy:
    def __init__(self):
        self.key = 7
        self.cache = "E"

    def get_rng_state(self):
        return self.key

    def set_rng_state(self, v):
        self.key = v

    def reseed(self, v):
        self.key = v

    def set_history_arrays(self, items):
        self.cache = "F" if items else "E"
        self.history_info = {"context_steps": None if not items else len(items[0]["state"])}

    def infer(self, image, wrist, state, prompt):
        rnd = np.random.default_rng(self.key)
        self.key += 1
        cmds = rnd.uniform(-0.05, 0.05, (5, 7))
        cmds[:, 0] += 0.1
        cmds[:, 1] += 0.2 if self.cache == "F" else -0.2 if self.cache == "P" else 0.0
        return cmds, {}


def setup(key="goal07", phase="test", threshold=1.0):
    env = helpers.FakeEnv(goal_dist=threshold)
    th = -45.0 if phase == "mirror" else 45.0
    s, tid = proto.TASKS[key]
    suite = helpers.FakeSuite(50)
    t = m.Task(
        env,
        TestPolicy(),
        helpers.args_for(s, 15),
        m.Options(attempts=2, theta=th, branches=True),
        s,
        tid,
        suite.get_task(tid),
        suite.get_task_init_states(tid),
        l2=latent.RotatedActions(env, th),
    )
    t.max_steps = 35
    return t


def synthetic_trial(t, idx=35, phase="test"):
    return worker.trial(m, t, phase, idx, cache_fn=lambda p, raw, codes: {k: k for k in codes})


class Checks(unittest.TestCase):
    def setUp(self):
        np.random.seed(7)
        mp = patch.object(common, "obs_to_images", lambda obs: helpers.fake_images(obs, size=8))
        mp.start()
        self.addCleanup(mp.stop)

    def test_grid_and_inputs(self):
        for n in (220, 280, 300):
            grids = proto.grids(n)
            self.assertEqual(len(set(grids["vector_sparse"])), 25)
            self.assertEqual(len(set(grids["vector_full"])), 128)
            self.assertEqual(grids["camera_sparse"][::7], [0, n - 1])
            self.assertEqual(len(set(grids["camera_full"]) & set(grids["camera_sparse"])), 2)
        self.assertEqual(len(proto.MAIN), 13)
        for tag, n in [
            ("V", 64),
            ("Q", 32),
            ("U", 32),
            ("QU", 64),
            ("VU", 96),
            ("VQ", 96),
            ("E", 0),
            ("F", 128),
        ]:
            self.assertEqual(sum(proto.token_mask(tag)), n)
        refs = proto.load(proto.HERE / "reference.json")
        self.assertEqual((len(refs), sum("S2" in r for r in refs.values())), (90, 77))

    def test_call_six(self):
        t = setup()
        r = synthetic_trial(t)
        self.assertEqual(t.env.resets, 14)
        self.assertEqual(len(r["arms"]), 13)
        for x, y in proto.PREFIX_PAIRS:
            a, b = (r["arms"][k] for k in (x, y))
            self.assertEqual(a["commands"][:25], b["commands"][:25])
            self.assertNotEqual(a["commands"][25:], b["commands"][25:])
            self.assertEqual(a["eef_path"][:26], b["eef_path"][:26])
            self.assertNotEqual(a["eef_path"][26:], b["eef_path"][26:])
            self.assertEqual(a["query_sha256"][5], b["query_sha256"][5])
        self.assertEqual(r["arms"]["S3"]["cache_path"], ["P"] * 5 + ["F"] * 2)
        self.assertEqual(r["arms"]["S4"]["cache_path"], ["F"] * 5 + ["P"] * 2)

    def test_runner_rng_and_control(self):
        t = setup()
        before = np.random.get_state()
        actual = [synthetic_trial(t, i) for i in (35, 36)]
        np.random.set_state(before)
        old = setup()
        ref = [m.run_scene(old, i) for i in (35, 36)]
        for x, y in zip(actual, ref, strict=True):
            self.assertEqual(proto.digest(x["first"]), proto.digest(y["attempts"][0]))
            for k, v in (("S1", "history"), ("empty", "no_history")):
                self.assertEqual(proto.digest(x["arms"][k]), proto.digest(y["branches"][v][0]))

    def test_first_success(self):
        t = setup(threshold=0.0)
        r = synthetic_trial(t)
        self.assertTrue(r["first"]["success"])
        self.assertEqual(r["arms"], {})
        self.assertEqual(t.env.resets, 1)

    def test_wrong_schedule_seed_and_state(self):
        original = synthetic_trial(setup())
        for field in ("cache_path", "commands", "state_prefix", "query_sha256", "policy_seed"):
            t = copy.deepcopy(original)
            a = t["arms"]["S4"]
            if field == "cache_path":
                a[field][4] = "P"
            if field == "commands":
                a[field][24][0] += 0.01
            if field == "state_prefix":
                a[field][-1] = "wrong"
            if field == "query_sha256":
                a[field][-1][1] = "wrong"
            if field == "policy_seed":
                a[field] += 1
            with self.assertRaises(ValueError):
                analyze.check_pairing("libero_goal", 7, "test", t)

    def test_mirror(self):
        r = synthetic_trial(setup(phase="mirror"), 35, "mirror")
        self.assertEqual(r["first"]["l2"]["theta_deg"], 45)
        self.assertEqual(set(r["arms"]), set(proto.CORE))

    def test_schedule(self):
        self.assertEqual(sum(len(proto.indices(x[2])) for x in proto.jobs("test")), 94)
        self.assertEqual(len(proto.jobs("mirror")), 6)
        self.assertEqual(len(launch.mapping({})), 8)
        self.assertRaises(ValueError, launch.mapping, {"CUDA_VISIBLE_DEVICES": "1,2"})

    def test_parallel_isolation(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "logs").mkdir()
            (root / "worker.py").write_text("""import os,sys
from pathlib import Path
name,theta,phase,folder=sys.argv[1:]
dst=Path(folder)/phase
dst.mkdir(exist_ok=True)
(dst/(name+'.json')).write_text(os.environ['CUDA_VISIBLE_DEVICES']+','+os.environ['MUJOCO_EGL_DEVICE_ID'])
""")
            devs = [(str(7 - i), str(i)) for i in range(8)]
            with patch.object(launch, "HERE", root), launch.h20.locked(root) as fd:
                launch.run_split(root, "test", devs, fd)
                for i, job in enumerate(proto.jobs("test")):
                    self.assertEqual(proto.path(root, job).read_text(), ",".join(devs[i]))

    def test_holm(self):
        p = [{"p_exact_nominal": 0.041}, {"p_exact_nominal": 0.012}]
        analyze.holm(p)
        np.testing.assert_allclose([a["holm"] for a in p], [0.041, 0.024])

    def test_complete_report_and_replicas(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            proto.save_json(out / "status.json", {"stage": "complete"})
            proto.save_json(
                out / "launch.json",
                dict(
                    version=proto.version(),
                    host="cpu",
                    cohort="test",
                    devices=[[str(i), str(i)] for i in range(8)],
                ),
            )
            for slot, job in enumerate(proto.jobs("test")):
                key, theta, phase = job
                suite, tid = proto.TASKS[key]
                np.random.seed(7)
                # Reuse two deterministic synthetic traces; update indices, order and seed as a fixture.
                t = setup(key, phase)
                pair = {i % 2: synthetic_trial(t, i, phase) for i in (35, 36)}
                rows = []
                for i in proto.indices(phase):
                    row = copy.deepcopy(pair[i % 2])
                    row["init"] = i
                    seed = m.attempt_seed(suite, tid, i, 2)
                    row["order"] = proto.order(seed, phase)
                    for a in row["arms"].values():
                        a["policy_seed"] = seed
                    rows.append(row)
                d = dict(
                    task=key,
                    phase=phase,
                    suite=suite,
                    tid=tid,
                    theta=theta,
                    host="cpu",
                    code={"mock": "yes"},
                    version=proto.version(),
                    checkpoint="/fixture/e51_h/run/9999",
                    render="colorspace_linear",
                    seed=7,
                    replan_steps=5,
                    cuda=str(slot),
                    egl=str(slot),
                    trials=rows,
                )
                dest = proto.path(out, job)
                dest.parent.mkdir(exist_ok=True)
                proto.save_json(dest, d)
            finish.finish(out, True)
            z = out / "switch_test_results.zip"
            with zipfile.ZipFile(z) as zh:
                self.assertIsNone(zh.testzip())
                self.assertEqual(json.loads(zh.read("test/metrics.json"))["pre_switch_checks"], 180)
            r = proto.load(dest)
            r["trials"][0]["arms"]["QU"]["success"] = True
            proto.save_json(dest, r)
            with self.assertRaises(ValueError):
                analyze.collect(out, "test")


if __name__ == "__main__":
    unittest.main()
