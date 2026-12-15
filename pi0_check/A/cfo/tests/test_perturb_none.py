"""--perturb none leaves the simulation unchanged (GOAL.md section 5), CPU, our client environment, reusing
layout_lib's test case (layout_lib/tests/sim_cases.py at layout_m1, imported read-only from our clone):

  source env_client.sh; JAX_PLATFORMS=cpu python -m pytest -s -p no:cacheprovider tests/test_perturb_none.py

For each of the six tasks, sim_cases.case_bitwise runs the eval loop's trial structure for the 50 init states (reset,
set_init_state, then for the first 4 trials 10 settle steps and 30 policy-like steps) with and without layout_eval's
LayoutRecorder for "none"; the simulation state (flattened MjSim state, qpos, qvel, body positions), numpy's global
random state and every returned observation are compared bit for bit, as in layout_lib's
test_none_is_bitwise_identical (the same assertions).
"""

from __future__ import annotations

import multiprocessing as mp
import pathlib
import sys

import numpy as np
import pytest

CO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CO / "layout_lib" / "tests"))
import sim_cases  # noqa: E402

KEYS = ["S1", "S2", "O1", "O2", "TO1", "TO2"]


@pytest.fixture(scope="session")
def jobs():
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(2 * len(KEYS))
    j = {(k, w): pool.apply_async(sim_cases.case_bitwise, (k, w)) for k in KEYS for w in (False, True)}
    yield j
    pool.terminate()


def _same(a, b, what):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), what


@pytest.mark.parametrize("key", KEYS)
def test_none_is_bitwise_identical(jobs, key):
    raw, wrapped = jobs[(key, False)].get(timeout=3600), jobs[(key, True)].get(timeout=3600)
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
