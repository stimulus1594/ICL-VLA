"""demo_swap unit tests (CPU, no checkpoint): the demo arrays that ContextFlowPolicy.set_task builds when parts of the
demo are swapped with the paired held-out task's, and the objects / regions named by the eval loop's other-task check
(libero_icl/eval_libero.py OTHER_TASK). The model is replaced by a stub whose demo_cache returns its input, so the
tests see exactly the arrays that would go into the model. Run:

  JAX_PLATFORMS=cpu python -m pytest -s contextflow/tests/test_demo_swap.py
"""

from __future__ import annotations

import itertools
import os
import pathlib
import subprocess
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from contextflow import config as _config
from contextflow import data as _data
from contextflow import model as _cfmodel
from contextflow import policy as _policy

BASE_COMMIT = "ce84a63"  # contextflow branch before demo_swap
REPO = pathlib.Path(__file__).resolve().parents[2]
HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
CONFIGS = ("cf_a2_demo_siglip", "cf_a2")


def _git_show(path: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:{path}"], capture_output=True, text=True,
                          check=True).stdout


class _StubModel:
    """Stands in for the loaded checkpoint: demo_cache returns the demo observation it is given."""

    def sample_actions(self, *a, **k):
        raise AssertionError("not used")

    def demo_cache(self, obs):
        return obs


@pytest.fixture(autouse=True)
def _no_checkpoint(monkeypatch):
    monkeypatch.setattr(_policy._model, "restore_params", lambda *a, **k: None)
    monkeypatch.setattr(_cfmodel.ContextFlowConfig, "load", lambda self, params: _StubModel())
    monkeypatch.setattr(_policy.nnx_utils, "module_jit", lambda f: f)


@pytest.fixture(scope="module")
def original_policy_module():
    """contextflow/policy.py as of ce84a63, imported under another name (it uses the same data / model modules,
    which demo_swap does not change)."""
    for path in ("contextflow/data.py", "contextflow/model.py", "contextflow/config.py"):
        assert (REPO / path).read_text() == _git_show(path), f"{path} differs from {BASE_COMMIT}"
    mod = types.ModuleType("contextflow_policy_ce84a63")
    exec(compile(_git_show("contextflow/policy.py"), f"{BASE_COMMIT}:contextflow/policy.py", "exec"), mod.__dict__)
    return mod


def _demo(pol, key: str) -> tuple[dict, dict]:
    """Run set_task for a held-out task; -> (the demo arrays given to the model without the batch axis, demo_info)."""
    pol.set_task(*HELD[key])
    o = pol.cache
    d = {"demo_images": {c: np.asarray(v)[0] for c, v in o.demo_images.items()},
         "demo_state": np.asarray(o.demo_state)[0], "demo_actions": np.asarray(o.demo_actions)[0],
         "demo_mask": np.asarray(o.demo_mask)[0]}
    return d, pol.demo_info


def _assert_same(a, b, what: str):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), what


def _assert_demo_equal(d1: dict, d2: dict, what: str):
    assert set(d1["demo_images"]) == set(d2["demo_images"]) == set(_data.CAMERA_FILES)
    for c in d1["demo_images"]:
        _assert_same(d1["demo_images"][c], d2["demo_images"][c], f"{what}: demo_images[{c}]")
    for k in ("demo_state", "demo_actions", "demo_mask"):
        _assert_same(d1[k], d2[k], f"{what}: {k}")


@pytest.mark.parametrize("config_name", CONFIGS)
@pytest.mark.parametrize("mode", ["task", "mismatch", "none"])
def test_default_parts_bitwise_equal_to_original(original_policy_module, config_name, mode):
    """With --demo_images/--demo_state/--demo_actions at their default (task), set_task gives the model exactly the
    arrays of the code before demo_swap (ce84a63), for every held-out task and demo mode."""
    new = _policy.ContextFlowPolicy(config_name, "/nonexistent", demo=mode)
    old = original_policy_module.ContextFlowPolicy(config_name, "/nonexistent", demo=mode)
    for key in HELD:
        dn, info_n = _demo(new, key)
        do, info_o = _demo(old, key)
        _assert_demo_equal(dn, do, f"{config_name} {mode} {key}")
        assert {k: info_n[k] for k in info_o} == info_o  # the old demo fields are unchanged
        assert info_n["parts"] == {"images": "task", "state": "task", "actions": "task"}
        assert info_n["part_episodes"] == {p: info_o["lerobot_episode"] for p in ("images", "state", "actions")}


SWAPS = list(itertools.product(("task", "mismatch"), repeat=3))


@pytest.mark.parametrize("parts", SWAPS, ids=["-".join(p) for p in SWAPS])
def test_each_part_comes_from_the_named_demo(parts):
    """Every part equals that part of the task's own demo (task) or of the paired task's demo (mismatch), each
    down-sampled on its own (8 frames / 128 steps), and demo_info names the LeRobot episode of each part."""
    cfg = _config.get_config("cf_a2_demo_siglip")
    norm = _data.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
    splits = _config.get_config("cf_a2_demo_siglip").splits()
    pol = _policy.ContextFlowPolicy("cf_a2_demo_siglip", "/nonexistent", demo="task", demo_images=parts[0],
                                    demo_state=parts[1], demo_actions=parts[2])
    for key in HELD:
        eps = {"task": splits["held_out"][key]["demo_lerobot_episode_index"],
               "mismatch": splits["held_out"][splits["mismatch"][key]]["demo_lerobot_episode_index"]}
        ref = {m: _data.demo_arrays(_data.find_episode(pol.tasks.data_dir, e), norm) for m, e in eps.items()}
        for k in ("demo_state", "demo_actions"):  # the two demonstrations differ, so the checks below tell them apart
            assert not np.array_equal(ref["task"][k], ref["mismatch"][k])
        for c in _data.CAMERA_FILES:
            assert not np.array_equal(ref["task"]["demo_images"][c], ref["mismatch"]["demo_images"][c])
        d, info = _demo(pol, key)
        for c in _data.CAMERA_FILES:
            _assert_same(d["demo_images"][c], ref[parts[0]]["demo_images"][c], f"{key} {parts}: images {c}")
            assert d["demo_images"][c].shape == (8, 224, 224, 3)
        _assert_same(d["demo_state"], ref[parts[1]]["demo_state"], f"{key} {parts}: state")
        _assert_same(d["demo_actions"], ref[parts[2]]["demo_actions"], f"{key} {parts}: actions")
        assert d["demo_state"].shape == (128, 8) and d["demo_actions"].shape == (128, 7)
        assert bool(d["demo_mask"]) is True
        assert info["mode"] == "task" and info["lerobot_episode"] == eps["task"]
        assert info["parts"] == dict(zip(("images", "state", "actions"), parts))
        assert info["part_episodes"] == {p: eps[m] for p, m in zip(("images", "state", "actions"), parts)}


def test_all_parts_mismatch_equals_mismatch_demo():
    """all_mm (every part swapped) gives the same arrays as the old --demo mismatch condition (c3)."""
    swap = _policy.ContextFlowPolicy("cf_a2", "/nonexistent", demo="task", demo_images="mismatch",
                                     demo_state="mismatch", demo_actions="mismatch")
    c3 = _policy.ContextFlowPolicy("cf_a2", "/nonexistent", demo="mismatch")
    for key in HELD:
        (d1, i1), (d2, i2) = _demo(swap, key), _demo(c3, key)
        _assert_demo_equal(d1, d2, key)
        assert i1["part_episodes"] == i2["part_episodes"]


def test_swaps_need_demo_task():
    for mode in ("none", "mismatch", "full", "other"):
        with pytest.raises(ValueError):
            _policy.ContextFlowPolicy("cf_a2", "/nonexistent", demo=mode, demo_state="mismatch")
    with pytest.raises(ValueError):
        _policy.ContextFlowPolicy("cf_a2", "/nonexistent", demo="task", demo_images="other")


@pytest.mark.parametrize("key", list(HELD))
def test_other_task_names_exist_in_bddl(key):
    """The objects and the region named by OTHER_TASK exist in the task's bddl file (LIBERO's parser), the predicate
    names are written the way the parser writes them, the target is the object of the task's own goal, and the
    other-task goal is the paired task's goal in this scene."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    from libero.libero.envs.predicates import VALIDATE_PREDICATE_FN_DICT
    from libero_icl.eval_libero import OTHER_TASK

    def parse(suite, tid):
        task = benchmark.get_benchmark_dict()[suite]().get_task(tid)
        return robosuite_parse_problem(str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file))

    suite, tid = HELD[key]
    p = parse(suite, tid)
    o = OTHER_TASK[(suite, tid)]
    objects = {n for names in p["objects"].values() for n in names} | {n for names in p["fixtures"].values() for n in names}
    names = objects | set(p["regions"])
    pred, a, b = o["goal"]
    assert pred in VALIDATE_PREDICATE_FN_DICT and pred == pred.lower()
    assert a in objects and b in names, (a, b, sorted(names))
    assert o["target"] in objects and o["other"] in objects
    assert o["other"] == a and o["target"] != o["other"]
    (own,) = p["goal_state"]
    assert own[0] == pred and own[1] == o["target"] and own[2] == b  # same predicate / place as the task's own goal
    paired = {"S1": "S2", "S2": "S1", "O1": "O2", "O2": "O1"}[key]
    (pg,) = parse(*HELD[paired])["goal_state"]
    if suite == "libero_object":  # the paired task's goal names objects of this scene
        assert pg == o["goal"]
    else:  # in the paired Spatial task the moved bowl is its akita_black_bowl_1; here it is the other bowl
        assert pg == ["on", "akita_black_bowl_1", "plate_1"] and o["goal"] == ["on", "akita_black_bowl_2", "plate_1"]
