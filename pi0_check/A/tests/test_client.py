"""Client tests (pi0_check GOAL.md 3.6), our client environment (env_client.sh); rendering needs EGL on a GPU (TEST_GPU):

  source env_client.sh; TEST_GPU=0 python -m pytest -s -p no:cacheprovider tests/test_client.py

For a real simulated observation (trial 0 = init state 0, env.seed(7), after the 10 settle steps), the request PcPolicy
sends through our loop (libero_icl.eval_libero.run_task with pc_eval's float64 state) is compared with the request the
official examples/libero/main.py (official LIBERO submodule, official openpi-client) sends for the same trial:
  - instruction "true": same four fields (observation/image, observation/wrist_image, observation/state, prompt), images
    and state bit for bit (same dtypes and shapes), the same prompt. S1 with the original rendering, O2 with the colour
    fix (the protocol's rendering);
  - instruction "butter" / "empty" (O1 and O2, colour fix): images and state still bit for bit equal to main.py's, the
    prompt is BUTTER / "" (the only difference).
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess

import numpy as np
import pytest

PA = pathlib.Path(__file__).resolve().parents[1]
FIELDS = ["observation/image", "observation/state", "observation/wrist_image", "prompt"]
BUTTER = "pick up the butter and place it in the basket"
TRUE_CASES = [("libero_spatial", 3, "default"), ("libero_object", 5, "colorspace_linear")]  # S1, O2
INSTR_CASES = [("libero_object", 7, "butter"), ("libero_object", 7, "empty"), ("libero_object", 5, "butter"),
               ("libero_object", 5, "empty")]  # O1, O2
_CACHE: dict = {}


def capture(who: str, suite: str, task_id: int, render: str, instruction: str, out: pathlib.Path) -> dict:
    key = (who, suite, task_id, render, instruction)
    if key in _CACHE:
        return _CACHE[key]
    envsh = PA / ("env_official_client.sh" if who == "official" else "env_client.sh")
    gpu = os.environ.get("TEST_GPU", "0")
    cmd = (f"source {envsh}; cd {PA}/.cache/tmp; CUDA_VISIBLE_DEVICES={gpu} MUJOCO_EGL_DEVICE_ID={gpu} "
           f"exec python {PA}/tests/capture_request.py {who} {suite} {task_id} {render} {instruction} {out}")
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=1800)
    assert out.exists(), f"{who} capture failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    z = np.load(out)
    res = {"arrays": {k.replace("__", "/"): z[k] for k in z.files if k != "_meta"}, "meta": json.loads(str(z["_meta"]))}
    _CACHE[key] = res
    return res


def _same_obs(off: dict, ours: dict) -> None:
    for k in ("observation/image", "observation/wrist_image", "observation/state"):
        a, b = off["arrays"][k], ours["arrays"][k]
        assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), k
    for k in off["meta"]:
        if k == "prompt":  # numpy's dtype of a str is its length (<U43); the type must be str in both
            assert off["meta"][k]["type"] == ours["meta"][k]["type"] == "str"
            continue
        assert off["meta"][k] == ours["meta"][k], (k, off["meta"][k], ours["meta"][k])


@pytest.mark.parametrize("suite,task_id,render", TRUE_CASES)
def test_request_equals_main_py(tmp_path, suite, task_id, render):
    off = capture("official", suite, task_id, render, "true", tmp_path / "official.npz")
    ours = capture("ours", suite, task_id, render, "true", tmp_path / "ours.npz")
    assert sorted(off["arrays"]) == sorted(ours["arrays"]) == FIELDS
    _same_obs(off, ours)
    assert off["arrays"]["prompt"].item() == ours["arrays"]["prompt"].item()
    print(suite, task_id, render, "state", off["arrays"]["observation/state"].tolist(), "dtype",
          off["arrays"]["observation/state"].dtype, "prompt", repr(off["arrays"]["prompt"].item()))


@pytest.mark.parametrize("suite,task_id,instruction", INSTR_CASES)
def test_instruction_changes_only_the_prompt(tmp_path, suite, task_id, instruction):
    off = capture("official", suite, task_id, "colorspace_linear", "true", tmp_path / "official.npz")
    ours = capture("ours", suite, task_id, "colorspace_linear", instruction, tmp_path / "ours.npz")
    assert sorted(off["arrays"]) == sorted(ours["arrays"]) == FIELDS
    _same_obs(off, ours)
    expected = {"butter": BUTTER, "empty": ""}[instruction]
    assert ours["arrays"]["prompt"].item() == expected
    assert off["arrays"]["prompt"].item() != expected
    print(suite, task_id, instruction, "prompt sent", repr(ours["arrays"]["prompt"].item()), "official",
          repr(off["arrays"]["prompt"].item()))


def test_prompt_for():
    from pc_client import BUTTER as B, prompt_for

    assert B == BUTTER
    assert prompt_for("true", "pick up the milk and place it in the basket") == \
        "pick up the milk and place it in the basket"
    assert prompt_for("butter", "x") == BUTTER and prompt_for("empty", "x") == ""
    with pytest.raises(ValueError):
        prompt_for("other", "x")
