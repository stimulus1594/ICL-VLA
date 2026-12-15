"""Extension tests with the weights (GOAL_EXT.md section 5), server environment (env_ext_server.sh), GPU (TEST_GPU):

  source $EXT/env_ext_server.sh; cd $EXT; CUDA_VISIBLE_DEVICES=0 $SERVER_PY -m pytest -s -p no:cacheprovider \
      tests/test_ext_gpu.py

run1 policy in-process (DemoServer + serve_ext.setup, i.e. the closed-loop server's code); before each compared call
the policy's random key is reset to jax.random.key(0), so compared calls use the same noise. Requests: the real S1
request of the main task's M0 (logs/m0/s1_request.npz) and the same observation as an O2 request.
  - demo_arrays with the dataset's own arrays: the actions equal those of the request without the field, bit for bit;
  - demo_off: replacing the demo content (other episodes for every part, changed arrays) leaves the actions unchanged
    bit for bit, and they differ from the unmasked demo's;
  - an empty instruction gives finite 50x7 actions (different from the instruction's).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

EXT = pathlib.Path(__file__).resolve().parents[1]
CO = EXT.parent
sys.path.insert(0, str(EXT / "lib"))
O2_PROMPT = "pick up the tomato sauce and place it in the basket"
CASES = {"S1": (35, 1278, 1280), "O2": (28, 821, 814)}


@pytest.fixture(scope="module")
def srv():
    import serve_ext
    import serve_official as so

    s = so.DemoServer.create("run1", port=0)
    serve_ext.setup(s)
    return s


def req(key):
    r = np.load(CO / "logs" / "m0" / "s1_request.npz")
    base = {"observation/image": r["image"], "observation/wrist_image": r["wrist_image"],
            "observation/state": r["state"], "prompt": str(r["prompt"]), "task_index": 35, "split": "test"}
    return base if key == "S1" else dict(base, prompt=O2_PROMPT, task_index=28)


def act(srv, r):
    import jax

    srv.policy._rng = jax.random.key(0)
    out = srv.infer(dict(r))
    a = np.asarray(out["actions"])
    assert a.shape == (50, 7) and np.isfinite(a).all()
    return a, out["demo_source"]


@pytest.mark.parametrize("key", list(CASES))
def test_identity_arrays_same_actions(srv, key):
    from ext_eval import lerobot_arrays

    ti, own, other = CASES[key]
    st, ac = lerobot_arrays(own)
    a0, s0 = act(srv, req(key))
    a1, s1 = act(srv, dict(req(key), demo_arrays={"states": st, "actions": ac}))
    assert np.array_equal(a0, a1), f"{key}: identity demo_arrays changed the actions"
    assert s0["official"] and s1["states"] == "arrays"
    a2, _ = act(srv, req(key))
    assert np.array_equal(a0, a2)  # same noise reproduces


@pytest.mark.parametrize("key", list(CASES))
def test_demo_off(srv, key):
    from ext_eval import lerobot_arrays

    ti, own, other = CASES[key]
    st, ac = lerobot_arrays(own)
    on, _ = act(srv, req(key))
    off, src = act(srv, dict(req(key), demo_off=True))
    assert src["demo_off"] is True
    off_other, _ = act(srv, dict(req(key), demo_off=True, demo_parts={"images": other, "states": other, "actions": other}))
    off_arrays, _ = act(srv, dict(req(key), demo_off=True, demo_arrays={"states": st + 0.05, "actions": -ac}))
    assert np.array_equal(off, off_other), f"{key}: masked demo content changed the actions"
    assert np.array_equal(off, off_arrays), f"{key}: masked demo arrays changed the actions"
    assert not np.array_equal(off, on), f"{key}: masking the demo did not change the actions"
    print(f"{key}: |off - on| mean {np.abs(off - on).mean():.4f}")


@pytest.mark.parametrize("key", list(CASES))
def test_empty_prompt(srv, key):
    a, _ = act(srv, req(key))
    e, src = act(srv, dict(req(key), prompt=""))
    assert not np.array_equal(a, e)
    print(f"{key}: |no_prompt - prompt| mean {np.abs(e - a).mean():.4f}")
