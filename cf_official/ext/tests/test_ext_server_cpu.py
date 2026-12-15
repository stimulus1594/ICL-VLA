"""Extension server tests without weights (GOAL_EXT.md section 5), server environment (env_ext_server.sh), CPU: the
official policy transforms and dataset, DemoServer from $EXT/core at official_m1, serve_ext.setup.

  source $EXT/env_ext_server.sh; cd $EXT; JAX_PLATFORMS=cpu $SERVER_PY -m pytest -s -p no:cacheprovider \
      tests/test_ext_server_cpu.py

  - the arrays the client reads from the LeRobot parquet equal the server dataset's rows of the episode (bit for bit);
  - demo_arrays carrying those arrays unchanged: the demo and the model inputs up to Normalize are the default ones
    bit for bit (the only difference is demo_source); changed arrays appear at the official 128 step positions;
  - demo_off: every demo mask of the model inputs is False (shapes kept), the demo arrays themselves are untouched;
    requests without the new fields are untouched by the extension.
"""

from __future__ import annotations

import pathlib
import sys
import types

import numpy as np
import pytest

EXT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXT / "core" / "tests"))
from test_server_demo import request, same  # noqa: E402  (main task's helpers at official_m1, read only)

DEMO = {"S1": (35, 1278), "S2": (36, 1280), "O1": (25, 814), "O2": (28, 821)}


@pytest.fixture(scope="module")
def env():
    import serve_ext
    import serve_official as so
    from openpi import transforms as T

    cfg = so.offline_config()
    dc = cfg.data.create_policy(cfg.assets_dirs, cfg.model)
    steps = [T.InjectDefaultPrompt(None)] + list(dc.data_transforms.inputs)
    official_chain = T.compose(steps)
    fake = types.SimpleNamespace(_input_transform=T.compose(list(steps)), metadata={})
    fake.infer = lambda obs: {"actions": np.zeros((50, 7)), "inputs": fake._input_transform(dict(obs))}
    srv = so.DemoServer(fake, info={"run": "none", "port": 0})
    serve_ext.setup(srv)
    return types.SimpleNamespace(srv=srv, official_chain=official_chain)


def lerobot_arrays(ep):
    sys.path.insert(0, str(EXT / "lib"))
    from ext_eval import lerobot_arrays as la

    return la(ep)


@pytest.mark.parametrize("key", list(DEMO))
def test_client_arrays_equal_server_rows(env, key):
    ti, ep = DEMO[key]
    ds = env.srv.dataset
    s, e = int(ds._ep_starts_np[ep]), int(ds._ep_ends_np[ep])
    st, ac = lerobot_arrays(ep)
    same(st, ds._states_np[s:e], f"{key} states")
    same(ac, ds._raw_actions_np[s:e], f"{key} actions")


@pytest.mark.parametrize("key", list(DEMO))
def test_identity_arrays(env, key):
    ti, ep = DEMO[key]
    st, ac = lerobot_arrays(ep)
    base = env.srv.build_demo(ti, {"task_index": ti, "split": "test", "prompt": "x"})
    d = env.srv.build_demo(ti, {"task_index": ti, "split": "test", "prompt": "x",
                                "demo_arrays": {"states": st, "actions": ac}})
    for k in ("dem_prompt_images", "dem_prompt_states", "dem_prompt_actions", "selected_episode"):
        same(base[k], d[k], f"{key} {k}")
    assert d["source"]["states"] == "arrays" and d["source"]["images"] == ep and d["post_inputs"] is None
    ref = env.official_chain(dict(request(ti)))
    out = env.srv.infer(request(ti, demo_arrays={"states": st, "actions": ac}))
    for k in ref:
        same(ref[k], out["inputs"][k], f"{key} chain {k}")
    # the dataset's columns are restored after the call
    ds = env.srv.dataset
    s, e = int(ds._ep_starts_np[ep]), int(ds._ep_ends_np[ep])
    same(st, ds._states_np[s:e], f"{key} restored")


def test_changed_arrays_positions(env):
    ti, ep = DEMO["O2"]
    st, ac = lerobot_arrays(ep)
    st2, ac2 = st.copy(), ac.copy()
    st2[:, 0] += 0.01
    ac2[:, 1] -= 0.02
    d = env.srv.build_demo(ti, {"task_index": ti, "split": "test", "prompt": "x",
                                "demo_arrays": {"states": st2, "actions": ac2}})
    n = len(st)
    pos = np.linspace(0, n - 1, num=min(128, n), dtype=int)
    same(st2[pos], d["dem_prompt_states"], "states at the official positions")
    same(ac2[pos], d["dem_prompt_actions"], "actions at the official positions")
    with pytest.raises(ValueError):
        env.srv.build_demo(ti, {"task_index": ti, "split": "test", "prompt": "x",
                                "demo_arrays": {"states": st2[:-1], "actions": ac2[:-1]}})


@pytest.mark.parametrize("key", list(DEMO))
def test_demo_off_masks(env, key):
    ti, ep = DEMO[key]
    ref = env.official_chain(dict(request(ti)))
    out = env.srv.infer(request(ti, demo_off=True))["inputs"]
    for k in ref:
        if k in ("dem_prompt_images_mask", "dem_prompt_all_states_mask", "dem_prompt_all_actions_mask"):
            continue
        same(ref[k], out[k], f"{key} {k}")
    for cam, m in out["dem_prompt_images_mask"].items():
        assert m.dtype == np.bool_ and m.shape == ref["dem_prompt_images_mask"][cam].shape and not m.any(), cam
    for k in ("dem_prompt_all_states_mask", "dem_prompt_all_actions_mask"):
        assert out[k].dtype == np.bool_ and out[k].shape == ref[k].shape and not out[k].any(), k
    assert ref["dem_prompt_all_states_mask"].all() and ref["dem_prompt_images_mask"]["base_0_rgb"].all()
    # a request without the new fields after a demo_off request is the default again
    again = env.srv.infer(request(ti))["inputs"]
    for k in ref:
        same(ref[k], again[k], f"{key} after demo_off {k}")
