"""Server-side demo tests (GOAL.md section 5), CPU, no model: the official policy transforms (create_policy of the
ContextFlow data config with policy_local_files_only=True) and the LeRobot dataset, server environment.

  source env_server.sh; PYTHONPATH=$CO/lib:$PYTHONPATH JAX_PLATFORMS=cpu $SERVER_PY -m pytest -s -p no:cacheprovider \
      tests/test_server_demo.py

Checks
  - without demo_parts, DemoServer.build_demo gives the arrays of the official InjectDemoFromCustomDataset bit for bit
    (images, states, actions, selected_episode), for the six tasks; through the whole input transform chain (repack,
    demo, CustomLeRobotLiberoIncontextInputs) the model inputs are the same bit for bit, also with demo_parts naming
    the task's own episode for every part;
  - demo_parts naming the paired task: each replaced part equals the paired episode's part of the official demo, the
    other parts are unchanged;
  - frame and step indices: images are the dataset frames at np.linspace(0, n - 1, 8, dtype=int), states / actions the
    rows at np.linspace(0, n - 1, min(128, n), dtype=int), padded with the last row to 128 (the official function);
    the positions that differ from rounding (CF*'s choice) are written to logs/m1/demo_positions.json.
"""

from __future__ import annotations

import json
import pathlib
import types

import numpy as np
import pytest

CO = pathlib.Path(__file__).resolve().parents[1]
TASKS = {"S1": 35, "S2": 36, "O1": 25, "O2": 28, "TO1": 20, "TO2": 21}
EPISODES = {"S1": 1278, "S2": 1280, "O1": 814, "O2": 821, "TO1": 807, "TO2": 808}
PAIR = {"S1": "S2", "S2": "S1", "O1": "O2", "O2": "O1"}
CONDS = {"images": ("images",), "states": ("states",), "actions": ("actions",), "states_actions": ("states", "actions"),
         "all": ("images", "states", "actions")}
FIELD = {"images": "dem_prompt_images", "states": "dem_prompt_states", "actions": "dem_prompt_actions"}


def arr(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def same(a, b, what):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), what
        for k in a:
            same(a[k], b[k], f"{what}/{k}")
        return
    a, b = arr(a), arr(b)
    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), what


@pytest.fixture(scope="module")
def env():
    import serve_official as so
    from openpi import transforms as T

    cfg = so.offline_config()
    dc = cfg.data.create_policy(cfg.assets_dirs, cfg.model)
    # the start of create_trained_policy_incontext's input transforms (it applies no repack: its repack_transforms
    # argument defaults to an empty group): InjectDefaultPrompt(None), InjectDemoFromCustomDataset,
    # CustomLeRobotLiberoIncontextInputs; Normalize and the model transforms follow
    steps = [T.InjectDefaultPrompt(None)] + list(dc.data_transforms.inputs)
    inject = next(t for t in steps if isinstance(t, T.InjectDemoFromCustomDataset))
    official_chain = T.compose(steps)  # one dataset object shared with the DemoServer below

    fake = types.SimpleNamespace(_input_transform=T.compose(list(steps)), metadata={})
    fake.infer = lambda obs: {"actions": np.zeros((50, 7)), "inputs": fake._input_transform(dict(obs))}
    srv = so.DemoServer(fake, info={"run": "none", "port": 0})
    return types.SimpleNamespace(so=so, T=T, inject=inject, official_chain=official_chain, srv=srv, cfg=cfg)


def request(task_index: int, prompt: str = "a task", **extra) -> dict:
    g = np.random.default_rng(task_index)
    return {"observation/image": g.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": g.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "observation/state": g.random(8), "prompt": prompt, "task_index": task_index, "split": "test", **extra}


def official_demo(env, ti):
    return env.inject({"task_index": ti, "split": "test", "prompt": "x"})


@pytest.mark.parametrize("key", list(TASKS))
def test_default_equals_official(env, key):
    ti = TASKS[key]
    off = official_demo(env, ti)
    ours = env.srv.build_demo(ti, {"task_index": ti, "split": "test", "prompt": "x"})
    for k in ("dem_prompt_images", "dem_prompt_states", "dem_prompt_actions", "selected_episode"):
        same(off[k], ours[k], f"{key} {k}")
    assert int(ours["selected_episode"][0]) == EPISODES[key]
    assert ours["source"] == {"task_index": ti, "images": EPISODES[key], "states": EPISODES[key],
                              "actions": EPISODES[key], "official": True}
    assert ours["post_inputs"] is None


@pytest.mark.parametrize("key", list(TASKS))
def test_chain_equals_official(env, key):
    """Model inputs after the whole input chain (before Normalize): official chain vs DemoServer, no extension field
    and demo_parts = own episode for every part."""
    ti = TASKS[key]
    ep = EPISODES[key]
    ref = env.official_chain(dict(request(ti)))
    for extra in ({}, {"demo_parts": {"images": ep, "states": ep, "actions": ep}}):
        out = env.srv.infer(request(ti, **extra))
        got = out["inputs"]
        assert got.keys() == ref.keys(), (sorted(got), sorted(ref))
        for k in ref:
            same(ref[k], got[k], f"{key} {extra and 'demo_parts'} {k}")
        assert {p: out["demo_source"][p] for p in ("images", "states", "actions")} == dict.fromkeys(
            ("images", "states", "actions"), ep)


@pytest.mark.parametrize("key", list(PAIR))
@pytest.mark.parametrize("cond", list(CONDS))
def test_swapped_parts(env, key, cond):
    ti, own, other = TASKS[key], EPISODES[key], EPISODES[PAIR[key]]
    off_own, off_other = official_demo(env, ti), official_demo(env, TASKS[PAIR[key]])
    parts = {p: (other if p in CONDS[cond] else own) for p in FIELD}
    d = env.srv.build_demo(ti, {"task_index": ti, "split": "test", "prompt": "x", "demo_parts": parts})
    for p, f in FIELD.items():
        same(d[f], (off_other if p in CONDS[cond] else off_own)[f], f"{key} {cond} {p}")
    assert d["source"]["images"] == parts["images"] and d["source"]["states"] == parts["states"]
    assert d["source"]["actions"] == parts["actions"] and d["source"]["official"] is False
    # through the chain: the model inputs carry the replaced parts
    out = env.srv.infer(request(ti, demo_parts=parts))
    assert {p: out["demo_source"][p] for p in FIELD} == parts


def test_positions(env):
    ds = env.srv.dataset
    rec = {}
    for key, ti in TASKS.items():
        ep = EPISODES[key]
        start, end = int(ds._ep_starts_np[ep]), int(ds._ep_ends_np[ep])
        n = end - start
        fpos = np.linspace(0, n - 1, num=8, dtype=int)
        apos = np.linspace(0, n - 1, num=min(128, n), dtype=int)
        d = env.srv.build_demo(ti, {"task_index": ti, "split": "test", "prompt": "x"})
        raw = ds._hf_dataset_raw[(start + fpos).tolist()]
        for col, out in (("image", "image"), ("wrist_image", "wrist_image")):
            same(np.asarray(raw[col], dtype=np.uint8), d["dem_prompt_images"][out], f"{key} {col}")
        st, ac = ds._states_np[start + apos], ds._raw_actions_np[start + apos]
        if len(apos) < 128:
            st = np.concatenate([st, np.repeat(st[-1:], 128 - len(apos), axis=0)])
            ac = np.concatenate([ac, np.repeat(ac[-1:], 128 - len(apos), axis=0)])
        same(st, d["dem_prompt_states"], f"{key} states")
        same(ac, d["dem_prompt_actions"], f"{key} actions")
        rfpos = np.round(np.linspace(0, n - 1, num=8)).astype(int)
        rapos = np.round(np.linspace(0, n - 1, num=min(128, n))).astype(int)
        rec[key] = {"episode": ep, "length": n, "frame_positions": fpos.tolist(),
                    "frame_positions_rounded": rfpos.tolist(), "frames_differing": int((fpos != rfpos).sum()),
                    "step_positions_differing": int((apos != rapos).sum()), "num_steps": int(len(apos))}
    out = CO / "logs" / "m1" / "demo_positions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: (v["frames_differing"], v["step_positions_differing"]) for k, v in rec.items()}))


def test_unknown_field_rejected(env):
    with pytest.raises(ValueError):
        env.srv.infer(request(35, demo_partz={"images": 1280}))
