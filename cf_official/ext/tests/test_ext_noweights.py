"""Extension tests without weights (GOAL_EXT.md section 5), client environment (env_ext.sh), CPU:

  source $EXT/env_ext.sh; cd $EXT; python -m pytest -s -p no:cacheprovider tests/test_ext_noweights.py

  - relayout.retarget.retarget_arrays is imported from $EXT/relayout_code (f7a82b9) and its imports do not clash:
    contextflow / libero_icl still come from $CO/code_cf, the main modules from $EXT/core (no copy of the relayout
    functions is needed, so there is no copy to compare);
  - d_T = d_P = 0 leaves the four A8 demos' state and action sequences unchanged (bit for bit after float32);
  - a 10 cm d_T moves the end-effector states by d_T from the end of the approach to the end of the lift and the
    actions by (o(t+1) - o(t)) / G (sanity of the call);
  - the probe's query frames are demo_swap's (24 per task, 3 LeRobot episodes, none of them the test demo, lengths as in
    the LeRobot data);
  - the LeRobot arrays the client rewrites equal the arrays relayout used (contextflow_pi05/data/libero4, the same
    episode): the largest difference is written to $CO/logs/ext/x0_arrays_check.json.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

EXT = pathlib.Path(__file__).resolve().parents[1]
CO = EXT.parent
DEMO = {"S1": 1278, "S2": 1280, "O1": 814, "O2": 821}


def test_imports():
    import contextflow
    import libero_icl
    import official_client
    import official_eval
    import relayout.gen
    import relayout.retarget as rt

    assert pathlib.Path(rt.__file__).resolve().is_relative_to((EXT / "relayout_code").resolve())
    assert pathlib.Path(relayout.gen.__file__).resolve().is_relative_to((EXT / "relayout_code").resolve())
    for m in (contextflow, libero_icl):
        assert pathlib.Path(m.__file__).resolve().is_relative_to((CO / "code_cf").resolve()), m.__file__
    for m in (official_client, official_eval):
        assert pathlib.Path(m.__file__).resolve().is_relative_to((EXT / "core").resolve()), m.__file__
    assert callable(rt.retarget_arrays) and rt.SPEC["O2"] == ("tomato_sauce_1", "basket_1")


@pytest.mark.parametrize("key", list(DEMO))
def test_zero_displacement_identity(key):
    from ext_eval import lerobot_arrays
    from relayout.retarget import retarget_arrays

    st, ac = lerobot_arrays(DEMO[key])
    s2, a2 = retarget_arrays(st.astype(np.float64), ac.astype(np.float64), np.zeros(2), np.zeros(2))
    assert s2.dtype == st.dtype == np.float32 and a2.dtype == ac.dtype == np.float32
    assert np.array_equal(s2, st) and np.array_equal(a2, ac)


def test_shift_moves_states():
    from ext_eval import lerobot_arrays
    from relayout import gen
    from relayout.retarget import retarget_arrays

    st, ac = lerobot_arrays(DEMO["O2"])
    d = np.array([0.1, 0.0])
    s2, a2 = retarget_arrays(st.astype(np.float64), ac.astype(np.float64), d, np.zeros(2))
    P = np.concatenate([st[:, :3], st[-1:, :3]], 0).astype(np.float64)
    ph = gen.phases(ac.astype(np.float64), P)
    o = gen.offset_schedule(len(ac), ph, d, np.zeros(2))
    assert np.allclose(s2[:, :3] - st[:, :3], o[: len(st)], atol=1e-6)
    seg = slice(ph["ta"], ph["tl"] + 1)
    assert np.allclose(s2[seg, 0] - st[seg, 0], 0.1, atol=1e-6) and np.allclose(s2[:, 3:], st[:, 3:])
    exp = np.clip(ac[:, :3].astype(np.float64) + (o[1:] - o[:-1]) / gen.G_STEADY, -1, 1).astype(np.float32)
    assert np.array_equal(a2[:, :3], exp) and np.array_equal(a2[:, 3:], ac[:, 3:])


def test_query_frames_are_demo_swaps():
    import probe_official

    src = json.loads(probe_official.PROBE_SRC.read_text())["tasks"]
    qf = probe_official.query_frames()
    assert list(qf) == ["O2", "S1", "O1", "S2"]
    meta = {json.loads(l)["episode_index"]: json.loads(l)["length"]
            for l in open(CO / ".cache/lerobot/physical-intelligence/libero/meta/episodes.jsonl")}
    for k, frames in qf.items():
        assert frames == src[k]["query_frames"] and len(frames) == 24
        eps = sorted({f["lerobot_episode"] for f in frames})
        assert len(eps) == 3 and DEMO[k] not in eps
        assert all(meta[f["lerobot_episode"]] == f["length"] and 0 <= f["frame"] <= f["length"] - 10 for f in frames)


def test_lerobot_vs_libero4_arrays():
    from contextflow import data as _data
    from contextflow.policy import TaskInfo
    from ext_eval import lerobot_arrays

    info = TaskInfo()
    rec = {}
    for key, ep in DEMO.items():
        st, ac = lerobot_arrays(ep)
        e = _data.find_episode(info.data_dir, ep)
        s4 = np.asarray(e.load("state"), dtype=np.float64)
        a4 = np.asarray(e.load("actions"), dtype=np.float64)[:, :7]
        assert s4.shape == st.shape and a4.shape == ac.shape, (key, s4.shape, st.shape, a4.shape, ac.shape)
        rec[key] = {"episode": ep, "length": int(len(st)),
                    "max_abs_diff_state": float(np.abs(s4 - st).max()),
                    "max_abs_diff_actions": float(np.abs(a4 - ac).max()),
                    "libero4_dir": str(e.path)}
    out = CO / "logs" / "ext" / "x0_arrays_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))
    assert all(v["max_abs_diff_state"] < 1e-5 and v["max_abs_diff_actions"] < 1e-5 for v in rec.values()), rec


def test_ext_policy_requests():
    """ExtPolicy (no server, no simulator): the request fields of every mode, the retarget record of the first
    inference of a trial and the per-trial reset."""
    import types

    from ext_eval import arrays_sha1, lerobot_arrays, make_ext_policy_class
    from relayout.retarget import retarget_arrays

    class Fake:
        def __init__(self):
            self.reqs = []

        def get_server_metadata(self):
            return {}

        def infer(self, obs):
            self.reqs.append(obs)
            if "demo_arrays" in obs:
                src = {"images": 821, "states": "arrays", "actions": "arrays", "arrays_episode": 821,
                       "arrays_sha1": arrays_sha1(obs["demo_arrays"]["states"], obs["demo_arrays"]["actions"])}
            else:
                ep = obs.get("demo_parts", {}).get("images", 821)
                src = {"images": ep, "states": ep, "actions": ep, "demo_off": obs.get("demo_off", False)}
            return {"actions": np.zeros((50, 7)), "demo_source": src}

    sources = json.loads(pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/relayout/outputs/retarget/demo_sources.json").read_text())
    st0 = sources["O2"]["settled_xy"]
    pos = np.zeros((2, 3))
    pos[0, :2] = np.asarray(st0["tomato_sauce_1"]) + [0.1, 0.0]
    pos[1, :2] = np.asarray(st0["basket_1"]) + [0.0, 0.02]
    env = types.SimpleNamespace(env=types.SimpleNamespace(sim=types.SimpleNamespace(data=types.SimpleNamespace(body_xpos=pos)),
                                                          obj_body_id={"tomato_sauce_1": 0, "basket_1": 1}))
    img, st = np.zeros((224, 224, 3), np.uint8), np.zeros(8)
    ExtPolicy = make_ext_policy_class()
    base_s, base_a = lerobot_arrays(821)
    for mode, k in (("retarget", None), ("arrays_identity", None), ("no_prompt", None), ("demo_off", None),
                    ("demo_episode", 2), ("demo_episode", 3)):
        fake = Fake()
        pol = ExtPolicy(0, mode=mode, demo_episode=k, client=fake)
        pol.attach_env(env)
        pol.set_task("libero_object", 5)
        pol.new_trial()
        _, info1 = pol.infer(img, img, st, "pick up the tomato sauce and place it in the basket")
        _, info2 = pol.infer(img, img, st, "pick up the tomato sauce and place it in the basket")
        r = fake.reqs[0]
        assert info2 == {} and fake.reqs[1].keys() == r.keys()
        if mode == "retarget":
            assert np.allclose(info1["d_target_xy"], [0.1, 0.0]) and np.allclose(info1["d_place_xy"], [0.0, 0.02])
            s2, a2 = retarget_arrays(base_s.astype(np.float64), base_a.astype(np.float64), np.array([0.1, 0.0]),
                                     np.array([0.0, 0.02]))
            assert np.array_equal(r["demo_arrays"]["states"], s2) and np.array_equal(r["demo_arrays"]["actions"], a2)
            assert info1["arrays_sha1"] == arrays_sha1(s2, a2)
            pol.new_trial()
            _, info3 = pol.infer(img, img, st, "x")
            assert info3["d_target_xy"] == info1["d_target_xy"]
        elif mode == "arrays_identity":
            assert np.array_equal(r["demo_arrays"]["states"], base_s) and np.array_equal(r["demo_arrays"]["actions"], base_a)
        else:
            assert "demo_arrays" not in r
        assert (r["prompt"] == "") == (mode == "no_prompt")
        assert r.get("demo_off", False) == (mode == "demo_off")
        if mode == "demo_episode":
            eps = sorted(json.loads(l)["episode_index"] for l in open(CO / ".cache/lerobot/physical-intelligence/libero/meta/episodes.jsonl")
                         if json.loads(l)["tasks"][0] == "pick up the tomato sauce and place it in the basket")
            assert r["demo_parts"] == dict.fromkeys(("images", "states", "actions"), eps[k - 1])
        else:
            assert "demo_parts" not in r
        assert r["task_index"] == 28 and r["split"] == "test"
