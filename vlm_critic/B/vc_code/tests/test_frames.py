"""Image unification (GOAL.md 3.3): orientation, size, one JPEG round trip, cache bytes equal recomputed bytes."""

from __future__ import annotations

import numpy as np

from vc import episodes as E
from vc import frames as VF
from vc import sources as S


def test_unify_shapes_and_orientation():
    img = np.zeros((128, 128, 3), np.uint8)
    img[:10] = 255  # bright top rows in raw orientation -> bottom after the 180 degree turn
    u = VF.unify(img, "hdf5")
    assert u.shape == (256, 256, 3) and u[-5:].mean() > 200 and u[:5].mean() < 50
    g = np.zeros((256, 256, 3), np.uint8)
    g[:10] = 255
    v = VF.unify(g, "gxllll")
    assert v.shape == (256, 256, 3) and v[:5].mean() > 200
    b = VF.unify_bytes(g, "rollout")
    assert VF.decode(b).shape == (256, 256, 3) and b[:2] == b"\xff\xd8"


def test_cache_equals_source():
    eps = [e for e in E.load() if e["source"] in ("hdf5", "gxllll", "minhao") and e["role"] == "test_unseen"][:3]
    eps += [e for e in E.load() if e["source"] == "minhao" and e["role"] == "test_unseen"][:1]
    for e in eps:
        fr = [0, e["n_frames"] - 1]
        cached = S.read_jpeg(e["id"], "top", fr, use_cache=True)
        fresh = S.read_jpeg(e["id"], "top", fr, use_cache=False)
        assert cached == fresh, e["id"]


def test_minhao_episode_is_history_then_continuation():
    e = next(x for x in E.load() if x["source"] == "minhao")
    t = e["branch_index"]
    hist, cont = S._mh_arrays(e["task"], e["demo"], t, e["rung"])["top"]
    assert len(hist) == t and e["n_frames"] == t + len(cont)
    a = S.raw_mh(e["task"], e["demo"], t, e["rung"], "top", [t - 1, t])
    assert np.array_equal(a[0], hist[t - 1]) and np.array_equal(a[1], cont[0])
