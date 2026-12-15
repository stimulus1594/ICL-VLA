"""Client tests (GOAL.md section 5), our client environment (env_client.sh); rendering needs EGL on a GPU (TEST_GPU):

  source env_client.sh; TEST_GPU=0 python -m pytest -s -p no:cacheprovider tests/test_client.py

  - for a real simulated observation (trial 0 = init state 0, env.seed(7), after the 10 settle steps), the request
    OfficialPolicy sends through our loop (libero_icl.eval_libero.run_task with official_eval's state) equals the one
    main_incontext.py (official LIBERO submodule, official openpi-client) sends: same fields, images bit for bit, state
    bit for bit (float64), the same task_index, prompt and split. S1 with the original rendering, O2 with the colour fix.
  - demo_parts requests of the five replacement conditions name the expected episodes (S1 1278 / S2 1280,
    O1 814 / O2 821) and the "task" condition sends no demo_parts field (the official request).
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess

import numpy as np
import pytest

CO = pathlib.Path(__file__).resolve().parents[1]
CASES = [("libero_spatial", 0, 3, "default"), ("libero_object", 0, 5, "colorspace_linear")]  # S1, O2


def capture(who: str, suite: str, idx: int, render: str, out: pathlib.Path) -> dict:
    envsh = CO / ("env_official_client.sh" if who == "official" else "env_client.sh")
    gpu = os.environ.get("TEST_GPU", "0")
    cmd = (f"source {envsh}; cd {CO}/.cache/tmp; CUDA_VISIBLE_DEVICES={gpu} MUJOCO_EGL_DEVICE_ID={gpu} "
           f"exec python {CO}/tests/capture_request.py {who} {suite} {idx} {render} {out}")
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=1800)
    assert out.exists(), f"{who} capture failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    z = np.load(out)
    meta = json.loads(str(z["_meta"]))
    return {"arrays": {k.replace("__", "/"): z[k] for k in z.files if k != "_meta"}, "meta": meta}


@pytest.mark.parametrize("suite,unseen,task_id,render", CASES)
def test_request_equals_main_incontext(tmp_path, suite, unseen, task_id, render):
    off = capture("official", suite, unseen, render, tmp_path / "official.npz")
    ours = capture("ours", suite, task_id, render, tmp_path / "ours.npz")
    assert sorted(off["arrays"]) == sorted(ours["arrays"]) == sorted(
        ["observation/image", "observation/wrist_image", "observation/state", "prompt", "task_index", "split"])
    for k in ("observation/image", "observation/wrist_image", "observation/state"):
        a, b = off["arrays"][k], ours["arrays"][k]
        assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), k
    for k in ("prompt", "task_index", "split"):
        assert off["arrays"][k].item() == ours["arrays"][k].item(), k
    for k in off["meta"]:
        assert off["meta"][k] == ours["meta"][k], (k, off["meta"][k], ours["meta"][k])
    print(suite, task_id, render, "state", off["arrays"]["observation/state"].tolist(),
          "task_index", off["arrays"]["task_index"].item())


def test_demo_parts_requests():
    from official_client import LeRobotMeta, OfficialPolicy, PART_CONDITIONS

    class Rec:
        def __init__(self):
            self.reqs = []

        def get_server_metadata(self):
            return {}

        def infer(self, obs):
            self.reqs.append(obs)
            return {"actions": np.zeros((50, 7))}

    own = {("libero_spatial", 3): 1278, ("libero_spatial", 8): 1280, ("libero_object", 7): 814,
           ("libero_object", 5): 821}
    pair = {("libero_spatial", 3): 1280, ("libero_spatial", 8): 1278, ("libero_object", 7): 821,
            ("libero_object", 5): 814}
    meta = LeRobotMeta()
    for (suite, tid), ep in own.items():
        for cond, replaced in PART_CONDITIONS.items():
            rec = Rec()
            pol = OfficialPolicy(0, client=rec, demo_parts=cond)
            pol.set_task(suite, tid)
            pol.infer(np.zeros((224, 224, 3), np.uint8), np.zeros((224, 224, 3), np.uint8), np.zeros(8), "x")
            req = rec.reqs[0]
            assert req["task_index"] == meta.task_index[pol.task_description]
            if cond == "task":
                assert "demo_parts" not in req
            else:
                assert req["demo_parts"] == {p: (pair[(suite, tid)] if p in replaced else ep)
                                             for p in ("images", "states", "actions")}, (suite, tid, cond)
