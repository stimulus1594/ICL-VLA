"""Server tests with the model (GOAL.md section 5), GPU, server environment, end to end over websocket:

  source env_server.sh; PYTHONPATH=$CO/lib:$PYTHONPATH TEST_GPU=0 $SERVER_PY -m pytest -s -p no:cacheprovider \
      tests/test_server_gpu.py

Four fresh servers of run1 on one GPU (TEST_GPU), each with its own port:
  A  serve_official.py --official   (code_official/scripts/serve_policy.py, offline config)
  B  serve_official.py              (DemoServer), the same requests as A
  C  serve_official.py              the same requests with demo_parts = the task's own episode for every part
  D  serve_official.py              the same requests with demo_parts = paired task's states and actions
Requests (official fields, as main_incontext.py sends them): the real S1 request of M0 (logs/m0/s1_request.npz), the
same with a changed state, the same observation as an O2 request (task_index 28, O2 prompt), the S1 request again
(demo cache switches back). Each server has the official policy's random key sequence (jax.random.key(0), split per
call), so the k-th request of every server uses the same noise.
Checks: B == A and C == A bit for bit for every request; D != A; demo_source of B, C, D as requested.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import pytest

CO = pathlib.Path(__file__).resolve().parents[1]
PORTS = {"A": 8190, "B": 8191, "C": 8192, "D": 8193}
O2_PROMPT = "pick up the tomato sauce and place it in the basket"
EP = {35: 1278, 28: 821}
PAIRED = {35: 1280, 28: 814}


@pytest.fixture(scope="module")
def servers(tmp_path_factory):
    gpu = os.environ.get("TEST_GPU", "0")
    logs = CO / "logs" / "m1" / "server_gpu_test"
    logs.mkdir(parents=True, exist_ok=True)
    procs = {}
    for name, port in PORTS.items():
        cmd = [sys.executable, "-m", "serve_official", "--run", "run1", "--port", str(port)]
        if name == "A":
            cmd.append("--official")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, XLA_PYTHON_CLIENT_MEM_FRACTION="0.2")
        f = open(logs / f"{name}.log", "w")
        procs[name] = (subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=str(tmp_path_factory.mktemp(name))), f)
    try:  # the servers are stopped however the setup or the test ends
        deadline = time.time() + 1200
        ready = set()
        while len(ready) < len(PORTS) and time.time() < deadline:
            for name in PORTS:
                text = (logs / f"{name}.log").read_text()
                if ("Creating server" in text if name == "A" else "[serve_official] serving" in text):
                    ready.add(name)
                assert procs[name][0].poll() is None, f"server {name} exited:\n{text[-3000:]}"
            time.sleep(5)
        assert len(ready) == len(PORTS), f"servers not ready: {set(PORTS) - ready}"
        time.sleep(5)
        yield logs
    finally:
        for p, f in procs.values():
            p.terminate()
            p.wait(timeout=60)
            f.close()


def requests():
    r = np.load(CO / "logs" / "m0" / "s1_request.npz")
    s1 = {"observation/image": r["image"], "observation/wrist_image": r["wrist_image"],
          "observation/state": r["state"], "prompt": str(r["prompt"]), "task_index": 35, "split": "test"}
    s1b = dict(s1, **{"observation/state": r["state"] + 1e-3})
    o2 = dict(s1, prompt=O2_PROMPT, task_index=28)
    return [s1, s1b, o2, s1]


def client(port):
    from openpi_client import websocket_client_policy as wcp  # code_official's openpi-client (server env)

    return wcp.WebsocketClientPolicy("127.0.0.1", port)


def test_bitwise_and_demo_parts(servers):
    reqs = requests()
    out = {k: [] for k in PORTS}
    cl = {k: client(p) for k, p in PORTS.items()}
    for r in reqs:
        ti = r["task_index"]
        out["A"].append(cl["A"].infer(dict(r)))
        out["B"].append(cl["B"].infer(dict(r)))
        own = EP[ti]
        out["C"].append(cl["C"].infer(dict(r, demo_parts={"images": own, "states": own, "actions": own})))
        out["D"].append(cl["D"].infer(dict(r, demo_parts={"images": own, "states": PAIRED[ti], "actions": PAIRED[ti]})))
    for i, r in enumerate(reqs):
        a = np.asarray(out["A"][i]["actions"])
        assert a.shape == (50, 7) and np.isfinite(a).all()
        assert "demo_source" not in out["A"][i]  # the official server does not know the field
        for k in ("B", "C"):
            b = np.asarray(out[k][i]["actions"])
            assert b.dtype == a.dtype and np.array_equal(a, b), f"request {i}: {k} differs from the official server"
            src = out[k][i]["demo_source"]
            assert (src["images"], src["states"], src["actions"]) == (EP[r["task_index"]],) * 3
        d = np.asarray(out["D"][i]["actions"])
        assert not np.array_equal(a, d), f"request {i}: swapped demo parts gave the official actions"
        src = out["D"][i]["demo_source"]
        assert (src["images"], src["states"], src["actions"]) == (EP[r["task_index"]], PAIRED[r["task_index"]],
                                                                   PAIRED[r["task_index"]])
        print(f"request {i} task_index {r['task_index']}: A==B==C, |D-A| mean {np.abs(d - a).mean():.4f}")
    text = (servers / "A.log").read_text()
    assert "demo episode(s): [1278]" in text and "demo episode(s): [821]" in text
