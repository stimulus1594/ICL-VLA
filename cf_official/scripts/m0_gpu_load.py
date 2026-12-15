"""M0 (GOAL.md section 8): on a GPU, every run loads and infers one real S1 request.

Same construction as scripts/prep/cpu_load_test.py (read only), i.e. the way scripts/serve_policy.py builds an in-context
policy (create_trained_policy_incontext, inference_dtype float32) with the offline override policy_local_files_only=True,
but on the GPU and with a real request: the observation of S1 init state 0 after the 10 settle steps
(scripts/m0_render.py request; prompt, task_index 35, split "test" as main_incontext.py sends them). Two inferences per
run (the first one compiles). The server log line of InjectDemoFromCustomDataset names the demo episode; it is parsed
from this process's own log by scripts/m0_gpu_load.sh.

  python m0_gpu_load.py <request.npz> <out.json> run1 [run2 run3]
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
import sys
import time

import numpy as np

CO = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official")


def main(req_path: str, out_path: str, runs: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    import jax
    import lerobot

    from openpi.policies import policy_config
    from openpi.training import config as _config
    import openpi

    req = np.load(req_path)
    out = pathlib.Path(out_path)
    results = json.loads(out.read_text()) if out.exists() else {}
    results["env"] = {"openpi": openpi.__file__, "lerobot": lerobot.__file__, "jax": jax.__version__,
                      "devices": [str(d) for d in jax.devices()], "backend": jax.default_backend()}
    cfg = _config.get_config("ContextFlow")
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, policy_local_files_only=True))
    for run in runs:
        ckpt = CO / "checkpoints" / "ContextFlow" / f"ContextFlow_{run}" / "19999"
        t0 = time.time()
        policy = policy_config.create_trained_policy_incontext(cfg, ckpt, inference_dtype="float32")
        t_load = time.time() - t0
        element = {
            "observation/image": req["image"],
            "observation/wrist_image": req["wrist_image"],
            "observation/state": req["state"],
            "prompt": str(req["prompt"]),
            "task_index": int(req["task_index"]),
            "split": "test",
        }
        times, acts = [], []
        for _ in range(2):
            t1 = time.time()
            a = np.asarray(policy.infer(dict(element))["actions"])
            times.append(round(time.time() - t1, 3))
            acts.append(a)
        stats = jax.devices()[0].memory_stats() or {}
        results[run] = {
            "checkpoint": str(ckpt), "load_s": round(t_load, 1), "infer_s": times,
            "actions_shape": list(acts[0].shape), "actions_finite": bool(np.isfinite(acts[0]).all()),
            "actions_abs_mean": float(np.abs(acts[0]).mean()), "actions_first_step": acts[0][0].round(5).tolist(),
            "peak_bytes_in_use_gib": round(stats.get("peak_bytes_in_use", 0) / 2**30, 2),
            "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        }
        logging.info("RESULT %s %s", run, json.dumps(results[run]))
        out.write_text(json.dumps(results, indent=1))
        del policy


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["run1"])
