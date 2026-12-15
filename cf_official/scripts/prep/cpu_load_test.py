"""CPU check of the official ContextFlow checkpoints with the overlay env (tools/fallback_env).

For each run: build the policy the way scripts/serve_policy.py does for in-context configs
(create_trained_policy_incontext, inference_dtype=float32), then infer one action chunk for an S1 request in the
official client format (dummy images and state, real prompt, task_index 35, split "test"). The server-side transform
InjectDemoFromCustomDataset reads the demonstration from the local LeRobot dataset; its log line names the episode.

Usage (from cf_official/scripts/prep/cpu_load_test.sh): python cpu_load_test.py run1 [run2 run3]
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys
import time

import numpy as np

CO = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official")
OUT = CO / "logs" / "prep" / "cpu_load_test.json"


def main(runs: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import jax

    from openpi.policies import policy_config
    from openpi.training import config as _config

    import dataclasses

    cfg = _config.get_config("ContextFlow")
    # The official default policy_local_files_only=False asks the HF hub for the dataset version; offline we read the
    # local copy instead (in-process config override, no change to the official files).
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, policy_local_files_only=True))
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for run in runs:
        ckpt = CO / "checkpoints" / "ContextFlow" / f"ContextFlow_{run}" / "19999"
        t0 = time.time()
        policy = policy_config.create_trained_policy_incontext(cfg, ckpt, inference_dtype="float32")
        t_load = time.time() - t0
        rng = np.random.default_rng(0)
        element = {
            "observation/image": rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8),
            "observation/state": rng.random(8).astype(np.float32),
            "prompt": "pick up the black bowl on the cookie box and place it on the plate",
            "task_index": 35,
            "split": "test",
        }
        t1 = time.time()
        out = policy.infer(element)
        t_infer = time.time() - t1
        actions = np.asarray(out["actions"])
        results[run] = {
            "checkpoint": str(ckpt),
            "jax_version": jax.__version__,
            "backend": jax.default_backend(),
            "load_s": round(t_load, 1),
            "infer_s": round(t_infer, 1),
            "actions_shape": list(actions.shape),
            "actions_finite": bool(np.isfinite(actions).all()),
            "actions_abs_mean": float(np.abs(actions).mean()),
            "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        }
        logging.info("RESULT %s %s", run, json.dumps(results[run]))
        OUT.write_text(json.dumps(results, indent=1))
        del policy


if __name__ == "__main__":
    main(sys.argv[1:] or ["run1"])
