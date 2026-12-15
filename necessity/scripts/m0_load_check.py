"""M0: every checkpoint of the given runs loads with its config and code (restore_params + config.load, which checks
that every parameter of the model is in the checkpoint with the right shape; demo frames of the video models read
from the checkpoint as in policy.py). Writes outputs/report/m0_load_check_<name>.json.

  source necessity/env_<tag>.sh; CUDA_VISIBLE_DEVICES=3 python necessity/scripts/m0_load_check.py --runs cf_a_s42,b0_s42 --name demo_swap_m1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import socket
import subprocess
import time
import traceback

import flax.traverse_util as traverse_util
import jax
import numpy as np

from nec import queries as Q
from nec.loss import LossModel
from nec.registry import NE, RUNS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--name", required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    qs = Q.load()
    code = os.environ["NE_CODE"]
    out = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()), "code": code,
           "code_commit": subprocess.run(["git", "-C", code, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "code_describe": subprocess.run(["git", "-C", code, "describe", "--tags", "--exact-match"], capture_output=True,
                                           text=True).stdout.strip(),
           "devices": [str(d) for d in jax.devices()], "results": []}
    for key in args.runs.split(","):
        r = RUNS[key]
        assert r.code == code, (key, r.code, code)
        lm = LossModel(r.config, r.kind, qs)
        for step in r.steps:
            ck = f"{r.ckpt_dir}/{step}"
            rec = {"run": key, "config": r.config, "step": step, "checkpoint": ck}
            t0 = time.time()
            try:
                lm.load(ck)
                flat = traverse_util.flatten_dict(lm.state.to_pure_dict(), sep="/")
                rec.update(ok=True, seconds=round(time.time() - t0, 1), n_params=int(sum(v.size for v in flat.values())),
                           n_leaves=len(flat), use_demo=bool(lm.mc.use_demo),
                           demo_frames=int(lm.mc.demo_frames) if lm.mc.use_demo else None,
                           demo_modules=sorted({k.split("/")[0] for k in flat if k.startswith("demo_")}),
                           # a fingerprint, so that two checkpoints of a run are seen to differ
                           fingerprint=float(np.asarray(flat["action_out_proj/kernel"], np.float32).sum()))
            except Exception as e:  # noqa: BLE001 - report and continue
                rec.update(ok=False, seconds=round(time.time() - t0, 1), error=repr(e), traceback=traceback.format_exc())
            out["results"].append(rec)
            print(json.dumps({k: v for k, v in rec.items() if k != "traceback"}), flush=True)
            lm.state = None
    path = pathlib.Path(NE, "outputs/report", f"m0_load_check_{args.name}.json")
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}: {sum(r['ok'] for r in out['results'])}/{len(out['results'])} loaded", flush=True)


if __name__ == "__main__":
    main()
