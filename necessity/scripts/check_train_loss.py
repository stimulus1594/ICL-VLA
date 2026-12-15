"""M1: loss of each checkpoint on batches of its own training data pipeline vs the training log (GOAL.md 4).

The batches come from the model code's own contextflow.train.CFDataLoader (same dataset class, demo source,
instruction dropout, seed and normalisation as in training; num_workers lowered to 4, which only changes how many
processes load the data). The loss is the model's compute_loss averaged over the batch, as train.py's loss_fn, with
train=True (the training augmentation) and with train=False (no augmentation, the setting of the M2 computation).
The log value is the mean of the logged training losses ("Step N: ... loss=...", each the mean over 50 steps) with
|N - step| <= 500. Passes if the ratio is within [0.1, 10] (same order of magnitude).

  source necessity/env_<tag>.sh; CUDA_VISIBLE_DEVICES=0 python necessity/scripts/check_train_loss.py --runs cf_a_s42 --name x
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import pathlib
import re
import socket
import time

import flax.nnx as nnx
import jax
import numpy as np

from contextflow import config as _config
from contextflow import train as _train
from nec import queries as Q
from nec.loss import LossModel
from nec.registry import NE, RUNS
import openpi.training.sharding as sharding

STEP_RE = re.compile(r"Step (\d+): .*?\bloss=([0-9.]+)")


def log_losses(path: str) -> dict[int, float]:
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = STEP_RE.search(line)
            if m:
                out[int(m.group(1))] = float(m.group(2))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--window", type=int, default=500)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    qs = Q.load()
    out = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()), "code": os.environ["NE_CODE"],
           "doc": __doc__, "results": []}
    mesh = sharding.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    for key in args.runs.split(","):
        r = RUNS[key]
        assert r.code == os.environ["NE_CODE"], (key, r.code)
        cfg = dataclasses.replace(_config.get_config(r.config), num_workers=4)
        loader = _train.CFDataLoader(cfg, data_sharding)
        it = iter(loader)
        batches = [next(it) for _ in range(args.batches)]
        logged = log_losses(r.train_log)
        lm = LossModel(r.config, r.kind, qs)
        fn = None
        for step in r.steps:
            lm.load(f"{r.ckpt_dir}/{step}")
            if fn is None:
                graphdef = lm.graphdef

                def loss_fn(state, rng, obs, actions, train):  # = train.py's loss_fn
                    model = nnx.merge(graphdef, state)
                    return model.compute_loss(rng, obs, actions, train=train).mean()

                fn = jax.jit(loss_fn, static_argnames="train")
            vals = {}
            for train in (True, False):
                vals[train] = [float(fn(lm.state, jax.random.PRNGKey(1000 * i + step), obs, act, train=train))
                               for i, (obs, act) in enumerate(batches)]
            win = {s: v for s, v in logged.items() if abs(s - step) <= args.window}
            log_mean = float(np.mean(list(win.values())))
            rec = {"run": key, "config": r.config, "step": step, "train_log": r.train_log,
                   "log_window": [min(win), max(win)], "log_points": len(win), "log_mean": log_mean,
                   "log_min": float(min(win.values())), "log_max": float(max(win.values())),
                   "batch_size": cfg.batch_size, "batches": args.batches,
                   "loss_train_aug": float(np.mean(vals[True])), "loss_train_aug_per_batch": vals[True],
                   "loss_no_aug": float(np.mean(vals[False])), "loss_no_aug_per_batch": vals[False],
                   "demo_source": getattr(cfg, "demo_source", "robot"), "prompt_dropout": getattr(cfg, "prompt_dropout", 0.0)}
            rec["ratio_aug"] = rec["loss_train_aug"] / log_mean
            rec["ratio_no_aug"] = rec["loss_no_aug"] / log_mean
            rec["pass"] = bool(0.1 <= rec["ratio_aug"] <= 10 and 0.1 <= rec["ratio_no_aug"] <= 10)
            out["results"].append(rec)
            print(json.dumps({k: v for k, v in rec.items() if not k.endswith("per_batch")}), flush=True)
        del loader, it, batches
    path = pathlib.Path(NE, "outputs/report", f"m1_train_loss_check_{args.name}.json")
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}: {sum(x['pass'] for x in out['results'])}/{len(out['results'])} pass", flush=True)


if __name__ == "__main__":
    main()
