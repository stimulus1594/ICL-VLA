"""Throughput of nec.loss for one checkpoint and a few unit batch sizes (development aid; no result files).

  source necessity/env_<tag>.sh; CUDA_VISIBLE_DEVICES=0 python necessity/scripts/bench.py --run cf_a_s42 --batches 1,2,4
"""

from __future__ import annotations

import argparse
import logging
import time

import jax

from nec import queries as Q
from nec.loss import LossModel
from nec.registry import RUNS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--batches", default="1,2,4")
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    r = RUNS[args.run]
    qs = Q.load()
    lm = LossModel(r.config, r.kind, qs)
    lm.load(f"{r.ckpt_dir}/{args.step or r.steps[-1]}")
    units = lm.units(instr_settings=(True,))
    for g in (int(x) for x in args.batches.split(",")):
        args_ = lm.batch_inputs(units[:g])
        t0 = time.time()
        out = lm.run_batch(*args_)
        t_first = time.time() - t0
        t0 = time.time()
        for _ in range(args.reps):
            out = lm.run_batch(*args_)
        dt = (time.time() - t0) / args.reps
        rows = g * 8 * Q.NUM_NOISE
        print(f"{args.run} G={g}: compile+run {t_first:.1f} s, {dt:.3f} s/batch, {dt / rows * 1e3:.2f} ms/row, "
              f"mean loss {out.mean():.4f}, peak mem {jax.local_devices()[0].memory_stats()['peak_bytes_in_use'] / 1e9:.1f} GB",
              flush=True)


if __name__ == "__main__":
    main()
