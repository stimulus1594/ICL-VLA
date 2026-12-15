"""M2: losses of one run at the given checkpoints -> outputs/loss/<config>_<seed>_<step>.npz (GOAL.md section 4).

For every query frame of outputs/loss/queries.json and every demo condition of its split (train: correct,
swap_random, swap_scene where the task shares its scene, none; held: correct, swap, none), and for the video models
with and without the instruction, the loss of each of the 8 noise keys (nec.loss). B0 has one condition ("model").

npz keys:
  <split>__<cond>__<instr>  float32 [n_split, 8]: loss per query frame (rows: qid_<split>) and noise key; NaN where
                            the condition does not apply (swap_scene of tasks without a same-scene task)
  qid_train, qid_held       query ids of the rows
  tau_train, tau_held       tau of every (query, key), replicated from compute_loss's formula (informational)
  meta                      JSON: run, checkpoint, code commit, host, timing, start-of-job checks
instr is "instr" (the task instruction) or "noinstr" (empty instruction, as the evaluation's --no_prompt).

At the start of every checkpoint two checks run and the job stops if one fails: the same units twice give bitwise
identical losses; with the demo masked, three different demo contents give bitwise identical losses.
Partial results are saved every --save_minutes to <file>.partial.npz and picked up again after a restart.

  source necessity/env_<tag>.sh; CUDA_VISIBLE_DEVICES=0 python necessity/scripts/run_loss.py --run vid_b_s42
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import socket
import subprocess
import sys
import time

import jax
import numpy as np

from nec import queries as Q
from nec.loss import LossModel, Unit, check_mask_invariance, check_repeat, taus
from nec.registry import NE, RUNS

log = logging.getLogger("run_loss")


def git(path: str, *args: str) -> str:
    return subprocess.run(["git", "-C", path, *args], capture_output=True, text=True).stdout.strip()


def key_of(split: str, cond: str, instr: bool) -> str:
    return f"{split}__{cond}__{'instr' if instr else 'noinstr'}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--steps", default=None, help="comma-separated; default: all of the run")
    p.add_argument("--batch", type=int, default=2, help="units per call (8 query frames x 8 keys each)")
    p.add_argument("--limit_groups", type=int, default=None, help="smoke test: only the first n groups of each split")
    p.add_argument("--out_dir", default=f"{NE}/outputs/loss")
    p.add_argument("--save_minutes", type=float, default=10.0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", stream=sys.stdout, force=True)
    r = RUNS[args.run]
    assert os.environ.get("NE_CODE") == r.code, (os.environ.get("NE_CODE"), r.code)
    qs = Q.load()
    lm = LossModel(r.config, r.kind, qs)
    instr_settings = (True, False) if r.family == "V" else (True,)
    qids = {s: np.array([q["qid"] for q in qs["queries"] if q["split"] == s]) for s in ("train", "held")}
    row = {s: {int(q): i for i, q in enumerate(v)} for s, v in qids.items()}
    tau = {s: taus(lm.keys[v]) for s, v in qids.items()}
    groups = qs["groups"]
    keep = set()
    if args.limit_groups:
        for s in ("train", "held"):
            keep |= set([g["gid"] for g in groups if g["split"] == s][: args.limit_groups])
    units = [u for u in lm.units(instr_settings=instr_settings) if not args.limit_groups or u.gid in keep]
    log.info(f"{args.run}: {len(units)} units ({len(units) * 64} query-key rows) per checkpoint, instr {instr_settings}")
    steps = [int(s) for s in args.steps.split(",")] if args.steps else list(r.steps)
    for step in steps:
        out_path = pathlib.Path(args.out_dir, f"{r.key}_{step}.npz")
        partial = out_path.with_suffix(".partial.npz")
        if out_path.exists():
            log.info(f"{out_path} exists, skipping")
            continue
        t_start = time.time()
        lm.load(f"{r.ckpt_dir}/{step}")
        # start-of-job checks
        first_train = next(g["gid"] for g in groups if g["split"] == "train")
        first_held = next(g["gid"] for g in groups if g["split"] == "held")
        checks = {"repeat": check_repeat(lm, units[: args.batch], args.batch),
                  "mask_train": check_mask_invariance(lm, first_train, args.batch),
                  "mask_held": check_mask_invariance(lm, first_held, args.batch)}
        log.info(f"checks: {json.dumps(checks)}")
        ok = checks["repeat"]["bitwise_equal"] and all(checks[k].get("bitwise_equal", True) for k in ("mask_train", "mask_held"))
        if not ok:
            log.error("start-of-job check failed; stopping (GOAL.md section 7)")
            sys.exit(2)
        # results, possibly resumed
        conds = {"train": [c for c in Q.TRAIN_CONDS], "held": [c for c in Q.HELD_CONDS]} if r.kind else \
            {"train": ["model"], "held": ["model"]}
        res = {key_of(s, c, i): np.full((len(qids[s]), Q.NUM_NOISE), np.nan, np.float32)
               for s in conds for c in conds[s] for i in instr_settings}
        done = set()
        if partial.exists():
            z = np.load(partial)
            for k in res:
                res[k] = z[k]
            done = {Unit(int(a), str(b), bool(c)) for a, b, c in json.loads(str(z["done"]))}
            log.info(f"resumed {len(done)} units from {partial}")
        todo = [u for u in units if u not in done]
        t_last = time.time()
        for i in range(0, len(todo), args.batch * 50):
            chunk = todo[i: i + args.batch * 50]
            out = lm.compute(chunk, args.batch)
            for u, v in out.items():
                g = groups[u.gid]
                k = key_of(g["split"], u.cond, u.instr)
                for j, q in enumerate(g["qids"]):
                    res[k][row[g["split"]][q]] = v[j]
                done.add(u)
            log.info(f"{len(done)}/{len(units)} units done")
            if time.time() - t_last > args.save_minutes * 60 and len(done) < len(units):
                np.savez(partial, **res, done=json.dumps(sorted([u.gid, u.cond, u.instr] for u in done)))
                t_last = time.time()
        assert len(done) == len(units)
        meta = {"run": r.key, "paper": r.paper, "config": r.config, "seed": r.seed, "step": step,
                "checkpoint": f"{r.ckpt_dir}/{step}", "kind": r.kind, "code": r.code, "code_tag": r.tag,
                "code_commit": git(r.code, "rev-parse", "HEAD"), "necessity_commit": git(NE, "rev-parse", "HEAD"),
                "necessity_dirty": bool(git(NE, "status", "--porcelain", "lib", "scripts")),
                "host": socket.gethostname(), "device": str(jax.devices()[0]),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "time_utc": time.strftime("%F %T", time.gmtime()), "seconds": round(time.time() - t_start, 1),
                "units": len(units), "batch": args.batch, "limit_groups": args.limit_groups,
                "instr_settings": ["instr" if i else "noinstr" for i in instr_settings], "checks": checks,
                "queries_json": Q.QUERIES_JSON, "queries_created_utc": qs["created_utc"],
                "loss": "compute_loss(key, obs[None], actions[None], train=False).mean() over the 50 action steps"}
        np.savez(out_path, **res, qid_train=qids["train"], qid_held=qids["held"], tau_train=tau["train"],
                 tau_held=tau["held"], meta=json.dumps(meta))
        if partial.exists():
            partial.unlink()
        log.info(f"wrote {out_path} in {meta['seconds'] / 60:.1f} min; " +
                 ", ".join(f"{k} {np.nanmean(v):.4f}" for k, v in res.items()))


if __name__ == "__main__":
    main()
