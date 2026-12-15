"""Freeze the plan (GOAL.md 8.2, M3) before any closed-loop val or final evaluation -> outputs/frozen_plan.json.

  python scripts/freeze_plan.py --eval_hours 6 --report_hours 4 --prep_hours 0.8

S rule (8.2): with the measured 200-step speeds, if all 8 trainings plus the estimated evaluation and report fit in
the 72 h budget counted from M0 (.stamps/m0_start) -> S = 20000, else 10000, else 5000 (and S must cover one pass of
the policy queries at batch 32, else the limit is reported). The same S, batch, GPUs and schedule for all 8 runs.
Records the code / data hashes every later stage is checked against (scripts/verify_frozen.py).
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys

PSR = "/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval"
sys.path.insert(0, f"{PSR}/scripts")
from step_time import parse, window  # noqa: E402

DATA_FILES = ["data/episodes.json", "data/counts.json", "data/framemap.npz", "data/plans.json", "data/stages.npz",
              "data/library/entries.npz", "data/library/entries.json", "data/norm/norm_stats.json",
              "data/queries/policy_queries.npy", "data/queries/policy_queries.json", "data/queries/policy_stage_type.npy",
              "data/rd/library_vecs.npy", "data/rd/policy_vecs.npy", "data/retrieval/policy_K.npy",
              "data/retrieval/policy_K_sims.npy", "data/retrieval/policy_R.npy", "data/retrieval/policy_G.npy",
              "data/retrieval/policy_ncand.npy", "data/retrieval/policy_retrieval.json", "data/signals/tasks.json"]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def git(repo, *a):
    return subprocess.run(["git", "-C", f"{PSR}/{repo}", *a], capture_output=True, text=True).stdout.strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_hours", type=float, required=True, help="estimated closed-loop val + M4 wall time")
    p.add_argument("--report_hours", type=float, default=4.0)
    p.add_argument("--prep_hours", type=float, default=0.5, help="time from now to the start of round 1")
    p.add_argument("--startup_hours", type=float, default=0.15, help="compile / load / checkpoints per run")
    a = p.parse_args()
    speed = {}
    for m in "bgrk":
        prog, steps = parse(f"{PSR}/logs/train/psr_{m}_speed200.log")
        w = window(prog, 50, 199)
        speed[m.upper()] = round(w[0], 3)
    m0 = dt.datetime.utcfromtimestamp(os.path.getmtime(f"{PSR}/.stamps/m0_start"))
    now = dt.datetime.utcnow()
    budget_end = m0 + dt.timedelta(hours=72)
    rounds = [("B", "G"), ("R", "K"), ("B", "G"), ("R", "K")]
    n_queries = json.load(open(f"{PSR}/data/queries/policy_queries.json"))["num"]
    choice = None
    est = {}
    for S in (20000, 10000, 5000):
        train_h = sum(max(speed[x], speed[y]) * S / 3600 + a.startup_hours for x, y in rounds)
        total_end = now + dt.timedelta(hours=a.prep_hours + train_h + a.eval_hours + a.report_hours)
        est[S] = {"train_hours": round(train_h, 2), "end_utc": total_end.strftime("%F %T"),
                  "fits": total_end <= budget_end, "passes_over_policy_queries": round(S * 32 / n_queries, 2)}
        if choice is None and est[S]["fits"]:
            choice = S
    if choice is None:
        raise SystemExit(f"even S=5000 does not fit: {est}")
    assert est[choice]["passes_over_policy_queries"] >= 1.0
    sys.path.insert(0, f"{PSR}/code")
    os.environ.setdefault("PSR_STEPS", str(choice))
    from contextflow import config as _config  # noqa: E402

    cfgs = {}
    for m in "bgrk":
        c = _config.get_config(f"psr_{m}")
        sched = _config.psr_schedule(choice)
        mc = c.model
        cfgs[m.upper()] = {"config": c.name, "demo_kind": mc.demo_kind, "demo_frames": mc.demo_frames, "demo_steps": mc.demo_steps,
                           "demo_slots": mc.demo_slots, "demo_seg_steps": mc.demo_seg_steps, "num_demo_tokens": mc.num_demo_tokens,
                           "max_token_len": mc.max_token_len, "action_horizon": mc.action_horizon,
                           "continuous_state": mc.continuous_state, "freeze_siglip": mc.freeze_siglip,
                           "paligemma_variant": mc.paligemma_variant, "action_expert_variant": mc.action_expert_variant,
                           "ctx_init": mc.ctx_init, "init_params": c.init_params, "batch_size": c.batch_size,
                           "optimizer": repr(c.optimizer), "schedule": repr(sched), "ema": c.ema_decay,
                           "norm_stats_dir": c.norm_stats_dir, "checkpoint_base_dir": c.checkpoint_base_dir}
    sys.path.insert(0, f"{PSR}/scripts")
    import cells as CL  # noqa: E402

    L = CL.lists()
    plan = {
        "frozen_utc": now.strftime("%F %T"), "host": os.uname().nodename, "m0_start_utc": m0.strftime("%F %T"),
        "budget_end_utc": budget_end.strftime("%F %T"),
        "rule": "GOAL.md 8.2: S=20000 if 8 trainings + estimated evaluation fit the 72 h budget, else 10000, else 5000",
        "measured_s_per_step_200": speed, "estimates": est, "eval_hours_estimate": a.eval_hours,
        "report_hours_estimate": a.report_hours,
        "train": {"steps": choice, "batch_size": 32, "fsdp_devices": 4, "gpus_per_run": 4, "seeds": [42, 43],
                  "exp_names": {"42": "run", "43": "s43"}, "rounds": ["B42/G42", "R42/K42", "B43/G43", "R43/K43"],
                  "gpus": {"first_of_pair": "0 1 2 3", "second_of_pair": "4 5 6 7"},
                  "schedule": {"warmup": min(1000, int(round(0.05 * choice))), "peak_lr": 2.5e-5, "end_lr": 2.5e-6,
                               "decay_steps": choice}, "save_interval": choice // 10, "keep_period": choice // 2,
                  "midpoint_step": choice // 2, "final_step": choice - 1, "evaluated_step": choice - 1,
                  "init": "pi05_base (merge_pretrained, random context expert)", "loss": "flow matching, first 7 dims"},
        "models": cfgs,
        "eval": {"protocol": "layout_eval layout_m1 (colour fix), seed 7, replan 5, 10 settle steps, init states 0-49 "
                             "(val 40-44), oracle_stage (psr.adapter), every query re-retrieves (R / K)",
                 "gpus": "0 1 2 3 4 5 7 (GPU 6 renders unstable frames, M0)", "processes_per_gpu": 3,
                 "order": ["val", "main", "train", "l0", "l10", "support", "nofilter", "nodemo"],
                 "cells": {k: len(v) for k, v in L.items() if k not in ("all", "smoke")},
                 "trials": {k: CL.trials(v) for k, v in L.items() if k not in ("all", "smoke")},
                 "final_trials_total": CL.trials(L["all"]), "cells_sha256": hashlib.sha256(" ".join(L["all"] + L["val"]).encode()).hexdigest()},
        "code": {"code": git("code", "rev-parse", "HEAD"), "code_describe": git("code", "describe", "--tags", "--always", "--dirty"),
                 "openpi": git("openpi", "rev-parse", "HEAD"), "layout_lib": git("layout_lib", "rev-parse", "HEAD")},
        "data_sha256": {f: sha_file(f"{PSR}/{f}") for f in DATA_FILES},
        "stage_definition": {"adapter_version": "psr_stage_v1", "confirm_steps": 3, "release_wait": 10,
                             "plans_sha256": json.load(open(f"{PSR}/data/plans.json"))["sha256"]},
        "library": {"entries_sha256": json.load(open(f"{PSR}/data/library/entries.json"))["meta"]["entries_sha256"],
                    "encoder": "ici_vla/outputs/retriever/round_1 (frozen)", "stage_filter": "stage_type"},
    }
    os.makedirs(f"{PSR}/outputs", exist_ok=True)
    out = f"{PSR}/outputs/frozen_plan.json"
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; the plan is frozen once")
    json.dump(plan, open(out, "w"), indent=1)
    print(json.dumps({k: plan[k] for k in ("measured_s_per_step_200", "estimates", "train")}, indent=1))


if __name__ == "__main__":
    main()
