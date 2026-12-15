"""M3: evaluate every trained model and the training-free baselines; write outputs/eval/metrics.json.

  python scripts/m3_evaluate.py                       # all methods below
  python scripts/m3_evaluate.py --only critic time    # a subset (merged into an existing metrics.json)
Per-episode progress curves go to outputs/eval/curves/<method>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

from crit import data as D
from crit.bank import Bank
from crit.evaluate import Evaluator, Scorer, summarize
from crit.train import load_model

# method -> (scorer kind, model directory or None, read out with the action chunk)
METHODS = {
    "critic": ("critic", "critic", False),
    "critic@act": ("critic", "critic", True),
    "critic_no_act": ("critic", "critic_no_act", False),
    "critic_no_sub": ("critic", "critic_no_sub", False),
    "critic_no_val": ("critic", "critic_no_val", False),
    "value_dgac": ("value", "value_dgac", False),
    "progress_reg": ("progress", "progress_reg", False),
    "siglip_cos": ("cosine", None, False),
    "time": ("time", None, False),
    "critic_s2k": ("critic", "critic_s2k", False),
    "critic_thr": ("critic", "critic", False),  # run with --modes abs rel: the threshold readout of GOAL.md 4.2 as written
    "critic_reg": ("critic", "critic_reg", False),
}
OUT = f"{D.CR}/outputs/eval"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--extra", nargs="*", default=[], help="extra critic model dirs to evaluate (sweep variants)")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", default=f"{OUT}/metrics.json")
    ap.add_argument("--pu", action="store_true", help="pseudo-unseen selection run (bank roles with crit.data.PU_IDX)")
    ap.add_argument("--modes", nargs="*", default=["abs", "rel", "handover"])
    ap.add_argument("--gates", nargs="*", default=["none", "abs", "rel"])
    ap.add_argument("--merge", nargs="*", default=None, help="merge per-method metric files into --out and exit")
    args = ap.parse_args()
    methods = dict(METHODS)
    for name in args.extra:
        methods[name] = ("critic", name, False)
    if args.merge:
        merged = {}
        for p in args.merge:
            with open(p) as f:
                d = json.load(f)
            for k, v in d.items():
                if k == "methods":
                    for name, r in v.items():
                        r["code_version"] = d.get("code_version")  # version of the tree that evaluated this method
                    merged.setdefault("methods", {}).update(v)
                else:
                    merged[k] = v
        with open(args.out, "w") as f:
            json.dump(merged, f, indent=1)
        print(f"merged {len(merged['methods'])} methods into {args.out}")
        return
    names = args.only or list(methods)
    bank = Bank(pu=args.pu)
    ev = Evaluator(bank, gates=tuple(args.gates))
    metrics = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            metrics = json.load(f)
    metrics.setdefault("methods", {})
    S = ev.sets()
    metrics["test_sets"] = {k: len(v) for k, v in S.items() if isinstance(v, list)}
    metrics["protocol"] = {
        "goal_frames": "subtask end frames of the task's lowest-numbered other hdf5 demo (demo 0; demo 1 for demo 0)",
        "calibration": "thresholds chosen to maximise pooled boundary F1 (+-10 steps) on demos 40-44 of the training "
                       "tasks (role val), never on test data",
        "boundary_f1": "pooled over episodes, one-to-one greedy matching within +-10 / +-5 steps (20 Hz)",
        "auc": "seen: demos 45-49 vs held-out gxllll failures (rank % 5 == 0) of the 36 training tasks that have "
               "failures; unseen: all 50 demos vs all gxllll failures of S1, S2, O1, O2",
        "fork_rank": "fraction of (successful, failed) continuation pairs of one minhao branch point where the "
                     "successful one scores higher, ties 0.5; seen: demos 45-49 of the 8 training spatial tasks, "
                     "unseen: S1, S2",
        "progress_spearman": "per-episode Spearman of predicted and label progress (mean), and pooled over all frames",
        "ci95": "bootstrap over episodes (F1, Spearman), over successes and failures separately (AUC), over branch "
                "points (fork ranking), 1000 resamples",
        "action_readout": "progress, boundaries and AUC read the critic with the action input masked (the "
                          "'no action' flag it is trained with); critic@act reads it with the recorded action chunks. "
                          "Fork ranking always uses the action chunks.",
    }
    try:
        rev = subprocess.run(["git", "-C", D.CR, "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
    except Exception:
        rev = "unknown"
    metrics["code_version"] = rev
    os.makedirs(f"{OUT}/curves", exist_ok=True)
    for name in names:
        kind, model_dir, with_action = methods[name]
        t0 = time.time()
        model, cfg = (None, None)
        if model_dir is not None:
            if not os.path.exists(f"{D.CR}/outputs/models/{model_dir}/model.pt"):
                print(f"skip {name}: no model {model_dir}", flush=True)
                continue
            model, cfg = load_model(model_dir)
        sc = Scorer(kind, bank, model, cfg, with_action=with_action)
        res, curves = ev.evaluate_method(sc, n_boot=args.n_boot, modes=tuple(args.modes))
        res["model_dir"] = model_dir
        res["seconds"] = round(time.time() - t0, 1)
        metrics["methods"][name] = res
        with open(f"{OUT}/curves/{name}.json", "w") as f:
            json.dump(curves, f)
        with open(args.out, "w") as f:
            json.dump(metrics, f, indent=1)
        print(name, json.dumps(summarize(res)), flush=True)


if __name__ == "__main__":
    main()
