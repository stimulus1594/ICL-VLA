"""H3 in the two-dimensional model: does the replayability of the training pairs predict whether a policy follows the
object? (the toy counterpart of relayout.replayability, which estimates it on LIBERO)

For every training configuration of the sweeps (share of decoupled pairs p_dec, layout jitter sigma of the coupled
pairs), the observation-blind nearest-state replay predictor (toy_icl.ReplayModel: the action of the nearest
demonstration state with the same holding flag, moving toward the next demonstration state) is applied to fresh training
samples (toy_icl.make_batch, the training distribution itself), and its squared action error is compared with the
expert action, in the training loss's units (motion / V^2 + gripper). No model is trained here: this is a property of
the data. The behaviour of the trained policies comes from toy/runs/{sweep,tr,jit}_episodic_*.json (last evaluation,
mean over seeds): success after a shift and a swap, on training and unseen tasks, and the share of first closes nearer
the demonstrated place after a shift.

  python toy_replayability.py --out runs/replayability.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics

import numpy as np
import torch

import toy_icl as T


def replay_error(p_dec: float, sigma: float, n: int, seed: int) -> dict:
    rng = np.random.default_rng([777, seed])
    b = T.make_batch(rng, n, p_dec=p_dec, sigma=sigma, colors_pool=list(range(T.N_TRAIN)))
    bt = T.to_t(b, "cpu")
    with torch.no_grad():
        pred = T.ReplayModel()(bt)
    act = bt["act"]
    motion = ((pred[:, :2] - act[:, :2]) ** 2).sum(-1) / T.V ** 2
    grip = (pred[:, 2] - act[:, 2]) ** 2
    # reference: the error of predicting the mean training action (no demonstration, no scene)
    mean_err = (((act[:, :2] - act[:, :2].mean(0)) ** 2).sum(-1) / T.V ** 2 + (act[:, 2] - act[:, 2].mean()) ** 2).mean()
    return {"replay_loss": float((motion + grip).mean()), "replay_motion": float(motion.mean()),
            "replay_grip": float(grip.mean()), "mean_action_loss": float(mean_err)}


def behaviour(runs: pathlib.Path, pattern: str) -> dict | None:
    rows = []
    for f in sorted(runs.glob(pattern)):
        d = json.loads(f.read_text())
        if "evals" not in d or d["evals"][-1]["step"] != d["args"]["steps"]:
            continue
        rows.append(d["evals"][-1])
    if not rows:
        return None
    out = {"n_seeds": len(rows)}
    for split in ("train_tasks", "held_tasks"):
        for cond in ("none", "shift", "swap"):
            out[f"{split}/{cond}"] = statistics.mean(r[f"{split}/{cond}"]["success"] for r in rows)
        out[f"{split}/shift_nearer_old"] = statistics.mean(r[f"{split}/shift"]["nearer_old"] for r in rows)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    runs = pathlib.Path(__file__).resolve().parent / "runs"
    configs = [(pd, 0.02, f"sweep_episodic_p{pd}_s*.json" if pd in (0.0, 0.5, 1.0) else f"tr_episodic_p{pd}_s*.json")
               for pd in (0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)]
    configs += [(0.0, sg, f"jit_episodic_p0.0_sig{sg}_s*.json") for sg in (0.05, 0.1, 0.2)]
    res = []
    for pd, sg, pat in configs:
        errs = [replay_error(pd, sg, args.n, s) for s in range(args.seeds)]
        e = {k: statistics.mean(x[k] for x in errs) for k in errs[0]}
        e["replay_loss_sd"] = statistics.stdev(x["replay_loss"] for x in errs) if len(errs) > 1 else 0.0
        res.append({"p_dec": pd, "sigma": sg, **e, "behaviour": behaviour(runs, pat), "runs": pat})
        b = res[-1]["behaviour"]
        print(f"p_dec {pd:<5} sigma {sg:<5} replay loss {e['replay_loss']:.4f} (mean-action {e['mean_action_loss']:.3f})  "
              + ("" if b is None else f"unseen shift {100 * b['held_tasks/shift']:.0f}% swap {100 * b['held_tasks/swap']:.0f}% "
                 f"train shift {100 * b['train_tasks/shift']:.0f}% ({b['n_seeds']} seeds)"), flush=True)
    pathlib.Path(args.out).write_text(json.dumps({"args": vars(args), "results": res}, indent=1))


if __name__ == "__main__":
    main()
