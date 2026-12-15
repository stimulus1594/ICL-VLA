"""How well does pure replay of the context demonstration predict the target actions? (PLAN.md R5: an observation-blind
predictor, so its error bounds the layout necessity N_L from above for the given pairing.)

For a training sample (target frame s of episode e, its action chunk; context episode c), the replay predictor finds
the context step j* whose proprioceptive state is nearest to the target's (EE position, plus the finger opening) and
predicts the context's action chunk from j*. Reported: mean squared error of the first K steps of the chunk in the
models' normalised action space (quantile normalisation of contextflow, 7 dims), per pairing rule, on the 16 tasks that
have re-arranged demos; also the error of the context-free mean predictor (the per-task mean chunk) as a scale.

  python -m relayout.replayability --out $RL/outputs/report/replayability.json
"""

from __future__ import annotations

import argparse
import collections
import json

import numpy as np

from contextflow import config as _config
from contextflow import data as _cfdata
from libero_icl.episodes import action_chunk


def nearest_replay(state, c_state, c_actions, horizon):
    d = np.linalg.norm(c_state[:, :3] - state[:3], axis=1) + np.abs((c_state[:, 6] - c_state[:, 7]) - (state[6] - state[7]))
    j = int(np.argmin(d))
    return action_chunk(c_actions, j, horizon), float(d[j])


def main():
    from relayout.data import LayoutPairDataset

    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--k", type=int, default=10, help="chunk steps compared")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    cfg = _config.get_config("rl_dec")
    norm = _cfdata.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")["actions"]
    tr = _cfdata.CFTransform(_cfdata.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json"), cfg.model.max_token_len,
                             cfg.model.action_dim, cfg.model.continuous_state)
    res = {}
    for pairing in ("native", "coupled", "decoupled"):
        ds = LayoutPairDataset(cfg.data_dir, cfg.relayout_dir, cfg.train_task_ids(), cfg.model.action_horizon, tr,
                               pairing=pairing, relayout_share=cfg.relayout_share, native_context=cfg.native_context)
        if pairing == "native":  # native pairing on the same tasks (ds.relayout is empty for 'native')
            ds_tasks = LayoutPairDataset(cfg.data_dir, cfg.relayout_dir, cfg.train_task_ids(), cfg.model.action_horizon,
                                         tr, pairing="coupled").relayout.keys()
        else:
            ds_tasks = ds.relayout.keys()
        tasks = set(ds_tasks)
        rng = np.random.default_rng(args.seed)
        rows = collections.defaultdict(list)
        mean_chunk = {}
        n = 0
        while n < args.n:
            i = int(rng.integers(len(ds)))
            t = int(ds.index[i, 0])
            if t not in tasks:
                continue
            t, layout, ep, s, c_layout, c_ep = ds.draw(i, rng) if pairing != "native" else (*_native_draw(ds, i, rng),)
            tgt = action_chunk(ds.actions[ep.path], s, args.k)[:, :7]
            pred, dist = nearest_replay(ds.state[ep.path][s], ds.state[c_ep.path], ds.actions[c_ep.path], args.k)
            tn, pn = _cfdata.quantile_normalize(tgt, norm), _cfdata.quantile_normalize(pred[:, :7], norm)
            err = float(((tn - pn) ** 2).mean())
            kind = "target_native" if layout == 0 else "target_relayout"
            rows["all"].append(err)
            rows[kind].append(err)
            rows["state_dist_all"].append(dist)
            mean_chunk.setdefault(t, []).append(tn)
            n += 1
        # context-free scale: the per-task mean chunk
        mse_mean = float(np.mean([((np.stack(v) - np.stack(v).mean(0)) ** 2).mean() for v in mean_chunk.values()]))
        res[pairing] = {"n": n, "replay_mse": float(np.mean(rows["all"])),
                        "replay_mse_ci95": 1.96 * float(np.std(rows["all"]) / np.sqrt(len(rows["all"]))),
                        "replay_mse_target_native": float(np.mean(rows["target_native"])) if rows["target_native"] else None,
                        "replay_mse_target_relayout": float(np.mean(rows["target_relayout"])) if rows["target_relayout"] else None,
                        "median_state_dist_m": float(np.median(rows["state_dist_all"])),
                        "per_task_mean_chunk_mse": mse_mean}
        print(pairing, json.dumps(res[pairing]), flush=True)
    json.dump({"args": vars(args), "tasks": sorted(int(t) for t in tasks), "results": res}, open(args.out, "w"), indent=1)


def _native_draw(ds, i, rng):
    """CF*'s pairing on the native data: target frame i, another native episode of the same task as context."""
    t, ei, s = (int(x) for x in ds.index[int(i)])
    ep = ds.native[t][ei]
    others = [e for e in ds.native[t] if e.path != ep.path]
    return t, 0, ep, s, 0, others[int(rng.integers(len(others)))]


if __name__ == "__main__":
    main()
