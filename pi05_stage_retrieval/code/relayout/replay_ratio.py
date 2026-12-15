"""Replayability of the training pairs of other robot datasets (paper Sec. 3, 'How large is N_L in practice?').

For each task of a dataset: draw target frames (episode e, step s) uniformly; pair each with a random other episode c of
the same task (the pairing of ContextFlow-style training); the observation-blind replay predictor finds the step j* of c
whose standardised proprioceptive state is nearest the target's and predicts c's next K actions; the context-free
predictor is the task's mean chunk. Chunks are compared in per-dimension standardised units; absolute joint targets are
taken as offsets from the current state (a[t+i] - state[t]), delta actions (LIBERO) as they are. K covers 0.5 s.
Reported per dataset: ratio = replay MSE / mean-chunk MSE over the sampled frames (0: replay is exact; 1: replay predicts
no better than ignoring the demonstration), with a bootstrap 95% interval over tasks, and the median nearest-state
distance in standardised units.

  python -m relayout.replay_ratio --out $RL/outputs/report/replay_ratio.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

DS = pathlib.Path("/high_perf_store3/users/fuhu/shared/datasets")
LIBERO4 = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/data/libero4")
ROBOTWIN_TASKS = ["dump_bin_bigbin", "move_can_pot", "place_bread_basket", "place_container_plate", "press_stapler",
                  "rotate_qrcode"]


def libero_native(lo: int, hi: int, max_eps: int):
    """{task: [(state [T, 8], actions [T, 7])]} from contextflow_pi05's libero4 (LIBERO's LeRobot data, 50 episodes)."""
    out = {}
    for t in range(lo, hi + 1):
        eps = sorted((LIBERO4 / f"task_{t}").glob("ep_*"))[:max_eps]
        out[t] = [(np.load(e / "state.npy").astype(np.float64), np.load(e / "actions.npy").astype(np.float64)) for e in eps]
    return out


def lerobot_v21(root: pathlib.Path, max_eps: int, rng):
    """LeRobot v2.1 (one parquet per episode, meta/episodes.jsonl): {task string: [(state, action)]}."""
    import pyarrow.parquet as pq

    info = json.loads((root / "meta" / "info.json").read_text())
    by_task: dict[str, list[int]] = {}
    for line in (root / "meta" / "episodes.jsonl").read_text().splitlines():
        r = json.loads(line)
        by_task.setdefault(r["tasks"][0], []).append(int(r["episode_index"]))
    out = {}
    for task, idx in by_task.items():
        if len(idx) < 2:
            continue
        pick = sorted(rng.choice(idx, size=min(max_eps, len(idx)), replace=False).tolist())
        eps = []
        for i in pick:
            f = root / info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i)
            tab = pq.read_table(f, columns=["observation.state", "action"]).to_pydict()
            eps.append((np.asarray(tab["observation.state"], np.float64), np.asarray(tab["action"], np.float64)))
        out[task] = eps
    return out


def lerobot_v30_dir(root: pathlib.Path, max_eps: int, rng):
    """LeRobot v3.0 (episodes concatenated in data/chunk-*/file-*.parquet with an episode_index column): the episodes of
    one task directory -> list of (state, action)."""
    import pyarrow.parquet as pq

    st, ac, ei = [], [], []
    for f in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        tab = pq.read_table(f, columns=["observation.state", "action", "episode_index"]).to_pydict()
        st += tab["observation.state"]
        ac += tab["action"]
        ei += tab["episode_index"]
    st, ac, ei = np.asarray(st, np.float64), np.asarray(ac, np.float64), np.asarray(ei)
    ids = np.unique(ei)
    pick = np.sort(rng.choice(ids, size=min(max_eps, len(ids)), replace=False))
    return [(st[ei == i], ac[ei == i]) for i in pick]


def random_pairs(tasks: dict, n_per_task: int, rng):
    """ContextFlow-style pairs: a uniform target frame and another episode of the same task as context.
    -> {task: [(target state, target actions, step, context state, context actions)]}"""
    out = {}
    for t, eps in tasks.items():
        if len(eps) < 2:
            continue
        lens = np.array([len(a) for _, a in eps])
        rows = []
        for _ in range(n_per_task):
            e = int(rng.integers(len(eps)))
            s = int(rng.integers(lens[e]))
            c = int(rng.integers(len(eps) - 1))
            c += c >= e
            rows.append((*eps[e], s, *eps[c]))
        out[t] = rows
    return out


def relayout_pairs(pairing: str, n_per_task: int, rng):
    """Pairs of relayout.data.LayoutPairDataset (the CF* recipe's targets on the 16 Spatial / Object tasks with
    re-arranged demonstrations; pairing native = CF*'s, coupled or decoupled)."""
    from contextflow import config as _config
    from contextflow import data as _cfdata
    from relayout.data import LayoutPairDataset

    cfg = _config.get_config("rl_dec")
    tr = _cfdata.CFTransform(_cfdata.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json"), cfg.model.max_token_len,
                             cfg.model.action_dim, cfg.model.continuous_state)
    ds = LayoutPairDataset(cfg.data_dir, cfg.relayout_dir, cfg.train_task_ids(), cfg.model.action_horizon, tr,
                           pairing="coupled" if pairing == "native" else pairing, relayout_share=cfg.relayout_share,
                           native_context=cfg.native_context)
    tasks = sorted(ds.relayout)
    out = {t: [] for t in tasks}
    while min(len(v) for v in out.values()) < n_per_task:
        i = int(rng.integers(len(ds)))
        t = int(ds.index[i, 0])
        if t not in out or len(out[t]) >= n_per_task:
            continue
        if pairing == "native":  # CF*'s pairs: native target, another native episode of the task
            _, ei, s = (int(x) for x in ds.index[i])
            ep = ds.native[t][ei]
            others = [e for e in ds.native[t] if e.path != ep.path]
            c_ep = others[int(rng.integers(len(others)))]
        else:
            t, layout, ep, s, c_layout, c_ep = ds.draw(i, rng)
        out[t].append((ds.state[ep.path].astype(np.float64), ds.actions[ep.path][:, :7].astype(np.float64), s,
                       ds.state[c_ep.path].astype(np.float64), ds.actions[c_ep.path][:, :7].astype(np.float64)))
    return out


def ratio(pairs: dict, kind: str, k: int, rng, search_dims=None):
    """Replay / mean-chunk MSE for one dataset's pairs ({task: [(se, ae, s, sc, ac)]}). kind 'delta' (actions used as
    they are) or 'absolute' (offsets from the current state). search_dims: state dims for the nearest-state search."""

    def chunk(state, act, s):
        idx = np.minimum(np.arange(s, s + k), len(act) - 1)  # pad with the last action, as action_chunk does
        a = act[idx]
        return a - state[s][: a.shape[1]] if kind == "absolute" else a

    allst = np.concatenate([r[0][r[2]][None] for rows in pairs.values() for r in rows])
    dims = list(range(allst.shape[1])) if search_dims is None else search_dims
    sstd = allst[:, dims].std(0) + 1e-6
    rows = {}
    for t, prs in pairs.items():
        tgt, rep, dist = [], [], []
        for se, ae, s, sc, acn in prs:
            d = np.linalg.norm((sc[:, dims] - se[s, dims]) / sstd, axis=1)
            j = int(np.argmin(d))
            tgt.append(chunk(se, ae, s))
            rep.append(chunk(sc, acn, j))
            dist.append(float(d[j]))
        rows[t] = (np.stack(tgt), np.stack(rep), np.array(dist))
    n_per_task = min(len(v) for v in pairs.values())
    all_t = np.concatenate([r[0] for r in rows.values()])
    astd = all_t.reshape(-1, all_t.shape[-1]).std(0) + 1e-6
    per_task = {}
    for t, (tg, rp, dist) in rows.items():
        tg, rp = tg / astd, rp / astd
        per_task[t] = {"replay": float(((tg - rp) ** 2).mean()), "mean": float(((tg - tg.mean(0)) ** 2).mean()),
                       "dist_median": float(np.median(dist))}
    rep = np.array([v["replay"] for v in per_task.values()])
    mean = np.array([v["mean"] for v in per_task.values()])
    boot = []
    for _ in range(2000):
        i = rng.integers(len(rep), size=len(rep))
        boot.append(rep[i].sum() / mean[i].sum())
    return {"ratio": float(rep.sum() / mean.sum()), "ratio_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "n_tasks": len(per_task), "n_frames_per_task": n_per_task, "k": k, "kind": kind,
            "median_state_dist": float(np.median([v["dist_median"] for v in per_task.values()])),
            "per_task": {str(t): v for t, v in per_task.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000, help="target frames per task")
    p.add_argument("--max_eps", type=int, default=100, help="episodes read per task")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only", default=None, help="comma-separated dataset names")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    ee = [0, 1, 2, 6, 7]  # LIBERO state: EE position and the two finger joints (as in relayout.replayability)
    rp = lambda tasks: random_pairs(tasks, a.n, rng)  # noqa: E731
    specs = {
        "libero_all_native": lambda: (rp(libero_native(100, 139, a.max_eps)), "delta", 10, ee),
        "libero16_native": lambda: (relayout_pairs("native", a.n, rng), "delta", 10, ee),
        "libero16_coupled": lambda: (relayout_pairs("coupled", a.n, rng), "delta", 10, ee),
        "libero16_decoupled": lambda: (relayout_pairs("decoupled", a.n, rng), "delta", 10, ee),
        "libero10_native": lambda: (rp(libero_native(100, 109, a.max_eps)), "delta", 10, ee),
        "libero_goal_native": lambda: (rp(libero_native(110, 119, a.max_eps)), "delta", 10, ee),
        "libero_object_native": lambda: (rp(libero_native(120, 129, a.max_eps)), "delta", 10, ee),
        "libero_spatial_native": lambda: (rp(libero_native(130, 139, a.max_eps)), "delta", 10, ee),
        "libero_plus": lambda: (rp(lerobot_v21(DS / "libero_plus_lerobot", a.max_eps, rng)), "delta", 10, ee),
        "robotwin2_clean": lambda: (rp({t: lerobot_v30_dir(DS / "robotwin2_lerobot" / t / "aloha-agilex_clean_50",
                                                           a.max_eps, rng) for t in ROBOTWIN_TASKS}), "absolute", 15, None),
        "robotwin2_randomized": lambda: (rp({t: lerobot_v30_dir(DS / "robotwin2_lerobot" / t / "aloha-agilex_randomized_500",
                                                                a.max_eps, rng) for t in ROBOTWIN_TASKS}), "absolute", 15, None),
        "piper_real": lambda: (rp(lerobot_v21(DS / "piper_data" / "axiboai" / "piper_stacking_v3", a.max_eps, rng)),
                               "absolute", 15, None),
    }
    names = list(specs) if a.only is None else a.only.split(",")
    out_p = pathlib.Path(a.out)
    res = json.loads(out_p.read_text())["results"] if out_p.exists() else {}
    for name in names:
        t0 = time.time()
        pairs, kind, k, dims = specs[name]()
        r = ratio(pairs, kind, k, rng, dims)
        r["seconds"] = round(time.time() - t0, 1)
        res[name] = r
        print(f"{name}: ratio {r['ratio']:.3f} [{r['ratio_ci95'][0]:.3f}, {r['ratio_ci95'][1]:.3f}], {r['n_tasks']} tasks, "
              f"median nearest-state distance {r['median_state_dist']:.2f} ({r['seconds']} s)", flush=True)
        out_p.write_text(json.dumps({"args": vars(a), "results": res}, indent=1))


if __name__ == "__main__":
    main()
