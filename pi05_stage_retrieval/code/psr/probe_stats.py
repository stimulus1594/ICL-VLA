"""M2 offline retrieval diagnostics (GOAL.md M2, 5.3): retrieval_probe + val frames as queries against the training
library with the frozen RD-Encoder. Nothing here changes the encoder, the filter or any training input.

  python -m psr.probe_stats      # outputs/m2/probe_stats.json

Per retrieval rule (K = top-3 cosine after the stage_type filter; R = 3 random of the same candidates; K_nofilter /
R_nofilter = the same without the filter; K_task = K restricted to the query's own task):
  same_task (top-1 / any / mean over the 3), same_stage (a filter check for K / R), same task + slot,
  DTW reference: the query's next 25 EEF positions vs the entry's 25 (ENC_STATS-normalised, ici_vla's ee_traj rule),
  gripper agreement: whether the next 25 target actions and the entry's 25 actions both / neither close or open.
  An oracle DTW (best same-stage candidate of the own task) on a fixed subsample of 2,000 queries.
Same-stage hits are 100% by construction for K / R (filter correctness, not encoder quality); K above R in
same-task hits means the encoder picks the task, not finer alignment inside the stage (GOAL.md 5.3).
"""

from __future__ import annotations

import json
import time

import numpy as np

from psr import consts as C
from psr import episodes as E

OUT = C.OUT / "m2"


def ee_norm(stats):
    lo = np.asarray(stats["state_min"][:3])
    hi = np.asarray(stats["state_max"][:3])
    return lambda x: (x - lo) / (hi - lo)


def traj(state: np.ndarray, f: int, n: int = 25) -> np.ndarray:
    idx = np.minimum(np.arange(f, f + n), len(state) - 1)
    return state[idx, :3]


def dtw_many(a: np.ndarray, bs: np.ndarray) -> np.ndarray:
    """a [n, 3], bs [M, n, 3] -> [M] DTW costs (ici_vla iv/text.dtw_many, copied)."""
    n = a.shape[0]
    M, m = bs.shape[0], bs.shape[1]
    c = np.linalg.norm(a[None, :, None, :] - bs[:, None, :, :], axis=-1)
    D = np.full((M, n + 1, m + 1), np.inf)
    D[:, 0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[:, i, j] = c[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
    return D[:, n, m]


def grip_events(a: np.ndarray) -> tuple[bool, bool]:
    s = a[:, -1] > 0
    return bool((~s[:-1] & s[1:]).any()), bool((s[:-1] & ~s[1:]).any())


def main() -> None:
    t0 = time.time()
    rows = E.by_lerobot()
    stats = json.load(open(C.ENC_STATS))
    nz = ee_norm(stats)
    ent = dict(np.load(C.PSR_DATA / "library" / "entries.npz"))
    q = np.load(C.PSR_DATA / "queries" / "probe_queries.npy")
    qst = np.load(C.PSR_DATA / "queries" / "probe_stage_type.npy")
    qsl = np.load(C.PSR_DATA / "queries" / "probe_slot.npy")
    rd = C.PSR_DATA / "retrieval"
    rules = {k: np.load(rd / f"probe_{k}.npy") for k in ("K", "R", "K_nofilter", "R_nofilter", "K_task")}
    sims = {k: np.load(rd / f"probe_{k}_sims.npy") for k in ("K", "K_nofilter", "K_task")}
    state = {le: np.load(f"{rows[le]['dir']}/state.npy").astype(np.float64) for le in np.unique(np.concatenate([q[:, 2], ent["lerobot_episode"]]))}
    act = {le: np.load(f"{rows[le]['dir']}/actions.npy") for le in state}
    ent_traj = np.stack([nz(traj(state[int(le)], int(s))) for le, s in zip(ent["lerobot_episode"], ent["start_frame"])])
    ent_grip = [grip_events(np.asarray(act[int(le)])[int(s):int(s) + 25]) if int(s) + 1 < len(act[int(le)]) else (False, False)
                for le, s in zip(ent["lerobot_episode"], ent["start_frame"])]
    q_traj = np.stack([nz(traj(state[int(le)], int(f))) for le, f in q[:, 2:]])
    q_grip = [grip_events(np.asarray(act[int(le)])[int(f):int(f) + 25]) for le, f in q[:, 2:]]
    res = {"num_queries": int(len(q)), "rules": {}}
    rng = np.random.default_rng(0)
    for name, ids in rules.items():
        ok = ids >= 0
        st_ = ent["task_index"][np.where(ok, ids, 0)] == q[:, 1:2]
        ss = ent["stage_type"][np.where(ok, ids, 0)] == qst[:, None]
        slot = st_ & (ent["subtask_slot"][np.where(ok, ids, 0)] == qsl[:, None])
        d = np.stack([dtw_many(q_traj[i], ent_traj[ids[i]]) for i in range(len(q))])
        ga = np.array([[ent_grip[int(j)] == q_grip[i] for j in ids[i]] for i in range(len(q))])
        r = {"same_task_top1": float(st_[:, 0].mean()), "same_task_any": float(st_.any(1).mean()),
             "same_task_mean": float(st_.mean()), "same_stage_mean": float(ss.mean()),
             "same_task_slot_top1": float(slot[:, 0].mean()), "dtw_top1_mean": float(d[:, 0].mean()),
             "dtw_top1_median": float(np.median(d[:, 0])), "dtw_mean3": float(d.mean()),
             "gripper_agree_top1": float(ga[:, 0].mean()), "gripper_agree_mean3": float(ga.mean()),
             "near_duplicate_pairs_same_episode": float(np.mean([len({int(ent["lerobot_episode"][j]) for j in x}) < 3 for x in ids]))}
        if name in sims:
            r["sim_top1_mean"] = float(np.nanmean(sims[name][:, 0]))
            r["sim_top3_mean"] = float(np.nanmean(sims[name][:, 2]))
        per = {}
        for s, si in C.STAGE_ID.items():
            m = qst == si
            if m.any():
                per[s] = {"n": int(m.sum()), "same_task_top1": float(st_[m, 0].mean()), "dtw_top1_mean": float(d[m, 0].mean())}
        r["per_stage_type"] = per
        suites = np.array([rows[int(le)]["suite"] for le in q[:, 2]])
        r["per_suite_same_task_top1"] = {s: float(st_[suites == s, 0].mean()) for s in C.SUITES}
        res["rules"][name] = r
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, dict)}, flush=True)
    # oracle DTW on a subsample: best own-task same-stage candidate
    sub = np.sort(rng.choice(len(q), 2000, replace=False))
    lib = ~ent["is_support"]
    best = []
    for i in sub:
        c = np.flatnonzero(lib & (ent["stage_type"] == qst[i]) & (ent["task_index"] == q[i, 1]))
        best.append(dtw_many(q_traj[i], ent_traj[c]).min())
    res["oracle_own_task_same_stage_dtw_subsample"] = {"n": 2000, "mean": float(np.mean(best)), "median": float(np.median(best))}
    for name in ("K", "R", "K_task"):
        d = np.array([dtw_many(q_traj[i], ent_traj[rules[name][i, :1]])[0] for i in sub])
        res["rules"][name]["dtw_top1_mean_subsample"] = float(d.mean())
    res["seconds"] = round(time.time() - t0, 1)
    res["time_utc"] = time.strftime("%F %T", time.gmtime())
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "probe_stats.json", "w"), indent=1)
    print(json.dumps(res["oracle_own_task_same_stage_dtw_subsample"]), res["seconds"])


if __name__ == "__main__":
    main()
