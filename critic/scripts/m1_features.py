"""M1: SigLIP feature cache for every frame of the three sources (both cameras), in the unified image format.

One npz per episode: outputs/features/<source>/<suite>/<task>/<episode>.npz with
  agent, wrist   fp16 [N, 1152]  pooled SigLIP features (crit.siglip) of the unified frames (crit.translate)
  act            fp32 [N, 7]     the action executed right after frame n (see crit.data for the per-source alignment)
  act_valid      bool [N]        False where that action is unknown (last frame)
  state          fp32 [N, 8]     ee pos (3) + axis-angle (3) + gripper qpos (2); only hdf5 and gxllll (has_state)
  success        int             1 for hdf5 demos, 0 for gxllll, success_any for minhao continuations
  split          str             train / test_seen / test_unseen (crit.data.split_of)
  hdf5: sub_end int [M], sub_names str [M], T          (subtask end frames from embodied_icl's labels)
  gxllll: episode_index, rank
  minhao continuation (demo_<k>_b<t>_<rung>): frame 0 is the branch-point observation (history_<t>[t-1]), frames
    1..L the continuation; success_final, rung, branch_index, demo
  minhao history (demo_<k>_h<t>): the t prefix frames; act[j] = hdf5 demo action j + 1

Usage: python scripts/m1_features.py --worker I --num_workers N   (one GPU per worker)
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback

import numpy as np

from crit import data as D


def jobs() -> list[tuple]:
    """(source, suite, task, cost) units of work: hdf5 per task, gxllll per task, minhao per (task, demo)."""
    out = []
    for suite, task in D.hdf5_tasks():
        out.append(("hdf5", suite, task, None, 7800))
    for suite in D.GX_SUITES:
        eps = D.gx_episodes(suite)
        for task in D.task_map()[suite]:
            n = sum(e["length"] for e in eps if e["task"] == task)
            if n:
                out.append(("gxllll", suite, task, None, n))
    for task in D.mh_tasks():
        for k in range(D.N_DEMOS):
            out.append(("minhao", "libero_spatial", task, k, 1150))
    return out


def assign(all_jobs, worker, num_workers):
    """Greedy longest-first assignment so that workers get similar numbers of frames."""
    loads = [0] * num_workers
    mine = []
    for j in sorted(all_jobs, key=lambda j: -j[-1]):
        w = int(np.argmin(loads))
        loads[w] += j[-1]
        if w == worker:
            mine.append(j)
    return mine


def save(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


class Extractor:
    def __init__(self):
        from crit.siglip import SiglipEncoder
        from crit.translate import Unifier

        self.enc = SiglipEncoder(batch=256)
        self.uni = Unifier()

    def feats(self, frames: dict, source: str) -> dict:
        out = {}
        for cam in ("agent", "wrist"):
            u = self.uni(frames[cam], source, cam)
            out[cam] = self.enc(u)[0]
        return out

    def feats_many(self, items: list[dict], source: str) -> list[dict]:
        """Encode the frames of several episodes in shared batches (short episodes would otherwise mostly be padding)."""
        if not items:
            return []
        lens = [len(x["agent"]) for x in items]
        cat = {cam: np.concatenate([x[cam] for x in items]) for cam in ("agent", "wrist")}
        f = self.feats(cat, source)
        out, pos = [], 0
        for n in lens:
            out.append({cam: f[cam][pos:pos + n] for cam in ("agent", "wrist")})
            pos += n
        return out

    def hdf5(self, suite, task):
        todo = [k for k in range(D.N_DEMOS) if not os.path.exists(D.feat_path("hdf5", suite, task, f"demo_{k}"))]
        for c in range(0, len(todo), 10):
            ks = todo[c:c + 10]
            demos = [D.read_hdf5_demo(suite, task, k) for k in ks]
            feats = self.feats_many(demos, "hdf5")
            for k, d, f in zip(ks, demos, feats):
                T = len(d["actions"])
                act = np.concatenate([d["actions"][1:], d["actions"][-1:]])  # obs[t] is after action t
                valid = np.ones(T, bool)
                valid[-1] = False
                ends, names, T_lab = D.subtask_bounds(suite, task, k)
                if T_lab != T:
                    raise ValueError(f"label T {T_lab} != {T} for {suite}/{task}/demo_{k}")
                save(D.feat_path("hdf5", suite, task, f"demo_{k}"), agent=f["agent"], wrist=f["wrist"], act=act,
                     act_valid=valid, state=d["state"], has_state=True, success=1,
                     split=D.split_of("hdf5", suite, task, f"demo_{k}"),
                     sub_end=np.asarray(ends, np.int32), sub_names=np.asarray(names), T=T)

    def gxllll(self, suite, task):
        todo = [e for e in D.gx_episodes(suite) if e["task"] == task
                and not os.path.exists(D.feat_path("gxllll", suite, task, f"ep{e['episode_index']:06d}"))]
        for c in range(0, len(todo), 4):
            es = todo[c:c + 4]
            data = [D.read_gx_episode(suite, e["episode_index"]) for e in es]
            feats = self.feats_many(data, "gxllll")
            for e, d, f in zip(es, data, feats):
                ep = f"ep{e['episode_index']:06d}"
                T = len(d["actions"])
                save(D.feat_path("gxllll", suite, task, ep), agent=f["agent"], wrist=f["wrist"], act=d["actions"],
                     act_valid=np.ones(T, bool), state=d["state"], has_state=True, success=0,
                     split=D.split_of("gxllll", suite, task, ep, gx_rank=e["rank"]),
                     episode_index=e["episode_index"], rank=e["rank"], T=T)

    def minhao(self, task, k):
        res = D.mh_result(task, k)
        split = D.split_of("minhao", "libero_spatial", task, f"demo_{k}")
        jobs, items = [], []
        for t_str, rungs in res["branches"].items():
            t = int(t_str)
            hpath = D.feat_path("minhao", "libero_spatial", task, f"demo_{k}_h{t}")
            todo = [r for r in D.MH_RUNGS
                    if not os.path.exists(D.feat_path("minhao", "libero_spatial", task, f"demo_{k}_b{t}_{r}"))]
            if os.path.exists(hpath) and not todo:
                continue
            hist = D.read_mh_history(task, k, t)
            if len(hist["agent"]) != t:
                raise ValueError(f"history_{t} has {len(hist['agent'])} frames")
            jobs.append(("h", t, None, None))
            items.append(hist)
            for rung in todo:
                b = D.read_mh_branch(task, k, t, rung)
                jobs.append(("b", t, rung, (b["actions"], rungs[rung])))
                items.append({"agent": b["agent"], "wrist": b["wrist"]})
        if not jobs:
            return
        feats = self.feats_many(items, "minhao")
        demo_actions = None
        hist_feat = {}
        for (kind, t, rung, extra), f in zip(jobs, feats):
            if kind == "h":
                hist_feat[t] = f
                hpath = D.feat_path("minhao", "libero_spatial", task, f"demo_{k}_h{t}")
                if not os.path.exists(hpath):
                    if demo_actions is None:
                        demo_actions = D.read_hdf5_demo("libero_spatial", task, k)["actions"]
                    save(hpath, agent=f["agent"], wrist=f["wrist"], act=demo_actions[1:t + 1].astype(np.float32),
                         act_valid=np.ones(t, bool), has_state=False, success=-1, split=split, demo=k,
                         branch_index=t, T=t)
                continue
            actions, rec = extra
            L = len(actions)
            fh = hist_feat[t]
            act = np.concatenate([actions, actions[-1:]])
            valid = np.ones(L + 1, bool)
            valid[-1] = False
            save(D.feat_path("minhao", "libero_spatial", task, f"demo_{k}_b{t}_{rung}"),
                 agent=np.concatenate([fh["agent"][-1:], f["agent"]]),
                 wrist=np.concatenate([fh["wrist"][-1:], f["wrist"]]), act=act, act_valid=valid,
                 has_state=False, success=int(rec["success_any"]), success_final=int(rec["success_final"]),
                 split=split, rung=rung, branch_index=t, demo=k, T=L + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, required=True)
    ap.add_argument("--num_workers", type=int, required=True)
    ap.add_argument("--minhao_reverse", action="store_true",
                    help="extra helper: all minhao jobs in reverse order (existing files are skipped)")
    args = ap.parse_args()
    if args.minhao_reverse:
        mine = [j for j in jobs() if j[0] == "minhao"][::-1]
    else:
        mine = assign(jobs(), args.worker, args.num_workers)
    print(f"worker {args.worker}: {len(mine)} jobs, {sum(j[-1] for j in mine)} frames (est.)", flush=True)
    ex = Extractor()
    for src, suite, task, k, _ in mine:
        t0 = time.time()
        try:
            if src == "hdf5":
                ex.hdf5(suite, task)
            elif src == "gxllll":
                ex.gxllll(suite, task)
            else:
                ex.minhao(task, k)
            print(f"done {src} {suite} {task} {'' if k is None else k} {time.time() - t0:.0f}s", flush=True)
        except Exception:
            print(f"FAIL {src} {suite} {task} {k}\n{traceback.format_exc()}", flush=True)
    print("WORKER_DONE", flush=True)


if __name__ == "__main__":
    main()
