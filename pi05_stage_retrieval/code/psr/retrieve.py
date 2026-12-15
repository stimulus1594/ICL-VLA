"""Precomputed contexts of the policy training queries (GOAL.md 5.4) and the offline probe retrievals (M2).

  python -m psr.retrieve policy     # data/retrieval/policy_{K,K_sims,R,G,ncand}.npy + policy_retrieval.json
  python -m psr.retrieve probe      # data/retrieval/probe_*.npy + probe_retrieval.json (diagnostics)

Training library = the 36 training tasks' library entries (positions 0-9); the hard filter is the query's stage_type
(never task_id). K: top-3 cosine (psr.rank.top_k); R: 3 draws from the same candidate set (psr.rank.random_k,
default_rng([R_SEED, query_index])); G: one library episode of the query's task (default_rng([G_SEED, query_index])).
Probe queries (retrieval_probe + val frames) additionally get the K ranking without the stage filter and the K ranking
restricted to the query's own task (diagnostics only, never used for training).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time

import numpy as np

from psr import consts as C
from psr import rank

RET_DIR = C.PSR_DATA / "retrieval"


def sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_library():
    ent = dict(np.load(C.PSR_DATA / "library" / "entries.npz"))
    vecs = np.load(C.PSR_DATA / "rd" / "library_vecs.npy")
    assert len(vecs) == len(ent["segment_id"]) and np.array_equal(ent["segment_id"], np.arange(len(vecs)))
    return ent, vecs


def run(name: str, chunk: int = 4096) -> None:
    from psr import episodes as E

    ent, lib = load_library()
    q = np.load(C.PSR_DATA / "queries" / f"{name}_queries.npy")
    qst = np.load(C.PSR_DATA / "queries" / f"{name}_stage_type.npy")
    qmeta = json.load(open(C.PSR_DATA / "queries" / f"{name}_queries.json"))
    qv = np.load(C.PSR_DATA / "rd" / f"{name}_vecs.npy")
    assert len(qv) == len(q)
    allowed = ~ent["is_support"]  # training library only
    N = len(q)
    K = np.full((N, 3), -1, np.int32)
    Ks = np.full((N, 3), np.nan, np.float32)
    R = np.full((N, 3), -1, np.int32)
    ncand = np.zeros(N, np.int32)
    extra = name == "probe"
    if extra:
        Knf = np.full((N, 3), -1, np.int32)
        Knfs = np.full((N, 3), np.nan, np.float32)
        Kt = np.full((N, 3), -1, np.int32)
        Kts = np.full((N, 3), np.nan, np.float32)
        Rnf = np.full((N, 3), -1, np.int32)
    cands = {s: rank.candidates(ent["stage_type"], allowed, s) for s in range(len(C.STAGE_TYPES))}
    all_c = rank.candidates(ent["stage_type"], allowed, 0, stage_filter=False)
    t0 = time.time()
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        S = qv[a:b] @ lib.T  # [n, M] cosine (unit vectors)
        for r in range(a, b):
            c = cands[int(qst[r])]
            ncand[r] = len(c)
            K[r], Ks[r] = rank.top_k(S[r - a, c], c)
            R[r] = rank.random_k(c, np.random.default_rng([rank.R_SEED, r]))
            if extra:
                Knf[r], Knfs[r] = rank.top_k(S[r - a, all_c], all_c)
                ct = c[ent["task_index"][c] == q[r, 1]]
                Kt[r], Kts[r] = rank.top_k(S[r - a, ct], ct)
                Rnf[r] = rank.random_k(all_c, np.random.default_rng([rank.R_SEED, r]))
        print(f"{name}: {b}/{N} ({time.time() - t0:.0f}s)", flush=True)
    RET_DIR.mkdir(parents=True, exist_ok=True)
    out = {"K": K, "K_sims": Ks, "R": R, "ncand": ncand}
    if name == "policy":
        lib_eps = {}
        for r in E.load():
            if r["split"] == "library":
                lib_eps.setdefault(r["task_index"], []).append((r["position"], r["lerobot_episode"]))
        lib_eps = {t: [le for _, le in sorted(v)] for t, v in lib_eps.items()}
        G = np.asarray([lib_eps[int(q[r, 1])][int(np.random.default_rng([rank.G_SEED, r]).integers(len(lib_eps[int(q[r, 1])])))]
                        for r in range(N)], np.int32)
        out["G"] = G
    if extra:
        out.update(K_nofilter=Knf, K_nofilter_sims=Knfs, K_task=Kt, K_task_sims=Kts, R_nofilter=Rnf)
    for k, v in out.items():
        np.save(RET_DIR / f"{name}_{k}.npy", v)
    rdmeta = json.load(open(C.PSR_DATA / "rd" / f"{name}_vecs.json"))
    lmeta = json.load(open(C.PSR_DATA / "rd" / "library_vecs.json"))
    same_task = ent["task_index"][K[:, 0]] == q[:, 1] if (K[:, 0] >= 0).all() else None
    meta = {"name": name, "num_queries": int(N), "queries_sha256": qmeta["queries_sha256"],
            "query_array_sha256_check": sha(q), "stage_type_sha256": sha(qst),
            "library": "training library (is_support False)", "num_library": int(allowed.sum()),
            "library_ids_sha256": sha(np.flatnonzero(allowed)), "stage_filter": "stage_type (hard)",
            "encoder": rdmeta["encoder"], "query_vecs_sha256": rdmeta["vecs_sha256"],
            "library_vecs_sha256": lmeta["vecs_sha256"], "enc_stats_sha256": rdmeta["enc_stats_sha256"],
            "seeds": {"R": rank.R_SEED, "G": rank.G_SEED},
            "files_sha256": {k: sha(v) for k, v in out.items()},
            "ncand_min": int(ncand.min()), "queries_with_lt3_candidates": int((ncand < 3).sum()),
            "queries_with_0_candidates": int((ncand == 0).sum()),
            "K_top1_same_task": None if same_task is None else float(same_task.mean()),
            "K_top1_sim_mean": float(np.nanmean(Ks[:, 0])),
            "K_stage_match": float(np.mean(ent["stage_type"][K[K >= 0]] == np.repeat(qst, 3)[K.reshape(-1) >= 0])),
            "R_stage_match": float(np.mean(ent["stage_type"][R[R >= 0]] == np.repeat(qst, 3)[R.reshape(-1) >= 0])),
            "seconds": round(time.time() - t0, 1), "time_utc": time.strftime("%F %T", time.gmtime())}
    json.dump(meta, open(RET_DIR / f"{name}_retrieval.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    run(sys.argv[1])
