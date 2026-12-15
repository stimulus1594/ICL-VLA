"""M3 check (GOAL.md 7): the closed-loop retriever service (psr.rd_server, one observation per request) returns, for
policy queries, the same vector and the same top-3 as the offline batch-1 encoding used for the training contexts.
Needs a running service on port 8100 (scripts/rd_servers.sh start 0). JAX env (client). -> outputs/m3/service_check.json"""
import json, os
import numpy as np
from psr.policy import RetrieverClient
from psr import consts as C, frames as F, encode as PE, rank
c = RetrieverClient(8100)
items = PE.items_of("policy")
qv = np.load(C.PSR_DATA / "rd" / "policy_vecs.npy", mmap_mode="r")
K = np.load(C.PSR_DATA / "retrieval" / "policy_K.npy")
qst = np.load(C.PSR_DATA / "queries" / "policy_stage_type.npy")
ent = dict(np.load(C.PSR_DATA / "library" / "entries.npz"))
pick = np.sort(np.random.default_rng(7).choice(len(items), 100, replace=False))
cos, same, maxdiff = [], [], 0.0
for i in pick:
    le, f, task, sub = items[i]
    fr = F.frame(le, f)
    cand = rank.candidates(ent["stage_type"], ~ent["is_support"], int(qst[i])).astype(np.int64)
    r = c.query({"top": fr["top"], "wrist": fr["wrist"], "state": fr["state"].astype(np.float64), "task": task,
                 "subtask": sub, "cand": cand, "k": 3, "return_vec": True})
    v = np.asarray(r["vec"], np.float32)
    cos.append(float(v @ np.asarray(qv[i])))
    maxdiff = max(maxdiff, float(np.abs(v - np.asarray(qv[i])).max()))
    same.append(list(np.asarray(r["ids"])) == list(K[i]))
res = {"n": len(pick), "cos_min": min(cos), "max_abs_diff": maxdiff, "top3_identical": float(np.mean(same)),
       "server": {k: c.meta[k] for k in ("encoder", "library_vecs_sha256", "entries_sha256", "torch_memory_fraction")}}
json.dump(res, open(C.OUT / "m3" / "service_check.json", "w"), indent=1)
print(res)
