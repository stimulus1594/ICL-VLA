"""M3 check: single-item encoding (what the closed-loop service does) vs the batch-64 offline encoding of the same
policy queries (what training used): cosine, and whether the top-3 under the same stage filter is the same.
-> outputs/m3/rd_single_vs_batch.json"""
import json, os, time
import numpy as np
from psr import consts as C, encode as PE, frames as F, rank, rd
stats = rd.load_stats(C.ENC_STATS)
items = PE.items_of("policy")
rng = np.random.default_rng(123)
pick = np.sort(rng.choice(len(items), 200, replace=False))
qv = np.load(C.PSR_DATA / "rd" / "policy_vecs.npy", mmap_mode="r")
lib = np.load(C.PSR_DATA / "rd" / "library_vecs.npy")
ent = dict(np.load(C.PSR_DATA / "library" / "entries.npz"))
qst = np.load(C.PSR_DATA / "queries" / "policy_stage_type.npy")
K = np.load(C.PSR_DATA / "retrieval" / "policy_K.npy")
enc = rd.Encoder(str(C.ENC), device="cuda")
cos, same_set, same_order, same_top1 = [], [], [], []
t0 = time.time()
for i in pick:
    le, f, task, sub = items[i]
    fr = F.frame(le, f)
    v = enc.embed([{"task": task, "t_sub": sub, "state_text": rd.state_to_text(fr["state"], stats), "top": fr["top"], "wrist": fr["wrist"]}], batch_size=1)[0]
    cos.append(float(v @ np.asarray(qv[i])))
    c = rank.candidates(ent["stage_type"], ~ent["is_support"], int(qst[i]))
    ids, _ = rank.top_k(lib[c] @ v, c)
    same_set.append(set(ids) == set(K[i])); same_order.append(list(ids) == list(K[i])); same_top1.append(ids[0] == K[i][0])
res = {"n": len(pick), "cos_min": min(cos), "cos_median": float(np.median(cos)), "cos_mean": float(np.mean(cos)),
       "top1_same": float(np.mean(same_top1)), "top3_same_set": float(np.mean(same_set)), "top3_same_order": float(np.mean(same_order)),
       "seconds": round(time.time() - t0, 1), "note": "batch 1 (service) vs batch 64 with right padding (offline); bf16 GEMM shapes differ"}
os.makedirs(C.OUT / "m3", exist_ok=True)
json.dump(res, open(C.OUT / "m3" / "rd_single_vs_batch.json", "w"), indent=1)
print(res)
