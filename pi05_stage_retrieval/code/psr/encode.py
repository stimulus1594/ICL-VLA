"""Offline RD-Encoder encodings (GOAL.md M2). RD environment (env_rd.sh), one process per GPU:

  python -m psr.encode --what library --shard k/8 --gpu k      # data/rd/library_shard<k>.npy
  python -m psr.encode --merge library                          # data/rd/library_vecs.npy + library_vecs.json

What is encoded (same input format for queries and entries: the retrieval is symmetric):
  library  every entry of data/library/entries.json (training library + held-out supports) at its start frame, with
           the entry's subtask_text;
  policy   every policy query of data/queries/policy_queries.npy with the query frame's subtask_text;
  probe    every retrieval_probe / val frame (data/queries/probe_queries.npy), offline diagnostics only.
Task = the episode's instruction; State = psr.rd.state_to_text with ENC_STATS (frozen).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

from psr import consts as C

RD_DIR = C.PSR_DATA / "rd"


def items_of(what: str) -> list[tuple[int, int, str, str]]:
    """-> [(lerobot_episode, frame, task text, subtask text)] in the order of the source array."""
    from psr import episodes as E

    rows = E.by_lerobot()
    if what == "library":
        ent = json.load(open(C.PSR_DATA / "library" / "entries.json"))["entries"]
        return [(e["lerobot_episode"], e["start_frame"], rows[e["lerobot_episode"]]["instruction"], e["subtask_text"])
                for e in ent]
    q = np.load(C.PSR_DATA / "queries" / f"{what}_queries.npy")
    texts = json.load(open(C.PSR_DATA / "queries" / f"{what}_queries.json"))["texts"]
    return [(int(le), int(f), rows[int(le)]["instruction"], texts[i]) for i, (_, _, le, f) in enumerate(q)]


def encode_shard(what: str, k: int, n: int, batch: int) -> None:
    from psr import frames as F
    from psr import rd

    stats = rd.load_stats(C.ENC_STATS)
    items = items_of(what)
    per = (len(items) + n - 1) // n
    mine = items[k * per:(k + 1) * per]
    enc = rd.Encoder(str(C.ENC), device="cuda")
    out = np.zeros((len(mine), enc.model.config.text_config.hidden_size), np.float32)
    t0 = time.time()
    for b in range(0, len(mine), batch):
        chunk = []
        for le, f, task, sub in mine[b:b + batch]:
            fr = F.frame(le, f)
            chunk.append({"task": task, "t_sub": sub, "state_text": rd.state_to_text(fr["state"], stats),
                          "top": fr["top"], "wrist": fr["wrist"]})
        out[b:b + len(chunk)] = enc.embed(chunk, batch_size=batch)
        if (b // batch) % 50 == 0:
            print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {what} shard {k}: {b + len(chunk)}/{len(mine)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    RD_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RD_DIR / f"{what}_shard{k}.npy", out)
    json.dump({"what": what, "shard": k, "of": n, "num": len(mine), "seconds": round(time.time() - t0, 1),
               "items_per_second": round(len(mine) / max(1e-9, time.time() - t0), 1)},
              open(RD_DIR / f"{what}_shard{k}.json", "w"))


def merge(what: str, n: int) -> None:
    parts = [np.load(RD_DIR / f"{what}_shard{k}.npy") for k in range(n)]
    v = np.concatenate(parts)
    items = items_of(what)
    assert len(v) == len(items), (len(v), len(items))
    norms = np.linalg.norm(v, axis=1)
    np.save(RD_DIR / f"{what}_vecs.npy", v)
    secs = [json.load(open(RD_DIR / f"{what}_shard{k}.json"))["seconds"] for k in range(n)]
    items_blob = json.dumps([list(x) for x in items]).encode()
    meta = {"what": what, "num": len(v), "dim": int(v.shape[1]), "encoder": str(C.ENC),
            "enc_stats": str(C.ENC_STATS), "enc_stats_sha256": hashlib.sha256(open(C.ENC_STATS, "rb").read()).hexdigest(),
            "items_sha256": hashlib.sha256(items_blob).hexdigest(),
            "vecs_sha256": hashlib.sha256(v.tobytes()).hexdigest(), "norm_min": float(norms.min()),
            "norm_max": float(norms.max()), "finite": bool(np.isfinite(v).all()), "shard_seconds": secs,
            "time_utc": time.strftime("%F %T", time.gmtime())}
    json.dump(meta, open(RD_DIR / f"{what}_vecs.json", "w"), indent=1)
    for k in range(n):
        os.remove(RD_DIR / f"{what}_shard{k}.npy")
    print(json.dumps(meta, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--what", choices=["library", "policy", "probe"])
    p.add_argument("--shard", default="0/1")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--merge", default=None)
    p.add_argument("--n", type=int, default=8)
    a = p.parse_args()
    if a.merge:
        merge(a.merge, a.n)
        return
    k, n = (int(x) for x in a.shard.split("/"))
    encode_shard(a.what, k, n, a.batch)


if __name__ == "__main__":
    main()
