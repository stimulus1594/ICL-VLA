"""Retrieval for every policy training query with the frozen RD-Encoder (GOAL.md 4.2, 8 M2). VLM env, 8 GPUs:

  torchrun --nproc_per_node 8 -m iv.retrieve_policy --encoder outputs/retriever/<final> --out data/retrieval/policy_top3

Queries: every frame of the policy split (iv.policy_data.Corpus.policy_queries order), each as <T, T_sub (the
frame's gripper segment name), top and wrist images, state text>; candidates: the training tasks' library
micro-demos (2,640); the top 3 by cosine. Writes <out>.npy ([N, 3] micro-demo ids), <out>_sims.npy and <out>.json
(encoder, query count and sha256 of the query array, library ids sha256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import time

import numpy as np

from iv.consts import NUM_DEMOS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    import torch
    import torch.distributed as dist

    from iv.policy_data import Corpus
    from iv.retriever import Encoder

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    c = Corpus()
    q = c.policy_queries()
    lib_ids = [d["id"] for d in c.demos if d["split"] == "library"]
    enc = Encoder(a.encoder, device="cuda")
    t0 = time.time()
    per = (len(lib_ids) + world - 1) // world
    mine = lib_ids[rank * per:(rank + 1) * per]
    le = enc.embed([c.demo(i) for i in mine], batch_size=a.batch)
    t = torch.zeros((per, le.shape[1]), device="cuda")
    t[:len(le)] = torch.from_numpy(le).cuda()
    g = [torch.zeros_like(t) for _ in range(world)]
    dist.all_gather(g, t)
    lib = torch.cat(g)[:len(lib_ids)]
    perq = (len(q) + world - 1) // world
    rows = list(range(rank * perq, min(len(q), (rank + 1) * perq)))
    top = np.zeros((perq, NUM_DEMOS), np.int64) - 1
    sims = np.zeros((perq, NUM_DEMOS), np.float32)
    for b in range(0, len(rows), a.batch):
        idx = rows[b:b + a.batch]
        e = enc.embed([c.frame(int(q[i][0]), int(q[i][1]), with_actions=False) for i in idx], batch_size=a.batch)
        s = torch.from_numpy(e).cuda() @ lib.T
        v, j = s.topk(NUM_DEMOS, dim=1)
        top[b:b + len(idx)] = np.asarray(lib_ids)[j.cpu().numpy()]
        sims[b:b + len(idx)] = v.cpu().numpy()
        if rank == 0 and (b // a.batch) % 50 == 0:
            print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] rank 0: {b + len(idx)}/{len(rows)} queries "
                  f"({time.time() - t0:.0f}s)", flush=True)
    tt, ss = torch.from_numpy(top).cuda(), torch.from_numpy(sims).cuda()
    gt_, gs_ = [torch.zeros_like(tt) for _ in range(world)], [torch.zeros_like(ss) for _ in range(world)]
    dist.all_gather(gt_, tt)
    dist.all_gather(gs_, ss)
    if rank == 0:
        top_all = torch.cat(gt_).cpu().numpy()[:len(q)]
        sims_all = torch.cat(gs_).cpu().numpy()[:len(q)]
        assert (top_all >= 0).all()
        out = pathlib.Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(out) + ".npy", top_all)
        np.save(str(out) + "_sims.npy", sims_all)
        same_task = float(np.mean([c.demos[int(top_all[i, 0])]["task_index"] == c.eps[int(q[i][0])]["task_index"]
                                   for i in range(len(q))]))
        json.dump({"encoder": a.encoder, "num_queries": int(len(q)),
                   "queries_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
                   "library_ids_sha256": hashlib.sha256(np.asarray(lib_ids, np.int64).tobytes()).hexdigest(),
                   "num_library": len(lib_ids), "top1_same_task": same_task,
                   "seconds": round(time.time() - t0, 1)}, open(str(out) + ".json", "w"), indent=1)
        print(f"done: {len(q)} queries in {time.time() - t0:.0f}s; top-1 from the query's task: {same_task:.4f}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
