"""Retrieval preprocessing for RICL on the regenerated LIBERO demos.

Stage `embed`: DINOv2 64-patch embeddings of every top (agentview) frame -> <ep>/top_image_emb.npy (float32).
Stage `knn`:   RICL's retrieve_within_collected_demo_groups.py for the priming tasks: for every frame of an episode,
               the knn_k nearest frames (L2) among all frames of the *other* episodes of the same task.
               Saved as <ep>/knn.npz:
                 retrieved  int32 [T, knn_k, 2]  (episode index within the task, step)
                 distances  float32 [T, knn_k + 1]  RICL convention: column j < knn_k is ||e(ret_j) - e(ret_0)||
                            (so column 0 is 0), the last column is ||e(query) - e(ret_0)||.
               RICL builds an autofaiss L2 index per group; here the search is exact (brute force on the GPU).
Stage `stats`: RICL's setup_norm_states_for_ricl.py distance part: max over the first num_retrieved columns and the
               query column of all priming frames -> <data_dir>/ricl_max_distance.json.

Usage:
  python -m libero_icl.build_retrieval embed --data_dir $ICL_ROOT/data/libero90 --task_ids 0-69 --gpus 0,1,2,3,4,5,6,7
  python -m libero_icl.build_retrieval knn   --data_dir $ICL_ROOT/data/libero90 --task_ids 0-19
  python -m libero_icl.build_retrieval stats --data_dir $ICL_ROOT/data/libero90 --task_ids 0-19 --num_retrieved 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib

import numpy as np

from libero_icl.episodes import list_episodes
from libero_icl.regenerate import parse_ids


def _embed_worker(gpu: int, data_dir: str, task_ids: list[int]) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from libero_icl import dinov2

    model = dinov2.load_dinov2("cuda")
    for ep in list_episodes(data_dir, task_ids):
        out = ep.path / "top_image_emb.npy"
        if out.exists():
            continue
        emb = dinov2.embed_batched(ep.load("top_image"), model, batch_size=256)
        assert emb.shape == (ep.length, dinov2.EMBED_DIM), emb.shape
        tmp = ep.path / "top_image_emb.tmp.npy"
        np.save(tmp, emb.astype(np.float32))
        tmp.rename(out)
    print(f"[gpu {gpu}] embedded tasks {task_ids}", flush=True)


def stage_embed(data_dir: str, task_ids: list[int], gpus: list[int]) -> None:
    ctx = mp.get_context("spawn")
    procs = []
    for i, gpu in enumerate(gpus):
        mine = task_ids[i :: len(gpus)]
        if mine:
            procs.append(ctx.Process(target=_embed_worker, args=(gpu, data_dir, mine)))
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"embed worker failed with exit code {p.exitcode}")


def stage_knn(data_dir: str, task_ids: list[int], knn_k: int, gpu: int) -> None:
    import torch

    device = torch.device(f"cuda:{gpu}")
    for tid in task_ids:
        eps = list_episodes(data_dir, [tid])
        embs = [torch.from_numpy(np.load(ep.path / "top_image_emb.npy")).to(device) for ep in eps]
        all_emb = torch.cat(embs)  # [N, D]
        ep_of = torch.cat([torch.full((ep.length,), i, device=device) for i, ep in enumerate(eps)])
        step_of = torch.cat([torch.arange(ep.length, device=device) for ep in eps])
        sq = (all_emb * all_emb).sum(-1)
        for i, ep in enumerate(eps):
            out = ep.path / "knn.npz"
            if out.exists():
                continue
            q = embs[i]
            # Squared L2 via the mm expansion, frames of the query episode excluded.
            d2 = (q * q).sum(-1, keepdim=True) - 2.0 * q @ all_emb.T + sq[None]
            d2[:, ep_of == i] = float("inf")
            k = min(knn_k, int((ep_of != i).sum()))
            top = torch.topk(d2, k, dim=-1, largest=False).indices  # [T, k], nearest first
            first = all_emb[top[:, 0]]  # [T, D]
            # Exact distances to the first retrieved frame (RICL convention).
            dist_ret = torch.stack([(all_emb[top[:, j]] - first).norm(dim=-1) for j in range(k)], dim=1)
            dist_query = (q - first).norm(dim=-1, keepdim=True)
            retrieved = torch.stack([ep_of[top], step_of[top]], dim=-1).int()
            np.savez(
                out,
                retrieved=retrieved.cpu().numpy(),
                distances=torch.cat([dist_ret, dist_query], dim=1).float().cpu().numpy(),
            )
        print(f"task {tid:02d}: knn done for {len(eps)} episodes, {all_emb.shape[0]} frames", flush=True)
        del embs, all_emb, sq
        torch.cuda.empty_cache()


def stage_stats(data_dir: str, task_ids: list[int], num_retrieved: int) -> None:
    max_d = 0.0
    n = 0
    for ep in list_episodes(data_dir, task_ids):
        d = np.load(ep.path / "knn.npz")["distances"]
        d = np.concatenate([d[:, :num_retrieved], d[:, -1:]], axis=1)
        max_d = max(max_d, float(d.max()))
        n += d.shape[0]
    out = pathlib.Path(data_dir) / "ricl_max_distance.json"
    out.write_text(json.dumps({"distances": {"max": max_d}, "num_frames": n, "task_ids": task_ids,
                               "num_retrieved": num_retrieved}, indent=1))
    print(f"max distance {max_d:.4f} over {n} frames -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["embed", "knn", "stats"])
    p.add_argument("--data_dir", required=True)
    p.add_argument("--task_ids", default="0-69")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--knn_k", type=int, default=100)
    p.add_argument("--num_retrieved", type=int, default=4)
    args = p.parse_args()
    ids = parse_ids(args.task_ids)
    gpus = [int(g) for g in args.gpus.split(",")]
    if args.stage == "embed":
        stage_embed(args.data_dir, ids, gpus)
    elif args.stage == "knn":
        stage_knn(args.data_dir, ids, args.knn_k, gpus[0])
    else:
        stage_stats(args.data_dir, ids, args.num_retrieved)


if __name__ == "__main__":
    main()
