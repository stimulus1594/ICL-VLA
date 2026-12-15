"""Retrieval buffer shared by the RICL-pi0-FAST and pi0.5-ICL LIBERO policies (no openpi imports here).

A buffer is a set of regenerated demo episodes with their DINOv2 top-image embeddings kept on the GPU. Search is exact
L2 (brute force). `context` collects the retrieved frames in the key layout used by both policies, and the RICL
distances: [0, d(ret_1, ret_0), ..., d(ret_{K-1}, ret_0), d(query, ret_0)] clipped to max_dist and divided by it.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from libero_icl import dinov2 as _dinov2
from libero_icl.episodes import action_chunk
from libero_icl.episodes import list_episodes

logger = logging.getLogger(__name__)


class RetrievalBuffer:
    # Buffers larger than this keep their embeddings in fp16 on the GPU (the shared buffer of all 49 evaluation tasks
    # is about 142k frames x 49152 dims, 28 GB in fp32). Per-task buffers (< 6k frames) stay fp32, i.e. exact.
    FP16_ABOVE_FRAMES = 30_000

    def __init__(self, data_dir: str, task_ids: list[int], max_eps: int | None, device: str = "cuda",
                 exclude: set[tuple[int, int]] | None = None):
        self.episodes = [ep for ep in list_episodes(data_dir, task_ids, max_eps=max_eps)
                         if not exclude or (ep.task_id, ep.ep) not in exclude]
        if not self.episodes:
            raise ValueError(f"no episodes for tasks {task_ids} in {data_dir}")
        self.states = [ep.load("state", mmap=False) for ep in self.episodes]
        self.actions = [ep.load("actions", mmap=False) for ep in self.episodes]
        n_frames = sum(ep.length for ep in self.episodes)
        dtype = torch.float16 if n_frames > self.FP16_ABOVE_FRAMES else torch.float32
        self.emb = torch.empty((n_frames, np.load(self.episodes[0].path / "top_image_emb.npy", mmap_mode="r").shape[1]),
                               dtype=dtype, device=device)
        i = 0
        for ep in self.episodes:
            e = torch.from_numpy(np.load(ep.path / "top_image_emb.npy"))
            self.emb[i : i + len(e)] = e.to(device=device, dtype=dtype)
            i += len(e)
        self.sq = (self.emb.float() ** 2).sum(-1) if dtype == torch.float32 else torch.cat(
            [(self.emb[j : j + 4096].float() ** 2).sum(-1) for j in range(0, n_frames, 4096)])
        self.frame_ep = np.concatenate([np.full(ep.length, i) for i, ep in enumerate(self.episodes)])
        self.frame_step = np.concatenate([np.arange(ep.length) for ep in self.episodes])
        logger.info(f"retrieval buffer: {len(self.episodes)} episodes, {n_frames} frames ({dtype}), tasks {sorted(set(task_ids))}")

    def search(self, query_emb: torch.Tensor, k: int) -> np.ndarray:
        q = query_emb.float()
        if self.emb.dtype == torch.float32:
            d2 = (q * q).sum(-1, keepdim=True) - 2.0 * q @ self.emb.T + self.sq[None]
        else:
            # fp16 storage, fp32 arithmetic: an fp16 matmul over 49152 dims is far too imprecise for ranking.
            chunk = 8192
            d2 = torch.cat([(q * q).sum(-1, keepdim=True) - 2.0 * q @ self.emb[j : j + chunk].float().T
                            + self.sq[None, j : j + chunk] for j in range(0, self.emb.shape[0], chunk)], dim=1)
        return torch.topk(d2, k, dim=-1, largest=False).indices[0].cpu().numpy()

    def context(self, idx: np.ndarray, query_emb: torch.Tensor, horizon: int, max_dist: float, prefix_fmt: str = "retrieved_{}_"):
        """Retrieved frames as a dict ({prefix}top_image, wrist_image, state, actions, prompt) + normalized distances."""
        out = {}
        info = []
        for ct, i in enumerate(idx):
            e, s = int(self.frame_ep[i]), int(self.frame_step[i])
            ep = self.episodes[e]
            p = prefix_fmt.format(ct)
            out[f"{p}top_image"] = np.asarray(ep.load("top_image")[s])
            out[f"{p}wrist_image"] = np.asarray(ep.load("wrist_image")[s])
            out[f"{p}state"] = self.states[e][s]
            out[f"{p}actions"] = action_chunk(self.actions[e], s, horizon)
            out[f"{p}prompt"] = ep.prompt
            info.append([ep.task_id, ep.ep, s])
        first = self.emb[idx[0]].float()
        d = [0.0] + [float((self.emb[i].float() - first).norm()) for i in idx[1:]] + [float((query_emb[0].float() - first).norm())]
        d = np.clip(np.array(d), 0, max_dist) / max_dist
        return out, info, d


class Retriever:
    """DINOv2 embedding of the query + kNN (or uniform random) selection from a RetrievalBuffer."""

    def __init__(self, data_dir: str, task_ids: list[int], max_eps: int | None, k: int, mode: str = "knn", seed: int = 0):
        self.data_dir = data_dir
        self.k = k
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.dinov2 = _dinov2.load_dinov2("cuda")
        self.buffer = RetrievalBuffer(data_dir, task_ids, max_eps)

    def set_buffer(self, task_ids: list[int], max_eps: int | None, exclude: set[tuple[int, int]] | None = None) -> None:
        del self.buffer
        torch.cuda.empty_cache()
        self.buffer = RetrievalBuffer(self.data_dir, task_ids, max_eps, exclude=exclude)

    def __call__(self, top_image: np.ndarray, horizon: int, max_dist: float, prefix_fmt: str = "retrieved_{}_"):
        query_emb = torch.from_numpy(_dinov2.embed(top_image[None], self.dinov2)).cuda()
        if self.mode == "random":
            idx = self.rng.choice(len(self.buffer.frame_ep), size=self.k, replace=False)
        else:
            idx = self.buffer.search(query_emb, self.k)
        return self.buffer.context(idx, query_emb, horizon, max_dist, prefix_fmt)
