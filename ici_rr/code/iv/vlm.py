"""Shared helpers for the vLLM Qwen3-VL engines (segment naming, planner, policy). VLM environment only.

Images: the 224x224 frames (resize_with_pad of the 256 renders) are passed as PIL images; the processor's min_pixels
and max_pixels are both 224 * 224 so that a 224 image is not enlarged to 256 (Qwen3-VL's default shortest_edge 65,536):
7 x 7 = 49 visual tokens per image (GOAL.md 3.2).
"""

from __future__ import annotations

import os

from iv.consts import IMG

MM_KWARGS = {"min_pixels": IMG * IMG, "max_pixels": IMG * IMG}


def make_llm(model: str, gpu_memory_utilization: float, max_model_len: int, max_images: int, seed: int = 0,
             max_num_seqs: int = 64, enable_prefix_caching: bool = True, **kw):
    from vllm import LLM

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    return LLM(model=model, dtype="bfloat16", gpu_memory_utilization=gpu_memory_utilization,
               max_model_len=max_model_len, limit_mm_per_prompt={"image": max_images, "video": 0},
               mm_processor_kwargs=dict(MM_KWARGS), seed=seed, max_num_seqs=max_num_seqs,
               enable_prefix_caching=enable_prefix_caching, **kw)


def pil(img):
    from PIL import Image
    import numpy as np

    return Image.fromarray(np.ascontiguousarray(img))


def image_part(img) -> dict:
    return {"type": "image_pil", "image_pil": pil(img)}
