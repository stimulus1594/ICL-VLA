"""DINOv2 retrieval embeddings, identical to RICL's openpi/policies/utils.py (EMBEDDING_TYPE='64PATCHES').

The 16x16 grid of ViT-B/14 patch tokens (x_norm_patchtokens) is average-pooled into an 8x8 grid of 2x2 blocks and
flattened, giving a 64*768 = 49152-d vector per 224x224 image. The model is loaded from the local torch-hub cache
($TORCH_HOME/hub, filled by `torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')`) so no network is needed.
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
import torch

N_PATCHES = 64
EMBED_DIM = N_PATCHES * 768
_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def torch_home() -> pathlib.Path:
    return pathlib.Path(os.environ.get("TORCH_HOME", pathlib.Path(os.environ["ICL_ROOT"]) / ".cache" / "torch"))


def load_dinov2(device: str = "cuda") -> torch.nn.Module:
    os.environ.setdefault("TORCH_HOME", str(torch_home()))
    repo = torch_home() / "hub" / "facebookresearch_dinov2_main"
    model = torch.hub.load(str(repo), "dinov2_vitb14", source="local")
    return model.eval().to(device)


@torch.no_grad()
def embed(images: np.ndarray, model: torch.nn.Module) -> np.ndarray:
    """images: uint8 [B, 224, 224, 3] -> float32 [B, 49152]."""
    assert images.dtype == np.uint8 and images.shape[1:] == (224, 224, 3), images.shape
    device = next(model.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2).float() / 255.0
    x = (x - _MEAN.to(device)) / _STD.to(device)
    tokens = model.forward_features(x)["x_norm_patchtokens"]  # [B, 256, 768]
    b = tokens.shape[0]
    # [B, 16, 16, 768] -> [B, 8, 2, 8, 2, 768] -> mean over the 2x2 blocks, row-major block order (same as RICL).
    grid = tokens.view(b, 8, 2, 8, 2, 768).mean(dim=(2, 4))
    return grid.reshape(b, EMBED_DIM).float().cpu().numpy()


def embed_batched(images: np.ndarray, model: torch.nn.Module, batch_size: int = 256) -> np.ndarray:
    return np.concatenate([embed(np.asarray(images[i : i + batch_size]), model) for i in range(0, len(images), batch_size)])
