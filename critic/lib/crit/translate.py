"""Image translators into the unified format (128x128, hdf5 look, raw robosuite orientation).

  gx: gxllll frames are 256x256 renders with MuJoCo's sRGB texture handling (LIBERO-Object floor much darker) and are
      rotated by 180 degrees (openpi env). Rotate back, then a small U-Net maps 256 -> 128 hdf5 look.
  mh: Minhao frames are 128x128 from another renderer (the robot arm comes out green / blue / yellow, the gripper navy).
      A small U-Net maps 128 -> 128 hdf5 look.
Both are trained on pixel-aligned pairs of recorded simulator states (scripts/m1_render_pairs.py,
scripts/m1_train_translator.py); the output is base + residual, base = 2x2 area downsample (gx) or the input (mh).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_DIR = "/high_perf_store3/users/fuhu/zero-wam/critic/outputs/models/translators"


def _block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, 1, 1), nn.GroupNorm(8, cout), nn.SiLU())


class UNet(nn.Module):
    def __init__(self, in_res: int, w: int = 32):
        super().__init__()
        self.in_res = in_res
        self.stem = _block(3, w, stride=2 if in_res == 256 else 1)  # -> 128
        self.d1 = _block(w, 2 * w, 2)  # 64
        self.d2 = _block(2 * w, 4 * w, 2)  # 32
        self.d3 = _block(4 * w, 4 * w, 2)  # 16
        self.u3 = _block(8 * w, 4 * w)
        self.u2 = _block(6 * w, 2 * w)
        self.u1 = _block(3 * w, w)
        self.out = nn.Conv2d(w, 3, 3, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):  # x float [b, 3, H, W] in [0, 1]
        base = F.avg_pool2d(x, 2) if self.in_res == 256 else x
        s0 = self.stem(x)
        s1 = self.d1(s0)
        s2 = self.d2(s1)
        s3 = self.d3(s2)
        u = self.u3(torch.cat([F.interpolate(s3, scale_factor=2, mode="nearest"), s2], 1))
        u = self.u2(torch.cat([F.interpolate(u, scale_factor=2, mode="nearest"), s1], 1))
        u = self.u1(torch.cat([F.interpolate(u, scale_factor=2, mode="nearest"), s0], 1))
        return base + self.out(u)


def to_tensor(frames: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(frames)).to(device).permute(0, 3, 1, 2).float() / 255.0


def to_uint8(t: torch.Tensor) -> np.ndarray:
    return (t.clamp(0, 1) * 255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def load(source: str, cam: str, device="cuda") -> UNet:
    ck = torch.load(f"{MODEL_DIR}/{source}_{cam}.pt", map_location="cpu")
    m = UNet(ck["in_res"], ck["width"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


class Unifier:
    """Maps raw frames of a source to the unified format. hdf5 frames pass through unchanged."""

    def __init__(self, device="cuda", batch: int = 128):
        self.device = device
        self.batch = batch
        self.models = {}

    def _model(self, source, cam):
        if (source, cam) not in self.models:
            self.models[(source, cam)] = load(source, cam, self.device)
        return self.models[(source, cam)]

    @torch.no_grad()
    def __call__(self, frames: np.ndarray, source: str, cam: str) -> np.ndarray:
        if source == "hdf5":
            return frames
        if source == "gxllll":
            frames = frames[:, ::-1, ::-1]  # undo openpi's 180-degree rotation
            m = self._model("gx", cam)
        elif source == "minhao":
            m = self._model("mh", cam)
        else:
            raise ValueError(source)
        out = []
        for i in range(0, len(frames), self.batch):
            out.append(to_uint8(m(to_tensor(frames[i:i + self.batch], self.device))))
        return np.concatenate(out) if out else np.zeros((0, 128, 128, 3), np.uint8)
