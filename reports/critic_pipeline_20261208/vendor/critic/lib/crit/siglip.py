"""Frozen SigLIP So400m/14 of pi05_base (the image tower `PaliGemma.img` of openpi's Pi0 / contextflow/model.py).

The module is built with exactly the arguments of `PaliGemma.img` (openpi.models.siglip.Module, num_classes=2048,
variant="So400m/14", pool_type="none", scan=True, dtype_mm=bfloat16) and its parameters are the `PaliGemma/img/...`
leaves of /high_perf_store3/users/fuhu/shared/models/pi05_base/params. They are exported once to
critic/.cache/siglip_pi05_base.npz so that every feature worker does not have to restore the full 3B checkpoint.

Input: uint8 frames [N, 128, 128, 3] in the unified format (hdf5 / raw robosuite orientation). The encoder rotates them
by 180 degrees (the upright view openpi's LIBERO pipeline feeds to pi0.5), resizes to 224x224 (bilinear), scales to
[-1, 1] and returns
  pooled: mean over the 256 patch tokens of the encoder output (after `encoder_norm`), [N, 1152]
  grid:   (optional) the 16x16 token grid average-pooled to 4x4, [N, 4, 4, 1152]
The 2048-d projection `head` is linear, so mean-pooled head outputs are an affine map of `pooled`.
"""

from __future__ import annotations

import os

import numpy as np

PI05_PARAMS = "/high_perf_store3/users/fuhu/shared/models/pi05_base/params"
CACHE = "/high_perf_store3/users/fuhu/zero-wam/critic/.cache/siglip_pi05_base.npz"
PREFIX = "PaliGemma/img/"


def export_params(path: str = CACHE) -> None:
    import orbax.checkpoint as ocp
    from flax import traverse_util

    from openpi.models import model as _model

    params = _model.restore_params(PI05_PARAMS, restore_type=np.ndarray)
    flat = traverse_util.flatten_dict(params, sep="/")
    img = {k[len(PREFIX):]: np.asarray(v) for k, v in flat.items() if k.startswith(PREFIX)}
    if not img:
        raise RuntimeError("no PaliGemma/img leaves in pi05_base params")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + ".tmp.npz", **img)
    os.replace(path + ".tmp.npz", path)
    del ocp


def load_params(path: str = CACHE) -> dict:
    from flax import traverse_util

    if not os.path.exists(path):
        export_params(path)
    z = np.load(path)
    return traverse_util.unflatten_dict({tuple(k.split("/")): z[k] for k in z.files})


class SiglipEncoder:
    def __init__(self, grid: bool = False, batch: int = 256):
        import jax
        import jax.numpy as jnp

        from openpi.models import siglip as _siglip

        self.batch = batch
        self.grid = grid
        self.module = _siglip.Module(num_classes=2048, variant="So400m/14", pool_type="none", scan=True,
                                     dtype_mm="bfloat16")
        self.params = jax.device_put(load_params())

        def fwd(params, x):
            x = x[:, ::-1, ::-1, :].astype(jnp.float32)
            x = jax.image.resize(x, (x.shape[0], 224, 224, 3), method="bilinear")
            x = x / 127.5 - 1.0
            _, out = self.module.apply({"params": params}, x, train=False)
            enc = out["encoded"].astype(jnp.float32)  # [n, 256, 1152], after encoder_norm
            pooled = enc.mean(axis=1)
            if not grid:
                return pooled, None
            g = enc.reshape(enc.shape[0], 4, 4, 4, 4, enc.shape[-1]).mean(axis=(2, 4))
            return pooled, g

        self._fwd = jax.jit(fwd)

    def __call__(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """frames: uint8 [N, 128, 128, 3] -> pooled fp16 [N, 1152] (and grid fp16 [N, 4, 4, 1152])."""
        n = len(frames)
        pooled, grids = [], []
        for i in range(0, n, self.batch):
            x = frames[i:i + self.batch]
            m = len(x)
            # the tail batch is padded to the next power of two (>= 16), not to the full batch size
            size = self.batch if m == self.batch else min(self.batch, max(16, 1 << (m - 1).bit_length()))
            if size > m:
                x = np.concatenate([x, np.zeros((size - m, *x.shape[1:]), x.dtype)])
            p, g = self._fwd(self.params, x)
            pooled.append(np.asarray(p)[:m].astype(np.float16))
            if self.grid:
                grids.append(np.asarray(g)[:m].astype(np.float16))
        out_p = np.concatenate(pooled) if pooled else np.zeros((0, 1152), np.float16)
        out_g = (np.concatenate(grids) if grids else np.zeros((0, 4, 4, 1152), np.float16)) if self.grid else None
        return out_p, out_g
