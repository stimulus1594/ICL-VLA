"""Image unification (vlm_critic/GOAL.md 3.3): one function for every source and every method.

  upright   hdf5 and minhao frames are stored in robosuite's raw orientation (upside down) and are rotated by 180 degrees;
            gxllll frames and the new rollouts are already upright (the openpi LIBERO client rotates them)
  resize    to 256 x 256; the 128 x 128 sources (hdf5, minhao) are upsampled with bicubic interpolation (PIL)
  jpeg      encoded once with quality 95 (4:2:0 chroma subsampling, PIL's default, set explicitly), then decoded

The new rollouts store the JPEG bytes of unify_bytes(frame, "rollout") for every frame (vcrec.record_eval), so reading
them only decodes; the other sources are unified when they are read, from their read-only files.
"""

from __future__ import annotations

import io

import numpy as np

SIZE = 256
JPEG_QUALITY = 95
JPEG_SUBSAMPLING = "4:2:0"
ROT180 = {"hdf5": True, "minhao": True, "gxllll": False, "rollout": False}


def upright(img: np.ndarray, source: str) -> np.ndarray:
    if source not in ROT180:
        raise ValueError(f"unknown source {source!r}")
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"expected an HxWx3 uint8 image, got {img.shape} {img.dtype}")
    return img[::-1, ::-1] if ROT180[source] else img


def resize(img: np.ndarray) -> np.ndarray:
    img = np.ascontiguousarray(img)
    if img.shape[:2] == (SIZE, SIZE):
        return img
    from PIL import Image

    return np.asarray(Image.fromarray(img).resize((SIZE, SIZE), Image.BICUBIC))


def encode(img: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img)).save(buf, format="JPEG", quality=JPEG_QUALITY,
                                                    subsampling=JPEG_SUBSAMPLING)
    return buf.getvalue()


def decode(b) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGB"))


def unify_bytes(img: np.ndarray, source: str) -> bytes:
    """JPEG bytes of the unified frame (upright, 256 x 256, quality 95)."""
    return encode(resize(upright(img, source)))


def unify(img: np.ndarray, source: str) -> np.ndarray:
    """The unified frame as a 256 x 256 x 3 uint8 array (JPEG-encoded and decoded once)."""
    return decode(unify_bytes(img, source))


def pack(jpegs: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate JPEG byte strings into (uint8 buffer, int64 offsets of length n + 1)."""
    off = np.zeros(len(jpegs) + 1, np.int64)
    off[1:] = np.cumsum([len(b) for b in jpegs])
    return np.frombuffer(b"".join(jpegs), np.uint8), off


def unpack(buf: np.ndarray, off: np.ndarray, i: int) -> bytes:
    return bytes(buf[off[i]:off[i + 1]])
