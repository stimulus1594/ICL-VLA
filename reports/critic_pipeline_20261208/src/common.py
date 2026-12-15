"""Paths, fonts and image helpers for the critic pipeline report (all inputs are read only)."""

from __future__ import annotations

import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # reports/critic_pipeline_20261208
FIG = os.path.join(ROOT, "figures")
ZW = "/high_perf_store3/users/fuhu/zero-wam"
CR = f"{ZW}/critic"  # read only
VA = f"{ZW}/vlm_critic/A"  # read only
HDF5_ROOT = "/high_perf_store3/users/fuhu/shared/datasets/libero_original_hdf5"
GX_ROOT = "/high_perf_store3/evad-autolabeling/junjie_data/gxllll/libero_failure"
VENDOR = os.path.join(ROOT, "vendor", "critic", "lib")  # clone of critic at 92526ba
if VENDOR not in sys.path:
    sys.path.insert(0, VENDOR)

FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"


def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    font_manager.fontManager.addfont(FONT)
    name = font_manager.FontProperties(fname=FONT).get_name()
    # Latin letters, digits and Greek from DejaVu Sans; CJK falls back to Droid Sans Fallback (per-glyph fallback)
    plt.rcParams.update({"font.family": ["DejaVu Sans", name], "axes.unicode_minus": False, "font.size": 11,
                         "axes.titlesize": 12, "figure.dpi": 110, "savefig.dpi": 110})
    return plt


def save_png(fig, name: str) -> str:
    """Chart: PNG quantized to 128 colours."""
    from PIL import Image

    os.makedirs(FIG, exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    im = im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    path = os.path.join(FIG, name + ".png")
    im.save(path, optimize=True)
    return path


def save_jpg(fig, name: str, quality: int = 90) -> str:
    """Figure with camera frames: JPEG."""
    from PIL import Image

    os.makedirs(FIG, exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    path = os.path.join(FIG, name + ".jpg")
    im.save(path, quality=quality, optimize=True)
    return path


def upscale(img: np.ndarray, size: int = 256) -> np.ndarray:
    from PIL import Image

    if img.shape[0] == size:
        return img
    return np.asarray(Image.fromarray(img).resize((size, size), Image.BICUBIC))
