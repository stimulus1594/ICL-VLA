"""Paths, fonts, number registry and image helpers for the VLM-critic report (all inputs are read only).

Inputs come only from vlm_critic/{A,B,report} (and GOAL.md there). The old shared directory is never read: frames come
from the rollout .npz files and from A's unified frame cache (vlm_critic/A/data/frames), not from the HDF5 originals.
"""

from __future__ import annotations

import io
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # reports/vlm_critic_20261209
FIG = os.path.join(ROOT, "figures")
ZW = "/high_perf_store3/users/fuhu/zero-wam"
VC = f"{ZW}/vlm_critic"
VA = f"{VC}/A"
VB = f"{VC}/B"
VR = f"{VC}/report"

FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"


def rel(path: str) -> str:
    """Path relative to zero-wam, for the source column of numbers.json."""
    return os.path.relpath(path, ZW) if path.startswith(ZW) else path


# ---------------------------------------------------------------------------------------------------------------------
# number registry: every number printed in the report is registered here with its source

class Numbers:
    def __init__(self):
        self.d: dict[str, dict] = {}

    def put(self, key: str, value, source: str, ci=None):
        e = {"value": value, "source": source}
        if ci is not None:
            e["ci95"] = [float(ci[0]), float(ci[1])]
        self.d[key] = e
        return value

    def dump(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.d, f, ensure_ascii=False, indent=1, sort_keys=True)


N = Numbers()


def f3(x) -> str:
    if x is None:
        return "无"
    return f"{x:.3f}"


def fci(ci) -> str:
    if ci is None:
        return ""
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def vci(v, ci) -> str:
    if v is None:
        return "无"
    return f"{v:.3f} {fci(ci)}".strip()


def pct(x, digits: int = 1) -> str:
    return "无" if x is None else f"{100 * x:.{digits}f}%"


# ---------------------------------------------------------------------------------------------------------------------
# matplotlib

def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    font_manager.fontManager.addfont(FONT)
    name = font_manager.FontProperties(fname=FONT).get_name()
    # Latin letters and digits from DejaVu Sans; CJK falls back to Droid Sans Fallback (per-glyph fallback)
    plt.rcParams.update({"font.family": ["DejaVu Sans", name], "axes.unicode_minus": False, "font.size": 10,
                         "axes.titlesize": 11, "figure.dpi": 110, "savefig.dpi": 110})
    return plt


def save_png(fig, name: str) -> str:
    """Chart: PNG quantized to 128 colours (no dither)."""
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


def save_jpg(fig, name: str, quality: int = 86) -> str:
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


def decode_jpeg(b: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGB"))
