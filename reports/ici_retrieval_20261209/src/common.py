"""Paths, fonts, number registry and image helpers for the ICI-VLA retrieval report (all inputs are read only).

Inputs come only from ici_vla/{data,outputs} (and GOAL.md / PROGRESS.md there). The ici_vla code is not imported
(the session on r5hcz is still working in that directory); the few rules this report needs (policy query order,
DTW, the 0-1000 text bins) are re-implemented in data.py and checked against the files ici_vla wrote
(queries_sha256 of policy_top3.json, pos_dtw of mined_round_1.json). The old shared directory is never read.
"""

from __future__ import annotations

import io
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # reports/ici_retrieval_20261209
FIG = os.path.join(ROOT, "figures")
ZW = "/high_perf_store3/users/fuhu/zero-wam"
IV = f"{ZW}/ici_vla"
DATA = f"{IV}/data"
OUT = f"{IV}/outputs"

FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"


def rel(path: str) -> str:
    """Path relative to zero-wam, for the source column of numbers.json."""
    return os.path.relpath(path, ZW) if path.startswith(ZW) else path


# ---------------------------------------------------------------------------------------------------------------------
# number registry: every number printed in the report is registered here with its source

class Numbers:
    def __init__(self):
        self.d: dict[str, dict] = {}

    def put(self, key: str, value, source: str):
        if isinstance(value, (np.integer,)):
            value = int(value)
        elif isinstance(value, (np.floating,)):
            value = float(value)
        self.d[key] = {"value": value, "source": source}
        return value

    def dump(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.d, f, ensure_ascii=False, indent=1, sort_keys=True)


N = Numbers()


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
