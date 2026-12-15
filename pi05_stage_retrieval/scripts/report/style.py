"""Matplotlib style of the report figures: DejaVu Sans with Droid Sans Fallback for the Chinese labels."""
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402

CJK = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
try:
    font_manager.fontManager.addfont(CJK)
    matplotlib.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
except Exception:  # noqa: BLE001
    pass
matplotlib.rcParams["axes.unicode_minus"] = False
