"""Matplotlib setup (CJK font fallback), saving, and drawing helpers shared by the figure scripts."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import common as C  # noqa: E402

font_manager.fontManager.addfont(C.CJK_FONT)
plt.rcParams.update({
    "font.family": ["DejaVu Sans", font_manager.FontProperties(fname=C.CJK_FONT).get_name()],
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
})

FAMILY_COLOR = {"grasp": C.C_GRASP, "place": C.C_PLACE, "articulation": C.C_ART, "implicit": C.C_IMPL}
FAMILY_ZH = {"grasp": "抓取 X", "place": "放置 X 到 Y（On/In）", "articulation": "开关类（Open/Close/TurnOn/TurnOff）",
             "implicit": "隐含步骤"}

# Short Chinese names for the objects that appear in the figures; anything else is shown by its BDDL name.
OBJ_ZH = {
    "akita_black_bowl_1": "黑碗", "akita_black_bowl_2": "黑碗2", "plate_1": "盘子", "plate_2": "右盘子",
    "wooden_cabinet_1_top_region": "上层抽屉", "wooden_cabinet_1_middle_region": "中层抽屉",
    "white_cabinet_1_bottom_region": "下层抽屉", "wooden_cabinet_1_top_side": "柜子顶上",
    "moka_pot_1": "摩卡壶", "moka_pot_2": "摩卡壶2", "flat_stove_1": "炉子", "flat_stove_1_cook_region": "炉面",
    "porcelain_mug_1": "白杯", "white_yellow_mug_1": "黄白杯", "red_coffee_mug_1": "红杯",
    "chocolate_pudding_1": "布丁", "living_room_table_plate_right_region": "盘子右边",
    "chefmate_8_frypan_1": "平底锅", "wooden_two_layer_shelf_1_bottom_region": "架子下层",
    "ketchup_1": "番茄酱", "wooden_tray_1_contain_region": "托盘", "alphabet_soup_1": "字母汤",
    "tomato_sauce_1": "番茄酱罐", "basket_1_contain_region": "篮子", "cream_cheese_1": "奶酪",
    "butter_1": "黄油", "butter_2": "后面的黄油", "black_book_1": "书", "desk_caddy_1_back_contain_region": "收纳盒后格",
    "microwave_1": "微波炉", "microwave_1_heating_region": "微波炉内", "wine_bottle_1": "酒瓶",
    "wine_rack_1_top_region": "酒架", "main_table_stove_front_region": "炉子前方",
}


def obj_zh(name: str) -> str:
    return OBJ_ZH.get(name, name)


def subtask_zh(name: str) -> str:
    p = name.split()
    head = p[0]
    if head == "grasp":
        return f"抓{obj_zh(p[1])}"
    if head == "on":
        return f"{obj_zh(p[1])}放到{obj_zh(p[2])}" + ("" if obj_zh(p[2]).endswith(("边", "方", "上", "面")) else "上")
    if head == "in":
        return f"{obj_zh(p[1])}放进{obj_zh(p[2])}"
    verb = {"open": "打开", "close": "关上", "turnon": "打开", "turnoff": "关掉"}[head]
    return f"{verb}{obj_zh(p[1])}"


def subtask_short(name: str) -> str:
    """Very short form for narrow bars: 抓X / 放X / 开X / 关X."""
    p = name.split()
    return {"grasp": "抓", "on": "放", "in": "放", "open": "开", "close": "关", "turnon": "开", "turnoff": "关"}[p[0]] + obj_zh(p[1])


def family(sub: dict) -> str:
    return "implicit" if sub.get("source") == "implicit" else C.kind(sub["name"])


def save(fig, name: str) -> str:
    C.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"figures/{name}"


def box(ax, x, y, w, h, text="", fc="#dddddd", ec="none", lw=1.0, fs=8.5, color="black", weight="normal", r=0.12,
        ha="center", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.12
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, weight=weight, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color="#555555", lw=1.4, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))


def runs(flags) -> list[tuple[int, int]]:
    """[start, end) runs of True."""
    f = np.asarray(flags, bool)
    out, s = [], None
    for t, v in enumerate(f):
        if v and s is None:
            s = t
        elif not v and s is not None:
            out.append((s, t))
            s = None
    if s is not None:
        out.append((s, len(f)))
    return out


def lanes(ax, T: int, items: list[tuple[str, object, str]], h: float = 0.62, fs: float = 8.5):
    """One horizontal lane per (label, bool array or list of [start, end) runs, colour), top to bottom."""
    n = len(items)
    for i, (lab, val, col) in enumerate(items):
        y = n - 1 - i
        rr = val if isinstance(val, list) else runs(val)
        ax.broken_barh([(a, b - a) for a, b in rr], (y - h / 2, h), color=col, lw=0)
        ax.axhline(y, color="#eeeeee", lw=0.6, zorder=0)
    ax.set_yticks(range(n), [it[0] for it in items][::-1], fontsize=fs)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, T)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def segbar(ax, subtasks: list[dict], T: int, y: float = 0.0, h: float = 0.8, fs: float = 8.5, label=True, tail=True,
           zh=True, min_label_frac: float = 0.07, short=False):
    for s in subtasks:
        col = FAMILY_COLOR[family(s)]
        w = max(s["end"] - s["start"], 0.6)
        ax.broken_barh([(s["start"], w)], (y - h / 2, h), color=col, ec="white", lw=0.8)
        if label and w >= min_label_frac * T:
            txt = subtask_short(s["name"]) if short else (subtask_zh(s["name"]) if zh else s["name"])
            ax.text(s["start"] + w / 2, y, txt, ha="center", va="center", fontsize=fs, color="white", weight="bold",
                    clip_on=True)
    if tail and subtasks:
        e = subtasks[-1]["end"]
        ax.broken_barh([(e, T - e)], (y - h / 2, h), color="#dddddd", ec="white", lw=0.8)


def frame(h5, demo: str, t: int):
    """Agentview frame of the raw HDF5, flipped to the usual upright view (as in write_sheets)."""
    return np.ascontiguousarray(h5["data"][demo]["obs/agentview_rgb"][t][::-1, ::-1])


def seconds_axis(ax, T: int):
    sec = ax.secondary_xaxis("top", functions=(lambda x: x / C.HZ, lambda s: s * C.HZ))
    sec.set_xlabel("秒（20 Hz）", fontsize=8.5)
    sec.tick_params(labelsize=8)
    return sec
