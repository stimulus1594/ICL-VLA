"""Paths, task lists, Chinese names, colours and matplotlib setup shared by the figure scripts.

Everything here only reads other projects' files:
  labels   embodied_icl/outputs/subtasks/libero_raw/<suite>/<task>.json   (130 files, one per task)
  frames   shared/datasets/libero_original_hdf5/<suite>/<task>_demo.hdf5  (obs/agentview_rgb, eye_in_hand_rgb, ee_pos, ...)
  order    shared/libero/LIBERO/libero/libero/benchmark/libero_suite_task_map.py  (task index inside each suite)
"""

from __future__ import annotations

import pathlib
import runpy

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
CACHE = HERE / "cache"
ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
LABELS = ZW / "embodied_icl/outputs/subtasks/libero_raw"
RAW = pathlib.Path("/high_perf_store3/users/fuhu/shared/datasets/libero_original_hdf5")
TASK_MAP = pathlib.Path("/high_perf_store3/users/fuhu/shared/libero/LIBERO/libero/libero/benchmark/libero_suite_task_map.py")
OLD_REPORT = ZW / "reports/libero_subtask_labels_20261203"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
HZ = 20  # LIBERO demos are recorded at the 20 Hz control rate

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]
SUITE_ZH = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "LIBERO-10",
            "libero_90": "LIBERO-90"}
SUITE_COLOR = {"libero_spatial": "#4c72b0", "libero_object": "#dd8452", "libero_goal": "#55a868", "libero_10": "#c44e52",
               "libero_90": "#8c8c8c"}

# Tasks our experiments single out (index = position in libero_suite_task_map, 0-based).
# Source: pi0_check/GOAL.md lines 78 and 85 (same split as relayout b0h and the B0 / CF* evaluations).
ROLES = {("libero_spatial", 3): "留出 S1", ("libero_spatial", 8): "留出 S2", ("libero_object", 7): "留出 O1",
         ("libero_object", 5): "留出 O2", ("libero_spatial", 6): "门槛 TS1", ("libero_spatial", 4): "门槛 TS2",
         ("libero_object", 9): "门槛 TO1", ("libero_object", 4): "门槛 TO2"}
ROLE_COLOR = {"留出": "#c0392b", "门槛": "#1f5fa8"}

# Subtask families and colours (same as the 12-03 label report).
FAMILY_COLOR = {"grasp": "#e0a030", "place": "#3366aa", "articulation": "#2e8b57", "implicit": "#8e44ad"}
FAMILY_ZH = {"grasp": "抓取 X", "place": "放置 X 到 Y（On/In）", "articulation": "开关类（Open/Close/TurnOn/TurnOff）",
             "implicit": "隐含步骤（目标里没写的开抽屉）"}
C_TAIL = "#d9d9d9"  # steps after the last subtask (goal already reached)

OBJ_ZH = {
    "akita_black_bowl_1": "黑碗", "akita_black_bowl_2": "黑碗2", "akita_black_bowl_3": "黑碗3", "alphabet_soup_1": "字母汤",
    "basket_1_contain_region": "篮子", "bbq_sauce_1": "烧烤酱", "black_book_1": "黑书", "butter_1": "黄油",
    "butter_2": "黄油2", "chefmate_8_frypan_1": "平底锅", "chocolate_pudding_1": "布丁", "cream_cheese_1": "奶油奶酪",
    "desk_caddy_1_back_contain_region": "收纳盒后格", "desk_caddy_1_front_contain_region": "收纳盒前格",
    "desk_caddy_1_left_contain_region": "收纳盒左格", "desk_caddy_1_right_contain_region": "收纳盒右格",
    "flat_stove_1": "炉子", "flat_stove_1_cook_region": "炉面", "ketchup_1": "番茄酱瓶",
    "kitchen_table_plate_right_region": "盘子右边", "kitchen_table_porcelain_mug_front_region": "白杯前面",
    "living_room_table_plate_left_region": "盘子左边", "living_room_table_plate_right_region": "盘子右边",
    "main_table_stove_front_region": "炉子前方", "microwave_1": "微波炉", "microwave_1_heating_region": "微波炉里",
    "milk_1": "牛奶", "moka_pot_1": "摩卡壶", "moka_pot_2": "摩卡壶2", "new_salad_dressing_1": "沙拉酱",
    "orange_juice_1": "橙汁", "plate_1": "盘子", "plate_2": "盘子2", "porcelain_mug_1": "白杯", "red_coffee_mug_1": "红杯",
    "salad_dressing_1": "沙拉酱", "study_table_desk_caddy_right_region": "收纳盒右边", "tomato_sauce_1": "番茄酱罐",
    "white_bowl_1": "白碗", "white_cabinet_1_bottom_region": "下层抽屉", "white_cabinet_1_top_region": "上层抽屉",
    "white_cabinet_1_top_side": "柜子顶上", "white_yellow_mug_1": "黄白杯", "wine_bottle_1": "酒瓶",
    "wine_rack_1_top_region": "酒架", "wooden_cabinet_1_bottom_region": "下层抽屉", "wooden_cabinet_1_middle_region": "中层抽屉",
    "wooden_cabinet_1_top_region": "上层抽屉", "wooden_cabinet_1_top_side": "柜子顶上",
    "wooden_tray_1_contain_region": "托盘", "wooden_two_layer_shelf_1_bottom_region": "架子下层",
    "wooden_two_layer_shelf_1_top_region": "架子上层", "wooden_two_layer_shelf_1_top_side": "架子顶上",
    "yellow_book_1": "黄书", "yellow_book_2": "黄书2",
}


def obj_zh(name: str) -> str:
    return OBJ_ZH.get(name, name)


def family(sub: dict | str, source: str | None = None) -> str:
    name, src = (sub["name"], sub.get("source")) if isinstance(sub, dict) else (sub, source)
    if src == "implicit":
        return "implicit"
    return {"grasp": "grasp", "on": "place", "in": "place"}.get(name.split()[0], "articulation")


def subtask_zh(name: str) -> str:
    p = name.split()
    if p[0] == "grasp":
        return f"抓{obj_zh(p[1])}"
    if p[0] == "on":
        y = obj_zh(p[2])
        return f"{obj_zh(p[1])}放到{y}" + ("" if y.endswith(("边", "方", "上", "里", "前面")) else "上")
    if p[0] == "in":
        return f"{obj_zh(p[1])}放进{obj_zh(p[2])}"
    return {"open": "打开", "close": "关上", "turnon": "打开", "turnoff": "关掉"}[p[0]] + obj_zh(p[1])


def subtask_short(name: str) -> str:
    """Short form for narrow bars: 抓X / 放X / 开X / 关X (X is the object the subtask acts on)."""
    p = name.split()
    return {"grasp": "抓", "on": "放", "in": "放", "open": "开", "close": "关", "turnon": "开", "turnoff": "关"}[p[0]] + obj_zh(p[1])


def tint(color: str, amount: float) -> tuple:
    """Mix a colour with white; amount 0 = unchanged, 1 = white."""
    r, g, b = mcolors.to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def shade(color: str, amount: float) -> tuple:
    """Mix a colour with black; amount 0 = unchanged, 1 = black."""
    r, g, b = mcolors.to_rgb(color)
    return (r * (1 - amount), g * (1 - amount), b * (1 - amount))


def task_map() -> dict[str, list[str]]:
    return runpy.run_path(str(TASK_MAP))["libero_task_map"]


def scene_code(task: str) -> str:
    """KITCHEN_SCENE10_xxx -> K10, LIVING_ROOM_SCENE2_xxx -> L2, STUDY_SCENE1_xxx -> S1 (LIBERO-10 / LIBERO-90 only)."""
    for pre, code in (("KITCHEN_SCENE", "K"), ("LIVING_ROOM_SCENE", "L"), ("STUDY_SCENE", "St")):
        if task.startswith(pre):
            return code + task[len(pre):].split("_", 1)[0]
    return ""


def setup_mpl():
    font_manager.fontManager.addfont(CJK_FONT)
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", font_manager.FontProperties(fname=CJK_FONT).get_name()],
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    })


def save(fig, name: str, dpi: int = 150, quality: int = 85) -> str:
    """PNG for charts; JPEG for figures made mostly of camera frames, so REPORT_inline.md stays small."""
    FIG.mkdir(parents=True, exist_ok=True)
    kw = {"pil_kwargs": {"quality": quality}} if name.endswith(".jpg") else {}
    fig.savefig(FIG / name, dpi=dpi, bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    if name.endswith(".png"):  # charts: a 128-colour palette looks the same and is about 3x smaller
        from PIL import Image
        im = Image.open(FIG / name).convert("RGB")
        im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(FIG / name, optimize=True)
    return f"figures/{name}"
