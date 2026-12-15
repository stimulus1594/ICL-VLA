"""Where does B0 (pi0.5, instruction only) go on the four held-out LIBERO tasks, and why?

  cd /high_perf_store3/users/fuhu/zero-wam/reports/b0_heldout_20261204
  mkdir -p tmp && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp \
      /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make.py && rm -rf tmp

Reads only:
  object / bowl positions  relayout/data/relayout_v1/task_*/plan.json (settled xy of the 50 demonstrations of each training
                           task) and the held-out tasks' evaluation records (pos_settled of the 50 trials)
  closures and grasps      relayout/outputs/eval/b0h/none/<suite>/task_XX.layout.json (B0), layout_test/outputs/eval/cf_a2/
                           none/... (CF*), relayout/outputs/eval/replay_open/none/... (open-loop replay of the demonstration)
  frames                   the videos/ of the same directories (trial 0 of each cell, one frame per policy step)
Writes numbers.json, figures/*.png, REPORT.md (figures linked) and REPORT_inline.md (figures embedded).
The maps are top views drawn in the camera's orientation (robot at the top, basket / plate side on the left).
"""

from __future__ import annotations

import base64
import collections
import datetime as dt
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as iio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
RL = ZW / "relayout"
HERE = pathlib.Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"

# LIBERO-Object / LIBERO-Spatial task ids of the relayout training tasks (relayout/code/relayout/specs.py)
OBJ_TRAIN = {120: (9, "orange_juice_1"), 121: (4, "ketchup_1"), 122: (1, "cream_cheese_1"), 123: (3, "bbq_sauce_1"),
             124: (0, "alphabet_soup_1"), 126: (2, "salad_dressing_1"), 127: (6, "butter_1"), 129: (8, "chocolate_pudding_1")}
OBJ_HELD = {"O1": (7, "milk_1"), "O2": (5, "tomato_sauce_1")}
SPA_TRAIN = {130: 6, 131: 4, 132: 5, 133: 7, 134: 0, 137: 1, 138: 2, 139: 9}
SPA_HELD = {"S1": 3, "S2": 8}
HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
SPOTS = {"A": (-0.12, -0.24), "B": (0.05, -0.10), "C": (-0.20, -0.08), "D": (-0.15, 0.06), "E": (0.10, -0.20),
         "F": (0.15, 0.03)}
BASKET = (0.0, 0.26)
ZH = {"alphabet_soup_1": "字母汤", "bbq_sauce_1": "烧烤酱", "butter_1": "黄油", "chocolate_pudding_1": "布丁",
      "cream_cheese_1": "奶油奶酪", "ketchup_1": "番茄酱瓶", "milk_1": "牛奶", "orange_juice_1": "橙汁",
      "salad_dressing_1": "沙拉酱", "tomato_sauce_1": "番茄酱罐", "basket_1": "篮子", "akita_black_bowl_1": "目标碗",
      "akita_black_bowl_2": "另一只碗", "cookies_1": "饼干盒", "plate_1": "盘子", "glazed_rim_porcelain_ramekin_1": "小烤碗"}
SPA_ZH = {6: "饼干盒旁边的碗", 4: "柜子上层抽屉里的碗", 5: "小烤碗上的碗", 7: "炉子上的碗", 0: "盘子和小烤碗之间的碗",
          1: "小烤碗旁边的碗", 2: "桌子中间的碗", 9: "木柜上的碗", 3: "饼干盒上的碗", 8: "盘子旁边的碗"}
MODELS = {"b0h": ("B0（只给指令）", RL / "outputs/eval/b0h"), "cf_a2": ("CF*", ZW / "layout_test/outputs/eval/cf_a2"),
          "replay_open": ("开环照抄示范", RL / "outputs/eval/replay_open")}
C_TGT, C_B0, C_OTHER = "#2e8b57", "#cc4444", "#9e9e9e"

font_manager.fontManager.addfont(CJK_FONT)
plt.rcParams.update({
    "font.family": ["DejaVu Sans", font_manager.FontProperties(fname=CJK_FONT).get_name()],
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
})


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def rel(p) -> str:
    return str(pathlib.Path(p).relative_to(ZW))


def P(xy):
    """world (x, y) -> plot (u, v) in the camera's orientation: robot (negative x) at the top, positive y on the left."""
    return -xy[1], -xy[0]


def spot_of(xy) -> tuple[str, float]:
    d = {k: float(np.hypot(xy[0] - v[0], xy[1] - v[1])) for k, v in SPOTS.items()}
    k = min(d, key=d.get)
    return k, d[k]


# ---------------------------------------------------------------------------------------------------- collect
def _median_pos(rows: list[dict]) -> dict:
    xs = collections.defaultdict(list)
    for r in rows:
        for o, xy in r.items():
            xs[o].append(xy[:2])
    return {o: np.median(np.array(v), 0).round(4).tolist() for o, v in xs.items()}


def eval_trials(model: str, key: str) -> list[dict]:
    suite, tid = HELD[key]
    return load(MODELS[model][1] / "none" / suite / f"task_{tid:02d}.layout.json")["trials"]


def collect() -> dict:
    n = {"generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"), "source": {}}
    # LIBERO-Object: the six spots and what stands on them in every task
    obj = {}
    for tid, (sid, tgt) in OBJ_TRAIN.items():
        plan = load(RL / f"data/relayout_v1/task_{tid}/plan.json")
        obj[sid] = {"target": tgt, "held": None, "pos": _median_pos([s["settled_xy"] for s in plan["sources"]]),
                    "prompt": plan["prompt"]}
    for key, (sid, tgt) in OBJ_HELD.items():
        d = load(MODELS["b0h"][1] / "none/libero_object" / f"task_{sid:02d}.layout.json")
        obj[sid] = {"target": tgt, "held": key, "pos": _median_pos([t["pos_settled"] for t in d["trials"]]),
                    "prompt": d["task_name"].replace("_", " ")}
    for sid, o in obj.items():
        o["spots"] = {}
        for name, xy in o["pos"].items():
            if name == "basket_1":
                continue
            k, dd = spot_of(xy)
            assert dd < 0.03, (sid, name, xy, k, dd)
            o["spots"][k] = name
        o["target_spot"] = next(k for k, v in o["spots"].items() if v == o["target"])
    n["object"] = {str(k): v for k, v in sorted(obj.items())}
    occ = collections.defaultdict(set)
    for sid, o in obj.items():
        for k, name in o["spots"].items():
            occ[k].add(name)
    n["spot_objects"] = {k: sorted(v) for k, v in sorted(occ.items())}
    n["trained_targets_at"] = {k: sorted(o["target"] for o in obj.values() if o["held"] is None and o["target_spot"] == k)
                               for k in ("A", "B")}
    # for each held-out Object scene: the training scenes that share an object on the same spot
    n["shared"] = {}
    for key, (sid, _) in OBJ_HELD.items():
        rows = []
        for tsid, o in obj.items():
            if o["held"] is not None:
                continue
            same = [k for k in SPOTS if obj[sid]["spots"].get(k) == o["spots"].get(k)]
            if same:
                rows.append({"task": tsid, "spots": same, "objects": [o["spots"][k] for k in same], "target": o["target"],
                             "target_spot": o["target_spot"]})
        n["shared"][key] = rows
    # LIBERO-Spatial: where the target bowl of every training task stands
    spa = {}
    for tid, sid in SPA_TRAIN.items():
        plan = load(RL / f"data/relayout_v1/task_{tid}/plan.json")
        spa[sid] = {"held": None, "pos": _median_pos([s["settled_xy"] for s in plan["sources"]]), "prompt": plan["prompt"]}
    for key, sid in SPA_HELD.items():
        d = load(MODELS["b0h"][1] / "none/libero_spatial" / f"task_{sid:02d}.layout.json")
        spa[sid] = {"held": key, "pos": _median_pos([t["pos_settled"] for t in d["trials"]]), "prompt": d["task_name"].replace("_", " ")}
    n["spatial"] = {str(k): v for k, v in sorted(spa.items())}
    trained_bowl = {sid: v["pos"]["akita_black_bowl_1"] for sid, v in spa.items() if v["held"] is None}
    n["spatial_check"] = {}
    for key, sid in SPA_HELD.items():
        pos = spa[sid]["pos"]
        out = {}
        for b in ("akita_black_bowl_1", "akita_black_bowl_2"):
            d = {t: float(np.hypot(pos[b][0] - xy[0], pos[b][1] - xy[1])) for t, xy in trained_bowl.items()}
            t = min(d, key=d.get)
            out[b] = {"nearest_trained_target_task": t, "dist_m": d[t]}
        n["spatial_check"][key] = out
    # closures and grasps of the three models on the four held-out tasks (no perturbation)
    n["closures"] = {}
    for m in MODELS:
        for key in HELD:
            tr = eval_trials(m, key)
            near = collections.Counter(t["first_close"]["nearest_object_now"] for t in tr if t["first_close"])
            lifted = collections.Counter(o for t in tr for o in t["lifted"])
            n["closures"][f"{m}|{key}"] = {
                "n": len(tr), "success": sum(bool(t["done"]) for t in tr), "no_close": sum(1 for t in tr if not t["first_close"]),
                "nearest": dict(near), "lifted": dict(lifted),
                "points": [[round(x, 4) for x in t["first_close"]["eef_xyz"][:2]] + [t["first_close"]["nearest_object_now"]]
                           for t in tr if t["first_close"]],
                "target": tr[0]["target"]}
    n["b0_choice"] = {k: max(n["closures"][f"b0h|{k}"]["nearest"].items(), key=lambda kv: kv[1])[0] for k in HELD}
    # a target standing on another object (S1: the bowl on the cookie box) shares its xy; the nearest-object test can name
    # either, so both count as "at the target"
    n["at_target"] = {}
    for key in HELD:
        tr = eval_trials("b0h", key)
        tgt = tr[0]["target"]
        ps = tr[0]["pos_settled"]
        same = [o for o, xyz in ps.items() if o != tgt and np.hypot(xyz[0] - ps[tgt][0], xyz[1] - ps[tgt][1]) < 0.02]
        n["at_target"][key] = [tgt] + same
    n["source"] = {
        "object_train": "relayout/data/relayout_v1/task_{120..129}/plan.json（每个训练任务 50 条示范，物体落稳后的位置）",
        "held_scenes": "relayout/outputs/eval/b0h/none/<suite>/task_XX.layout.json（50 次试验的 pos_settled）",
        "closures": {m: rel(v[1]) + "/none/<suite>/task_XX.layout.json" for m, v in MODELS.items()},
        "videos": {m: rel(v[1]) + "/none/<suite>/videos/task_XX_trial_0_*.mp4" for m, v in MODELS.items()}}
    (HERE / "numbers.json").write_text(json.dumps(n, ensure_ascii=False, indent=1))
    return n


# ---------------------------------------------------------------------------------------------------- drawing
def save(fig, name: str) -> str:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"figures/{name}"


def _table(ax, lim=0.36, xlim=None):
    ax.add_patch(FancyBboxPatch((-lim, -0.3), 2 * lim, 0.6, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#f7f3ec",
                                ec="#d8cfc0", lw=1, zorder=0))
    ax.text(0, 0.335, "机器人在这一侧", ha="center", va="center", fontsize=7.5, color="#888888")
    ax.set_xlim(-(xlim or lim + 0.02), xlim or lim + 0.02)
    ax.set_ylim(-0.32, 0.36)
    ax.set_aspect("equal")
    ax.axis("off")


def _object_scene(ax, o: dict, highlight_spot=None, show_spot_names=True, fs=7.6):
    _table(ax)
    u, v = P(BASKET)
    ax.add_patch(Rectangle((u - 0.05, v - 0.04), 0.1, 0.08, fc="#e9dccb", ec="#8d6e63", lw=1.2, zorder=1))
    ax.text(u, v, "篮子", ha="center", va="center", fontsize=fs, color="#5d4037", zorder=2)
    for k, xy in SPOTS.items():
        u, v = P(xy)
        name = o["spots"].get(k)
        is_t = name == o["target"]
        ring = "#b8860b" if k in ("A", "B") else "#bdbdbd"
        ax.add_patch(Circle((u, v), 0.028, fc="#f6d77a" if is_t else "white", ec=ring, lw=2.0 if k in ("A", "B") else 1.0,
                            zorder=2))
        if highlight_spot and k in highlight_spot:
            ax.add_patch(Circle((u, v), 0.042, fc="none", ec=C_B0, lw=2.0, ls=(0, (3, 2)), zorder=3))
        if show_spot_names:
            ax.text(u, v, k, ha="center", va="center", fontsize=8 if k in ("A", "B") else 7, weight="bold",
                    color="#8a6100" if k in ("A", "B") else "#999999", zorder=4)
        ax.text(u, v - 0.045, ZH.get(name, name), ha="center", va="top", fontsize=fs, zorder=4,
                weight="bold" if is_t else None, color="#222222" if is_t else "#555555")


def fig_object_layout(n: dict) -> str:
    """Ten LIBERO-Object scenes: six fixed spots, targets only on A or B."""
    obj = {int(k): v for k, v in n["object"].items()}
    rows = [[s for s in sorted(obj) if obj[s]["target_spot"] == "A" and obj[s]["held"] is None] + [7],
            [s for s in sorted(obj) if obj[s]["target_spot"] == "B" and obj[s]["held"] is None] + [5]]
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.6))
    for r, sids in enumerate(rows):
        for c, sid in enumerate(sids):
            ax = axes[r, c]
            o = obj[sid]
            _object_scene(ax, o)
            held = o["held"]
            ax.set_title(f"{'留出 ' + held + '：' if held else '训练任务 '}{'' if held else str(sid) + '：'}拿{ZH[o['target']]}",
                         fontsize=10.5, color="#c44e52" if held else "#222222")
            if held:
                ax.add_patch(FancyBboxPatch((-0.372, -0.312), 0.744, 0.668, boxstyle="round,pad=0.005,rounding_size=0.02",
                                            fc="none", ec="#c44e52", lw=2.2, ls=(0, (4, 2)), zorder=5, clip_on=False))
    for r, k in enumerate(("A", "B")):
        axes[r, 0].text(-0.43, 0.0, f"目标在 {k}", rotation=90, ha="center", va="center", fontsize=12, weight="bold",
                        color="#8a6100", transform=axes[r, 0].transData)
    so = n["spot_objects"]
    tt = n["trained_targets_at"]
    fig.suptitle("LIBERO-Object 的 10 个场景：6 个固定位置（A–F）加篮子，目标只会在 A 或 B 上（黄色圆是目标；按相机方向画的俯视示意）",
                 x=0.01, ha="left", fontsize=12.5, weight="bold", y=1.0)
    fig.text(0.01, -0.02,
             f"A 上出现过的物体只有：{'、'.join(ZH[x] for x in so['A'])}；B 上只有：{'、'.join(ZH[x] for x in so['B'])}。"
             f"训练里目标在 A 的是{'、'.join(ZH[x] for x in tt['A'])}，在 B 的是{'、'.join(ZH[x] for x in tt['B'])}。\n"
             "留出的 O1 牛奶在 A，O2 番茄酱罐在 B：位置都是训练里练过的，只是物体换成了没当过目标的那个。",
             fontsize=10, va="top", linespacing=1.6)
    fig.tight_layout()
    return save(fig, "fig1_object_layout.png")


def _scatter_closures(ax, pts, colours, s=22):
    for name, colr in colours.items():
        q = [p for p in pts if (p[2] == name) == (name != "__other__")] if name != "__other__" else \
            [p for p in pts if p[2] not in colours]
        if not q:
            continue
        uv = np.array([P(p[:2]) for p in q])
        ax.scatter(uv[:, 0], uv[:, 1], s=s, marker="x", color=colr, lw=1.4, zorder=6)


def fig_b0_object(n: dict) -> str:
    obj = {int(k): v for k, v in n["object"].items()}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11.2))
    for r, key in enumerate(("O1", "O2")):
        sid = OBJ_HELD[key][0]
        o = obj[sid]
        cl = n["closures"][f"b0h|{key}"]
        choice = n["b0_choice"][key]
        ax = axes[r, 0]
        _object_scene(ax, o)
        other = {c: C_OTHER for c in cl["nearest"] if c not in (choice, o["target"])}
        colours = {choice: C_B0, o["target"]: C_TGT, **other}
        _scatter_closures(ax, cl["points"], colours)
        ax.set_title(f"{key}：指令是\"{o['prompt']}\"\nB0 第一次合夹爪的位置（× 是 50 次试验）", fontsize=10.5)
        ch_spot = next(k for k, v in o["spots"].items() if v == choice)
        ax.text(0.0, -0.36, f"离夹爪最近的是{ZH[choice]}（在 {ch_spot}）：{cl['nearest'][choice]}/{cl['n']}；"
                            f"是{ZH[o['target']]}（目标，在 {o['target_spot']}）：{cl['nearest'].get(o['target'], 0)}/{cl['n']}\n"
                            f"抓起过{ZH[choice]} {cl['lifted'].get(choice, 0)} 次；成功 {cl['success']}/{cl['n']}",
                ha="center", va="top", fontsize=9.5, transform=ax.transData,
                color="#222222", linespacing=1.5)
        # the training scene that shares an object with this one on spot B
        sh = n["shared"][key]
        ax = axes[r, 1]
        if sh:
            s0 = sh[0]
            t = obj[s0["task"]]
            _object_scene(ax, t, highlight_spot=s0["spots"])
            same = "、".join(f"{ZH[x]}在 {k}" for x, k in zip(s0["objects"], s0["spots"]))
            ax.set_title(f"训练任务 {s0['task']}：拿{ZH[t['target']]}（目标在 {t['target_spot']}）\n"
                         f"8 个训练场景里唯一和 {key} 有同一物体在同一位置的：{same}", fontsize=10.5)
        else:
            ax.axis("off")
    handles = [Line2D([], [], marker="x", ls="", color=C_B0, mew=1.6, label="离 B0 去抓的那个物体最近"),
               Line2D([], [], marker="x", ls="", color=C_TGT, mew=1.6, label="离目标最近"),
               Line2D([], [], marker="o", ls="", mfc="#f6d77a", mec="#b8860b", ms=10, label="目标物体"),
               Line2D([], [], marker="o", ls="", mfc="none", mec=C_B0, ms=13, mew=1.6, label="和留出场景相同的位置和物体")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=4)
    return save(fig, "fig2_b0_object.png")


def _spatial_scene(ax, sc: dict, trained: dict, fs=7.8):
    _table(ax, xlim=0.43)
    for sid, xy in trained.items():
        u, v = P(xy)
        ax.plot([u], [v], marker="D", ms=8, mfc="none", mec="#6a4c93", mew=1.8, zorder=8)
        ax.text(u + 0.016, v + 0.016, f"任务 {sid}", fontsize=7.2, color="#6a4c93", zorder=8, weight="bold")
    b1, ck = sc["pos"].get("akita_black_bowl_1"), sc["pos"].get("cookies_1")
    stacked = b1 is not None and ck is not None and np.hypot(b1[0] - ck[0], b1[1] - ck[1]) < 0.02
    order = ("plate_1", "cookies_1", "glazed_rim_porcelain_ramekin_1", "akita_black_bowl_2", "akita_black_bowl_1")
    for name in order:
        xy = sc["pos"].get(name)
        if xy is None:
            continue
        u, v = P(xy)
        if name == "akita_black_bowl_1":
            ax.add_patch(Circle((u, v), 0.03, fc="#f6d77a", ec="#b8860b", lw=1.8, zorder=4))
        elif name == "akita_black_bowl_2":
            ax.add_patch(Circle((u, v), 0.03, fc="#444444", ec="#111111", lw=1.2, zorder=4))
        elif name == "plate_1":
            ax.add_patch(Circle((u, v), 0.05, fc="#f2f2f2", ec="#999999", lw=1.0, zorder=1))
        else:
            ax.add_patch(Rectangle((u - 0.03, v - 0.025), 0.06, 0.05, fc="#e8d9c4" if name == "cookies_1" else "#eeeeee",
                                   ec="#999999", lw=1.0, zorder=1))
        if stacked and name == "cookies_1":
            continue  # labelled with the bowl standing on it
        lab = "目标碗（在饼干盒上）" if stacked and name == "akita_black_bowl_1" else ZH[name]
        dy = -0.05 if name != "plate_1" else -0.065
        ax.text(u, v + dy, lab, ha="center", va="top", fontsize=fs, zorder=5,
                weight="bold" if name.startswith("akita") else None)


def fig_b0_spatial(n: dict) -> str:
    spa = {int(k): v for k, v in n["spatial"].items()}
    trained = {sid: v["pos"]["akita_black_bowl_1"] for sid, v in spa.items() if v["held"] is None}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6))
    for c, key in enumerate(("S1", "S2")):
        sid = SPA_HELD[key]
        sc = spa[sid]
        cl = n["closures"][f"b0h|{key}"]
        ax = axes[c]
        _spatial_scene(ax, sc, trained)
        colours = {"akita_black_bowl_2": C_B0, **{o: C_TGT for o in n["at_target"][key]}}
        _scatter_closures(ax, cl["points"], {**colours, **{k: C_OTHER for k in cl["nearest"] if k not in colours}})
        chk = n["spatial_check"][key]
        o2, o1 = chk["akita_black_bowl_2"], chk["akita_black_bowl_1"]
        ax.set_title(f"{key}：指令是\"{sc['prompt']}\"", fontsize=10.5)
        ax.text(0.0, -0.36,
                f"B0 第一次合夹爪时离另一只碗最近 {cl['nearest'].get('akita_black_bowl_2', 0)}/{cl['n']}，在目标碗处 "
                f"{sum(cl['nearest'].get(o, 0) for o in n['at_target'][key])}/{cl['n']}；成功 {cl['success']}/{cl['n']}\n"
                f"另一只碗所在的位置，正是训练任务 {o2['nearest_trained_target_task']}（{SPA_ZH[o2['nearest_trained_target_task']]}）"
                f"的目标碗位置（相距 {100 * o2['dist_m']:.1f} cm）\n"
                f"目标碗的位置离最近的训练目标位置也有 {100 * o1['dist_m']:.1f} cm（任务 {o1['nearest_trained_target_task']}）",
                ha="center", va="top", fontsize=9.3, transform=ax.transData, linespacing=1.55)
    handles = [Line2D([], [], marker="o", ls="", mfc="#f6d77a", mec="#b8860b", ms=10, label="目标碗"),
               Line2D([], [], marker="o", ls="", mfc="#444444", mec="#111111", ms=10, label="另一只碗"),
               Line2D([], [], marker="D", ls="", mfc="white", mec="#6a4c93", ms=8, label="8 个训练任务里目标碗的位置"),
               Line2D([], [], marker="x", ls="", color=C_B0, mew=1.6, label="B0 合夹爪处，离另一只碗最近"),
               Line2D([], [], marker="x", ls="", color=C_TGT, mew=1.6, label="B0 合夹爪处，在目标碗处")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=9.3)
    fig.suptitle("LIBERO-Spatial：两只碗长得一样，B0 去抓的是放在「训练里目标碗待过的位置」上的那只", x=0.01, ha="left",
                 fontsize=12.5, weight="bold", y=1.09)
    fig.tight_layout()
    return save(fig, "fig3_b0_spatial.png")


def _video(model: str, key: str):
    suite, tid = HELD[key]
    vids = sorted((MODELS[model][1] / "none" / suite / "videos").glob(f"task_{tid:02d}_trial_0_*.mp4"))
    return iio.mimread(vids[0], memtest=False)


def fig_frames(n: dict) -> str:
    keys = ("O1", "O2", "S1", "S2")
    fig = plt.figure(figsize=(12.6, 3.55 * len(keys)))
    gsx = fig.add_gridspec(len(keys), 4, left=0.08, right=0.99, top=0.95, bottom=0.03, hspace=0.42, wspace=0.04)
    axes = np.array([[fig.add_subplot(gsx[r, c]) for c in range(4)] for r in range(len(keys))])
    for r, key in enumerate(keys):
        fr = _video("b0h", key)
        t0 = eval_trials("b0h", key)[0]
        fc = t0["first_close"]
        k = min(fc["step"], len(fr) - 1) if fc else len(fr) - 1
        picks = [(0, "开始"), (k, "第一次合夹爪"), (min(k + 30, len(fr) - 1), "再过 30 步"), (len(fr) - 1, "最后一帧")]
        for c, (i, lab) in enumerate(picks):
            ax = axes[r, c]
            ax.imshow(fr[i])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(C_TGT if t0["done"] else C_B0)
                sp.set_linewidth(2)
            ax.set_title(f"{lab}（第 {i} 步）", fontsize=9)
        near = ZH.get(fc["nearest_object_now"], fc["nearest_object_now"]) if fc else "没有合夹爪"
        lifted = "、".join(ZH.get(o, o) for o in t0["lifted"]) or "没有"
        tgt = ZH.get(t0["target"], t0["target"]).replace("目标碗", "目标碗")
        axes[r, 0].set_ylabel(f"{key}：拿{tgt if key[0] == 'O' else SPA_ZH[HELD[key][1]]}\n{'成功' if t0['done'] else '失败'}",
                              fontsize=10, weight="bold")
        pos0, pos3 = axes[r, 0].get_position(), axes[r, 3].get_position()
        fig.text((pos0.x0 + pos3.x1) / 2, pos0.y0 - 0.006, f"第一次合夹爪时离夹爪最近：{near}；整次试验抓起过：{lifted}",
                 ha="center", va="top", fontsize=9.5)
    fig.suptitle("B0 在 4 个留出任务上的第 0 次试验（边框红 = 失败，绿 = 成功；录像只存了每格的第 0 次）", x=0.01, y=0.99,
                 ha="left", fontsize=12, weight="bold")
    return save(fig, "fig4_b0_frames.png")


def fig_compare(n: dict) -> str:
    keys = ("O1", "O2", "S1", "S2")
    fig, ax = plt.subplots(figsize=(13, 5.2))
    y = 0
    yt, yl = [], []
    for key in keys:
        for m in MODELS:
            cl = n["closures"][f"{m}|{key}"]
            ch = n["b0_choice"][key]
            a = sum(cl["nearest"].get(o, 0) for o in n["at_target"][key])
            b = cl["nearest"].get(ch, 0)
            c = cl["n"] - a - b
            ax.barh(y, a, color=C_TGT, height=0.72)
            ax.barh(y, b, left=a, color=C_B0, height=0.72)
            ax.barh(y, c, left=a + b, color=C_OTHER, height=0.72)
            for x0, w, lab in ((0, a, a), (a, b, b), (a + b, c, c)):
                if w >= 4:
                    ax.text(x0 + w / 2, y, str(lab), ha="center", va="center", fontsize=8.5, color="white", weight="bold")
            ax.text(cl["n"] + 0.8, y, f"成功 {cl['success']}/{cl['n']}", va="center", fontsize=8.8)
            yt.append(y)
            yl.append(f"{key}  {MODELS[m][0]}")
            y -= 1
        y -= 0.6
    ax.set_yticks(yt, yl, fontsize=9)
    ax.set_xlim(0, 60)
    ax.set_xlabel("50 次试验里，第一次合夹爪时离夹爪最近的是哪个物体")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C_TGT, label="目标处（S1 的目标碗放在饼干盒上，离饼干盒最近也算）"),
                       Patch(color=C_B0, label="B0 常去抓的那个：O1 奶油奶酪、O2 牛奶、S1/S2 另一只碗"),
                       Patch(color=C_OTHER, label="其他 / 没合夹爪")], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3,
              frameon=False, fontsize=8.8)
    ax.set_title("同样的场景、同样的初始状态：B0 去训练里的目标位置，CF* 和开环照抄示范去示范里的目标位置", loc="left", pad=28)
    fig.tight_layout()
    return save(fig, "fig5_compare.png")


# ---------------------------------------------------------------------------------------------------- report
def report_md(n: dict, F: dict) -> str:
    obj = {int(k): v for k, v in n["object"].items()}
    so, tt = n["spot_objects"], n["trained_targets_at"]
    cl = n["closures"]
    o1, o2 = obj[7], obj[5]
    c1, c2 = cl["b0h|O1"], cl["b0h|O2"]
    s1, s2 = cl["b0h|S1"], cl["b0h|S2"]
    sh1, sh2 = n["shared"]["O1"][0], n["shared"]["O2"][0]
    chk = n["spatial_check"]

    def zh(x):
        return ZH.get(x, x)

    def nearest(m, key, obj_name):
        return cl[f"{m}|{key}"]["nearest"].get(obj_name, 0)

    rows = []
    for key in ("O1", "O2", "S1", "S2"):
        ch = n["b0_choice"][key]
        rows.append(f"| {key} | " + " | ".join(
            f"{sum(nearest(m, key, o) for o in n['at_target'][key])} / {nearest(m, key, ch)} / {cl[f'{m}|{key}']['success']}"
            for m in MODELS) + " |")
    return f"""# B0 在 4 个留出任务上去了哪里（{n['generated_at_utc']} UTC）

本文件由 `src/make.py` 生成，数字都从第 6 节列出的文件里读出来。图在 `figures/` 里；只能拿到一个文件时看 `REPORT_inline.md`。

**一句话**：B0 没有把指令里没见过的物体名对应到画面里的那个物体上。它在场景里找"训练时当过目标的东西或位置"，然后做训练里练过的那套动作。Object 任务上它去了另一个目标点位，Spatial 任务上它拿了另一只碗。CF* 和开环照抄示范之所以能成功，是因为示范的轨迹本来就去对的位置。

这里的 B0 是只给指令的 π0.5（`contextflow_pi05/outputs/checkpoints/b0/run/29999`），用 relayout 的评测协议在 4 个留出任务上各跑 50 次（初始状态 0–49，带颜色修正），合计成功 {sum(cl[f'b0h|{k}']['success'] for k in HELD)}/200。

## 1. LIBERO-Object 的场景结构

![LIBERO-Object 的 10 个场景](F1)

- 10 个 Object 任务的场景，物体都放在同样 6 个位置上（图里的 A–F），篮子永远在同一处。不同任务之间只是哪个物体放在哪个位置不同。
- **目标只会在 A 或 B 上。** A 上出现过的物体只有{'、'.join(zh(x) for x in so['A'])}；B 上只有{'、'.join(zh(x) for x in so['B'])}。训练任务里，目标在 A 的是{'、'.join(zh(x) for x in tt['A'])}，在 B 的是{'、'.join(zh(x) for x in tt['B'])}。
- 留出的 O1 牛奶在 A，O2 番茄酱罐在 B。位置都是训练里练过的，动作上只需要"选 A 还是选 B"，再做练过的那套抓取和放进篮子。难点全在于认出指令说的是哪个物体。

## 2. Object 任务：B0 选错了点位

![B0 在 O1、O2 上第一次合夹爪的位置](F2)

- **O1（"拿牛奶"）**：牛奶在 A，奶油奶酪在 B。B0 第一次合夹爪时，离夹爪最近的是奶油奶酪 {c1['nearest'].get('cream_cheese_1', 0)}/{c1['n']} 次，抓起奶油奶酪 {c1['lifted'].get('cream_cheese_1', 0)} 次，成功 {c1['success']}/{c1['n']}。
  - 奶油奶酪是训练任务 {sh1['task']} 的目标，在那个场景里它也正好在 B。8 个训练场景里，和 O1 有"同一物体在同一位置"的只有这一处（右图虚线圈）。
  - 也就是说，B0 认出了一个训练里当过目标的物体，就去做那个训练任务，没有理会指令里的"milk"。
- **O2（"拿番茄酱"）**：番茄酱罐在 B，牛奶在 A，两个在 Object 训练任务里都没当过目标。LIBERO-10 里有一个训练任务要拿番茄酱罐，但场景完全不同；去掉这个任务重训的 B0-strict 在 O2 上是 0/50（`contextflow_pi05/outputs/report/REPORT.md` 第 6 节）。B0 离牛奶最近 {c2['nearest'].get('milk_1', 0)}/{c2['n']} 次，抓起牛奶 {c2['lifted'].get('milk_1', 0)} 次，成功 {c2['success']}/{c2['n']}。
  - 和 O2 有同一物体在同一位置的训练场景，只有任务 {sh2['task']}：那里 B 上也是番茄酱罐，目标{zh(obj[sh2['task']]['target'])}在 {obj[sh2['task']]['target_spot']}。B0 去了 A，和那个任务的做法一致。这一条只是和数据吻合的猜测，没有单独验证。
- 两个任务里，指令中新物体的名字（milk、tomato sauce）都没有让 B0 去对的位置。

## 3. Spatial 任务：B0 拿了另一只碗

![B0 在 S1、S2 上第一次合夹爪的位置](F3)

- Spatial 任务里两只黑碗长得完全一样，指令靠位置关系说明拿哪只（"饼干盒上的"、"盘子旁边的"）。
- **S1（"饼干盒上的碗"）**：B0 合夹爪时离另一只碗最近 {s1['nearest'].get('akita_black_bowl_2', 0)}/{s1['n']} 次，在目标碗处 {sum(s1['nearest'].get(o, 0) for o in n['at_target']['S1'])}/{s1['n']} 次，成功 {s1['success']}/{s1['n']}。另一只碗所在的位置，和训练任务 {chk['S1']['akita_black_bowl_2']['nearest_trained_target_task']}（{SPA_ZH[chk['S1']['akita_black_bowl_2']['nearest_trained_target_task']]}）的目标碗只差 {100 * chk['S1']['akita_black_bowl_2']['dist_m']:.1f} cm；而目标碗所在的位置，离最近的训练目标位置有 {100 * chk['S1']['akita_black_bowl_1']['dist_m']:.1f} cm。
- **S2（"盘子旁边的碗"）**：离另一只碗最近 {s2['nearest'].get('akita_black_bowl_2', 0)}/{s2['n']} 次，在目标碗处 {sum(s2['nearest'].get(o, 0) for o in n['at_target']['S2'])}/{s2['n']} 次，成功 {s2['success']}/{s2['n']}。另一只碗的位置和训练任务 {chk['S2']['akita_black_bowl_2']['nearest_trained_target_task']}（{SPA_ZH[chk['S2']['akita_black_bowl_2']['nearest_trained_target_task']]}）的目标碗只差 {100 * chk['S2']['akita_black_bowl_2']['dist_m']:.1f} cm；目标碗离最近的训练目标位置 {100 * chk['S2']['akita_black_bowl_1']['dist_m']:.1f} cm。
- 和 Object 一样：B0 去抓的是放在"训练里目标待过的位置"上的那只碗，没有按指令里的位置关系选。

## 4. 画面

![B0 第 0 次试验的画面](F4)

每个留出任务的第 0 次试验（录像只存了第 0 次）。O1、O2、S1 的第 0 次是典型情况；S2 的第 0 次碰巧是成功的 {s2['success']} 次之一，拿的是目标碗。

## 5. 对比：CF* 和开环照抄示范去了哪里

![三个做法第一次合夹爪时离谁最近](F5)

每格是"第一次合夹爪在目标处 / 离 B0 常去抓的那个最近 / 成功"，各 50 次。S1 的目标碗放在饼干盒上，两者位置重合，离饼干盒最近也算在目标处。

| 任务 | {' | '.join(v[0] for v in MODELS.values())} |
| --- | --- | --- | --- |
{chr(10).join(rows)}

- CF* 和开环照抄示范在同样的场景里去的是目标。原因很简单：给它们的示范就是这个任务的，示范的轨迹本来就去目标所在的点位，照着走就到了。
- 所以在这套评测里，"读懂了示范里的任务"和"照着示范的轨迹走"分不开：4 个任务合计，CF* 是 {sum(cl[f'cf_a2|{k}']['success'] for k in HELD)}/200，开环照抄是 {sum(cl[f'replay_open|{k}']['success'] for k in HELD)}/200。B0 没有示范可照抄，只能靠指令，而它读不懂没见过的物体名。
- 这也说明了为什么后来要加挪动和交换：把物体挪开以后，照抄轨迹就到不了目标了。

## 6. 数字来源

| 内容 | 文件 |
| --- | --- |
| 训练任务的物体位置 | {n['source']['object_train']} |
| 留出任务的物体位置 | {n['source']['held_scenes']} |
| 第一次合夹爪的位置、离谁最近、抓起过什么、成败 | {'；'.join(f"{MODELS[m][0]}：`{v}`" for m, v in n['source']['closures'].items())} |
| 画面 | `{n['source']['videos']['b0h']}` |
"""


def inline_md(md: str) -> str:
    refs = {}

    def ref(m):
        key = m.group(2).rsplit("/", 1)[-1].rsplit(".", 1)[0]
        refs[key] = m.group(2)
        return f"![{m.group(1)}][{key}]"

    body = re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.png)\)", ref, md)
    defs = [f"[{k}]: data:image/png;base64,{base64.b64encode((HERE / v).read_bytes()).decode()}" for k, v in refs.items()]
    return body.rstrip() + "\n\n" + "\n\n".join(defs) + "\n"


def main():
    n = collect()
    F = {"F1": fig_object_layout(n), "F2": fig_b0_object(n), "F3": fig_b0_spatial(n), "F4": fig_frames(n), "F5": fig_compare(n)}
    md = report_md(n, F)
    for k, v in F.items():
        md = md.replace(f"]({k})", f"]({v})")
    (HERE / "REPORT.md").write_text(md)
    (HERE / "REPORT_inline.md").write_text(inline_md(md))
    print("REPORT.md, REPORT_inline.md,", len(F), "figures")


if __name__ == "__main__":
    main()
