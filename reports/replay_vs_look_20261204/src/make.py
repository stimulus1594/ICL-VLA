"""Figures: does the model copy the demonstration's actions or look at the scene? (CF* vs the relayout models)

  cd /high_perf_store3/users/fuhu/zero-wam/reports/replay_vs_look_20261204
  mkdir -p tmp && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp \
      /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make.py && rm -rf tmp

Reads only (result files of demo_swap, layout_test and relayout, the evaluation videos and training logs); writes
numbers.json, figures/*.png, REPORT.md (figures linked) and REPORT_inline.md (figures embedded) into this directory.
Every number in the text is formatted from numbers.json.
"""

from __future__ import annotations

import base64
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

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
HERE = pathlib.Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
LT_EVAL = ZW / "layout_test/outputs/eval"
RL_EVAL = ZW / "relayout/outputs/eval"
SWAP = ZW / "demo_swap/outputs/report/numbers.json"
TABLES = ZW / "relayout/outputs/report/layout_tables.json"
NOVEL = ZW / "relayout/outputs/report/novel_tables.json"
LOGS = {"cf_a2": ZW / "contextflow_pi05/logs/train_cf_a2.log", "rl_cpl": ZW / "relayout/logs/train_rl_cpl.log",
        "rl_dec": ZW / "relayout/logs/train_rl_dec.log"}
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"

TASKS = {"TO1": ("libero_object", 9), "TO2": ("libero_object", 4),
         "S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
GROUPS = {"train": ("TO1", "TO2"), "held": ("S1", "S2", "O1", "O2")}
# model -> (label, colour); CF* was evaluated by layout_test, the others by relayout (same protocol, same init states)
MODELS = {"replay_open": ("开环重放（不用模型，\n照着示范的动作执行）", "#8c8c8c"), "cf_a2": ("CF*（复现的 ContextFlow）", "#4c72b0"),
          "rl_cpl": ("耦合配对 rl_cpl", "#dd8452"), "rl_dec": ("解耦配对 rl_dec", "#c44e52"),
          "rl_mate_held_shf": ("rl_mate_held_shf（解耦 +\n身份组、留出线索、打乱场景）", "#2e8b57")}
CONDS = [("all_task", "本任务示范"), ("img_mm", "只换画面"), ("state_mm", "只换状态"), ("act_mm", "只换动作"),
         ("state_act_mm", "换状态和动作"), ("all_mm", "三样全换")]
NAMES = {"akita_black_bowl_1": "碗", "akita_black_bowl_2": "另一只碗", "glazed_rim_porcelain_ramekin_1": "小烤碗",
         "cookies_1": "饼干盒", "plate_1": "盘子", "milk_1": "牛奶", "cream_cheese_1": "奶油奶酪", "tomato_sauce_1": "番茄酱罐",
         "butter_1": "黄油", "orange_juice_1": "橙汁", "ketchup_1": "番茄酱瓶", "bbq_sauce_1": "烧烤酱",
         "salad_dressing_1": "沙拉酱", "alphabet_soup_1": "字母汤", "chocolate_pudding_1": "巧克力布丁", "basket_1": "篮子"}
C_OK, C_FAIL = "#2e8b57", "#cc4444"

font_manager.fontManager.addfont(CJK_FONT)
plt.rcParams.update({
    "font.family": ["DejaVu Sans", font_manager.FontProperties(fname=CJK_FONT).get_name()],
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
})


def rel(p) -> str:
    return str(pathlib.Path(p).relative_to(ZW))


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def eval_dir(model: str, perturb: str, suite: str) -> pathlib.Path:
    return (LT_EVAL if model == "cf_a2" else RL_EVAL) / model / perturb / suite


# ---------------------------------------------------------------------------------------------------- collect
def trials(model: str, perturb: str, key: str) -> list[dict]:
    """Per trial: success, first gripper closure in the frame of the displacement (old target position = (0, 0),
    new = (1, 0), unit = the displacement), its distances to the old and new position, the lifted objects."""
    suite, tid = TASKS[key]
    f = eval_dir(model, perturb, suite) / f"task_{tid:02d}.layout.json"
    out = []
    for t in load(f)["trials"]:
        fc = t.get("first_close")
        row = {"task": key, "init": t["init_state"], "success": bool(t.get("done")), "lifted": t.get("lifted", []),
               "close": None, "n_close": t.get("num_close_events"), "steps": t.get("policy_steps")}
        old, new = np.array(t["target_xy_old"]), np.array(t["target_xy_new"])
        d = new - old
        L = float(np.linalg.norm(d))
        if fc and L > 0:
            e = d / L
            p = np.array(fc["eef_xyz"][:2]) - old
            row["close"] = {"u": float(p @ e / L), "v": float(p @ np.array([-e[1], e[0]]) / L), "step": fc["step"],
                            "d_old": fc["dist_target_old"], "d_new": fc["dist_target_new"],
                            "nearest": fc["nearest_object_now"]}
        out.append(row)
    return out


def losses(path) -> list[tuple[int, float]]:
    pat = re.compile(r"^Step (\d+): (.*)$")
    rows = []
    for line in pathlib.Path(path).read_text(errors="replace").replace("\r", "\n").split("\n"):
        m = pat.match(line)
        if m:
            kv = dict(x.split("=", 1) for x in m.group(2).split(", ") if "=" in x)
            if "loss" in kv:
                rows.append((int(m.group(1)), float(kv["loss"])))
    return rows


def collect() -> dict:
    sw = load(SWAP)
    lt = load(TABLES)
    tab, paired = lt["tables"], lt["paired"]
    n = {"generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
         "source": {"demo_swap": rel(SWAP), "tables": rel(TABLES),
                    "trials": "layout_test/outputs/eval/cf_a2/<perturb>/<suite>/task_XX.layout.json；"
                              "relayout/outputs/eval/<model>/<perturb>/<suite>/task_XX.layout.json",
                    "videos": "同上目录下 videos/task_XX_trial_0_*.mp4（每格第 0 次试验的录像，每个策略步一帧）",
                    "loss": {m: rel(p) for m, p in LOGS.items()}}}
    # 1. demo_swap: which part of the demonstration matters
    cl = sw["closed_loop"]
    n["swap"] = {m: {c: {"k": cl[m][c]["total"]["success"], "n": cl[m][c]["total"]["n"],
                         "other": cl[m][c]["total"]["other_success"]} for c, _ in CONDS} for m in ("cf_a2", "cf_a2_demo_siglip")}
    n["swap_p"] = {m: {c: sw["mcnemar"][m][f"{c} vs all_task"]["p"] for c, _ in CONDS if c != "all_task"}
                   for m in ("cf_a2", "cf_a2_demo_siglip")}
    lifted = sw["lifted_objects"]["cf_a2"]
    n["swap_lifted"] = {}
    for k in ("S1", "S2", "O1", "O2"):
        own = max(lifted["all_task"][k].items(), key=lambda kv: kv[1])
        act = max(lifted["act_mm"][k].items(), key=lambda kv: kv[1])
        dist = sw["layout"][k]["distance_m"]
        n["swap_lifted"][k] = {"own": own, "act": act, "act_dist_to_paired_target_m": dist.get(act[0]),
                               "paired_target": sw["layout"][k]["paired_target"]}
    # 2. where the gripper closes after a 10 cm shift
    n["shift10"] = {}
    for m in MODELS:
        for g, keys in GROUPS.items():
            rows = [r for k in keys for r in trials(m, "shift10", k)]
            cl_ = [r for r in rows if r["close"]]
            n["shift10"][f"{m}|{g}"] = {
                "n": len(rows), "success": sum(r["success"] for r in rows), "no_close": len(rows) - len(cl_),
                "nearer_new": sum(r["close"]["d_new"] < r["close"]["d_old"] for r in cl_),
                "within_3cm_old": sum(r["close"]["d_old"] < 0.03 for r in cl_),
                "within_3cm_new": sum(r["close"]["d_new"] < 0.03 for r in cl_),
                "points": [[round(r["close"]["u"], 3), round(r["close"]["v"], 3), int(r["success"])] for r in cl_]}
    n["tables"] = {f"{m}|{g}|{p}": {"k": tab[f"{m}|{g}|{p}"]["success"], "n": tab[f"{m}|{g}|{p}"]["n"]}
                   for m in MODELS for g in GROUPS for p in ("none", "shift10") if f"{m}|{g}|{p}" in tab}
    n["lost_old"] = {f"{m}|{g}": {"lost_old": tab[f"{m}|{g}|shift10"]["lost_old"], "none_success": tab[f"{m}|{g}|shift10"]["none_success"]}
                     for m in ("cf_a2", "rl_cpl", "rl_dec", "rl_mate_held_shf") for g in GROUPS}
    n["paired"] = {k: paired[k] for k in ("cf_a2|rl_cpl|train|shift10", "rl_cpl|rl_dec|train|shift10")}
    n["rl_dec_shift10_lifted"] = {}
    for k in ("O1", "O2"):
        cnt = {}
        for r in trials("rl_dec", "shift10", k):
            for o in r["lifted"]:
                cnt[o] = cnt.get(o, 0) + 1
        n["rl_dec_shift10_lifted"][k] = sorted(cnt.items(), key=lambda kv: -kv[1])[0]
    nt = load(NOVEL)["tables"]
    n["novel"] = {f"{m}|{pt}": {"k": nt[f"{m}|all|{pt}"]["success"], "n": nt[f"{m}|all|{pt}"]["n"]}
                  for m in ("cf_a2", "rl_mate_held_shf") for pt in ("none", "shift10")}
    n["source"]["novel"] = rel(NOVEL)
    # 3. frames of trial 0
    n["frames"] = {}
    for key, models in (("TO2", ("replay_open", "cf_a2", "rl_cpl", "rl_dec")), ("O1", ("cf_a2", "rl_dec", "rl_mate_held_shf"))):
        rows = {}
        for m in models:
            t0 = trials(m, "shift10", key)[0]
            rows[m] = {"success": t0["success"], "close": t0["close"], "lifted": t0["lifted"], "n_close": t0["n_close"],
                       "steps": t0["steps"]}
        n["frames"][key] = rows
    # 4. losses (same data for rl_cpl and rl_dec) and whether rl_dec still reads the demonstration
    n["loss"] = {}
    for m, p in LOGS.items():
        rows = losses(p)
        last = [v for s, v in rows if s >= 18000]
        n["loss"][m] = {"curve": rows, "mean_18k_20k": float(np.mean(last))}
    n["rl_dec_demo"] = {c: {"k": tab[f"{m}|held|none"]["success"], "n": tab[f"{m}|held|none"]["n"],
                            "per_task": tab[f"{m}|held|none"]["per_task"]}
                        for c, m in (("c1", "rl_dec"), ("c2", "rl_dec_c2"), ("c3", "rl_dec_c3"))}
    c3 = {}
    for k in ("S1", "S2"):
        rows = trials("rl_dec_c3", "none", k)
        cnt = {}
        for r in rows:
            for o in r["lifted"]:
                cnt[o] = cnt.get(o, 0) + 1
        c3[k] = sorted(cnt.items(), key=lambda kv: -kv[1])[:2]
    n["rl_dec_c3_lifted"] = c3
    (HERE / "numbers.json").write_text(json.dumps(n, ensure_ascii=False, indent=1))
    return n


# ---------------------------------------------------------------------------------------------------- figures
def save(fig, name: str) -> str:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"figures/{name}"


def fig_swap(n: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    xs = np.arange(len(CONDS))
    for i, (m, lab, col) in enumerate((("cf_a2", "CF*", "#4c72b0"), ("cf_a2_demo_siglip", "CF*+DS（示范单独编码）", "#8fb3de"))):
        v = [n["swap"][m][c]["k"] for c, _ in CONDS]
        ax.bar(xs + (i - 0.5) * 0.38, v, 0.36, color=col, label=lab)
        for x, y in zip(xs + (i - 0.5) * 0.38, v):
            ax.text(x, y + 2, str(y), ha="center", fontsize=8.5)
    ax.set_xticks(xs, [lab for _, lab in CONDS])
    ax.set_ylabel("4 个留出任务合计成功 / 200")
    ax.set_ylim(0, 195)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.axvspan(2.5, 5.5, color="#fbe9e7", zorder=0)
    ax.text(4.0, 120, "这三组里示范的动作\n换成了配对任务的", ha="center", fontsize=9.5, color="#b23b3b")
    ax.set_title("(a) 把示范的某一部分换成配对任务的：换动作就失败，换画面几乎不变", loc="left")
    ax = axes[1]
    keys = ["S1", "S2", "O1", "O2"]
    sl = n["swap_lifted"]
    near = [k for k in keys if sl[k]["act_dist_to_paired_target_m"] is not None and sl[k]["act_dist_to_paired_target_m"] < 0.02]
    own = [sl[k]["own"][1] for k in keys]
    act = [sl[k]["act"][1] for k in keys]
    xs = np.arange(4)
    ax.bar(xs - 0.2, own, 0.38, color="#4c72b0", label="本任务示范：抓起最多的物体")
    ax.bar(xs + 0.2, act, 0.38, color="#dd8452", label="只换动作：抓起最多的物体")
    for x, k in zip(xs, keys):
        ax.text(x - 0.2, sl[k]["own"][1] + 1, f"{NAMES.get(sl[k]['own'][0], sl[k]['own'][0])}\n{sl[k]['own'][1]}", ha="center",
                fontsize=8.5, va="bottom")
        ax.text(x + 0.2, sl[k]["act"][1] + 1, f"{NAMES.get(sl[k]['act'][0], sl[k]['act'][0])}\n{sl[k]['act'][1]}",
                ha="center", fontsize=8.5, va="bottom", color="#a0522d")
    if near:
        dmax = max(sl[k]["act_dist_to_paired_target_m"] for k in near)
        ax.text(0.99, 0.97, f"{'、'.join(near)}：只换动作时抓起的物体，\n离配对任务示范里目标的位置不到 {100 * dmax + 0.05:.1f} cm",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#a0522d",
                bbox=dict(boxstyle="round", fc="#fdf3ec", ec="#e0b090"))
    ax.set_xticks(xs, keys)
    ax.set_ylabel("抓起这个物体的试验数 / 50")
    ax.set_ylim(0, 82)
    ax.legend(frameon=False, loc="upper left", fontsize=8.2)
    ax.set_title(f"(b) CF* 只换动作以后抓别的东西；{'、'.join(near)} 抓的正是配对任务示范里目标位置上的物体", loc="left",
                 fontsize=10)
    fig.tight_layout()
    return save(fig, "fig1_demo_swap.png")


def fig_close(n: dict) -> str:
    models = list(MODELS)
    fig, axes = plt.subplots(2, len(models), figsize=(18, 7.4), sharex=True, sharey=True)
    lim_u, lim_v = (-1.3, 2.3), (-1.3, 1.3)
    for r, (g, glab) in enumerate((("train", "训练任务 TO1、TO2\n（各 50 个初始状态）"), ("held", "留出任务 S1、S2、O1、O2\n（各 50 个初始状态）"))):
        for c, m in enumerate(models):
            ax = axes[r, c]
            s = n["shift10"][f"{m}|{g}"]
            pts = np.array(s["points"]) if s["points"] else np.zeros((0, 3))
            ax.add_patch(plt.Circle((0, 0), 0.3, fc="none", ec="#555555", ls=(0, (3, 2)), lw=1.3))
            ax.add_patch(plt.Circle((1, 0), 0.3, fc="#f6e7c8", ec="#b8860b", lw=1.3, zorder=0))
            ax.annotate("", xy=(0.72, 0), xytext=(0.28, 0), arrowprops=dict(arrowstyle="->", color="#999999", lw=1.2))
            ax.text(0, -0.42, "老位置", ha="center", va="top", fontsize=8.5, color="#555555")
            ax.text(1, -0.42, "新位置", ha="center", va="top", fontsize=8.5, color="#b8860b")
            u = np.clip(pts[:, 0], lim_u[0] + 0.05, lim_u[1] - 0.05)
            v = np.clip(pts[:, 1], lim_v[0] + 0.05, lim_v[1] - 0.05)
            ok = pts[:, 2] > 0
            ax.scatter(u[~ok], v[~ok], s=16, marker="x", color=C_FAIL, lw=1.1, label="失败", zorder=3)
            ax.scatter(u[ok], v[ok], s=16, color=C_OK, alpha=0.8, label="成功", zorder=4)
            ax.set_xlim(*lim_u)
            ax.set_ylim(*lim_v)
            ax.set_aspect("equal")
            ax.grid(color="#eeeeee", lw=0.8)
            ax.set_title(f"成功 {s['success']}/{s['n']}；离新位置更近 {s['nearer_new']}/{s['n'] - s['no_close']}", fontsize=9.5,
                         loc="left")
            if r == 0:
                ax.text(0.5, 1.2, MODELS[m][0], transform=ax.transAxes, ha="center", va="bottom", fontsize=10.5,
                        weight="bold", color=MODELS[m][1])
            if c == 0:
                ax.set_ylabel(glab + "\n\n垂直于挪动方向", fontsize=9.5)
            if r == 1:
                ax.set_xlabel("沿挪动方向（1 = 挪了 10 cm）")
    handles = [Line2D([], [], marker="o", ls="", color=C_OK, label="这次成功"),
               Line2D([], [], marker="x", ls="", color=C_FAIL, label="这次失败")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("目标挪 10 cm 以后，夹爪第一次合上的位置（每个点是一次试验；画框外的点贴在边上）", x=0.01, ha="left", y=1.0,
                 fontsize=12, weight="bold")
    fig.tight_layout()
    return save(fig, "fig2_where_close.png")


def _video(model: str, perturb: str, key: str):
    suite, tid = TASKS[key]
    vids = sorted((eval_dir(model, perturb, suite) / "videos").glob(f"task_{tid:02d}_trial_0_*.mp4"))
    return iio.mimread(vids[0], memtest=False)


def fig_frames(n: dict, key: str, name: str, title: str) -> str:
    rows = n["frames"][key]
    models = list(rows)
    none0 = _video("cf_a2", "none", key)[0].astype(float)
    shift0 = _video("cf_a2", "shift10", key)[0].astype(float)
    H = 3.25 * (len(models) + 1)
    fig, axes = plt.subplots(len(models) + 1, 3, figsize=(10.2, H))
    scene = [(none0, "不挪（原来的摆放）"), (shift0, "挪 10 cm 以后（试验开始时）"),
             (0.5 * none0 + 0.5 * shift0, "两张叠在一起：虚影是原来的位置")]
    for j, (im, t) in enumerate(scene):
        ax = axes[0, j]
        ax.imshow(np.clip(im, 0, 255).astype(np.uint8))
        ax.set_title(t, fontsize=9.5)
        ax.axis("off")
    for i, m in enumerate(models, start=1):
        fr = _video(m, "shift10", key)
        info = rows[m]
        k = min(info["close"]["step"], len(fr) - 1) if info["close"] else len(fr) - 1
        picks = [(k, "第一次合上夹爪"), (min(k + 30, len(fr) - 1), "再过 30 步"), (len(fr) - 1, "最后一帧")]
        for j, (idx, t) in enumerate(picks):
            ax = axes[i, j]
            ax.imshow(fr[idx])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(C_OK if info["success"] else C_FAIL)
                sp.set_linewidth(2.2)
            ax.set_title(f"{t}（第 {idx} 步）", fontsize=9)
        cl = info["close"]
        what = (f"第一次合上时离老位置 {100 * cl['d_old']:.1f} cm、离新位置 {100 * cl['d_new']:.1f} cm" if cl else "没有合上夹爪")
        lifted = "、".join(NAMES.get(o, o) for o in info["lifted"]) or "没有"
        axes[i, 0].set_ylabel(f"{MODELS[m][0]}\n{'成功' if info['success'] else '失败'}", fontsize=10, color=MODELS[m][1],
                              weight="bold")
        axes[i, 1].text(0.5, -0.06, f"{what}；整次试验抓起过：{lifted}", transform=axes[i, 1].transAxes, ha="center",
                        va="top", fontsize=9)
    fig.suptitle(title, x=0.01, y=1 - 0.12 / H, ha="left", va="top", fontsize=11.5, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / H))
    return save(fig, name)


def fig_loss_demo(n: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for m, lab, col in (("cf_a2", "CF*（只有原始示范）", "#4c72b0"), ("rl_cpl", "耦合配对 rl_cpl", "#dd8452"),
                        ("rl_dec", "解耦配对 rl_dec", "#c44e52")):
        c = np.array(n["loss"][m]["curve"])
        w = 10
        sm = np.convolve(c[:, 1], np.ones(w) / w, mode="valid")
        ax.plot(c[w - 1:, 0], sm, color=col, lw=1.8, label=f"{lab}：18k–20k 步平均 {n['loss'][m]['mean_18k_20k']:.4f}")
    ax.set_yscale("log")
    ax.set_xlabel("训练步数")
    ax.set_ylabel("训练 loss（500 步滑动平均，对数轴）")
    ax.legend(frameon=False)
    ax.set_title("(a) 训练 loss：耦合和解耦几乎一样，看 loss 分不出模型在重放还是在看画面", loc="left", fontsize=10)
    ax = axes[1]
    dd = n["rl_dec_demo"]
    labs = [("c1", "给本任务示范"), ("c2", "不给示范"), ("c3", "给配对任务的示范")]
    v = [dd[c]["k"] for c, _ in labs]
    ax.bar(range(3), v, 0.6, color=["#c44e52", "#bbbbbb", "#e8a0a0"])
    for x, (c, _) in enumerate(labs):
        ax.text(x, dd[c]["k"] + 1.5, f"{dd[c]['k']}/{dd[c]['n']}", ha="center", fontsize=9.5, weight="bold")
    c3 = n["rl_dec_c3_lifted"]
    ax.text(2, 9, "示范一换就去抓别的东西：\n" + "\n".join(f"{k} 抓起{NAMES.get(o, o)} {cnt}/50" for k in ("S1", "S2")
                                                for o, cnt in c3[k][:1]), ha="center", va="bottom", fontsize=8.8, color="#a33")
    ax.set_xticks(range(3), [lab for _, lab in labs])
    ax.set_ylabel("4 个留出任务合计成功 / 200（不挪）")
    ax.set_ylim(0, max(v) * 1.35)
    ax.set_title("(b) 解耦模型仍然在读示范：示范拿掉或换掉就做不对", loc="left", fontsize=10)
    fig.tight_layout()
    return save(fig, "fig5_loss_demo.png")


# ---------------------------------------------------------------------------------------------------- text
def frac(c) -> str:
    return f"{c['k']}/{c['n']}"


def fmt_p(p: float) -> str:
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def report_md(n: dict, F: dict) -> str:
    sw, swp, sl = n["swap"]["cf_a2"], n["swap_p"]["cf_a2"], n["swap_lifted"]
    sd = n["swap"]["cf_a2_demo_siglip"]
    s10, tb, lo = n["shift10"], n["tables"], n["lost_old"]
    pp = n["paired"]
    near = {k: v for k, v in sl.items() if v["act_dist_to_paired_target_m"] is not None and v["act_dist_to_paired_target_m"] < 0.02}
    fr_t, fr_h = n["frames"]["TO2"], n["frames"]["O1"]
    dd, c3 = n["rl_dec_demo"], n["rl_dec_c3_lifted"]
    dl, nv = n["rl_dec_shift10_lifted"], n["novel"]

    def obj(o):
        return NAMES.get(o, o)

    def cm(x):
        return f"{100 * x:.1f}"

    def closeinfo(r):
        c = r["close"]
        return f"离老位置 {cm(c['d_old'])} cm、离新位置 {cm(c['d_new'])} cm" if c else "没有合上夹爪"

    def fr_rows(rows):
        out = []
        for m, r in rows.items():
            c = r["close"]
            out.append(f"| {MODELS[m][0].replace(chr(10), '')} | {cm(c['d_old']) + ' cm' if c else '—'} | {cm(c['d_new']) + ' cm' if c else '—'} | "
                       f"{r['n_close']} | {'、'.join(obj(o) for o in r['lifted']) or '没有'} | {'成功' if r['success'] else '失败'} |")
        return "\n".join(out)

    fr_rows_t = fr_rows(fr_t)
    near_txt = "、".join(f"{k} 抓起{obj(v['act'][0])} {v['act'][1]}/50" for k, v in near.items())
    md = f"""# 模型是在照抄示范的动作，还是在看画面（{n['generated_at_utc']} UTC）

本文件由 `src/make.py` 生成，数字都从第 5 节列出的结果文件里读出来。图在同目录的 `figures/` 里；只能拿到一个文件时看 `REPORT_inline.md`。

**一句话**：复现的 ContextFlow（CF*）在没训练过的任务上能成功，靠的是照着示范的动作走，没有去看物体现在在哪：把示范的动作换掉它就失败，把物体挪 10 cm 它常去老位置。只改训练时的配对规则（解耦配对），同样的数据训出来的模型在训练任务上就跟着物体走了。没训练过的任务还要再加数据（rl_mate_held_shf）才跟得上。

**图里比较的几种做法**（除开环重放外是同一个结构：pi0.5 加示范上下文，训练配方也一样，只有训练数据不同）：

- **开环重放**：不用模型，在挪过的场景里照着示范的动作原样执行。它代表"完全照抄"。
- **CF\***：复现的 ContextFlow，只用 LIBERO 原始示范训练，示范和目标总是同一种摆放。
- **耦合配对 rl_cpl**：在 CF* 的数据上加了 2,529 条在仿真里重新摆放过物体的示范，给目标配同一种摆放的示范。
- **解耦配对 rl_dec**：数据和 rl_cpl 完全一样，只是给目标配另一种摆放的示范。
- **rl_mate_held_shf**：在解耦配对之上再加三类数据（`relayout/PROGRESS.md` 12-03 03:40 和 06:17 两条）：
  - 身份组：一组场景里的可动物体都换成同一个形状，纹理随机，指令为空，只能从示范认出要拿哪个；
  - 留出线索：身份组里约 20% 的目标穿牛奶或番茄酱罐的纹理，少数用它们的形状；
  - 打乱场景：干扰物换成别的物体，场景里有哪些物体不再暗示是哪个任务。

## 1. 换掉示范的哪一部分，模型会坏

![示范成分替换](F_SWAP)

- 实验（demo_swap）：给 CF* 的示范由三部分组成：画面、状态、动作。每次只把其中一部分换成配对任务（S1↔S2、O1↔O2）的示范，其余不变。4 个留出任务各 50 次。
- CF* 用本任务示范是 {frac(sw['all_task'])}。**只换画面**还有 {frac(sw['img_mm'])}（配对 McNemar p = {fmt_p(swp['img_mm'])}，没有显著变化）；**只换动作**掉到 {frac(sw['act_mm'])}（p = {fmt_p(swp['act_mm'])}）。示范单独编码的 CF*+DS 也一样：{frac(sd['all_task'])} → 只换画面 {frac(sd['img_mm'])} → 只换动作 {frac(sd['act_mm'])}。
- 换了动作以后，{'、'.join(near)} 上它抓起的是配对任务示范里目标所在位置上的东西（按 50 个初始状态的平均位置，这些物体离那个位置都不到 {cm(max(v['act_dist_to_paired_target_m'] for v in near.values()) + 0.0005)} cm）：{near_txt}。S1 上抓起最多的是{obj(sl['S1']['act'][0])}（{sl['S1']['act'][1]}/50），它不在那个位置。
- 也就是说，示范里起作用的是动作序列；画面换成别的任务的，模型几乎不受影响。

## 2. 物体挪 10 cm 以后，夹爪在哪里合上

![合上夹爪的位置](F_CLOSE)

- 每个点是一次试验：以物体原来的位置为原点、挪动方向为横轴，1 表示挪了 10 cm。点落在左边的虚线圈附近 = 去了老位置；落在右边的黄圈附近 = 跟着物体走了。
- **开环重放**是"完全照抄"的参照：点都在老位置一带，训练任务上没有一次离新位置更近（{s10['replay_open|train']['nearer_new']}/{s10['replay_open|train']['n'] - s10['replay_open|train']['no_close']}），成功 {s10['replay_open|train']['success']}/{s10['replay_open|train']['n']}。
- **CF\\***：训练任务上成功 {s10['cf_a2|train']['success']}/{s10['cf_a2|train']['n']}。点散在老位置和新位置之间，{s10['cf_a2|train']['nearer_new']}/{s10['cf_a2|train']['n'] - s10['cf_a2|train']['no_close']} 次离新位置更近；不挪时成功、挪开后去了老位置而失败的有 {lo['cf_a2|train']['lost_old']} 次（不挪时成功 {lo['cf_a2|train']['none_success']} 次）。
- **耦合配对**（同样的数据，示范和目标同一种摆放）和 CF* 差不多：{s10['rl_cpl|train']['success']}/{s10['rl_cpl|train']['n']}（对 CF* 配对 McNemar p = {fmt_p(pp['cf_a2|rl_cpl|train|shift10']['p'])}），去老位置而失败 {lo['rl_cpl|train']['lost_old']} 次。
- **解耦配对**（示范和目标不同摆放）：训练任务 {s10['rl_dec|train']['success']}/{s10['rl_dec|train']['n']}，{s10['rl_dec|train']['nearer_new']}/{s10['rl_dec|train']['n'] - s10['rl_dec|train']['no_close']} 次合上时离新位置更近，去老位置而失败 {lo['rl_dec|train']['lost_old']} 次（对耦合 p = {fmt_p(pp['rl_cpl|rl_dec|train|shift10']['p'])}）。
- 留出任务（下排）更难。解耦配对的点很多落在框外：它看了画面，但去抓训练里当过目标的物体（O1 抓起{obj(dl['O1'][0])} {dl['O1'][1]}/50，O2 抓起{obj(dl['O2'][0])} {dl['O2'][1]}/50，都是训练任务的目标），挪 10 cm 只有 {s10['rl_dec|held']['success']}/{s10['rl_dec|held']['n']}。rl_mate_held_shf 是 {s10['rl_mate_held_shf|held']['success']}/{s10['rl_mate_held_shf|held']['n']}（CF* {s10['cf_a2|held']['success']}/{s10['cf_a2|held']['n']}）。
- 要注意：rl_mate_held_shf 的训练数据里有留出线索，O1、O2 的物体外观在训练里当过目标，所以对它来说这两个任务不算完全没见过。训练数据里完全没有的 3 个新物体（N1–N3，各 50 次）是更干净的测试：不挪时 rl_mate_held_shf {frac(nv['rl_mate_held_shf|none'])}、CF* {frac(nv['cf_a2|none'])}；挪 10 cm 后 rl_mate_held_shf {frac(nv['rl_mate_held_shf|shift10'])}、CF* {frac(nv['cf_a2|shift10'])}。

## 3. 同一次试验的画面

同一个任务、同一个初始状态（第 0 次试验）、同样挪 10 cm，几个模型各跑一次。录像每个策略步存一帧；边框绿色 = 成功，红色 = 失败。

### 3.1 训练任务 TO2（把番茄酱瓶放进篮子）

![训练任务的画面](F_FR_T)

- 表里的距离都是第一次合上夹爪时，夹爪到番茄酱瓶老位置和新位置的水平距离。

| | 第一次合上时离老位置 | 离新位置 | 合上夹爪的次数 | 抓起过 | 结果 |
| --- | --- | --- | --- | --- | --- |
{fr_rows_t}

- 开环重放、CF*、耦合配对第一次都在老位置一带合上，扑空。耦合配对后来又抓起了番茄酱瓶，但到 {fr_t['rl_cpl']['steps']} 步的时限都没放进篮子。解耦配对一开始就去了新位置。

### 3.2 留出任务 O1（把牛奶放进篮子；这个任务不在训练里）

![留出任务的画面](F_FR_H)

- CF*：{closeinfo(fr_h['cf_a2'])}，抓起过{('、'.join(obj(o) for o in fr_h['cf_a2']['lifted']) or '没有东西')}，{'成功' if fr_h['cf_a2']['success'] else '最后没放进篮子，失败'}。
- 解耦配对 rl_dec：抓起的是{('、'.join(obj(o) for o in fr_h['rl_dec']['lifted']) or '没有东西')}（第一次合上时{closeinfo(fr_h['rl_dec'])}），{'成功' if fr_h['rl_dec']['success'] else '失败'}。它在看画面，但找的是训练里当过目标的物体。
- rl_mate_held_shf：{closeinfo(fr_h['rl_mate_held_shf'])}，{'成功' if fr_h['rl_mate_held_shf']['success'] else '失败'}。它的训练数据里有牛奶的纹理当过目标（留出线索，见开头）。

## 4. 为什么训练时发现不了；解耦后还读不读示范

![loss 和示范消融](F_LOSS)

- 训练 loss 在 18k–20k 步的平均：耦合 {n['loss']['rl_cpl']['mean_18k_20k']:.4f}，解耦 {n['loss']['rl_dec']['mean_18k_20k']:.4f}。两者用的是同一份数据，loss 几乎相同，行为却完全不同。在耦合数据上，照抄示范的动作已经是最优解，loss 不会逼模型去看画面。CF* 是 {n['loss']['cf_a2']['mean_18k_20k']:.4f}，但它的训练数据不同（没有重新摆放的示范），不能直接比。
- 解耦模型并没有扔掉示范：留出任务不挪时，给本任务示范 {frac(dd['c1'])}，不给示范 {frac(dd['c2'])}，给配对任务的示范 {frac(dd['c3'])}；示范一换就去抓别的东西（S1 抓起{obj(c3['S1'][0][0])} {c3['S1'][0][1]}/50，S2 抓起{obj(c3['S2'][0][0])} {c3['S2'][0][1]}/50）。它从示范里读"做什么"，从画面里找"在哪"。

## 5. 数字来源

| 内容 | 文件 |
| --- | --- |
| 第 1 节 | `{n['source']['demo_swap']}`（`closed_loop`、`mcnemar`、`lifted_objects`、`layout`） |
| 第 2 节 | {n['source']['trials']}（每次试验的 `first_close`、`target_xy_old`、`target_xy_new`、`lifted`）；成功数和配对检验 `{n['source']['tables']}`；新物体 `{n['source']['novel']}` |
| 第 3 节 | {n['source']['videos']}；距离和抓起的物体同第 2 节 |
| 第 4 节 | 训练日志 {', '.join(f'`{v}`' for v in n['source']['loss'].values())}；示范消融 `{n['source']['tables']}`（`rl_dec`、`rl_dec_c2`、`rl_dec_c3`）和 `relayout/outputs/eval/rl_dec_c3/none/` 的每次试验 |
"""
    for k, v in F.items():
        md = md.replace(k, v)
    return md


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
    F = {"F_SWAP": fig_swap(n), "F_CLOSE": fig_close(n),
         "F_FR_T": fig_frames(n, "TO2", "fig3_frames_train.png", "训练任务 TO2，第 0 次试验，番茄酱瓶挪 10 cm"),
         "F_FR_H": fig_frames(n, "O1", "fig4_frames_heldout.png", "留出任务 O1，第 0 次试验，牛奶挪 10 cm"),
         "F_LOSS": fig_loss_demo(n)}
    md = report_md(n, F)
    (HERE / "REPORT.md").write_text(md)
    (HERE / "REPORT_inline.md").write_text(inline_md(md))
    print("REPORT.md, REPORT_inline.md,", len(F), "figures")


if __name__ == "__main__":
    main()
