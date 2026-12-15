"""Figure: how E7.1 trains a history policy on B0's own attempts (data -> one training sample -> H vs NH -> test).

  cd /high_perf_store3/users/fuhu/zero-wam/reports/e71_training_20261204
  mkdir -p tmp && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp \
      /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python src/make.py && rm -rf tmp

Reads only: libero_latent/data/e71 (index.json and the arrays of one training scene), libero_latent/outputs/report/
numbers_e71.json and e71_subtasks_e04.json. Writes numbers.json, figures/e71_training.png, REPORT.md (figure linked)
and REPORT_inline.md (figure embedded) into this directory. Every number in the figure and the text comes from those
files; the drawing of the model is a schematic.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
LL = ZW / "libero_latent"
DATA = LL / "data/e71"
NUM = LL / "outputs/report/numbers_e71.json"
SUB = LL / "outputs/report/e71_subtasks_e04.json"
HERE = pathlib.Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
EXAMPLE = {"task": 38, "init": 0}  # a mixed training scene: attempt 1 failed, attempt 2 succeeded
TARGET_FRAC = 0.3  # the target frame shown: this fraction of the successful attempt
HORIZON = 50  # action chunk (contextflow.e71_data: "50-step action chunk, as CFDataset")

TASK_ZH = {6: "打开柜子下层抽屉", 11: "打开柜子上层抽屉", 12: "把后面的黑碗放到盘子上", 14: "把中间的黑碗放到盘子上",
           29: "把黑碗放进柜子上层抽屉", 38: "把右边的摩卡壶放到炉子上", 43: "把白碗放到柜子顶上",
           49: "番茄酱放进篮子", 59: "番茄酱放进托盘", 77: "书放进收纳盒后格"}
C_OK, C_FAIL, C_EMPTY = "#2e8b57", "#d9534f", "#bdbdbd"
C_H, C_R, C_NH, C_R0 = "#c44e52", "#e8a0a0", "#4c72b0", "#8c8c8c"

font_manager.fontManager.addfont(CJK_FONT)
plt.rcParams.update({
    "font.family": ["DejaVu Sans", font_manager.FontProperties(fname=CJK_FONT).get_name()],
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
})


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def rel(p) -> str:
    return str(pathlib.Path(p).relative_to(ZW))


# ---------------------------------------------------------------------------------------------------- collect
def collect() -> dict:
    idx = load(DATA / "index.json")
    nm = load(NUM)
    tasks = idx["tasks"]
    scenes = {(s["task"], s["init_state"]): s for s in idx["scenes"]}
    grid = np.full((len(tasks), 30, 4), -1, dtype=int)  # 1 success, 0 failure
    for (t, i), s in scenes.items():
        for a in s["attempts"]:
            grid[tasks.index(t), i, a["attempt"] - 1] = int(a["success"])
    by_split = nm["data"]["by_split"] if "by_split" in nm["data"] else None
    counts = {}
    for split, (lo, hi) in idx["splits"].items():
        sc = [s for s in idx["scenes"] if s["split"] == split]
        if not sc:
            continue
        cls = {c: sum(s["class"] == c for s in sc) for c in ("always_fail", "mixed", "always_success")}
        mixed = [s for s in sc if s["class"] == "mixed"]
        counts[split] = {"inits": [lo, hi], "scenes": len(sc), "classes": cls,
                         "successes": sum(a["success"] for s in sc for a in s["attempts"]),
                         "failures": sum(not a["success"] for s in sc for a in s["attempts"]),
                         "mixed_successes": sum(a["success"] for s in mixed for a in s["attempts"]),
                         "mixed_failures": sum(not a["success"] for s in mixed for a in s["attempts"]),
                         "target_frames": sum(a["length"] for s in sc for a in s["attempts"] if a["success"])}
    test = idx["splits"]["test"]
    ex = scenes[(EXAMPLE["task"], EXAMPLE["init"])]
    fail = next(a for a in ex["attempts"] if not a["success"])
    succ = next(a for a in ex["attempts"] if a["success"])
    sub = next(c for c in load(SUB)["cells"] if c["task_id"] == EXAMPLE["task"])
    lab = next((f for f in sub["failures"] if f["init_state"] == EXAMPLE["init"] and f["attempt"] == fail["attempt"]), None)
    tr = nm["train"]
    pr = nm["param_report"]["e71_h"]
    n = {"generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
         "source": {"index": rel(DATA / "index.json"), "numbers": rel(NUM), "subtasks": rel(SUB),
                    "example": rel(DATA / f"task_{EXAMPLE['task']:02d}/init_{EXAMPLE['init']:02d}")},
         "tasks": tasks, "grid": grid.tolist(), "splits": idx["splits"], "counts": counts, "test_inits": test,
         "e04_cum4": nm["data"]["e04_counts"]["cumulative_4"],
         "example": {"task": EXAMPLE["task"], "init": EXAMPLE["init"], "prompt": ex["prompt"], "class": ex["class"],
                     "split": ex["split"], "failure": fail, "success": succ,
                     "failure_label": {"sequence": sub["sequence"]["sequence"], "stop": lab["stop"] if lab else None,
                                       "reached": lab["reached"] if lab else None}},
         "train": {}, "param": {"loaded": pr["loaded"], "loaded_params": pr["loaded_params"],
                                                    "new": pr["new"], "new_params": pr["new_params"],
                                                    "new_by_module": pr["new_by_module"], "init": pr["init_params"]},
         "branches": {b: {"cumulative": nm["branches"][b]["cumulative"], "cumulative_counts": nm["branches"][b]["cumulative_counts"],
                          "scenes": nm["branches"][b]["scenes"]} for b in ("H", "R", "NH", "R0")},
         "mcnemar": {},
         "replay": {k: nm["data"]["replay"][k] for k in ("attempts", "ok", "state_ok", "max_state_diff")},
         "policy_check": [{k: v[k] for k in ("task", "init_state", "attempt", "queries", "queries_equal", "max_abs_action_diff")}
                          for v in nm["policy_check"].values()]}
    for m in ("e71_h", "e71_nh"):
        t = tr[m]
        n["train"][m] = {k: t[k] for k in ("sec_per_step_median", "wall_hours_batch1_to_last", "last_step", "loss_mean_9500_9999")}
    n["train"]["same_targets"] = tr["same_targets_h_nh"]
    pt = tr["e71_h"]["planned_types"]
    assert pt == tr["e71_nh"]["planned_types"], "H and NH must use the same sample types"
    n["mix_counts"] = dict(zip(("history", "e04", "libero4"), pt["counts"]))
    n["mix_indices"] = pt["indices"]
    n["mcnemar"] = {k: v["within_4"] for k, v in nm["mcnemar"].items()}
    (HERE / "numbers.json").write_text(json.dumps(n, ensure_ascii=False, indent=1, default=str))
    return n


# ---------------------------------------------------------------------------------------------------- figure
def _box(ax, x, y, w, h, text, fc, ec, fs=9.5, weight=None, color="#222222", ls="-", lw=1.4, ha="center", z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec=ec, lw=lw,
                                ls=ls, transform=ax.transAxes, zorder=z))
    tx = x + w / 2 if ha == "center" else x + 0.012
    ax.text(tx, y + h / 2, text, transform=ax.transAxes, ha=ha, va="center", fontsize=fs, weight=weight, color=color,
            zorder=z + 1, linespacing=1.45)


def _arrow(fig, xy0, xy1, color="#555555", lw=1.8, style="-|>", ls="-"):
    fig.patches.append(FancyArrowPatch(xy0, xy1, transform=fig.transFigure, arrowstyle=style, mutation_scale=16,
                                       color=color, lw=lw, ls=ls))


def panel_grid(fig, gs, n):
    """(a) every attempt of B0 on the 10 E0.4 tasks, 2x2 squares per scene."""
    sub = gs.subgridspec(1, 2, width_ratios=[3.3, 1], wspace=0.12)
    ax = fig.add_subplot(sub[0])
    g = np.array(n["grid"])
    T = len(n["tasks"])
    img = np.ones((T * 3, 30 * 3, 3))
    col = {1: matplotlib.colors.to_rgb(C_OK), 0: matplotlib.colors.to_rgb(C_FAIL), -1: (0.9, 0.9, 0.9)}
    for r in range(T):
        for i in range(30):
            for a in range(4):
                rr, cc = r * 3 + a // 2, i * 3 + a % 2
                img[rr, cc] = col[int(g[r, i, a])]
    ax.imshow(img, aspect="auto", interpolation="nearest", extent=(0, 30, T, 0))
    lo, hi = n["splits"]["val"]
    ax.add_patch(Rectangle((lo, -0.02), hi - lo + 1, T + 0.04, fc="none", ec="#1f4e79", lw=2.0, ls=(0, (4, 2)), zorder=5))
    ax.text(lo + (hi - lo + 1) / 2, -0.25, "验证\n（只给探针用）", ha="center", va="bottom", fontsize=8.5, color="#1f4e79")
    tl, th = n["splits"]["train"]
    ax.text((tl + th + 1) / 2, -0.25, f"训练划分：初始状态 {tl}–{th}", ha="center", va="bottom", fontsize=9.5, weight="bold")
    ax.set_yticks(np.arange(T) + 0.33, [f"任务 {t}：{TASK_ZH.get(t, '')}" for t in n["tasks"]], fontsize=8.6)
    ax.set_xticks(np.arange(0, 30, 3) + 0.33, [str(i) for i in range(0, 30, 3)])
    ax.set_xlabel("初始状态（场景）编号")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ex = n["example"]
    r = n["tasks"].index(ex["task"])
    ax.add_patch(Rectangle((ex["init"] - 0.04, r - 0.04), 0.74, 0.74, fc="none", ec="#111111", lw=2.2, zorder=6))
    ax.annotate("(b) 用的场景", (ex["init"] + 0.7, r + 0.35), (ex["init"] + 4.2, r + 0.9), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="#111111", lw=1.2), zorder=7)
    ax.set_title(f"(a) 数据来源：B0 在 10 个它没训练过的 LIBERO-90 任务上，每个场景独立试 4 次（E0.4，共 {g.size:,} 次）",
                 loc="left", pad=34)
    ax2 = fig.add_subplot(sub[1])
    ax2.axis("off")
    # legend of the 2x2 squares
    lx, ly = 0.02, 0.96
    ax2.text(lx, ly, "每个场景 4 个小方块：", transform=ax2.transAxes, fontsize=9, va="top", weight="bold")
    for k, (dx, dy) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        ax2.add_patch(Rectangle((lx + 0.05 + dx * 0.09, ly - 0.2 - dy * 0.09), 0.08, 0.08, transform=ax2.transAxes,
                                fc="#eeeeee", ec="#999999"))
        ax2.text(lx + 0.09 + dx * 0.09, ly - 0.16 - dy * 0.09, f"{k + 1}", transform=ax2.transAxes, ha="center",
                 va="center", fontsize=8)
    ax2.text(lx + 0.28, ly - 0.16, "= 第 1–4 次尝试", transform=ax2.transAxes, fontsize=8.6, va="center")
    ax2.add_patch(Rectangle((lx + 0.28, ly - 0.29), 0.05, 0.05, transform=ax2.transAxes, fc=C_OK))
    ax2.text(lx + 0.35, ly - 0.265, "成功", transform=ax2.transAxes, fontsize=8.6, va="center")
    ax2.add_patch(Rectangle((lx + 0.53, ly - 0.29), 0.05, 0.05, transform=ax2.transAxes, fc=C_FAIL))
    ax2.text(lx + 0.6, ly - 0.265, "失败", transform=ax2.transAxes, fontsize=8.6, va="center")
    c = n["counts"]["train"]
    cl = c["classes"]
    lines = [("训练划分的 " + f"{c['scenes']} 个场景：", None),
             (f"  4 次都失败 {cl['always_fail']}", C_FAIL), (f"  时成时败 {cl['mixed']}", "#b8860b"),
             (f"  4 次都成功 {cl['always_success']}", C_OK)]
    y = ly - 0.43
    for t, colr in lines:
        ax2.text(lx, y, t, transform=ax2.transAxes, fontsize=9, va="top", color=colr or "#222222",
                 weight="bold" if colr is None else None)
        y -= 0.075
    ax2.text(lx, y - 0.03, f"历史样本只从时成时败的场景里取：\n其中 {c['mixed_successes']} 次成功当目标，\n"
                           f"{c['mixed_failures']} 次失败当上下文",
             transform=ax2.transAxes, fontsize=9, va="top", color="#8a5a00", linespacing=1.5)
    ts = n["test_inits"]
    ax2.text(lx, 0.0, f"测试用的初始状态 {ts[0]}–{ts[1]}（200 个场景）\nE0.4 没跑过，训练和探针都不用",
             transform=ax2.transAxes, fontsize=8.6, va="bottom", color="#555555", linespacing=1.5)


def _frame(ax, im, colr, title=None, fs=8):
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(colr)
        sp.set_linewidth(1.6)
    if title:
        ax.set_title(title, fontsize=fs, pad=2)


def _actions(ax, a, xlabel, title):
    for d, lab, colr in ((0, "Δx", "#1f77b4"), (1, "Δy", "#ff7f0e"), (2, "Δz", "#2ca02c"), (6, "夹爪", "#555555")):
        ax.plot(np.arange(len(a)), a[:, d], lw=1.2, color=colr, label=lab)
    ax.set_xlim(0, len(a) - 1)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_title(title, fontsize=9, loc="left")
    ax.legend(ncol=4, fontsize=7.5, frameon=False, loc="lower right")
    ax.tick_params(labelsize=7.5)
    ax.grid(color="#f0f0f0")


def panel_sample(fig, gs, n):
    """(b) one history sample of the example scene, with the real frames: two inputs on top, the model, the output."""
    ex = n["example"]
    fdir, sdir = DATA / ex["failure"]["dir"], DATA / ex["success"]["dir"]
    ftop, fwr = np.load(fdir / "top_image.npy"), np.load(fdir / "wrist_image.npy")
    fmeta = load(fdir / "meta.json")
    stop, swr = np.load(sdir / "top_image.npy", mmap_mode="r"), np.load(sdir / "wrist_image.npy", mmap_mode="r")
    sact, fact = np.load(sdir / "actions.npy"), np.load(fdir / "actions.npy")
    T = len(sact)
    t = int(TARGET_FRAC * T)
    sub = gs.subgridspec(3, 2, height_ratios=[3.5, 1.05, 2.0], width_ratios=[9.2, 5.0], hspace=0.45, wspace=0.10)
    # input 1: the context of H = one failed attempt of the same scene
    c0 = sub[0, 0].subgridspec(2, 1, height_ratios=[2.0, 1.15], hspace=0.42)
    c1 = c0[0].subgridspec(2, 8, hspace=0.08, wspace=0.05)
    for k in range(8):
        _frame(fig.add_subplot(c1[0, k]), ftop[k], C_FAIL, f"第 {fmeta['frame_index'][k]} 步")
        _frame(fig.add_subplot(c1[1, k]), fwr[k], C_FAIL)
    axp = fig.add_subplot(c0[1])
    si = np.linspace(0, len(fact) - 1, 128).round().astype(int)
    _actions(axp, fact[si], "重采样后的 128 步", "这次失败执行的动作（状态同样取 128 步）")
    lab = ex["failure_label"]
    stop_txt = f"，{len(lab['sequence'])} 个子任务完成了 {lab['stop']} 个" if lab["stop"] is not None else ""
    y_in = fig.add_subplot(c1[0, 0]).get_position().y1
    fig.axes[-1].remove()
    fig.text(sub[0, 0].get_position(fig).x0, y_in + 0.017,
             f"输入 1（只有 H 有）：同一场景第 {ex['failure']['attempt']} 次尝试，失败（跑满 {ex['failure']['length']} 步{stop_txt}）\n"
             f"上排俯视、下排腕部相机，在整次尝试里均匀取 8 帧", fontsize=9.6, weight="bold", color=C_FAIL, linespacing=1.45)
    # input 2: the target frame of a successful attempt of the same scene
    c2 = sub[0, 1].subgridspec(2, 2, height_ratios=[2.0, 1.0], hspace=0.12, wspace=0.06)
    _frame(fig.add_subplot(c2[0, 0]), stop[t], C_OK, f"俯视（第 {t} 步）", fs=8.5)
    _frame(fig.add_subplot(c2[0, 1]), swr[t], C_OK, f"腕部（第 {t} 步）", fs=8.5)
    axt = fig.add_subplot(c2[1, :])
    axt.axis("off")
    axt.text(0.0, 0.92, f"指令：\"{ex['prompt']}\"", fontsize=9.2, transform=axt.transAxes, va="top")
    axt.text(0.0, 0.56, "加上这一步的机器人状态（8 维）", fontsize=9.2, transform=axt.transAxes, va="top")
    axt.text(0.0, 0.22, f"这次尝试成功，共 {T} 步，从中均匀抽一帧当目标", fontsize=8.8, transform=axt.transAxes, va="top",
             color="#555555")
    fig.text(sub[0, 1].get_position(fig).x0, y_in + 0.017,
             f"输入 2（H 和 NH 都有）：同一场景第 {ex['success']['attempt']} 次尝试，成功\n当前这一帧的画面、状态和指令",
             fontsize=9.6, weight="bold", color=C_OK, linespacing=1.45)
    # the model
    axm = fig.add_subplot(sub[1, :])
    axm.axis("off")
    p = n["param"]
    _box(axm, 0.0, 0.04, 0.2, 0.92, "NH 的输入 1\n永远是空的上下文\n（其余完全一样）", "#f5f5f5", "#9e9e9e", fs=9.2,
         ls=(0, (3, 2)))
    _box(axm, 0.23, 0.04, 0.755, 0.92,
         f"模型 = B0 的结构 + 3 个上下文压缩器（分别处理上下文的图像、状态、动作）\n"
         f"从 B0 第 29999 步载入 {p['loaded']} 个张量；新建 {p['new']} 个，共 {p['new_params'] / 1e6:.0f}M 个参数，只在这 3 个压缩器里\n"
         f"上下文为空时，算出的损失和动作与 B0 逐位相同（第 0 步核对）",
         "#f3f6fb", "#4c72b0", fs=9.8)
    pm = axm.get_position()
    for col_spec, colr in ((sub[0, 0], C_FAIL), (sub[0, 1], C_OK)):
        pos = col_spec.get_position(fig)
        x = pos.x0 + pos.width / 2
        _arrow(fig, (x + 0.03 if colr == C_FAIL else x, pos.y0 - 0.016), (x + 0.03 if colr == C_FAIL else x, pm.y1 + 0.002),
               color=colr, lw=2.0)
    # the output: the action chunk the loss compares to
    c3 = sub[2, :].subgridspec(1, 2, width_ratios=[1.6, 1], wspace=0.12)
    axa = fig.add_subplot(c3[0])
    _actions(axa, sact[t:t + HORIZON], "之后的 50 步", f"训练目标：输入 2 那一帧之后 50 步的动作（成功那次真实执行的）")
    axl = fig.add_subplot(c3[1])
    axl.axis("off")
    _box(axl, 0.02, 0.08, 0.96, 0.84,
         "损失：流匹配（和 B0 一样）\n模型预测这 50 步动作，和真实动作比\n\n"
         "H、NH 每一步抽到的目标帧和噪声都一样\n只有输入 1 不同",
         "#fbf7ef", "#b8860b", fs=9.4)
    pa = axa.get_position()
    _arrow(fig, (pa.x0 + pa.width / 2, pm.y0 - 0.002), (pa.x0 + pa.width / 2, pa.y1 + 0.013), color="#4c72b0", lw=2.2)


def panel_mix(fig, gs, n):
    """(c) the three sample types and what H / NH see as context."""
    ax = fig.add_subplot(gs)
    ax.axis("off")
    mix = n["mix_counts"]
    tot = sum(mix.values())
    segs = [("history", "历史样本：时成时败场景里一次成功的帧"), ("e04", "E0.4 样本：任一训练场景里一次成功的帧"),
            ("libero4", "libero4 样本：B0 原来的训练数据（36 个任务）")]
    x0, wtot = 0.10, 0.86
    for r, (name, ctx) in enumerate((("H", ("同一场景的一次失败", "空", "空")), ("NH", ("空", "空", "空")))):
        y = 0.5 - r * 0.34
        x = x0
        ax.text(x0 - 0.012, y + 0.12, name, transform=ax.transAxes, ha="right", va="center", fontsize=12, weight="bold",
                color=C_H if name == "H" else C_NH)
        for (key, lab), c in zip(segs, ctx):
            w = wtot * mix[key] / tot
            fc = "#f8d7d6" if c != "空" else "#f2f2f2"
            ec = C_FAIL if c != "空" else "#bbbbbb"
            ax.add_patch(Rectangle((x, y), w, 0.24, transform=ax.transAxes, fc=fc, ec=ec, lw=1.3))
            ax.text(x + w / 2, y + 0.12, f"上下文：{c}", transform=ax.transAxes, ha="center", va="center", fontsize=9.5,
                    weight="bold" if c != "空" else None, color=C_FAIL if c != "空" else "#666666")
            if r == 0:
                ax.text(x + w / 2, 0.97, f"{lab}\n{mix[key]:,} 个（{100 * mix[key] / tot:.0f}%）", transform=ax.transAxes,
                        ha="center", va="top", fontsize=8.8, linespacing=1.4)
            x += w
    ax.text(x0, -0.12, f"10k 步 × batch 32 = {tot:,} 个样本，每个用一次。目标帧部分两个模型完全一样，只有第一段的上下文不同。"
                       f"各用 4 张卡训约 {n['train']['e71_h']['wall_hours_batch1_to_last']:.1f} 小时。",
            transform=ax.transAxes, fontsize=9.2, va="top", color="#333333")
    ax.set_title("(c) 训练样本的三种来源：H 和 NH 只在第一种上不同", loc="left", x=0.0, y=1.08)


def panel_test(fig, gs, n):
    """(d) how the trained models are run on the test scenes, and the cumulative success."""
    sub = gs.subgridspec(1, 2, width_ratios=[1.35, 1], wspace=0.12)
    ax = fig.add_subplot(sub[0])
    ax.axis("off")
    rows = [("H", "e71_h，带历史", C_H, ["共享：空", "前面最近一次失败", "前面最近一次失败", "前面最近一次失败"]),
            ("R", "e71_h，不给历史", C_R, ["共享：空", "空", "空", "空"]),
            ("NH", "e71_nh", C_NH, ["空", "空", "空", "空"]),
            ("R0", "B0 本身", C_R0, ["没有上下文"] * 4)]
    for r, (name, what, colr, ctx) in enumerate(rows):
        y = 0.78 - r * 0.2
        ax.text(0.0, y + 0.07, f"{name}", transform=ax.transAxes, fontsize=11.5, weight="bold", color=colr, va="center")
        ax.text(0.055, y + 0.07, what, transform=ax.transAxes, fontsize=8.6, color="#444444", va="center")
        for k in range(4):
            x = 0.25 + k * 0.188
            fc = "#f8d7d6" if "失败" in ctx[k] else "#f4f4f4"
            _box(ax, x, y, 0.17, 0.14, f"第 {k + 1} 次\n上下文：{ctx[k]}", fc, colr, fs=7.8)
            if k < 3:
                ax.annotate("", xy=(x + 0.188, y + 0.07), xytext=(x + 0.17, y + 0.07), xycoords="axes fraction",
                            arrowprops=dict(arrowstyle="->", color="#999999", lw=1.0))
    ax.text(0.0, -0.02, "H 和 R 的第 1 次是同一次；之后两条分支用同样的随机种子各跑 3 次。\n"
                        "H 的上下文取这条分支前面最近的一次失败，前面都成功时为空。每个场景都跑满 4 次。",
            transform=ax.transAxes, fontsize=8.8, va="top", color="#333333", linespacing=1.5)
    ax.set_title(f"(d) 测试：{n['branches']['H']['scenes']} 个新场景（初始状态 {n['test_inits'][0]}–{n['test_inits'][1]}），"
                 f"每个场景试 4 次", loc="left")
    ax2 = fig.add_subplot(sub[1])
    ends = {}
    for b, colr, mk in (("H", C_H, "o"), ("R", C_R, "s"), ("NH", C_NH, "^"), ("R0", C_R0, "D")):
        v = [100 * x for x in n["branches"][b]["cumulative"]]
        ax2.plot(range(1, 5), v, marker=mk, color=colr, lw=2, label=f"{b}：{n['branches'][b]['cumulative_counts'][-1]}/200")
        ends.setdefault(round(v[-1], 1), []).append((b, colr))
    for val, bs in ends.items():
        ax2.text(4.1, val, f"{'、'.join(b for b, _ in bs)} {val:.1f}%", va="center", fontsize=8.5, color=bs[0][1])
    ax2.set_xticks(range(1, 5), [f"前 {k} 次" for k in range(1, 5)])
    ax2.set_xlim(0.8, 4.85)
    ax2.set_ylim(35, 100)
    ax2.set_ylabel("至少成功一次的场景（%）")
    ax2.grid(axis="y", color="#eeeeee")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)
    mc = n["mcnemar"]
    txt = [f"H 对 R：p = {mc['H-R']['p_exact']:.3f}", f"H 对 NH：p = {mc['H-NH']['p_exact']:.2f}"]
    ax2.set_title("结果：看了失败的 H 没有比不看的 R、NH 好\n" + "，".join(txt) + "（4 次内，按场景配对）", loc="left",
                  fontsize=10)


def make_figure(n: dict) -> str:
    fig = plt.figure(figsize=(16, 23.5))
    gs = fig.add_gridspec(4, 1, height_ratios=[4.4, 7.6, 2.3, 4.0], hspace=0.42, left=0.13, right=0.985, top=0.94,
                          bottom=0.03)
    fig.suptitle("E7.1：怎样用 B0 自己的尝试训练一个带历史的策略", x=0.01, ha="left", fontsize=15, weight="bold", y=0.995)
    panel_grid(fig, gs[0], n)
    panel_sample(fig, gs[1], n)
    fig.text(0.01, gs[1].get_position(fig).y1 + 0.045, "(b) 一个历史样本是怎么拼出来的（真实数据：(a) 里框出的场景）",
             fontsize=11.5, weight="bold")
    panel_mix(fig, gs[2], n)
    panel_test(fig, gs[3], n)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "e71_training.png", dpi=130, facecolor="white")
    plt.close(fig)
    return "figures/e71_training.png"


def report_md(n: dict, fig_path: str) -> str:
    c, cv = n["counts"]["train"], n["counts"]["val"]
    cl = c["classes"]
    ex = n["example"]
    p = n["param"]
    mix = n["mix_counts"]
    tot = sum(mix.values())
    b = n["branches"]
    mc = n["mcnemar"]
    tr = n["train"]
    st = tr["same_targets"]
    ts = n["test_inits"]
    rp, pcs = n["replay"], n["policy_check"]

    def pc(k):
        return f"{100 * mix[k] / tot:.0f}%"

    def cum(br):
        return f"{b[br]['cumulative_counts'][-1]}/{b[br]['scenes']}（{100 * b[br]['cumulative'][-1]:.1f}%）"

    return f"""# E7.1：怎样用 B0 自己的尝试训练带历史的策略（{n['generated_at_utc']} UTC）

本文件由 `src/make.py` 生成，数字都从第 5 节列出的文件里读出来。图在 `figures/` 里；只能拿到一个文件时看 `REPORT_inline.md`。

![E7.1 的训练流程]({fig_path})

一句话：先让 B0 在没训练过的任务上反复试，把同一场景里"失败一次、成功一次"配成对；训练时给模型看那次失败，让它预测那次成功的动作。同样的数据再训一个不看失败的模型（NH）做对照。

## 1. 数据：B0 自己的 {len(n['grid']) * 30 * 4:,} 次尝试（图 a）

- 来源是 E0.4：B0 在 10 个 LIBERO-90 任务上，初始状态 0–29，每个场景独立试 4 次。B0 只在 LIBERO 四个套件的 36 个任务上训练过，这些 LIBERO-90 任务它没见过；4 次累计成功 {100 * n['e04_cum4']:.1f}%。
- E0.4 存了每一步的仿真状态和执行的动作，没存画面。E7.1 在仿真里把这些尝试原样重放，重新渲染出相机画面：重放的仿真状态和当时存下的逐位相同（{rp['state_ok']}/{rp['attempts']} 次，最大差 {rp['max_state_diff']}）；把重放出的画面交给 B0，它算出的动作和当时存下的也逐位相同（抽查 {len(pcs)} 次尝试，{'、'.join(f"{x['queries_equal']}/{x['queries']}" for x in pcs)} 次查询）。所以训练用的画面就是 B0 当时看到的。
- 每个场景按 4 次的结果分成三类。训练划分（初始状态 {c['inits'][0]}–{c['inits'][1]}）有 {c['scenes']} 个场景：4 次都失败 {cl['always_fail']} 个，时成时败 {cl['mixed']} 个，4 次都成功 {cl['always_success']} 个。
- 验证划分（初始状态 {cv['inits'][0]}–{cv['inits'][1]}，{cv['scenes']} 个场景）只给离线探针用。测试用的初始状态 {ts[0]}–{ts[1]}（200 个场景）E0.4 没跑过，训练和探针都不用。

## 2. 一个训练样本（图 b，用的是任务 {ex['task']}"{TASK_ZH[ex['task']]}"、初始状态 {ex['init']} 这个场景）

- **目标**：从一次成功尝试里均匀抽一帧。模型的输入是这一帧的俯视和腕部画面、机器人状态和指令，要预测的是这次成功之后 50 步真实执行的动作。
- **上下文（只有 H 有）**：同一场景里的一次失败，在这个场景的失败里均匀抽。格式和 ContextFlow 给示范的格式一样：在整次失败里均匀取 8 帧，两个相机各 8 帧，加上重采样成 128 步的状态和动作。
- 这样配出来的一对，画面、物体摆放、指令都一样，区别只在一次失败了、一次成功了。
- **NH**：同一个样本，上下文换成空的。

## 3. 训练样本的配比、模型和训练（图 c）

| 样本种类 | 占比 | 个数 | 目标帧从哪来 | H 的上下文 | NH 的上下文 |
| --- | --- | --- | --- | --- | --- |
| 历史样本 | {pc('history')} | {mix['history']:,} | 训练划分时成时败场景里的成功（{c['mixed_successes']} 次成功，配 {c['mixed_failures']} 次失败） | 同一场景的一次失败 | 空 |
| E0.4 样本 | {pc('e04')} | {mix['e04']:,} | 训练划分任一场景里的成功 | 空 | 空 |
| libero4 样本 | {pc('libero4')} | {mix['libero4']:,} | B0 原来的训练数据（36 个任务） | 空 | 空 |

- 10k 步 × batch 32 = {tot:,} 个样本，每个用一次。H 和 NH 每一步抽到的目标帧和噪声都一样，都由样本编号决定（目标帧每 50 步核对一次，{st['equal']}/{st['batches_compared']} 次相同）。两者只差第一种样本的上下文。
- **模型**：B0 的结构加 3 个上下文压缩器，分别处理上下文的图像、状态和动作。从 B0 第 29999 步载入 {p['loaded']} 个张量，新建 {p['new']} 个，共 {p['new_params'] / 1e6:.0f}M 个参数，都在这 3 个压缩器里。训练开始前核对过：上下文为空时，算出的损失和动作和 B0 逐位相同。
- **训练**：损失和 B0 一样是流匹配损失，batch 32，10k 步，cosine 学习率（warmup 500 步，2.5e-5 降到 2.5e-6）。H 和 NH 各用 4 张卡，各约 {tr['e71_h']['wall_hours_batch1_to_last']:.1f} 小时。最后 500 步的平均损失 H {tr['e71_h']['loss_mean_9500_9999']:.4f}、NH {tr['e71_nh']['loss_mean_9500_9999']:.4f}。

## 4. 测试时怎么用（图 d）

- 200 个新场景，每个场景都试满 4 次，前面成功了也继续试。
- **H 和 R** 用同一个模型（e71_h）：第 1 次是同一次，上下文为空；之后两条分支用同样的随机种子各跑 3 次。H 的上下文是这条分支前面最近的一次失败（前面都成功时为空），R 永远不给上下文。
- **NH**（e71_nh）和 **R0**（B0）各自独立试 4 次。
- 4 次内至少成功一次的场景：H {cum('H')}，R {cum('R')}，NH {cum('NH')}，R0 {cum('R0')}。
- H 对 R：只有 H 成功的场景 {mc['H-R']['a_only']} 个，只有 R 成功的 {mc['H-R']['b_only']} 个，p = {mc['H-R']['p_exact']:.3f}。H 对 NH：{mc['H-NH']['a_only']} 对 {mc['H-NH']['b_only']}，p = {mc['H-NH']['p_exact']:.2f}。NH 对 R0：{mc['NH-R0']['a_only']} 对 {mc['NH-R0']['b_only']}，p = {mc['NH-R0']['p_exact']:.1e}。
- 所以比 B0 高的部分来自"用 B0 自己的成功微调"，NH 不看失败也得到了；看了失败的 H 没有在这之上再提高。

## 5. 数字来源

| 内容 | 文件 |
| --- | --- |
| 图 a、第 1 节 | `{n['source']['index']}`（每个场景每次尝试的成败和划分） |
| 图 b | `{n['source']['example']}/a{ex['failure']['attempt']}`（失败：8 帧 × 2 个相机、状态、动作）和 `a{ex['success']['attempt']}`（成功：每一步的画面、状态、动作）；子任务标签 `{n['source']['subtasks']}` |
| 图 c、图 d、第 3、4 节 | `{n['source']['numbers']}`（`train`、`param_report`、`branches`、`mcnemar`），由 E7.1 的报告脚本从训练日志和评测结果算出；详细报告 `libero_latent/outputs/report/REPORT_E71.md` |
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
    f = make_figure(n)
    md = report_md(n, f)
    (HERE / "REPORT.md").write_text(md)
    (HERE / "REPORT_inline.md").write_text(inline_md(md))
    print("REPORT.md, REPORT_inline.md,", f)


if __name__ == "__main__":
    main()
