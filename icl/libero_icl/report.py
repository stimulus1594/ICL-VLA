"""Build the results report with figures and videos from the finished evaluation runs.

  source icl/env.sh openpi
  python -m libero_icl.report                 # -> icl/report/{REPORT.md, index.html, figures/, videos/}

Every run directory in icl/outputs/eval that is listed in RUNS and has results is included (runs with fewer tasks
than the reference are marked). Videos use the trial-0 rollout of each task, which starts from the same init state
for every method, so side-by-side videos compare the methods on identical scenes.
"""

from __future__ import annotations

import argparse
import glob
import html
import json
import math
import os
import pathlib
import re

import numpy as np

ICL_ROOT = pathlib.Path(os.environ.get("ICL_ROOT", "/high_perf_store3/users/fuhu/zero-wam/icl"))
EVAL = ICL_ROOT / "outputs" / "eval"
DATA = ICL_ROOT / "data" / "libero90"
FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"  # CJK glyphs only (no Latin)


def latin_font() -> str:
    import matplotlib

    return os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")

# (eval dir, label, family). Family decides the color and the baseline used for paired tests.
RUNS = [
    ("pi0_fast_libero", "π0-FAST 基线 (pi0_fast_libero)", "pi0fast_base"),
    ("ricl_run1_task", "RICL-π0-FAST (任务库, 插值)", "pi0fast"),
    ("ricl_run1_task_nointerp", "RICL-π0-FAST (任务库, 不插值)", "pi0fast"),
    ("ricl_run1_shared", "RICL-π0-FAST (共享库, 不插值)", "pi0fast"),
    ("ricl_run1_task_random", "RICL-π0-FAST (随机检索)", "pi0fast"),
    ("ricl_run1_shared_random", "RICL-π0-FAST (共享库, 随机检索)", "pi0fast"),
    ("ricl_run1_5000_task", "RICL-π0-FAST (5000 步)", "pi0fast"),
    ("ricl_ema_run1_task", "RICL-π0-FAST+EMA (任务库, 插值)", "pi0fast"),
    ("ricl_ema_run1_shared", "RICL-π0-FAST+EMA (共享库, 不插值)", "pi0fast"),
    ("ricl_ema_raw_run1_task", "RICL-π0-FAST+EMA 的原始权重 (任务库, 插值)", "pi0fast"),
    ("pi05_libero", "π0.5 基线 (pi05_libero)", "pi05_base"),
    ("pi05_ricl_mix_run1_task", "π0.5-RICL (任务库)", "pi05"),
    ("pi05_ricl_mix_run1_shared", "π0.5-RICL (共享库)", "pi05"),
    ("pi05_ricl_mix_run1_task_random", "π0.5-RICL (随机检索)", "pi05"),
    ("pi05_ricl_mix_run1_task_interp", "π0.5-RICL (任务库, 插值)", "pi05"),
    ("pi05_ricl_run1_task", "π0.5-RICL-20任务 (任务库)", "pi05"),
    ("pi05_ricl_mix_ac_run1_task", "π0.5-ICL v2 动作上下文 (任务库)", "pi05"),
    ("pi05_ricl_mix_ac_run1_task_random", "π0.5-ICL v2 动作上下文 (随机检索)", "pi05"),
    ("pi05_ricl_mix_ac_pd_run1_task", "π0.5-ICL v3 动作上下文+指令dropout (任务库)", "pi05"),
    ("pi05_ricl_mix_ac_pd_run1_task_noprompt", "π0.5-ICL v3 (任务库, 不给指令)", "pi05"),
    ("pi05_ricl_mix_ac_pd_run1_task_random", "π0.5-ICL v3 (随机检索)", "pi05"),
    ("pi05_ricl_mix_ac_pd_ema_run1_task", "π0.5-ICL v3+EMA (任务库)", "pi05"),
    ("pi05_ricl_mix_ac_pd_ema_run1_task_noprompt", "π0.5-ICL v3+EMA (任务库, 不给指令)", "pi05"),
    ("pi05_ricl_mix_ac_pd_ema_run1_task_random", "π0.5-ICL v3+EMA (随机检索)", "pi05"),
    ("pi05_ricl_mix_ac_pd_ema_raw_run1_task", "π0.5-ICL v3+EMA 的原始权重 (任务库)", "pi05"),
    ("pi05_ricl_mix_ac_pd_ema_raw_run1_task_noprompt", "π0.5-ICL v3+EMA 的原始权重 (任务库, 不给指令)", "pi05"),
    ("pi05_ricl_mix_ac_pd_ema_constlr_run1_task", "π0.5-ICL v3+EMA 恒定LR (任务库)", "pi05"),
    ("pi05_ricl_mix_ac_pd_ema_constlr_run1_task_noprompt", "π0.5-ICL v3+EMA 恒定LR (任务库, 不给指令)", "pi05"),
    ("pi05_ricl_mix_ac_pd_ema_constlr_run1_task_random", "π0.5-ICL v3+EMA 恒定LR (随机检索)", "pi05"),
    ("pi05_ricl_mix_ac_pd_ema_constlr_raw_run1_task", "π0.5-ICL v3+EMA 恒定LR 的原始权重 (任务库)", "pi05"),
    ("pi05_ricl_mix_ac_pd_ema_constlr_raw_run1_task_noprompt", "π0.5-ICL v3+EMA 恒定LR 的原始权重 (任务库, 不给指令)", "pi05"),
    ("knn_copy_task", "kNN 动作复制（无模型，任务库）", "copy"),
    ("knn_copy_shared", "kNN 动作复制（无模型，共享库）", "copy"),
]
COLORS = {"pi0fast_base": "#9e9e9e", "pi0fast": "#e07b39", "pi05_base": "#607d8b", "pi05": "#2e7dd1", "copy": "#7cb342"}
BASE_OF = {"pi0fast": "pi0_fast_libero", "pi05": "pi05_libero"}
# The four methods shown side by side in the comparison videos.
VIDEO_RUNS = ["pi0_fast_libero", "ricl_run1_task", "pi05_libero", "pi05_ricl_mix_run1_task"]


def load_run(name: str) -> dict[int, dict]:
    out = {}
    for f in sorted((EVAL / name).glob("task_*.json")):
        r = json.loads(f.read_text())
        out[r["task_id"]] = r
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(a: dict, b: dict) -> tuple[int, int, float]:
    from libero_icl.summarize import mcnemar_exact

    n10 = n01 = 0
    for t in set(a) & set(b):
        sa = {tr["init_state"]: tr["success"] for tr in a[t]["trials"]}
        sb = {tr["init_state"]: tr["success"] for tr in b[t]["trials"]}
        for i in set(sa) & set(sb):
            n10 += sa[i] and not sb[i]
            n01 += sb[i] and not sa[i]
    return n10, n01, mcnemar_exact(n10, n01)


# ----------------------------------------------------------------------------------------------------------- figures


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont(FONT)
    # Per-glyph fallback: Latin, digits and Greek from DejaVu Sans, CJK from Droid Sans Fallback.
    plt.rcParams["font.family"] = ["DejaVu Sans", font_manager.FontProperties(fname=FONT).get_name()]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def fig_success(runs, labels, families, path):
    plt = _plt()
    names = list(runs)
    rates, lo, hi = [], [], []
    for n in names:
        k = sum(r["num_success"] for r in runs[n].values())
        m = sum(r["num_trials"] for r in runs[n].values())
        rates.append(k / max(m, 1))
        a, b = wilson(k, m)
        lo.append(rates[-1] - a)
        hi.append(b - rates[-1])
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 1.2))
    y = np.arange(len(names))[::-1]
    ax.barh(y, [100 * r for r in rates], xerr=[[100 * v for v in lo], [100 * v for v in hi]],
            color=[COLORS[families[n]] for n in names], capsize=3)
    for yi, r, h, n in zip(y, rates, hi, names, strict=True):
        ax.text(100 * (r + h) + 1.0, yi, f"{100 * r:.1f}%", va="center", fontsize=9)
    ax.set_yticks(y, [labels[n] for n in names], fontsize=9)
    ax.set_xlabel("成功率 (%)，LIBERO-90 未见任务 20–69（去掉 51），每任务 10 次；误差线为 Wilson 95% 区间")
    ax.set_xlim(0, max(100 * max(rates) + 15, 30))
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_per_task(runs, labels, path):
    plt = _plt()
    names = list(runs)
    tasks = sorted(set().union(*[r.keys() for r in runs.values()]))
    mat = np.full((len(tasks), len(names)), np.nan)
    prompts = {}
    for j, n in enumerate(names):
        for i, t in enumerate(tasks):
            if t in runs[n]:
                mat[i, j] = runs[n][t]["num_success"]
                prompts[t] = runs[n][t]["prompt"]
    fig, ax = plt.subplots(figsize=(6.5 + 0.9 * len(names), 0.28 * len(tasks) + 3.0))
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=10, aspect="auto")
    for i in range(len(tasks)):
        for j in range(len(names)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] < 6 else "black")
    ax.set_xticks(range(len(names)), [labels[n] for n in names], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(tasks)), [f"{t}: {prompts[t][:48]}" for t in tasks], fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.03, label="成功次数 / 10")
    ax.set_title("每个任务的成功次数（行：LIBERO-90 任务；列：方法）", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_paired(runs, labels, path):
    plt = _plt()
    pairs = [(BASE_OF["pi0fast"], "ricl_run1_task"), (BASE_OF["pi05"], "pi05_ricl_mix_run1_task")]
    pairs = [p for p in pairs if p[0] in runs and p[1] in runs]
    if not pairs:
        return False
    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4.8), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (b, m) in zip(axes[0], pairs, strict=True):
        ts = sorted(set(runs[b]) & set(runs[m]))
        x = np.array([runs[b][t]["num_success"] for t in ts]) + rng.uniform(-0.15, 0.15, len(ts))
        y = np.array([runs[m][t]["num_success"] for t in ts]) + rng.uniform(-0.15, 0.15, len(ts))
        ax.scatter(x, y, s=22, color=COLORS["pi05" if "pi05" in m else "pi0fast"], alpha=0.8)
        ax.plot([0, 10], [0, 10], "k--", lw=0.8)
        for t, xi, yi in zip(ts, x, y, strict=True):
            if abs(runs[b][t]["num_success"] - runs[m][t]["num_success"]) >= 4:
                ax.annotate(str(t), (xi, yi), fontsize=7, xytext=(3, 3), textcoords="offset points")
        n10, n01, p = mcnemar(runs[m], runs[b])
        ax.set_title(f"{labels[m]}\nvs {labels[b]}\n配对 McNemar：只有 ICL 成功 {n10}，只有基线成功 {n01}，p={p:.2g}", fontsize=9)
        ax.set_xlabel(f"{labels[b]} 成功次数")
        ax.set_ylabel(f"{labels[m]} 成功次数")
        ax.set_xlim(-0.6, 10.6)
        ax.set_ylim(-0.6, 10.6)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def parse_losses(log: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    steps, losses = [], []
    if log.exists():
        for line in log.read_text(errors="ignore").splitlines():
            m = re.search(r"Step (\d+): .*?loss=([0-9.eE+-]+)", line)
            if m:
                steps.append(int(m.group(1)))
                losses.append(float(m.group(2)))
    return np.array(steps), np.array(losses)


def fig_loss(path) -> bool:
    plt = _plt()
    curves = [
        ("RICL-π0-FAST：FAST token 交叉熵（含插值）", ICL_ROOT / "logs/train/ricl_run1.log", COLORS["pi0fast"]),
        ("π0.5-RICL：flow matching MSE", ICL_ROOT / "logs/train/pi05_libero_ricl_mix_run1.log", COLORS["pi05"]),
        ("π0.5-ICL v2 动作上下文：flow matching MSE", ICL_ROOT / "logs/train/pi05_libero_ricl_mix_ac_run1.log", COLORS["pi05"]),
        ("π0.5-ICL v3 动作上下文+指令dropout：flow matching MSE", ICL_ROOT / "logs/train/pi05_libero_ricl_mix_ac_pd_run1.log", COLORS["pi05"]),
    ]
    curves = [(t, *parse_losses(p), c) for t, p, c in curves]
    curves = [c for c in curves if len(c[1])]
    if not curves:
        return False
    fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 3.6), squeeze=False)
    for ax, (title, s, l, c) in zip(axes[0], curves, strict=True):
        ax.plot(s, l, color=c, alpha=0.35, lw=0.8)
        if len(l) > 20:
            k = 20
            ax.plot(s[k - 1:], np.convolve(l, np.ones(k) / k, mode="valid"), color=c, lw=1.8)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("训练步")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def retrieval_records(run: dict[int, dict]):
    for t, r in run.items():
        for tr in r["trials"]:
            for k, inf in enumerate(tr.get("retrieval") or []):
                yield t, tr, k, inf


def fig_distance(runs, labels, path) -> bool:
    plt = _plt()
    names = [n for n in runs if any(True for _ in retrieval_records(runs[n]))]
    if not names:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    bins = np.linspace(0, 1, 41)
    for n in names:
        first = [inf["query_distance"] for _, _, k, inf in retrieval_records(runs[n]) if k == 0]
        allv = [inf["query_distance"] for _, _, _, inf in retrieval_records(runs[n])]
        axes[0].hist(first, bins=bins, histtype="step", lw=1.5, label=labels[n], density=True)
        axes[1].hist(allv, bins=bins, histtype="step", lw=1.5, label=labels[n], density=True)
    axes[0].set_title("每个 episode 第一次检索：查询到最近示范帧的归一化距离", fontsize=9)
    axes[1].set_title("整个 episode 的所有检索（1.0 = 超过训练集最大距离）", fontsize=9)
    for ax in axes:
        ax.set_xlabel("d / d_max")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# ------------------------------------------------------------------------------------------------- images / videos


def _font(size: int, cjk: bool = True):
    from PIL import ImageFont

    return ImageFont.truetype(FONT if cjk else latin_font(), size)


def draw_text(draw, xy, text: str, size: int, fill) -> None:
    """PIL has no font fallback: draw runs of CJK characters with Droid and everything else with DejaVu."""
    x, y = xy
    runs: list[tuple[bool, str]] = []
    for ch in text:
        cjk = ord(ch) >= 0x2E80
        if runs and runs[-1][0] == cjk:
            runs[-1] = (cjk, runs[-1][1] + ch)
        else:
            runs.append((cjk, ch))
    for cjk, s in runs:
        f = _font(size, cjk)
        draw.text((x, y), s, font=f, fill=fill)
        x += draw.textlength(s, font=f)


def label_image(img: np.ndarray, text: str, color=(255, 255, 255), bg=(0, 0, 0), size: int = 14, height: int = 22) -> np.ndarray:
    from PIL import Image, ImageDraw

    h, w = img.shape[:2]
    canvas = Image.new("RGB", (w, h + height), bg)
    canvas.paste(Image.fromarray(img), (0, height))
    draw_text(ImageDraw.Draw(canvas), (4, 2), text, size, color)
    return np.asarray(canvas)


def demo_frame(task_id: int, ep: int, step: int) -> np.ndarray:
    d = DATA / (f"task_{task_id:02d}" if task_id < 100 else f"task_{task_id:03d}") / f"ep_{ep:02d}"
    return np.asarray(np.load(d / "top_image.npy", mmap_mode="r")[step])


def read_video(path: str) -> list[np.ndarray]:
    import imageio

    return [np.asarray(f) for f in imageio.mimread(path, memtest=False)]


def trial0_video(name: str, task: int) -> tuple[list[np.ndarray], bool] | None:
    files = glob.glob(str(EVAL / name / "videos" / f"task_{task:02d}_trial_0_*.mp4"))
    if not files:
        return None
    return read_video(files[0]), files[0].endswith("success.mp4")


def write_video(path: pathlib.Path, frames: list[np.ndarray], fps: int = 20) -> None:
    import imageio

    imageio.mimwrite(path, frames, fps=fps, macro_block_size=8, quality=7)


def _pad_to(img: np.ndarray, h: int, w: int) -> np.ndarray:
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[: img.shape[0], : img.shape[1]] = img
    return out


def compare_video(runs, labels, task: int, path: pathlib.Path) -> bool:
    panels = []
    for n in VIDEO_RUNS:
        v = trial0_video(n, task) if n in runs else None
        if v is not None:
            panels.append((n, *v))
    if len(panels) < 2:
        return False
    length = max(len(f) for _, f, _ in panels)
    frames = []
    prompt = next(iter(runs[panels[0][0]][task]["prompt"] for _ in [0]))
    for k in range(0, length, 2):  # every second env step, played at 20 fps = 4x real time (env runs at 20 Hz)
        tiles = []
        for n, f, ok in panels:
            img = np.kron(f[min(k, len(f) - 1)], np.ones((2, 2, 1), dtype=np.uint8))  # 448x448
            done = k >= len(f) - 1
            status = ("成功" if ok else "失败") if done else f"step {min(k, len(f) - 1)}"
            color = (120, 255, 120) if (done and ok) else ((255, 120, 120) if done else (255, 255, 255))
            tiles.append(label_image(label_image(img, status, color=color, size=16, height=24), labels[n], size=15, height=24))
        row = np.concatenate(tiles, axis=1)
        frames.append(label_image(row, f"任务 {task}: {prompt}（同一初始状态，trial 0）", size=18, height=30))
    write_video(path, frames)
    return True


def retrieval_video(run: dict[int, dict], name: str, label: str, task: int, path: pathlib.Path) -> bool:
    v = trial0_video(name, task)
    if v is None or task not in run:
        return False
    frames_q, ok = v
    infos = run[task]["trials"][0].get("retrieval") or []
    if not infos:
        return False
    cache = {}
    out = []
    j = 0
    for k in range(0, len(frames_q), 2):
        while j + 1 < len(infos) and infos[j + 1]["t"] <= k:
            j += 1
        inf = infos[j]
        query = label_image(np.kron(frames_q[k], np.ones((2, 2, 1), dtype=np.uint8)),
                            f"当前观测 step {k}  d/d_max={inf['query_distance']:.2f}", size=15, height=24)
        tiles = []
        for c, (t, ep, st) in enumerate(inf["retrieved"]):
            key = (t, ep, st)
            if key not in cache:
                cache[key] = demo_frame(t, ep, st)
            same = "同任务" if t == task else f"任务 {t}"
            tiles.append(label_image(cache[key], f"#{c + 1} {same} ep{ep} s{st}", size=12, height=20))
        grid = np.concatenate([np.concatenate(tiles[:2], axis=1), np.concatenate(tiles[2:4], axis=1)], axis=0)
        height = max(query.shape[0], grid.shape[0])
        frame = np.concatenate([_pad_to(query, height, query.shape[1]), _pad_to(grid, height, grid.shape[1])], axis=1)
        status = ("成功" if ok else "失败") if k >= len(frames_q) - 2 else "进行中"
        out.append(label_image(frame, f"{label}  任务 {task}: {run[task]['prompt']}  [{status}]  右：当前上下文里的 4 个检索示范帧",
                               size=16, height=28))
    write_video(path, out)
    return True


def retrieval_figure(run: dict[int, dict], name: str, label: str, task: int, path: pathlib.Path) -> bool:
    v = trial0_video(name, task)
    if v is None or task not in run:
        return False
    frames_q, _ = v
    infos = run[task]["trials"][0].get("retrieval") or []
    if not infos:
        return False
    picks = sorted({infos[int(round(q * (len(infos) - 1)))]["t"] for q in (0, 0.25, 0.5, 0.75, 1.0)})
    rows = []
    for t0 in picks:
        inf = next(i for i in infos if i["t"] == t0)
        q = label_image(frames_q[min(t0, len(frames_q) - 1)], f"查询 step {t0} d={inf['query_distance']:.2f}", size=12, height=20)
        tiles = [q]
        for c, (t, ep, st) in enumerate(inf["retrieved"]):
            tiles.append(label_image(demo_frame(t, ep, st), f"#{c + 1} 任务{t} ep{ep} s{st}", size=12, height=20))
        rows.append(np.concatenate(tiles, axis=1))
    img = label_image(np.concatenate(rows, axis=0), f"{label}  任务 {task}: {run[task]['prompt']}（每行：查询帧 + 4 个检索帧）",
                      size=14, height=24)
    from PIL import Image

    Image.fromarray(img).save(path)
    return True


def rollout_strip(runs, labels, task: int, path: pathlib.Path) -> bool:
    rows = []
    for n in VIDEO_RUNS:
        v = trial0_video(n, task) if n in runs else None
        if v is None:
            continue
        f, ok = v
        idx = np.linspace(0, len(f) - 1, 6).astype(int)
        strip = np.concatenate([f[i] for i in idx], axis=1)
        rows.append(label_image(strip, f"{labels[n]}  {'成功' if ok else '失败'}  （{len(f)} 步）", size=13, height=22))
    if len(rows) < 2:
        return False
    w = max(r.shape[1] for r in rows)
    rows = [_pad_to(r, r.shape[0], w) for r in rows]
    from PIL import Image

    Image.fromarray(label_image(np.concatenate(rows, axis=0), f"任务 {task}: {next(iter(runs.values()))[task]['prompt']}",
                                size=14, height=24)).save(path)
    return True


# ----------------------------------------------------------------------------------------------------------- report


def task_grid(path: pathlib.Path, task_ids: list[int], title: str, cols: int = 10) -> bool:
    """First frame of ep_00 of every task, labelled with the task id and a short prompt."""
    from libero_icl.episodes import list_episodes

    tiles = []
    for t in task_ids:
        eps = list_episodes(DATA, [t], max_eps=1)
        if not eps:
            continue
        img = np.asarray(eps[0].load("top_image")[0])[::2, ::2]  # 112x112
        tiles.append(label_image(img, f"{t}", size=12, height=16))
    if not tiles:
        return False
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i : i + cols]
        row += [np.zeros_like(tiles[0])] * (cols - len(row))
        rows.append(np.concatenate(row, axis=1))
    from PIL import Image

    Image.fromarray(label_image(np.concatenate(rows, axis=0), title, size=14, height=24)).save(path)
    return True


def context_figure(path: pathlib.Path) -> bool:
    """What pi0.5-RICL sees for one training sample: 4 retrieved blocks + the query block (images + decoded text)."""
    from PIL import Image, ImageDraw

    from openpi_icl import data as _data

    ns = _data.load_norm_stats("/high_perf_store3/users/fuhu/shared/models/pi05_libero/assets/physical-intelligence/libero/norm_stats.json")
    tf = _data.IclTransform(ns, num_retrieved=4)
    ds = _data.IclLiberoDataset(str(DATA), [9], 4, 10, None)
    raw = ds[len(ds) // 3]
    x = tf(raw)
    pg = tf._pg
    rows = []
    names = [f"检索块 {i + 1}" for i in range(4)] + ["查询块（当前观测）"]
    for b, name in enumerate(names):
        toks = [int(t) for t, m in zip(x["tokens"][b], x["token_mask"][b], strict=True) if m]
        n_fast = sum(1 for t in toks if t >= pg.vocab_size() - 1 - 128 - 2048 and t < pg.vocab_size() - 128)
        text = pg.decode(toks)
        text = re.sub(r"(<loc\d{4}>|<seg\d{3}>|[^\x00-\x7f])+", f" <{n_fast} 个 FAST token> ", text) if n_fast else text
        img = np.concatenate([x["image"]["base_0_rgb"][b], x["image"]["left_wrist_0_rgb"][b]], axis=1)[::2, ::2]
        canvas = Image.new("RGB", (img.shape[1] + 720, img.shape[0] + 8), (255, 255, 255))
        canvas.paste(Image.fromarray(img), (0, 4))
        d = ImageDraw.Draw(canvas)
        draw_text(d, (img.shape[1] + 10, 8), name, 15, (20, 20, 120))
        import textwrap

        for li, chunk in enumerate(textwrap.wrap(text.replace("\n", " \\n "), width=88)[:4]):
            draw_text(d, (img.shape[1] + 10, 32 + 20 * li), chunk, 13, (0, 0, 0))
        rows.append(np.asarray(canvas))
    out = label_image(np.concatenate(rows, axis=0),
                      f"π0.5-RICL 训练样本的上下文（{raw['query_prompt']}）：俯视图 + 腕部图 + 文本", size=14, height=26)
    Image.fromarray(out).save(path)
    return True


def mask_figure(path: pathlib.Path) -> bool:
    """Block-causal attention mask of pi0.5-RICL (each image drawn as 16 tokens instead of 256)."""
    plt = _plt()
    from openpi_icl import data as _data

    ns = _data.load_norm_stats("/high_perf_store3/users/fuhu/shared/models/pi05_libero/assets/physical-intelligence/libero/norm_stats.json")
    x = _data.IclTransform(ns, num_retrieved=4)(_data.IclLiberoDataset(str(DATA), [9], 4, 10, None)[100])
    img_tok = 16
    mask, ar, kind = [], [], []
    for b in range(5):
        for k in range(2):
            mask += [True] * img_tok
            ar += [b > 0 and k == 0] + [False] * (img_tok - 1)
            kind += [0] * img_tok
        valid = x["token_mask"][b]
        mask += list(valid[valid])
        ar += list(x["token_ar"][b][valid])
        kind += [1 if not a else 2 for a in x["token_ar"][b][valid]]
    mask += [True] * 10
    ar += [True] + [False] * 9
    kind += [3] * 10
    mask, ar = np.array(mask), np.array(ar)
    cs = np.cumsum(ar)
    attn = (cs[None, :] <= cs[:, None]) & mask[None, :] & mask[:, None]
    colors = np.array([[0.75, 0.85, 1.0], [1.0, 0.85, 0.6], [1.0, 0.6, 0.6], [0.6, 0.9, 0.6]])
    rgb = np.ones(attn.shape + (3,))
    rgb[attn] = colors[np.array(kind)][None, :, :].repeat(len(kind), 0)[attn]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(rgb, interpolation="nearest")
    ax.set_title("π0.5-RICL 注意力 mask（行看列；蓝=图像，橙=文本前缀，红=检索动作 FAST token，绿=action expert）\n"
                 "块间因果：后面的块能看到前面的块；action expert 看到全部上下文", fontsize=9)
    ax.set_xlabel("key token（每张图只画 16 个 token）")
    ax.set_ylabel("query token")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def pick_video_tasks(runs, k: int) -> list[int]:
    """Tasks where the four video methods disagree most (and every one of them has a trial-0 video)."""
    names = [n for n in VIDEO_RUNS if n in runs]
    common = sorted(set.intersection(*[set(runs[n]) for n in names])) if names else []
    scored = []
    for t in common:
        s = [runs[n][t]["num_success"] for n in names]
        scored.append((max(s) - min(s), max(s), -t, t))
    scored.sort(reverse=True)
    return [t for *_, t in scored[:k]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ICL_ROOT / "report"))
    p.add_argument("--num_video_tasks", type=int, default=6)
    p.add_argument("--no_video", action="store_true")
    args = p.parse_args()
    out = pathlib.Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "videos").mkdir(parents=True, exist_ok=True)

    labels = {n: lab for n, lab, _ in RUNS}
    families = {n: fam for n, _, fam in RUNS}
    runs = {n: load_run(n) for n, _, _ in RUNS}
    runs = {n: r for n, r in runs.items() if r}
    ref_tasks = max(len(r) for r in runs.values())

    md = []
    md.append("## 结果总表\n")
    subset_ref = "ricl_run1_shared" if "ricl_run1_shared" in runs else "ricl_run1_task"
    md.append("LIBERO-90 任务 20–69（训练时没见过，任务 51 没有可重放的示范，去掉），每任务 benchmark 初始状态 0–9 各 1 次。"
              f"“RICL 子集”= `{subset_ref}` 至少成功一次的任务（arXiv:2610.05492 的筛选方式：RICL-Image、共享检索库、不插值）。"
              "McNemar 是和同系列基线在同一批 (任务, 初始状态) 上的配对精确检验。\n")
    ricl_subset = [t for t, r in runs.get(subset_ref, {}).items() if r["num_success"] > 0]
    md.append("| 方法 | 任务数 | 成功/次数 | 成功率 (95% CI) | RICL 子集 | 对基线 McNemar（只 ICL 成功 / 只基线成功 / p） |")
    md.append("| --- | --- | --- | --- | --- | --- |")
    table = {}
    for n in runs:
        r = runs[n]
        k = sum(x["num_success"] for x in r.values())
        m = sum(x["num_trials"] for x in r.values())
        lo, hi = wilson(k, m)
        sub = [t for t in ricl_subset if t in r]
        sk = sum(r[t]["num_success"] for t in sub)
        sm = sum(r[t]["num_trials"] for t in sub)
        base = BASE_OF.get(families[n])
        mc = ""
        if base and base in runs and base != n:
            n10, n01, pv = mcnemar(r, runs[base])
            mc = f"{n10} / {n01} / {pv:.2g}"
        mark = "" if len(r) == ref_tasks else "（未完成）"
        md.append(f"| {labels[n]}{mark} | {len(r)} | {k}/{m} | {100 * k / max(m, 1):.1f}% ({100 * lo:.1f}–{100 * hi:.1f}) | "
                  f"{100 * sk / max(sm, 1):.1f}% ({len(sub)} 个任务) | {mc} |")
        table[n] = {"tasks": len(r), "success": k, "trials": m, "rate": k / max(m, 1), "ci95": [lo, hi],
                    "ricl_subset_rate": sk / max(sm, 1), "ricl_subset_tasks": len(sub)}
    (out / "summary.json").write_text(json.dumps(table, indent=1, ensure_ascii=False))
    md.append("")

    figs = []
    fig_success(runs, labels, families, out / "figures/success.png")
    figs.append(("success.png", "总成功率"))
    fig_per_task(runs, labels, out / "figures/per_task.png")
    figs.append(("per_task.png", "每个任务的成功次数"))
    if fig_paired(runs, labels, out / "figures/paired.png"):
        figs.append(("paired.png", "逐任务配对比较（虚线以上 = ICL 更好）"))
    if fig_loss(out / "figures/loss.png"):
        figs.append(("loss.png", "训练曲线"))
    if fig_distance(runs, labels, out / "figures/retrieval_distance.png"):
        figs.append(("retrieval_distance.png", "检索距离分布"))
    if task_grid(out / "figures/tasks_priming.png", list(range(20)), "RICL priming 任务：LIBERO-90 任务 0–19（每个 20 条示范）"):
        figs.append(("tasks_priming.png", "训练（priming）任务"))
    if task_grid(out / "figures/tasks_eval.png", [t for t in range(20, 70) if t != 51], "评测任务：LIBERO-90 任务 20–69（去掉 51），训练时没见过"):
        figs.append(("tasks_eval.png", "评测任务"))
    if task_grid(out / "figures/tasks_mix.png", list(range(100, 140)), "π0.5-RICL-mix 额外的 priming 任务：LIBERO spatial/object/goal/10（任务号 100–139）"):
        figs.append(("tasks_mix.png", "π0.5-RICL-mix 额外的 priming 任务"))
    if context_figure(out / "figures/context_example.png"):
        figs.append(("context_example.png", "π0.5-RICL 的上下文长什么样"))
    if mask_figure(out / "figures/attention_mask.png"):
        figs.append(("attention_mask.png", "π0.5-RICL 的注意力 mask"))

    # Same-task retrieval rate for the runs with logged retrieval (shared buffers make this informative).
    rates = []
    for n in runs:
        same = total = 0
        for t, _, _, inf in retrieval_records(runs[n]):
            for tt, _, _ in inf["retrieved"]:
                same += tt == t
                total += 1
        if total:
            rates.append(f"| {labels[n]} | {100 * same / total:.1f}% | {total} |")
    if rates:
        md.append("## 在线检索：检索到的示范帧来自本任务的比例\n")
        md.append("| 方法 | 同任务比例 | 检索帧数 |\n| --- | --- | --- |")
        md.extend(rates)
        md.append("")

    md.append("## 图\n")
    for f, cap in figs:
        md.append(f"### {cap}\n\n![{cap}](figures/{f})\n")

    videos = []
    if not args.no_video:
        tasks = pick_video_tasks(runs, args.num_video_tasks)
        md.append("## 视频与可视化\n")
        md.append("对比视频：四种方法在同一初始状态（trial 0）下的执行，2 倍放大，4 倍速。检索视频：左边是当前观测，右边是此刻上下文里的 4 个检索示范帧。\n")
        for t in tasks:
            vpath = out / "videos" / f"compare_task{t:02d}.mp4"
            if compare_video(runs, labels, t, vpath):
                videos.append(vpath.name)
                md.append(f"### 任务 {t}: {runs[VIDEO_RUNS[0]][t]['prompt']}\n")
                md.append(f"- 对比视频：[videos/{vpath.name}](videos/{vpath.name})")
                spath = out / "figures" / f"rollouts_task{t:02d}.png"
                if rollout_strip(runs, labels, t, spath):
                    md.append(f"\n![rollouts](figures/{spath.name})\n")
            for n in ("ricl_run1_task", "pi05_ricl_mix_run1_task"):
                if n in runs:
                    rp = out / "videos" / f"retrieval_{n}_task{t:02d}.mp4"
                    if retrieval_video(runs[n], n, labels[n], t, rp):
                        videos.append(rp.name)
                        md.append(f"- 检索视频（{labels[n]}）：[videos/{rp.name}](videos/{rp.name})")
                    fp = out / "figures" / f"retrieval_{n}_task{t:02d}.png"
                    if retrieval_figure(runs[n], n, labels[n], t, fp):
                        md.append(f"\n![retrieval](figures/{fp.name})\n")
            md.append("")

    narrative = out / "narrative.md"
    head = narrative.read_text() if narrative.exists() else "# 结果报告\n"
    tail_file = out / "narrative_end.md"
    tail = ("\n" + tail_file.read_text()) if tail_file.exists() else ""
    text = head.rstrip() + "\n\n" + "\n".join(md) + "\n" + tail
    (out / "REPORT.md").write_text(text)
    (out / "index.html").write_text(to_html(text))
    print(f"wrote {out / 'REPORT.md'}, {out / 'index.html'}; {len(figs)} figures, {len(videos)} videos")


def to_html(md: str) -> str:
    """Minimal Markdown -> HTML for this report (headings, tables, images, links to videos rendered as players)."""
    lines, out, in_table = md.splitlines(), [], False
    for line in lines:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("- :"):
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
                out.append("<tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cells) + "</tr>")
            else:
                out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        m = re.match(r"^(#+) (.*)", line)
        if m:
            n = len(m.group(1))
            out.append(f"<h{n}>{_inline(m.group(2))}</h{n}>")
        elif line.startswith("!["):
            src = re.search(r"\((.*?)\)", line).group(1)
            out.append(f'<p><img src="{src}" style="max-width:100%"></p>')
        elif ".mp4" in line:
            src = re.search(r"\((videos/.*?\.mp4)\)", line).group(1)
            out.append(f"<p>{_inline(line.lstrip('- '))}<br><video src=\"{src}\" controls loop muted style=\"max-width:100%\"></video></p>")
        elif line.startswith("- "):
            out.append(f"<li>{_inline(line[2:])}</li>")
        elif line.strip():
            out.append(f"<p>{_inline(line)}</p>")
    if in_table:
        out.append("</table>")
    style = ("body{font-family:sans-serif;max-width:1400px;margin:auto;padding:16px;line-height:1.5}"
             "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:4px 8px;font-size:14px}"
             "th{background:#f3f3f3}code{background:#f3f3f3;padding:0 3px}")
    return f"<!doctype html><html><head><meta charset='utf-8'><title>ICL 结果报告</title><style>{style}</style></head><body>" \
           + "\n".join(out) + "</body></html>"


def _inline(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"`(.*?)`", r"<code>\1</code>", s)
    s = re.sub(r"\[(.*?)\]\((.*?)\)", r'<a href="\2">\1</a>', s)
    s = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", s)
    return s


if __name__ == "__main__":
    main()
