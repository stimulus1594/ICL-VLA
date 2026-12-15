"""Timeline of the exploration (trainings and evaluations from the logs) and the ContextFlow figures."""

from __future__ import annotations

import datetime as dt
import glob
import json
import os
import re

import numpy as np

from common import CF, CKPT, COL, EVAL, ICL, RUNS, add_img, arrow, canvas, cf_status, mp, note, plt, rbox, save, tint

import matplotlib.dates as mdates  # noqa: E402


def _hms(s: str) -> int:
    return sum(int(x) * 60 ** i for i, x in enumerate(reversed(s.split(":"))))


def _utc(ts: float) -> dt.datetime:
    return dt.datetime.utcfromtimestamp(ts)


def train_span(cfg: str, log: str):
    """(start, end, host): end = final checkpoint time, start = end - tqdm 'elapsed' of the last attempt."""
    end = _utc((CKPT / cfg / "run1" / "9999" / "_CHECKPOINT_METADATA").stat().st_mtime)
    text = (ICL / "logs" / "train" / log).read_text(errors="ignore")
    el = re.findall(r"elapsed:(\d[\d:]*)", text)[-1]
    host = re.findall(r"Running on: t-\d+-(\w+)-worker", text)[-1]
    return end - dt.timedelta(seconds=_hms(el)), end, host


def eval_span(name: str):
    """(start, end, host) of an evaluation run: first task claim -> last task result."""
    starts, hosts = [], set()
    for c in glob.glob(str(EVAL / name / "task_*.claim")):
        p = open(c).read().split()
        hosts.add(re.search(r"t-\d+-(\w+)-worker", p[0]).group(1))
        starts.append(dt.datetime.strptime(f"{p[2]} {p[3]}", "%Y-%m-%d %H:%M:%S"))
    ends = [_utc(os.path.getmtime(f)) for f in glob.glob(str(EVAL / name / "task_*.json"))]
    return min(starts), max(ends), "/".join(sorted(hosts))


def _progress_times():
    out = {}
    for m in re.finditer(r"^## (\d{4}-\d\d-\d\d \d\d:\d\d(?::\d\d)?) (M\d)", (CF / "PROGRESS.md").read_text(), re.M):
        fmt = "%Y-%m-%d %H:%M:%S" if m.group(1).count(":") == 2 else "%Y-%m-%d %H:%M"
        out[m.group(2)] = dt.datetime.strptime(m.group(1), fmt)
    return out


def fig20_timeline():
    st = cf_status()
    lanes = []  # (label, start, end, color, hatch)
    for cfg, log, name, c in (("pi0_fast_libero_ricl", "ricl_run1.log", "RICL", COL["ricl"]),
                              ("pi05_libero_ricl_mix", "pi05_libero_ricl_mix_run1.log", "v1", COL["v1"]),
                              ("pi05_libero_ricl_mix_ac", "pi05_libero_ricl_mix_ac_run1.log", "v2", COL["v2"]),
                              ("pi05_libero_ricl_mix_ac_pd", "pi05_libero_ricl_mix_ac_pd_run1.log", "v3", COL["v3"])):
        a, b, h = train_span(cfg, log)
        lanes.append((f"训练 {name}（{h}）", a, b, c, None))
        note(f"train_span/{name}", [f"{a:%m-%d %H:%M}", f"{b:%m-%d %H:%M}", h, round((b - a).total_seconds() / 3600, 1)])
    evals = list(RUNS) + ["pi05_ricl_mix_ac_2000_task_2trials"]
    spans = []
    for n in evals:
        a, b, h = eval_span(n)
        label = RUNS[n][0] if n in RUNS else "v2（2000 步，每任务 2 次）"
        c = COL[RUNS[n][1]] if n in RUNS else COL["v2"]
        spans.append((f"评测 {label}（{h}）", a, b, c, None))
    lanes += sorted(spans, key=lambda x: x[1])
    pt = _progress_times()
    lanes.append(("ContextFlow M0–M2（5fnmt）", pt["M0"] - dt.timedelta(minutes=5), pt["M2"], COL["cf"], None))
    lanes.append(("ContextFlow B0 训练（4l4g9）", st["start"], st["now"], COL["cf"], None))
    fig, ax = plt.subplots(figsize=(15, 9.6))
    y = np.arange(len(lanes))[::-1]
    for yi, (l, a, b, c, hatch) in zip(y, lanes, strict=True):
        ax.barh(yi, mdates.date2num(b) - mdates.date2num(a), left=mdates.date2num(a), color=c, height=0.66, hatch=hatch)
    ax.barh(y[-1], mdates.date2num(st["eta"]) - mdates.date2num(st["now"]), left=mdates.date2num(st["now"]), color="white",
            edgecolor=COL["cf"], hatch="///", height=0.66)
    ax.set_yticks(y, [l for l, *_ in lanes], fontsize=8.2)
    kill = _utc((ICL / "logs" / "v2_jobs_t-20261118181804-f7nx7-worker-0.log").stat().st_mtime)
    restart = dt.datetime.strptime(
        re.search(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]", (ICL / "logs" / "v2_jobs_t-20261126001512-qkjhj-worker-0.log").read_text()).group(1),
        "%Y-%m-%d %H:%M:%S")
    for when, text, c, ha in ((kill, f"{kill:%m-%d %H:%M} f7nx7 上的\n任务全部被杀 ", "#c0392b", "right"),
                              (restart, f" {restart:%m-%d %H:%M}\n 在 qkjhj 上重启", "#2e7d32", "left"),
                              (st["now"], f"现在\n{st['now']:%m-%d %H:%M}", "#333333", "center")):
        ax.axvline(mdates.date2num(when), color=c, lw=1.2, ls="--")
        ax.text(mdates.date2num(when), y[0] + 1.1, text, color=c, fontsize=8.5, ha=ha, va="bottom")
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    ax.set_xlim(mdates.date2num(dt.datetime(2026, 11, 23, 19)), mdates.date2num(st["eta"] + dt.timedelta(hours=1)))
    ax.set_ylim(-0.8, len(lanes) + 1.6)
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel("时间（UTC）；括号里是机器（任务号的最后 5 位）；B0 的斜线段是按当前速度估计的剩余时间")
    save(fig, "fig20_timeline")
    note("kill_time", f"{kill:%m-%d %H:%M:%S}")
    note("restart_time", f"{restart:%m-%d %H:%M:%S}")


def fig21_cf_arch():
    d = CF / "data" / "libero4" / "task_135"  # S1, its A8 demo is LeRobot episode 1278 = ep_00 (see meta.json)
    meta = json.loads((d / "ep_00" / "meta.json").read_text())
    top, wrist = np.load(d / "ep_00" / "top_image.npy"), np.load(d / "ep_00" / "wrist_image.npy")
    state, actions = np.load(d / "ep_00" / "state.npy"), np.load(d / "ep_00" / "actions.npy")
    idx = np.linspace(0, len(top) - 1, 8).round().astype(int)
    W, H = 15.6, 8.4
    fig, ax = canvas(W, H)
    ax.text(0.2, H - 0.12, "ContextFlow-π0.5：整条示范压缩成 128 个 token，由单独的上下文专家和当前观测一起编码", fontsize=11.5,
            va="top", weight="bold")
    ax.text(0.2, H - 0.5, f"示范：S1 的固定示范（LeRobot episode 1278，{meta['length']} 帧）：{meta['prompt']}", fontsize=8.8, va="top")
    s = 0.56
    for row, (arr, name) in enumerate(((top, "俯视"), (wrist, "腕部"))):
        y = H - 1.55 - row * (s + 0.12)
        ax.text(0.2, y + s / 2, name, fontsize=8.5, va="center")
        for j, i in enumerate(idx):
            add_img(fig, 0.75 + j * (s + 0.04), y, s, s, arr[i])
    ax.text(0.75, H - 1.55 - 2 * (s + 0.12) + s + 0.03, "每路相机均匀取 8 帧（含首尾）", fontsize=7.8, color="#555555", va="top")
    for k, (arr, name, yy) in enumerate(((state, "状态（8 维）", 3.6), (actions, "动作（7 维）", 2.35))):
        pax = fig.add_axes([0.75 / W, yy / H, 4.7 / W, 0.85 / H])
        tt = np.linspace(0, 1, len(arr))
        pax.plot(tt, (arr - arr.mean(0)) / (arr.std(0) + 1e-6), lw=0.8)
        pax.set_xticks([])
        pax.set_yticks([])
        pax.set_title(f"{name}：按时间重采样到 128 步", fontsize=8, loc="left", pad=2)
    blocks = [  # (x, y, w, h, color, text)
        (5.95, 5.55, 2.45, 1.25, "#aed6f1", "图像压缩器（4 层）\n32 个 query，交叉注意力\n→ 自注意力 → MLP\n每路相机 32 个 token"),
        (5.95, 3.55, 2.45, 0.95, "#f9e79f", "状态压缩器（2 层）\n32 个 token"),
        (5.95, 2.3, 2.45, 0.95, "#f5b7b1", "动作压缩器（2 层）\n32 个 token"),
    ]
    for x, y, w, h, c, t in blocks:
        rbox(ax, x, y, w, h, c, "#555555", lw=1, r=0.08)
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5, linespacing=1.35)
    arrow(ax, (5.45, 6.15), (5.93, 6.15), lw=1.4, ms=12)
    arrow(ax, (5.5, 4.02), (5.93, 4.02), lw=1.4, ms=12)
    arrow(ax, (5.5, 2.77), (5.93, 2.77), lw=1.4, ms=12)
    rbox(ax, 8.8, 2.3, 0.9, 4.5, "#ebdef0", "#7d3c98", lw=1.2, r=0.08)
    ax.text(9.25, 4.55, "128 个\n示范\ntoken\n\n2×32\n+ 32\n+ 32", ha="center", va="center", fontsize=8.5, linespacing=1.3)
    for y0 in (6.15, 4.02, 2.77):
        arrow(ax, (8.42, y0), (8.78, y0), lw=1.2, ms=10)
    cur = np.load(d / "ep_01" / "top_image.npy")[0], np.load(d / "ep_01" / "wrist_image.npy")[0]
    add_img(fig, 6.0, 0.3, 1.05, 1.05, cur[0], title="当前俯视", fs=7.5)
    add_img(fig, 7.15, 0.3, 1.05, 1.05, cur[1], title="当前腕部", fs=7.5)
    rbox(ax, 8.4, 0.38, 1.7, 0.9, "#d6eaf8", "#555555", lw=1, r=0.08)
    ax.text(9.25, 0.83, "SigLIP（冻结）\n512 个图像 token\n+ 指令 + 离散状态", ha="center", va="center", fontsize=7.8, linespacing=1.3)
    ax.text(6.0, 1.6, "当前观测（示意：同一任务另一条 episode 的第一帧）", fontsize=7.8, color="#555555")
    rbox(ax, 10.25, 1.2, 2.25, 5.6, tint(COL["cf"], 0.12), COL["cf"], lw=1.8, r=0.12)
    ax.text(11.37, 5.9, "上下文专家\n（Gemma 2B 形状）", ha="center", va="center", fontsize=10, weight="bold", linespacing=1.3)
    ax.text(11.37, 4.2, "CF-A：transformer 层\n随机初始化（按论文）\n\nCF-B：用 pi05_base\n的权重\n\n都全量训练", ha="center",
            va="center", fontsize=8.6, linespacing=1.35)
    ax.text(11.37, 1.85, "示范块内部双向；\n当前块看得到示范，\n示范看不到当前块", ha="center", va="center", fontsize=8, linespacing=1.3,
            color="#555555")
    arrow(ax, (9.72, 4.55), (10.23, 4.55), lw=1.6)
    arrow(ax, (10.12, 0.83), (10.6, 1.18), lw=1.6)
    rbox(ax, 12.95, 2.6, 2.4, 3.1, tint("#27ae60", 0.15), "#27ae60", lw=1.8, r=0.12)
    ax.text(14.15, 4.9, "动作专家\ngemma_300m", ha="center", va="center", fontsize=10, weight="bold", linespacing=1.3)
    ax.text(14.15, 3.5, "pi05_base 权重 + LoRA\n（rank 32，α 32）\n50 个带噪动作 token\n看得到全部前缀", ha="center", va="center",
            fontsize=8.4, linespacing=1.35)
    arrow(ax, (12.52, 4.15), (12.93, 4.15), lw=1.6)
    ax.text(14.15, 2.1, "flow matching 10 步\n→ 50 步动作块\n（每 5 步重新推理）", ha="center", va="center", fontsize=8.6, linespacing=1.35)
    ax.text(12.95, 0.85, "推理时示范块的 KV 每个任务只算一次：\n缓存 103 ms，之后每次推理 122 ms\n（不带示范的 π0.5 是 114 ms）",
            fontsize=8.2, va="center", linespacing=1.4, color="#555555")
    ax.text(0.2, 0.62, "参数量（M）：SigLIP 414.8（冻结）；压缩器 143.2；\n上下文专家 2508.5；动作专家 427.9（冻结）+ LoRA 22.1",
            fontsize=8.2, va="center", linespacing=1.4, color="#555555")
    save(fig, "fig21_cf_arch")


def fig22_cf_status():
    st = cf_status()
    pt = _progress_times()
    fig = plt.figure(figsize=(15, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.55, 2], width_ratios=[1.7, 1], hspace=0.35, wspace=0.18)
    a0 = fig.add_subplot(gs[0, :])
    a0.axis("off")
    a0.set_xlim(0, 8)
    a0.set_ylim(0, 1)
    frac = st["step"] / st["total"]
    ms = [("M0", "环境", "done"), ("M1", "数据", "done"), ("M2", "代码 + 单测", "done"), ("M3", "GPU 冒烟", "done"),
          ("M4", f"B0 + 门槛\n训练 {100 * frac:.0f}%", "run"), ("M5", "CF-A / CF-B", "todo"), ("M6", "c1–c6 评测", "todo"),
          ("M7", "报告", "todo")]
    for i, (m, t, s) in enumerate(ms):
        c = {"done": "#27ae60", "run": "#f39c12", "todo": "#bdc3c7"}[s]
        a0.add_patch(mp.FancyBboxPatch((i + 0.06, 0.1), 0.88, 0.8, boxstyle="round,pad=0,rounding_size=0.08", fc=tint(c, 0.25),
                                       ec=c, lw=2, transform=a0.transData))
        when = f"\n{pt[m]:%m-%d %H:%M}" if m in pt else ""
        a0.text(i + 0.5, 0.5, f"{m} {t}{when}", ha="center", va="center", fontsize=8.6, linespacing=1.3)
    a0.set_title("里程碑（绿 = 完成，橙 = 进行中，灰 = 待做；时间是 PROGRESS.md 的记录，UTC）", fontsize=10, loc="left")
    a1 = fig.add_subplot(gs[1, 0])
    cf_end = st["eta"] + dt.timedelta(hours=14.7)  # PROGRESS.md: CF-A on 4 GPUs 2.65 s/step -> 20k steps ~14.7 h
    plan = [("B0 训练（8 卡，30k 步）", st["start"], st["now"], st["eta"]),
            ("CF-A 训练（GPU 0–3，20k 步）", None, st["eta"], cf_end), ("CF-B 训练（GPU 4–7，20k 步）", None, st["eta"], cf_end),
            ("c1–c6 评测 + 报告", None, cf_end, cf_end + dt.timedelta(hours=1)),
            ("可选：strict 划分（B0-strict、CF-B-strict）", None, cf_end + dt.timedelta(hours=1), cf_end + dt.timedelta(hours=17))]
    y = np.arange(len(plan))[::-1]
    for yi, (l, a, b, c) in zip(y, plan, strict=True):
        if a is not None:
            a1.barh(yi, mdates.date2num(b) - mdates.date2num(a), left=mdates.date2num(a), color=COL["cf"], height=0.6)
        a1.barh(yi, mdates.date2num(c) - mdates.date2num(b), left=mdates.date2num(b), color="white", edgecolor=COL["cf"],
                hatch="///", height=0.6)
    a1.scatter([mdates.date2num(st["eta"])], [y[0] - 0.55], marker="v", color="#f39c12", s=60, zorder=5)
    a1.text(mdates.date2num(st["eta"] - dt.timedelta(minutes=40)), y[0] - 0.55, "B0 训完后：B1×4 + M4 门槛评测\n（训练任务 ≥ 70% 才继续）",
            fontsize=8, ha="right", va="center", color="#b9770e")
    a1.axvline(mdates.date2num(st["now"]), color="#333333", ls="--", lw=1)
    a1.text(mdates.date2num(st["now"]), y[0] + 0.55, f"现在 {st['now']:%m-%d %H:%M}", fontsize=8.5, ha="center")
    a1.set_yticks(y, [p[0] for p in plan], fontsize=9)
    a1.xaxis_date()
    a1.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
    a1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    a1.set_ylim(-0.9, len(plan) - 0.2)
    a1.grid(axis="x", alpha=0.3)
    a1.set_title("计划（实心 = 已完成，斜线 = 估计）：B0 按当前速度，CF 按 PROGRESS.md 的 2.65 s/步", fontsize=10, loc="left")
    a2 = fig.add_subplot(gs[1, 1])
    s, l = st["steps"], st["losses"]
    a2.plot(s, l, color=COL["cf"], alpha=0.3, lw=0.8)
    if len(l) > 10:
        a2.plot(s[9:], np.convolve(l, np.ones(10) / 10, mode="valid"), color=COL["cf"], lw=2)
    a2.set_yscale("log")
    a2.set_xlim(0, st["total"])
    a2.set_xlabel("训练步")
    a2.set_title(f"B0 loss：{l[0]:.3f} → {l[-1]:.3f}（第 {s[-1]:,} 步，{st['rate']:.1f} s/步）", fontsize=10, loc="left")
    a2.grid(alpha=0.25, which="both")
    save(fig, "fig22_cf_status")
    note("cf", {"step": st["step"], "total": st["total"], "now": f"{st['now']:%m-%d %H:%M}", "eta": f"{st['eta']:%m-%d %H:%M}",
                "start": f"{st['start']:%m-%d %H:%M}", "loss0": float(l[0]), "loss_last": float(l[-1]), "cf_end": f"{cf_end:%m-%d %H:%M}"})
