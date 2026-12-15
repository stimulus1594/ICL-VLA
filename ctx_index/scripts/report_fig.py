"""Figures of the ctx_index report (outputs/report/figures/*.png) and the list of cuts and fixes."""

from __future__ import annotations

import json

import numpy as np

import make_report as R
import report_data as D

INDEX_TIMES = (0, 40, 80, 120)  # GOAL.md section 7: t of the index figure
O1_EPISODE = 814  # O1's A8 demonstration (GOAL.md section 1.1)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    cjk = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"  # the only CJK font on the machine
    try:
        font_manager.fontManager.addfont(cjk)
        fam = ["DejaVu Sans", "Droid Sans Fallback"]
    except (OSError, RuntimeError):
        fam = ["DejaVu Sans"]
    plt.rcParams.update({"font.size": 8, "font.family": fam})
    return plt


def index_figure() -> tuple[str, dict]:
    """O1's A8 demonstration: frames and steps of U, K, L, GL at t = 0, 40, 80, 120 (L / GL aligned by phase with the
    demonstration as its own rollout). Returns the figure and the indices it shows."""
    from contextflow import ctx_index as ci
    from contextflow import data as _data

    plt = _plt()
    ep = _data.find_episode(f"{D.ZW}/contextflow_pi05/data/libero4", O1_EPISODE)
    acts, st = np.asarray(ep.load("actions")), np.asarray(ep.load("state"))
    top = np.asarray(ep.load("top_image"))
    seg = ci.segment_demo(acts, st)
    L = seg.length
    inner = [int(b) for b in seg.bounds[1:-1]]
    rows = [("U", None), ("K", None)] + [(x, t) for x in ("L", "GL") for t in INDEX_TIMES]
    data = {"lerobot_episode": O1_EPISODE, "length": int(L), "bounds": [int(b) for b in seg.bounds], "rows": []}
    n = len(rows)
    rh = 0.98 / n  # the bottom 2% holds the caption
    fig = plt.figure(figsize=(13, 1.38 * n))
    x0, dx, w = 0.13, 0.0715, 0.066
    for r, (index, t) in enumerate(rows):
        j = None
        if t is not None:
            _, j = ci.train_alignment(seg, acts, st, t)
        fi = ci.frame_indices(index, L, j=j, seg=seg)
        si = ci.step_indices(index, L, j=j)
        data["rows"].append({"index": index, "t": t, "j": None if j is None else int(j),
                             "frames": [int(x) for x in fi], "steps": [int(x) for x in si]})
        base = 1 - (r + 1) * rh
        for c in range(len(fi)):
            ax = fig.add_axes([x0 + c * dx, base + 0.30 * rh, w, 0.56 * rh])
            ax.imshow(top[min(max(int(fi[c]), 0), L - 1)])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(str(int(fi[c])) + ("" if 0 <= fi[c] < L else "→" + str(min(max(int(fi[c]), 0), L - 1))),
                         fontsize=6, pad=1)
        ax = fig.add_axes([x0, base + 0.10 * rh, 12 * dx - (dx - w), 0.10 * rh])
        ax.scatter(si, np.zeros_like(si), s=3, marker="|", color="k", lw=0.5)
        ax.axvspan(0, L - 1, color="tab:blue", alpha=0.08)
        for b in inner:
            ax.axvline(b, color="tab:red", lw=0.9)
        ax.set_xlim(-20, L + 115)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=5, pad=1, length=2)
        lab = f"{index}（静态：每个任务一次）" if t is None else f"{index}  t={t}  j={j}"
        fig.text(0.005, base + 0.55 * rh, lab, fontsize=8, va="center")
        fig.text(0.005, base + 0.15 * rh, f"{len(fi)} 帧 / {len(si)} 步", fontsize=6, va="center", color="gray")
    fig.text(x0, 0.004, f"下方条带：取的步（黑），示范范围 0–{L - 1}（浅蓝），分段边界 {' / '.join(map(str, inner))}（红）；"
             "超出两端的步按规则填充；缩略图上的数是帧号（a→b：超出两端，用端点 b）", fontsize=7, color="gray")
    f = R.FIG / "index_o1.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    return f"figures/{f.name}", data


JT_PANELS = [(m, p, k, i) for m in ("ci_l", "ci_gl", "ci_l_state", "ci_l_vis")
             for p, k, i in (("none", "O1", 0), ("shift10", "O1", 0), ("none", "S1", 1))]


def jt_figure(N) -> str | None:
    from contextflow import ctx_diag

    plt = _plt()
    panels = []
    for m, p, k, i in JT_PANELS:
        c = D.cell(m, p, k)
        if c is None:
            continue
        rec = c["retrieval"][i]
        ds = R.demo_state_of(c["demo"]["lerobot_episode"])
        te = ctx_diag.trial_errors(rec, ds, c["succ"][i])
        if te is None:
            continue
        panels.append((m, p, k, i, c["succ"][i], te, c["demo"]["segments"]["task"]["bounds"]))
    if not panels:
        return None
    cols = 3
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.6 * rows), squeeze=False)
    for ax, (m, p, k, i, s, te, bounds) in zip(axes.flat, panels):
        ax.plot(te["t"], te["j"], ".-", ms=3, lw=0.8, label="j（策略）")
        ax.plot(te["t"], te["j_star"], ".-", ms=3, lw=0.8, label="j*（事后 DTW）")
        ax.plot([0, max(te["t"])], [0, max(te["t"])], ":", color="gray", lw=0.6, label="j = t")
        for b in bounds[1:-1]:
            ax.axhline(b, color="tab:red", lw=0.5)
        ax.set_title(f"{m} {p} {k} 初始状态 {i}（{'成功' if s else '失败'}）", fontsize=8)
        ax.set_xlabel("t（本回合的步，从第一次推理算起）")
        ax.set_ylabel("示范步")
        ax.legend(fontsize=6)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    f = R.FIG / "jt_curves.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    return f"figures/{f.name}"


def loss_figure(N) -> str | None:
    plt = _plt()
    runs = {n: v for n, v in N["training"].items() if v and v["losses"]}
    runs.update({f"{n}（参考）": v for n, v in N.get("training_reference", {}).items() if v and v["losses"]})
    if not runs:
        return None
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 3.4))
    for n, v in runs.items():
        s = np.asarray(v["losses"], dtype=float)
        a0.plot(s[:, 0], s[:, 1], lw=0.8, label=n)
        k = s[:, 0] >= 10000
        x, y = s[k, 0], s[k, 1]
        w = 10  # 10 logged points = 500 steps
        if len(y) >= w:
            a1.plot(x[w - 1:], np.convolve(y, np.ones(w) / w, mode="valid"), lw=1.0, label=n)
    a0.set_yscale("log")
    a0.set_xlabel("步")
    a0.set_ylabel("loss（每 50 步的均值）")
    a0.set_title("全程（对数坐标）", fontsize=8)
    a1.set_xlabel("步")
    a1.set_ylabel("loss（500 步滑动平均）")
    a1.set_title("第 10000–19999 步", fontsize=8)
    a1.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    f = R.FIG / "loss.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    return f"figures/{f.name}"


def make_all(N) -> dict:
    idx, data = index_figure()
    N["index_figure"] = data
    N["jt_panels"] = [{"model": m, "perturb": p, "task": k, "init_state": i} for m, p, k, i in JT_PANELS]
    return {"index": idx, "jt": jt_figure(N), "loss": loss_figure(N)}


def cuts_and_fixes(N) -> list[str]:
    out = []
    st = R.CI / "outputs" / "pipeline"
    cuts = sorted(st.glob("cut_*.done")) if st.exists() else []
    pl = N.get("pipeline", {})
    h = {k: (v or {}).get("hours") for k, v in pl.items()}
    if cuts:
        out += [f"- 砍掉：{c.read_text().strip()}" for c in cuts]
    else:
        out.append("- 没有砍掉任何训练或格子。第 4.3 节的时间门槛：第 1 轮评测完（M2 结束）时距 M0 开始 "
                   f"{h.get('r1_eval')} h（门槛 30 h，没到，训了 `ci_k`）；第 2 轮的 D 格子做完（M3 结束）时 {h.get('r2_d')} h"
                   f"（门槛 50 h，没到，训了 `ci_v9_{N['best']}`）；第 3 轮评测完时 {h.get('r3_eval')} h"
                   "（`outputs/pipeline/*.done`）。")
    import subprocess

    r = subprocess.run(["git", "--no-optional-locks", "-C", str(R.CI / "code"), "log", "--oneline", "ci_m1..HEAD"],
                       capture_output=True, text=True)
    after = [x for x in r.stdout.splitlines() if x.strip()]
    N["code_commits_after_ci_m1"] = after
    if after:
        out.append(f"- 打 `ci_m1` 以后代码有 {len(after)} 个提交：" + "；".join(after))
    else:
        out.append("- 打 `ci_m1` 以后 `$CI/code` 没有新提交：索引、对齐、抖动、配置和策略的代码都没改，所有训练和评测都用 `ci_m1`"
                   "（每个结果文件的 `code_version` 都是 `ci_m1`，`outputs/m2`、`m3`、`m4` 的 `cells_check.json`）。")
    fx = R.OUT / "fixes.json"
    N["fixes"] = json.loads(fx.read_text()) if fx.exists() else []
    for x in N["fixes"]:
        out.append(f"- 修过：{x}")
    return out
