"""Method figures added on 2026-12-13 (run on the experiment machine):

    /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python scripts/make_method_figures.py

figures/vlm_critic_method.pdf  queries, training data and test sets of the VLM critics (E1.3)
figures/stage_method.pdf       stage-conditioned retrieval of micro-demonstrations (E0, App. app:index)

Camera frames are real (read only):
  VLM critic: the example of reports/vlm_critic_20261209 (rule: in vlm_critic/A/data/queries/rollout_test_unseen_sub, task
    O1, the first successful episode in file order; its last-frame success query and its first subgoal query with label 1);
    rollout frames from the episode's .npz, the reference demonstration from vlm_critic/A/data/frames/.
  Retrieval: the query example of pi05_stage_retrieval/outputs/report/figs_method.json (policy episode 981, frame 55; the
    top-3 retrieved entries) and its split example (episode 808); frames from ici_vla/data/frames/ (the LeRobot frames,
    224x224, that the stage-retrieval run also reads), gripper actions from ici_vla/data/index/frames.npz.
"""

from __future__ import annotations

import io
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
VA = ZW / "vlm_critic/A"
IV = ZW / "ici_vla"
PSR = ZW / "pi05_stage_retrieval"

plt.rcParams.update({"font.size": 6.5, "pdf.fonttype": 42, "ps.fonttype": 42})
C_BLUE, C_ORANGE, C_GREEN, C_VERM, C_SKY, C_GREY, C_PURPLE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9",
                                                              "#999999", "#CC79A7")
FILL = {"blue": "#E8F1F8", "green": "#E5F3EE", "orange": "#FCF0DC", "grey": "#F1F1F1", "purple": "#F5E9F1",
        "verm": "#FBE7DC"}
EDGE = {"blue": C_BLUE, "green": C_GREEN, "orange": C_ORANGE, "grey": C_GREY, "purple": C_PURPLE, "verm": C_VERM}


# ---------------------------------------------------------------------------------------------------------------------
# drawing helpers (axes in 0.1-inch units, equal aspect)

def canvas(w_in: float, h_in: float):
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10 * w_in)
    ax.set_ylim(0, 10 * h_in)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text="", col="grey", fs=6.3, weight="normal", ha="center", lw=0.8, dashed=False, r=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=FILL[col], ec=EDGE[col],
                                lw=lw, ls="--" if dashed else "-", zorder=1))
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.6
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, weight=weight, zorder=5, linespacing=1.15)


def arrow(ax, x0, y0, x1, y1, col="#444444", lw=0.9, style="-|>", ls="-", rad=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=7, connectionstyle=f"arc3,rad={rad}"), zorder=4)


def img(ax, im, x, y, s, border="#555555", lw=0.5):
    ax.imshow(im, extent=[x, x + s, y, y + s], zorder=3, interpolation="lanczos")
    ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=border, lw=lw, zorder=4))


def label(ax, x, y, text, fs=7.0):
    ax.text(x, y, text, ha="left", va="top", fontsize=fs, weight="bold", zorder=6)


def grip_strip(ax, g, x, y, w, h):
    """g: [n] gripper commands (> 0 closed)."""
    n = len(g)
    for i, v in enumerate(g):
        ax.add_patch(Rectangle((x + i * w / n, y), w / n, h, fc="#333333" if v > 0 else "white", ec="#888888", lw=0.25,
                               zorder=3))


# ---------------------------------------------------------------------------------------------------------------------
# data

def jpeg(b: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGB"))


def vc_episodes() -> dict:
    return {json.loads(line)["id"]: json.loads(line) for line in open(VA / "data/episodes.jsonl")}


def vc_frame(eid: str, cam: str, f: int, eps: dict) -> np.ndarray:
    if eid.startswith("rollout:"):
        z = np.load(eps[eid]["path"])
        buf, off = z[f"{cam}_jpeg"], z[f"{cam}_off"]
        return jpeg(buf[off[f]:off[f + 1]])
    z = np.load(VA / "data/frames" / (eid.replace(":", "/") + ".npz"))
    idx = z[f"{cam}_idx"].tolist()
    i = idx.index(f)
    buf, off = z[f"{cam}_jpeg"], z[f"{cam}_off"]
    return jpeg(buf[off[i]:off[i + 1]])


def vc_example() -> tuple[dict, dict, dict]:
    eps = vc_episodes()
    sub = [json.loads(line) for line in open(VA / "data/queries/rollout_test_unseen_sub.jsonl")]
    order, seen = [], set()
    for q in sub:
        if q["held"] == "O1" and q["episode"] not in seen:
            seen.add(q["episode"])
            order.append(q["episode"])
    succ = next(e for e in order if eps[e]["success"])
    sq = [q for q in sub if q["episode"] == succ]
    s1 = next(q for q in sq if q["k"] == 0 and q["label"] == 1)
    done = next(json.loads(line) for line in open(VA / "data/queries/rollout_test_unseen_done.jsonl")
                if json.loads(line)["episode"] == succ and json.loads(line).get("is_last"))
    return eps, done, s1


class Lerobot:
    def __init__(self):
        ix = json.load(open(IV / "data/index/episodes.json"))
        self.eps = {e["episode_index"]: e for e in ix["episodes"]}
        self.tasks = ix["tasks"]
        meta = json.load(open(IV / "data/frames/frames.json"))
        shape = tuple(meta["shape"])
        self.top = np.memmap(IV / "data/frames/top.u8", np.uint8, "r", shape=shape)
        self.wrist = np.memmap(IV / "data/frames/wrist.u8", np.uint8, "r", shape=shape)
        self.actions = np.load(IV / "data/index/frames.npz")["actions"]

    def frame(self, ep: int, f: int, cam: str = "top") -> np.ndarray:
        e = self.eps[ep]
        f = min(f, e["length"] - 1)
        return np.asarray((self.top if cam == "top" else self.wrist)[e["offset"] + f])

    def grip(self, ep: int, f: int, n: int = 25) -> np.ndarray:
        e = self.eps[ep]
        idx = np.minimum(np.arange(f, f + n), e["length"] - 1)
        return self.actions[e["offset"] + idx, 6]


# ---------------------------------------------------------------------------------------------------------------------
# VLM critic method

def fig_vlm_critic_method() -> None:
    eps, dq, sq = vc_example()
    W, H = 6.9, 3.25
    fig, ax = canvas(W, H)
    # (a) success query --------------------------------------------------------------------------------------------
    label(ax, 0.3, 32.2, "(a) Success query, every 10 steps and at the last frame")
    s, g = 3.4, 0.25
    x0, y0 = 0.6, 25.4
    for i, f in enumerate(dq["top"]):
        img(ax, vc_frame(dq["episode"], "top", f, eps), x0 + i * (s + g), y0, s)
    xw = x0 + 8 * (s + g) + 0.6
    img(ax, vc_frame(dq["episode"], "wrist", dq["wrist"][0], eps), xw, y0, s, border=C_BLUE, lw=0.8)
    ax.text(x0, y0 - 0.4, f"top camera: 8 frames from step 0 to $t$ (here $t={dq['t']}$, the last frame)",
            fontsize=5.8, va="top")
    ax.text(xw + s / 2, y0 - 0.4, "wrist at $t$", fontsize=5.8, va="top", ha="center", color=C_BLUE)
    ax.text(x0, y0 - 1.9, f"\u201cTask: {dq['instruction']}. Has the robot completed the task now?\n"
            f"Answer yes or no.\u201d", fontsize=5.8, va="top", style="italic", linespacing=1.2)
    # (b) subgoal query --------------------------------------------------------------------------------------------
    label(ax, 0.3, 19.6, "(b) Subgoal query, every 5 steps")
    y1 = 12.4
    img(ax, vc_frame(sq["ref_episode"], "top", sq["ref_top"][0], eps), x0, y1, s, border=C_GREEN, lw=0.9)
    img(ax, vc_frame(sq["ref_episode"], "wrist", sq["ref_wrist"][0], eps), x0 + s + g, y1, s, border=C_GREEN, lw=0.9)
    ax.text(x0, y1 - 0.4, "reference demo:\nend of subgoal $k$", fontsize=5.8, va="top", color=C_GREEN,
            linespacing=1.2)
    xc = x0 + 2 * (s + g) + 2.0
    for i, f in enumerate(sq["top"]):
        img(ax, vc_frame(sq["episode"], "top", f, eps), xc + i * (s + g), y1, s)
    xw2 = xc + 3 * (s + g) + 0.6
    img(ax, vc_frame(sq["episode"], "wrist", sq["wrist"][0], eps), xw2, y1, s, border=C_BLUE, lw=0.8)
    ax.text(xc, y1 - 0.4, "current: top at $t{-}10$, $t{-}5$, $t$\nwrist at $t$", fontsize=5.8, va="top",
            linespacing=1.2)
    ax.text(x0, y1 - 2.9, f"\u201cSubgoal: {sq['subtask_text']}. Is this subgoal completed now?\u201d",
            fontsize=5.8, va="top", style="italic")
    # VLM and outputs -----------------------------------------------------------------------------------------------
    vx, vy, vw, vh = 37.2, 12.0, 9.0, 15.8
    box(ax, vx, vy, vw, vh, "Qwen3-VL-8B\n+ LoRA\n\nzero-shot,\nSFT or\nGRPO", "blue", fs=6.4)
    arrow(ax, xw + s + 0.4, y0 + s / 2, vx, vy + vh - 3.2)
    arrow(ax, xw2 + s + 0.4, y1 + s / 2, vx, vy + 3.2)
    ox, ow = 48.8, 19.8
    box(ax, ox, 22.6, ow, 6.0, "$p(\\mathrm{yes})$: task completed at $t$\nthe last frame scores the episode",
        "orange", fs=6.0)
    box(ax, ox, 11.0, ow, 6.0, "$p(\\mathrm{yes})$: subgoal $k$ completed at $t$\nboundaries are read out in order",
        "orange", fs=6.0)
    arrow(ax, vx + vw, vy + vh - 3.2, ox, 25.6)
    arrow(ax, vx + vw, vy + 3.2, ox, 14.0)
    # (c) data ------------------------------------------------------------------------------------------------------
    label(ax, 0.3, 6.3, "(c) Training data (training tasks only) and test")
    yb, hb = 0.4, 3.7
    items = [(0.6, 10.2, "demonstrations", "grey"), (11.6, 10.4, "another policy's\nfailures", "verm"),
             (22.8, 12.0, "same-source rollouts\n(B0, B32, B36)", "green"),
             (35.6, 9.4, "branched\ncontinuations", "grey")]
    for x, w, t, c in items:
        box(ax, x, yb, w, hb, t, c, fs=5.8)
    box(ax, 46.4, yb, 6.6, hb, "SFT\n(yes/no)", "blue", fs=5.9)
    box(ax, 54.2, yb, 6.0, hb, "GRPO", "blue", fs=5.9)
    box(ax, 61.4, yb, 7.2, hb, "test on\nheld-out tasks", "orange", fs=5.8)
    arrow(ax, 45.0, yb + hb / 2, 46.4, yb + hb / 2)
    arrow(ax, 53.0, yb + hb / 2, 54.2, yb + hb / 2)
    arrow(ax, 60.2, yb + hb / 2, 61.4, yb + hb / 2)
    fig.savefig(FIG / "vlm_critic_method.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# stage-conditioned retrieval method

def fig_stage_method() -> None:
    lr = Lerobot()
    fm = json.load(open(PSR / "outputs/report/figs_method.json"))
    ex = fm["query_example"]
    q_ep, q_f = ex["episode"], ex["frame"]
    k_src = ex["K_src"]  # [task, episode, start]
    sp_ep = fm["split_example_episode"]
    intervals = fm["split_example_intervals"]
    W, H = 6.9, 2.95
    fig, ax = canvas(W, H)
    stage_col = {"GRASP": C_SKY, "PLACE": C_ORANGE, "DONE": C_GREY}
    # (a) library ---------------------------------------------------------------------------------------------------
    label(ax, 0.3, 29.2, "(a) Library of micro-demonstrations")
    L = lr.eps[sp_ep]["length"]
    xl, yl, wl = 0.8, 22.6, 20.6
    for a_, b_, st in intervals:
        ax.add_patch(Rectangle((xl + wl * a_ / L, yl), wl * (b_ - a_) / L, 1.6, fc=stage_col.get(st, C_GREY),
                               ec="white", lw=0.6, zorder=2))
        if b_ - a_ > 12:
            ax.text(xl + wl * (a_ + b_) / (2 * L), yl + 0.8, st.lower(), ha="center", va="center", fontsize=5.5,
                    zorder=3)
    starts = [f for a_, b_, _ in intervals for f in range(a_, b_, 5)]
    assert len(starts) == fm["split_example_entries"]
    e_f = 25
    assert e_f in starts
    for f in starts:
        ax.plot([xl + wl * f / L] * 2, [yl - 0.6, yl], color=C_VERM if f == e_f else "#333333",
                lw=1.1 if f == e_f else 0.45, zorder=3)
    ax.text(xl, yl + 2.1, f"a demonstration ({L} steps), split into subtasks", fontsize=5.8, va="bottom")
    ax.text(xl, yl - 0.9, "an entry every 5 steps within each subtask", fontsize=5.8, va="top")
    xe, ye, s = 0.8, 12.6, 3.8
    ax.text(xe, ye + s + 0.4, f"entry at step {e_f}", fontsize=5.8, va="bottom", color=C_VERM)
    img(ax, lr.frame(sp_ep, e_f, "top"), xe, ye, s)
    img(ax, lr.frame(sp_ep, e_f, "wrist"), xe + s + 0.3, ye, s)
    ax.text(xe, ye - 0.4, "first frames", fontsize=5.8, va="top")
    xs = xe + 2 * s + 1.2
    box(ax, xs, ye + 2.2, 5.0, 1.6, "first state", "grey", fs=5.7, r=0.3)
    grip_strip(ax, lr.grip(sp_ep, e_f), xs, ye, 11.6, 1.2)
    ax.text(xs, ye - 0.4, "next 25 actions\n(gripper: white open, black closed)", fontsize=5.6, va="top",
            linespacing=1.2)
    ax.text(xl, 7.4, "library: the first 10 demonstrations of each\ntraining task; at test time also the held-out\n"
            "task's demonstration", fontsize=5.6, va="top", color="#444444", linespacing=1.25)
    # (b) query -----------------------------------------------------------------------------------------------------
    label(ax, 23.8, 29.2, "(b) Query at every replanning step")
    xq, yq = 24.3, 21.2
    img(ax, lr.frame(q_ep, q_f, "top"), xq, yq, s, border=C_BLUE, lw=0.8)
    img(ax, lr.frame(q_ep, q_f, "wrist"), xq + s + 0.3, yq, s, border=C_BLUE, lw=0.8)
    ax.text(xq, yq - 0.4, "current top and wrist", fontsize=5.8, va="top", color=C_BLUE)
    ax.text(xq + 2 * s + 1.0, yq + s, "+ instruction\n+ subtask (from\n   the simulator)\n+ state", fontsize=5.7,
            va="top", linespacing=1.25)
    box(ax, 24.3, 13.6, 18.4, 3.2, "frozen RD-Encoder (ICI-VLA)", "purple", fs=6.0)
    arrow(ax, xq + s + 0.15, yq - 1.5, xq + s + 0.15, 16.8)
    box(ax, 24.3, 6.6, 18.4, 4.6, "entries of the same subtask type\nK: top 3 by cosine similarity\n"
        "R: 3 at random", "purple", fs=5.9)
    arrow(ax, 33.5, 13.6, 33.5, 11.2)
    # (c) context and policy ---------------------------------------------------------------------------------------
    label(ax, 44.6, 29.2, "(c) Context and policy")
    xr, yr, sr = 45.2, 22.4, 3.4
    for i, (task, ep, st) in enumerate(k_src):
        x = xr + i * 7.9
        img(ax, lr.frame(ep, st, "top"), x, yr, sr, border=C_PURPLE, lw=0.8)
        grip_strip(ax, lr.grip(ep, st), x, yr - 1.2, 6.4, 0.8)
        ax.text(x + sr + 0.35, yr + sr - 0.1, f"{i + 1}", fontsize=5.8, va="top", color=C_PURPLE, weight="bold")
    ax.text(xr, yr + sr + 0.4, "the 3 segments retrieved for the query in (b)", fontsize=5.8, va="bottom",
            color=C_PURPLE)
    arrow(ax, 42.7, 8.9, xr - 0.3, yr + 1.2, rad=-0.3)
    box(ax, 45.2, 14.0, 23.4, 4.6, "compressors: top 32 + wrist 32 + states 32\n+ actions 32 = 128 context tokens",
        "grey", fs=5.8)
    arrow(ax, 56.9, yr - 1.5, 56.9, 18.6)
    box(ax, 45.2, 6.6, 23.4, 5.4, "$\\pi_{0.5}$: context expert + action expert\nflow matching $\\Rightarrow$ action chunk",
        "blue", fs=5.9)
    arrow(ax, 56.9, 14.0, 56.9, 12.0)
    # loop: execute 5 steps, then query again
    ax.plot([56.9, 56.9, 33.5], [6.6, 4.4, 4.4], color=C_BLUE, lw=0.8, ls="--", zorder=4)
    arrow(ax, 33.5, 4.4, 33.5, 6.6, col=C_BLUE, lw=0.8, ls="--")
    ax.text(45.2, 4.8, "execute 5 steps, then query again", fontsize=5.7, va="bottom", ha="center", color=C_BLUE)
    ax.text(0.8, 0.9, "G: one whole demonstration (8 uniform frames, 128 steps) in the same 128 tokens.   "
            "B: no demonstration.   All four models receive the instruction and the current subtask.",
            fontsize=5.7, va="bottom", color="#444444")
    fig.savefig(FIG / "stage_method.pdf")
    plt.close(fig)


def main() -> None:
    fig_vlm_critic_method()
    fig_stage_method()
    print("wrote figures/vlm_critic_method.pdf, figures/stage_method.pdf")


if __name__ == "__main__":
    main()
