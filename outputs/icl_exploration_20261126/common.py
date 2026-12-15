"""Shared data access, numbers and drawing helpers for the ICL exploration figures (see make_figures.py).

Everything is read from the project directories (read only):
  icl/outputs/eval/<run>/task_XX.json (+ videos/, task_XX.claim)   closed-loop results, one file per task
  icl/outputs/offline_eval/probe/<name>.json                       offline context probe (per-task action MAE)
  icl/logs/train/*.log, icl/outputs/checkpoints/*/run1/9999         training curves and finish times
  icl/data/libero90                                                demo frames, actions, DINOv2 embeddings
  contextflow_pi05/{logs,PROGRESS.md,data}                         ContextFlow status
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys

import numpy as np

ICL = pathlib.Path(os.environ.get("ICL_ROOT", "/high_perf_store3/users/fuhu/zero-wam/icl"))
sys.path.insert(0, str(ICL))
from libero_icl import report as R  # noqa: E402  (load_run, wilson, mcnemar, parse_losses, CJK fonts, frames)

CF = ICL.parent / "contextflow_pi05"
OUT = pathlib.Path(__file__).resolve().parent
FIG = OUT / "figures"
DATA = ICL / "data" / "libero90"
EVAL = ICL / "outputs" / "eval"
PROBE = ICL / "outputs" / "offline_eval" / "probe"
CKPT = ICL / "outputs" / "checkpoints"
DPI = 160

plt = R._plt()  # Agg backend; DejaVu Sans for Latin/Greek, Droid Sans Fallback for CJK
from matplotlib import patches as mp  # noqa: E402

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11})

COL = {
    "pi0fast": "#9e9e9e", "ricl": "#e07b39", "pi05": "#5d6d7e", "v1": "#2e86de", "v2": "#8e44ad",
    "v3": "#138d75", "v3np": "#48c9b0", "copy": "#7cb342", "cf": "#c0392b",
}

# eval dir -> (label, family). Family picks the color.
RUNS = {
    "pi0_fast_libero": ("π0-FAST 基线", "pi0fast"),
    "ricl_run1_task": ("RICL（任务库，插值）", "ricl"),
    "ricl_run1_task_nointerp": ("RICL（任务库，不插值）", "ricl"),
    "ricl_run1_shared": ("RICL（共享库）", "ricl"),
    "ricl_run1_task_random": ("RICL（任务库，随机检索）", "ricl"),
    "ricl_run1_shared_random": ("RICL（共享库，随机检索）", "ricl"),
    "ricl_run1_5000_task": ("RICL（5000 步）", "ricl"),
    "pi05_libero": ("π0.5 基线", "pi05"),
    "pi05_ricl_mix_run1_task": ("v1（kNN）", "v1"),
    "pi05_ricl_mix_run1_task_random": ("v1（随机检索）", "v1"),
    "pi05_ricl_mix_run1_shared": ("v1（共享库）", "v1"),
    "pi05_ricl_mix_run1_task_interp": ("v1（kNN + 插值）", "v1"),
    "pi05_ricl_mix_ac_run1_task": ("v2（kNN）", "v2"),
    "pi05_ricl_mix_ac_run1_task_random": ("v2（随机检索）", "v2"),
    "pi05_ricl_mix_ac_pd_run1_task": ("v3（kNN，带指令）", "v3"),
    "pi05_ricl_mix_ac_pd_run1_task_random": ("v3（随机检索，带指令）", "v3"),
    "pi05_ricl_mix_ac_pd_run1_task_noprompt": ("v3（kNN，只给示范）", "v3np"),
    "knn_copy_task": ("kNN 动作复制（任务库）", "copy"),
    "knn_copy_shared": ("kNN 动作复制（共享库）", "copy"),
}

_runs: dict[str, dict] = {}


def run(name: str) -> dict[int, dict]:
    if name not in _runs:
        _runs[name] = R.load_run(name)
        assert len(_runs[name]) == 49, (name, len(_runs[name]))
    return _runs[name]


def totals(name: str, tasks=None) -> tuple[int, int]:
    r = run(name)
    ts = list(r) if tasks is None else list(tasks)
    return sum(r[t]["num_success"] for t in ts), sum(r[t]["num_trials"] for t in ts)


def pct(name: str, tasks=None) -> float:
    k, n = totals(name, tasks)
    return 100.0 * k / n


def succ(name: str, t: int) -> int:
    return run(name)[t]["num_success"]


def outcomes(name: str) -> dict[tuple[int, int], bool]:
    return {(t, tr["init_state"]): bool(tr["success"]) for t, r in run(name).items() for tr in r["trials"]}


def mcnemar(a: str, b: str) -> tuple[int, int, float]:
    """(#pairs only a succeeds, #pairs only b succeeds, exact two-sided p) over the same (task, init state)."""
    return R.mcnemar(run(a), run(b))


def col(name: str) -> str:
    return COL[RUNS[name][1]]


def lab(name: str) -> str:
    return RUNS[name][0]


TASKS = sorted(run("pi05_libero"))
SCENE = {t: re.match(r"^([A-Z_]+_SCENE\d+)_", run("pi05_libero")[t]["task_name"]).group(1) for t in TASKS}
PROMPT = {t: run("pi05_libero")[t]["prompt"] for t in TASKS}
SCENES = sorted(set(SCENE.values()), key=lambda s: (not s.startswith("KITCHEN"), int(re.search(r"\d+$", s).group())))


def scene_cn(s: str) -> str:
    return s.replace("KITCHEN_SCENE", "厨房场景 ").replace("LIVING_ROOM_SCENE", "客厅场景 ")


# Tasks where RICL with the shared buffer succeeds at least once: arXiv:2610.05492's task filter.
SUB = [t for t in TASKS if succ("ricl_run1_shared", t) > 0]
# Tasks the pi0.5 baseline never solves ("new" skills for the pi0.5 family).
NOVEL = [t for t in TASKS if succ("pi05_libero", t) == 0]

NUM: dict = {}


def note(key: str, value):
    NUM[key] = value
    return value


def probe(name: str) -> tuple[dict[int, float], float]:
    d = json.loads((PROBE / f"{name}.json").read_text())
    return {int(k): float(v) for k, v in d["per_task"].items()}, float(d["mean"])


def sign_test(lower: dict[int, float], higher: dict[int, float]) -> tuple[int, int, float]:
    """#tasks with lower[t] < higher[t], #tasks, exact two-sided binomial p."""
    from scipy.stats import binomtest

    ts = sorted(set(lower) & set(higher))
    k = sum(lower[t] < higher[t] for t in ts)
    return k, len(ts), float(binomtest(k, len(ts), 0.5).pvalue)


# ------------------------------------------------------------------------------------------------- drawing helpers


def canvas(w: float, h: float):
    """Figure whose single axes covers it, in inch coordinates (0..w, 0..h)."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def tint(c, a: float):
    import matplotlib.colors as mc

    r, g, b = mc.to_rgb(c)
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def rbox(ax, x, y, w, h, fc, ec, lw=1.2, r=0.12, **kw):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, **kw))


def arrow(ax, p0, p1, color="#555555", lw=1.8, ms=16, style="-|>", **kw):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0, **kw))


def add_img(fig, x, y, w, h, img, title=None, fs=7.5, tc="black", border=None, lw=2.0, loc="center"):
    """Image axes at inch position (x, y, w, h) of `fig`."""
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(border is not None)
        if border is not None:
            s.set_edgecolor(border)
            s.set_linewidth(lw)
    if title:
        ax.set_title(title, fontsize=fs, color=tc, pad=2, loc=loc)
    return ax


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def frame(task: int, ep: int, step: int) -> np.ndarray:
    return R.demo_frame(task, ep, step)


def video(name: str, task: int):
    """Trial-0 rollout frames and success flag (the same init state 0 for every method)."""
    return R.trial0_video(name, task)


# ---------------------------------------------------------------------------------------------- retrieval example

_ret: dict = {}


def retrieval_example(task: int = 46, ep: int = 0, step: int = 100, k: int = 4, seed: int = 0) -> dict:
    """The three probe contexts of libero_icl.offline_eval for one query frame (demo `ep` of `task`, frame `step`):
    knn    = kNN over the task's other 19 demos (the query demo is excluded),
    random = uniformly random frames of those demos,
    other  = kNN over the demos of the next evaluation task.
    Every entry is (task, ep, step, MAE of its next 5 actions vs the query's next 5 actions); the MAE of the first
    entry is what kNN action copying gets on this frame."""
    key = (task, ep, step, k, seed)
    if key in _ret:
        return _ret[key]
    import torch

    from libero_icl.episodes import action_chunk
    from libero_icl.episodes import list_episodes
    from libero_icl.retrieval import RetrievalBuffer

    q = next(e for e in list_episodes(DATA, [task]) if e.ep == ep)
    q_emb = torch.from_numpy(np.array(np.load(q.path / "top_image_emb.npy", mmap_mode="r")[step], dtype=np.float32)[None])
    gt = action_chunk(q.load("actions", mmap=False), step, 5)
    other = TASKS[(TASKS.index(task) + 1) % len(TASKS)]

    def entries(buf, idx):
        res = []
        for j in idx:
            e, s = int(buf.frame_ep[j]), int(buf.frame_step[j])
            res.append((buf.episodes[e].task_id, buf.episodes[e].ep, s,
                        float(np.abs(action_chunk(buf.actions[e], s, 5) - gt).mean())))
        return res

    own = RetrievalBuffer(str(DATA), [task], 20, device="cpu", exclude={(task, ep)})
    out = {"task": task, "ep": ep, "step": step, "other_task": other}
    out["knn"] = entries(own, own.search(q_emb, k))
    out["random"] = entries(own, np.random.default_rng(seed).choice(len(own.frame_ep), size=k, replace=False))
    del own
    oth = RetrievalBuffer(str(DATA), [other], 20, device="cpu")
    out["other"] = entries(oth, oth.search(q_emb, k))
    _ret[key] = out
    return out


# ------------------------------------------------------------------------------------------------ ContextFlow status


def cf_status() -> dict:
    """Latest B0 training progress from contextflow_pi05/logs/train_b0.log."""
    import datetime as dt

    log = CF / "logs" / "train_b0.log"
    text = log.read_text(errors="ignore")
    steps, losses = [], []
    for m in re.finditer(r"Step (\d+): .*?loss=([0-9.eE+-]+)", text):
        steps.append(int(m.group(1)))
        losses.append(float(m.group(2)))
    prog = re.findall(r"Progress on: ([0-9.]+)(k?)it/([0-9.]+)kit rate:([0-9.]+)s/it remaining:([0-9:]+) elapsed:([0-9:]+)", text)
    done, kflag, total, rate, remaining, elapsed = prog[-1]
    done = float(done) * (1000 if kflag else 1)
    hms = lambda s: sum(int(x) * 60 ** i for i, x in enumerate(reversed(s.split(":"))))  # noqa: E731
    mtime = dt.datetime.utcfromtimestamp(log.stat().st_mtime)
    return {
        "steps": np.array(steps), "losses": np.array(losses), "step": int(done), "total": int(float(total) * 1000),
        "rate": float(rate), "now": mtime, "eta": mtime + dt.timedelta(seconds=hms(remaining)),
        "start": mtime - dt.timedelta(seconds=hms(elapsed)),
    }
