"""Read-only loaders and the derived quantities of the retrieval report (numpy / json; no ici_vla import).

Re-implemented from ici_vla (and checked against its files):
  policy_queries  iv.policy_data.Corpus.policy_queries(("policy",)), checked with policy_top3.json queries_sha256;
  to_bins         iv.text.to_bins (VLA-0's 0..1000 mapping, clipped);
  ee_traj, dtw    iv.retriever.ee_traj / dtw_many, checked with mined_round_1.json pos_dtw.
Lag ("落后") of a demonstration = the query's step (rollout) or frame (training) minus the demonstration's start frame
in its own episode; > 0: the demonstration starts earlier in its episode than the query.
"""

from __future__ import annotations

import functools
import glob
import hashlib
import json
import os

import numpy as np

from common import DATA, OUT

K = 25
NUM_BINS = 1000

# closed-loop runs on the 8 training tasks x init states 40-44 (GOAL.md 4.4 val; diagnostics of PROGRESS.md)
RUNS = {
    "r1": ("R1", f"{OUT}/val/r1/none/none"),
    "r3_vlm": ("R3，VLM 规划器", f"{OUT}/val/r3/train/vlm"),
    "r3_gt": ("R3，真值规划器", f"{OUT}/diag/gt_r25/r3/train/gt"),
    "r3_gt8": ("R3，真值规划器，每次执行 8 步", f"{OUT}/diag/gt_r8/r3/train/gt"),
}
TASK_ORDER = [("libero_spatial", 6), ("libero_spatial", 4), ("libero_object", 9), ("libero_object", 4),
              ("libero_goal", 8), ("libero_goal", 9), ("libero_10", 4), ("libero_10", 6)]
GATE = {("libero_spatial", 6): "TS1", ("libero_spatial", 4): "TS2", ("libero_object", 9): "TO1",
        ("libero_object", 4): "TO2"}
SUITE_ZH = {"libero_spatial": "spatial", "libero_object": "object", "libero_goal": "goal", "libero_10": "libero_10"}


def task_label(suite: str, tid: int) -> str:
    g = GATE.get((suite, tid))
    return f"{SUITE_ZH[suite]} {tid}" + (f"（{g}）" if g else "")


# ---------------------------------------------------------------------------------------------------------------------
# training data

def _json(name: str):
    return json.load(open(os.path.join(DATA, name)))


@functools.lru_cache(None)
def index() -> dict:
    return _json("index/episodes.json")


@functools.lru_cache(None)
def eps() -> dict:
    return {e["episode_index"]: e for e in index()["episodes"]}


@functools.lru_cache(None)
def task_of_prompt() -> dict:
    return {v: int(k) for k, v in index()["tasks"].items()}


@functools.lru_cache(None)
def arrays() -> dict:
    fr = np.load(os.path.join(DATA, "index/frames.npz"))
    return {"actions": fr["actions"].astype(np.float64), "state": fr["state"].astype(np.float64)}


@functools.lru_cache(None)
def stats() -> dict:
    return _json("stats.json")


@functools.lru_cache(None)
def segments() -> dict:
    return _json("segments.json")


@functools.lru_cache(None)
def names() -> dict:
    return _json("subtask_names.json")["names"]


@functools.lru_cache(None)
def demos() -> list:
    d = _json("microdemos.json")
    assert all(m["id"] == i for i, m in enumerate(d))
    return d


@functools.lru_cache(None)
def splits() -> dict:
    return _json("splits.json")


@functools.lru_cache(None)
def frames():
    meta = _json("frames/frames.json")
    shape = tuple(meta["shape"])
    return (np.memmap(os.path.join(DATA, "frames/top.u8"), np.uint8, "r", shape=shape),
            np.memmap(os.path.join(DATA, "frames/wrist.u8"), np.uint8, "r", shape=shape))


def frame(ep: int, f: int, cam: str = "top") -> np.ndarray:
    e = eps()[ep]
    f = min(f, e["length"] - 1)
    top, wrist = frames()
    return np.asarray((top if cam == "top" else wrist)[e["offset"] + f])


def to_bins(x, lo, hi) -> np.ndarray:
    x, lo, hi = (np.asarray(v, dtype=np.float64) for v in (x, lo, hi))
    return np.clip(np.rint((x - lo) / (hi - lo) * NUM_BINS), 0, NUM_BINS).astype(np.int64)


def action_bins(ep: int, f: int) -> np.ndarray:
    """[K, 7] bins of actions[f : f + K] (last action repeated), as in the training target / demo text."""
    e = eps()[ep]
    idx = np.minimum(np.arange(f, f + K), e["length"] - 1)
    a = arrays()["actions"][e["offset"] + idx]
    return to_bins(a, stats()["actions_min"], stats()["actions_max"])


def state_bins(ep: int, f: int) -> np.ndarray:
    e = eps()[ep]
    return to_bins(arrays()["state"][e["offset"] + f], stats()["state_min"], stats()["state_max"])


def seg_index(ep: int, f: int) -> int:
    segs = segments()[str(ep)]["segments"]
    return next(j for j, s in enumerate(segs) if s["start"] <= f < s["end"])


def t_sub(ep: int, f: int) -> str:
    return names()[str(ep)][seg_index(ep, f)]


def first_close(ep: int) -> int:
    e = eps()[ep]
    g = arrays()["actions"][e["offset"]: e["offset"] + e["length"], 6]
    return int(np.argmax(g > 0)) if (g > 0).any() else -1


def plan_phase(task_index: int, pointer: int) -> str:
    """Phase (open / closed) of subtask `pointer` of the test-time plan of a training task: the segments of the
    task's library episode at position 0 (iv.server make_plan: plan source "episode 0"; iv.gt_planner)."""
    ep = splits()["tasks"][str(task_index)]["library"][0]
    return segments()[str(ep)]["segments"][pointer]["phase"]


@functools.lru_cache(None)
def policy_queries() -> np.ndarray:
    rows = []
    for t, d in sorted(splits()["tasks"].items(), key=lambda kv: int(kv[0])):
        if d["role"] != "train":
            continue
        for ep in d["policy"]:
            rows += [(ep, f) for f in range(eps()[ep]["length"])]
    return np.asarray(rows, np.int64)


@functools.lru_cache(None)
def train_retrieval() -> dict:
    q = policy_queries()
    meta = _json("retrieval/policy_top3.json")
    sha = hashlib.sha256(q.tobytes()).hexdigest()
    assert sha == meta["queries_sha256"], "policy query order differs from ici_vla's"
    top = np.load(os.path.join(DATA, "retrieval/policy_top3.npy"))
    sims = np.load(os.path.join(DATA, "retrieval/policy_top3_sims.npy"))
    assert top.shape == (len(q), 3) and sims.shape == top.shape
    start = np.asarray([m["start"] for m in demos()])
    dtask = np.asarray([m["task_index"] for m in demos()])
    dsub = np.asarray([m["subtask"] for m in demos()])
    qtask = np.asarray([eps()[int(ep)]["task_index"] for ep in q[:, 0]])
    qseg = np.empty(len(q), np.int64)
    for i, (ep, f) in enumerate(q):
        qseg[i] = seg_index(int(ep), int(f))
    same_task = dtask[top] == qtask[:, None]
    same_key = same_task & (dsub[top] == qseg[:, None])
    lag = q[:, 1:2] - start[top]
    return {"q": q, "top": top, "sims": sims, "lag": lag, "same_task": same_task, "same_key": same_key,
            "meta": meta}


# ---------------------------------------------------------------------------------------------------------------------
# DTW of the RD-Encoder mining (iv.retriever)

def ee_traj(ep: int, f: int) -> np.ndarray:
    e = eps()[ep]
    idx = np.minimum(np.arange(f, f + K), e["length"] - 1)
    lo = np.asarray(stats()["state_min"][:3])
    hi = np.asarray(stats()["state_max"][:3])
    return (arrays()["state"][e["offset"] + idx, :3] - lo) / (hi - lo)


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    n, m = len(a), len(b)
    c = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = c[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m])


def demo_traj(demo_id: int) -> np.ndarray:
    m = demos()[demo_id]
    return ee_traj(m["episode_index"], m["start"])


@functools.lru_cache(None)
def mined(round_: int = 1) -> list:
    return json.load(open(f"{OUT}/retriever/mined_round_{round_}.json"))


@functools.lru_cache(None)
def rounds() -> dict:
    return json.load(open(f"{OUT}/retriever/rounds.json"))


# ---------------------------------------------------------------------------------------------------------------------
# closed-loop runs

def _task_files(run: str) -> list[str]:
    root = RUNS[run][1]
    fs = [f for f in glob.glob(os.path.join(root, "*", "task_*.json")) if not f.endswith(".layout.json")]
    assert len(fs) == 8, (run, len(fs))
    return fs


@functools.lru_cache(None)
def run_tasks(run: str) -> list[dict]:
    out = []
    for f in _task_files(run):
        d = json.load(open(f))
        lay = json.load(open(f.replace(".json", ".layout.json")))
        assert [t["init_state"] for t in d["trials"]] == [t["init_state"] for t in lay["trials"]]
        out.append({"suite": d["suite"], "task_id": d["task_id"], "prompt": d["prompt"],
                    "task_index": task_of_prompt()[d["prompt"]], "num_success": d["num_success"],
                    "num_trials": d["num_trials"], "trials": d["trials"], "layout": lay["trials"], "file": f,
                    "args": d.get("args", {})})
    out.sort(key=lambda t: TASK_ORDER.index((t["suite"], t["task_id"])))
    return out


@functools.lru_cache(None)
def run_queries(run: str) -> list[dict]:
    """Every query of a run with its trial context; for ICL runs the demos, their lag and the age (queries since the
    last retrieval)."""
    start = [m["start"] for m in demos()]
    out = []
    for t in run_tasks(run):
        for tr, lay in zip(t["trials"], t["layout"]):
            age = 0
            for r in tr["retrieval"]:
                q = {"suite": t["suite"], "task_id": t["task_id"], "task_index": t["task_index"],
                     "init_state": tr["init_state"], "success": tr["success"], "query": r["query"], "step": r["step"],
                     "confidence": r.get("confidence")}
                if "retrieved" in r:
                    now = bool(r["retrieved_now"])
                    age = 0 if now else age + 1
                    ids = [x["id"] for x in r["retrieved"]]
                    q.update(now=now, reasons=list(r["retrieve_reason"]), ids=ids, sims=r.get("similarities"),
                             t_sub=r["t_sub"], pointer=r["pointer"], age=age,
                             lag=[r["step"] - start[i] for i in ids],
                             same_task=[x["task_index"] == t["task_index"] for x in r["retrieved"]],
                             same_key=[x["task_index"] == t["task_index"] and x["subtask"] == r["pointer"]
                                       for x in r["retrieved"]],
                             planner_answer=r.get("planner_answer"))
                out.append(q)
    return out


def trial_summary(run: str) -> list[dict]:
    """Per trial: success, steps, first close step, number of close events, lifted objects, first T_sub change."""
    out = []
    for t in run_tasks(run):
        for tr, lay in zip(t["trials"], t["layout"]):
            fc = lay.get("first_close")
            tsub = [r["step"] for r in tr["retrieval"] if "t_sub" in (r.get("retrieve_reason") or [])]
            out.append({"suite": t["suite"], "task_id": t["task_id"], "init_state": tr["init_state"],
                        "success": tr["success"], "steps": tr["steps"],
                        "first_close": fc["step"] if fc else None,
                        "nearest_at_close": fc.get("nearest_object_now") if fc else None,
                        "num_close_events": lay.get("num_close_events"), "lifted": lay.get("lifted") or [],
                        "first_tsub_change": tsub[0] if tsub else None, "n_queries": len(tr["retrieval"])})
    return out


def video_path(run: str, suite: str, tid: int) -> str:
    fs = glob.glob(os.path.join(RUNS[run][1], suite, "videos", f"task_{tid:02d}_trial_0_*.mp4"))
    assert len(fs) == 1, fs
    return fs[0]


@functools.lru_cache(None)
def video(run: str, suite: str, tid: int) -> list:
    import imageio

    return [np.asarray(f) for f in imageio.mimread(video_path(run, suite, tid), memtest=False)]
