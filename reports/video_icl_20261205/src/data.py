"""Inputs of the video_icl visual report (all read only).

  video_icl/outputs/eval/<model>/<seed>/<held|train>/<condition>/<suite>/task_XX.json   closed-loop results (50 trials each)
  video_icl/outputs/eval/<model>/<seed>/probe.json                                     offline probe
  video_icl/data/ego_frames/<suite>/task<NN>/demo_00.npz                               human-video frames shown to the model
  contextflow_pi05/data/libero4/task_<100 + task_index>/ep_00/top_image.npy            the fixed robot demo (top camera)
  video_icl/outputs/eval/<model>/<seed>/held/<condition>/<suite>/videos/*trial_0*.mp4   rollouts (trial 0)
  video_icl/outputs/baselines/                                                         B0, B1, CF-A' snapshots used by video_icl
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
VID = ZW / "video_icl"
EV = VID / "outputs/eval"
HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
TRAIN = {"TS1": ("libero_spatial", 6), "TS2": ("libero_spatial", 4), "TO1": ("libero_object", 9), "TO2": ("libero_object", 4)}
LEROBOT_TI = {"S1": 35, "S2": 36, "O1": 25, "O2": 28}  # LeRobot task_index of the held-out tasks (libero4 task = 100 + it)
PROMPT = {"S1": "pick up the black bowl on the cookie box and place it on the plate",
          "S2": "pick up the black bowl next to the plate and place it on the plate",
          "O1": "pick up the milk and place it in the basket", "O2": "pick up the tomato sauce and place it in the basket"}
HUMAN = [("vid_a", "s42"), ("vid_a", "s43"), ("vid_b", "s42"), ("vid_b", "s43"), ("vid_a_ds", "s42"), ("vid_b_ds", "s42")]
ROBOT = [("vid_a_robot", "s42"), ("vid_b_robot", "s42")]
HCOND = ("h1", "h2", "h3", "h4", "h5", "h6", "h7_d1", "h7_d2")
RCOND = ("r1", "r2", "r3", "r4", "r5", "r6")


def rel(p) -> str:
    return str(pathlib.Path(p).relative_to(ZW))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def trials(model, seed, split, cond, key) -> dict[int, bool] | None:
    suite, tid = (HELD if split == "held" else TRAIN)[key]
    p = EV / model / seed / split / cond / suite / f"task_{tid:02d}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    a = d["args"]
    assert d["num_trials"] == 50 and a["seed"] == 7 and a["init_offset"] == 0 and a["replan_steps"] == 5, p
    return {int(t["init_state"]): bool(t["success"]) for t in d["trials"]}


def results() -> dict:
    out = {}
    for model, seed in HUMAN + ROBOT:
        conds = RCOND if "robot" in model else HCOND
        tconds = ("r1", "r4", "r6") if "robot" in model else ("h1", "h4", "h6")
        r = {"held": {}, "train": {}}
        for c in conds:
            ts = {k: trials(model, seed, "held", c, k) for k in HELD}
            r["held"][c] = {k: sum(v.values()) for k, v in ts.items()} | {"total": sum(sum(v.values()) for v in ts.values())}
            r["held"][c]["_t"] = ts
        for c in tconds:
            ts = {k: trials(model, seed, "train", c, k) for k in TRAIN}
            if all(v is not None for v in ts.values()):
                r["train"][c] = {k: sum(v.values()) for k, v in ts.items()} | {"total": sum(sum(v.values()) for v in ts.values())}
        out[f"{model}/{seed}"] = r
    return out


def paired(res, pairs) -> dict:
    """pairs: [(label, [(model/seed, cond_a, cond_b), ...])] -> pooled McNemar over (seed, task, init state)."""
    out = {}
    for lab, items in pairs:
        oa = ob = ka = kb = 0
        for ms, ca, cb in items:
            for k in HELD:
                a, b = res[ms]["held"][ca]["_t"][k], res[ms]["held"][cb]["_t"][k]
                oa += sum(a[i] and not b[i] for i in a)
                ob += sum(b[i] and not a[i] for i in a)
                ka += sum(a.values())
                kb += sum(b.values())
        out[lab] = {"a": ka, "b": kb, "only_a": oa, "only_b": ob, "p": mcnemar(oa, ob), "n": 200 * len(items)}
    return out


def probes() -> dict:
    out = {}
    for model, seed in HUMAN + ROBOT:
        d = json.loads((EV / model / seed / "probe.json").read_text())
        out[f"{model}/{seed}"] = {k: {w: {v: d["results"][k][w][v]["change"] for v in d["variants"]} for w in ("with", "without")}
                                  for k in HELD}
    return out


def frames() -> dict:
    out = {}
    for k, (suite, tid) in HELD.items():
        h = np.load(VID / f"data/ego_frames/{suite}/task{tid:02d}/demo_00.npz")
        r4 = json.loads((EV / "vid_a_robot/s42/held/r4" / suite / f"task_{tid:02d}.json").read_text())["demo"]
        top = np.load(pathlib.Path(r4["episode_dir"]) / "top_image.npy", mmap_mode="r")
        idx = np.round(np.linspace(0, len(top) - 1, 16)).astype(int)
        out[k] = {"human": h["frames16"], "human_idx": h["idx16"], "human_n": int(h["n_frames"]), "robot": np.asarray(top[idx]),
                  "robot_n": int(len(top)), "robot_episode": r4["lerobot_episode"], "robot_dir": rel(r4["episode_dir"])}
    return out


def video(model, seed, cond, key) -> pathlib.Path:
    suite, tid = HELD[key]
    return sorted((EV / model / seed / "held" / cond / suite / "videos").glob(f"task_{tid:02d}_trial_0_*.mp4"))[0]


def baselines() -> dict:
    out = {}
    for name, sub in (("B0", "b0"), ("B1", "b1_paper"), ("CF-A'", "cf_a2")):
        tot = 0
        for k, (suite, tid) in HELD.items():
            fs = sorted((VID / "outputs/baselines" / sub).rglob(f"{suite}/task_{tid:02d}.json"))
            tot += json.loads(fs[0].read_text())["num_success"]
        out[name] = tot
    return out
