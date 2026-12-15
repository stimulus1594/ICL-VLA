"""Splits, gripper segmentation, micro-demonstrations and normalisation statistics (GOAL.md 3.1, 3.2).

  python -m iv.dataset build     # data/splits.json, data/segments.json, data/microdemos.json, data/stats.json

Splits (3.1): the episodes of each of B0's 36 training tasks (contextflow_pi05/data/splits.json,
text_train_task_indices) sorted by episode_index; positions 0-9 library, 10-14 retriever (anchors), 15-16 val, the
rest policy. The 4 held-out tasks (LeRobot task_index 25, 28, 35, 36) only form test-time libraries: L1 = position 0,
L_all = all of them.

Segmentation (3.2, our rule; the paper only says "Qwen3-VL heuristics"): the gripper command actions[:, 6] (-1 open,
+1 close) cuts an episode where it changes: open -> close starts a grasp, close -> open is a release. Segments
shorter than MIN_SEG frames are merged away (a short interior segment joins both neighbours, i.e. the flicker is
ignored; a short first / last segment joins its neighbour), repeatedly, shortest first. Segments alternate between
"open" (approach / after a release) and "closed" (transport) phases. The segment's instruction T_sub comes from
iv.segment_names (Qwen3-VL-8B-Instruct, zero-shot).

Micro-demos (3.2): from frame 0 every K = 25 frames, not overlapping; the last one is padded with its last action.
Each records the start frame (its images and 8-d state), the start frame's segment (T_sub) and K actions.

Statistics (3.2): per-dimension min / max of actions and states over the training tasks' policy + library frames
(VLA-0 maps each action dimension linearly from the dataset's min / max to 0..1000).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from iv.consts import CF_SPLITS, DATA, HELD_OUT, HELD_OUT_TASKS, K, SPLIT_POS

MIN_SEG = 5  # frames


def train_task_indices() -> list[int]:
    t = json.load(open(CF_SPLITS))["text_train_task_indices"]
    assert len(t) == 36 and not set(t) & set(HELD_OUT_TASKS), t
    return sorted(t)


def make_splits(ix: dict) -> dict:
    by_task: dict[int, list[int]] = {}
    for e in ix["episodes"]:
        by_task.setdefault(e["task_index"], []).append(e["episode_index"])
    train = train_task_indices()
    out = {"train_tasks": train, "held_out_tasks": list(HELD_OUT_TASKS),
           "held_out_keys": {str(t): HELD_OUT[t][0] for t in HELD_OUT_TASKS}, "tasks": {}}
    for t in sorted(by_task):
        eps = sorted(by_task[t])
        if t in HELD_OUT_TASKS:
            out["tasks"][str(t)] = {"role": "held_out", "L1": eps[:1], "L_all": eps}
        elif t in train:
            sp = {name: [eps[i] for i in r if i < len(eps)] for name, r in SPLIT_POS.items()}
            sp["policy"] = eps[max(r.stop for r in SPLIT_POS.values()):]
            assert len(sp["policy"]) >= 12, (t, len(eps))
            out["tasks"][str(t)] = {"role": "train", **sp}
        else:
            raise AssertionError(f"task {t} is neither training nor held out")
    return out


def gripper_segments(cmd: np.ndarray, min_len: int = MIN_SEG) -> list[dict]:
    """cmd [T] (+-1) -> [{start, end, phase}] covering 0..T, phases alternating."""
    cmd = np.asarray(cmd)
    T = len(cmd)
    cuts = (np.nonzero(np.diff(np.sign(cmd)) != 0)[0] + 1).tolist()
    bounds = [0] + cuts + [T]
    segs = [[bounds[i], bounds[i + 1]] for i in range(len(bounds) - 1)]
    while len(segs) > 1:
        lens = [b - a for a, b in segs]
        i = int(np.argmin(lens))
        if lens[i] >= min_len:
            break
        if i == 0:
            segs[0:2] = [[segs[0][0], segs[1][1]]]
        elif i == len(segs) - 1:
            segs[-2:] = [[segs[-2][0], segs[-1][1]]]
        else:
            segs[i - 1:i + 2] = [[segs[i - 1][0], segs[i + 1][1]]]
    out = []
    for a, b in segs:
        # phase of the segment = the majority gripper command in it (after merging, flickers are inside)
        closed = float((cmd[a:b] > 0).mean()) > 0.5
        out.append({"start": int(a), "end": int(b), "phase": "closed" if closed else "open"})
    return out


def build(ix: dict, fr: dict) -> dict:
    splits = make_splits(ix)
    role_of = {}
    for t, d in splits["tasks"].items():
        if d["role"] == "train":
            for name in ("library", "retriever", "val", "policy"):
                for ep in d[name]:
                    role_of[ep] = name
        else:
            for ep in d["L_all"]:
                role_of[ep] = "held_out"
    acts, state = fr["actions"], fr["state"]
    segments, demos = {}, []
    for e in ix["episodes"]:
        ep, off, n = e["episode_index"], e["offset"], e["length"]
        segs = gripper_segments(acts[off:off + n, 6])
        segments[str(ep)] = {"task_index": e["task_index"], "length": n, "segments": segs}
        seg_of = np.zeros(n, np.int64)
        for j, s in enumerate(segs):
            seg_of[s["start"]:s["end"]] = j
        for c, f0 in enumerate(range(0, n, K)):
            demos.append({"id": len(demos), "episode_index": ep, "task_index": e["task_index"], "chunk": c,
                          "start": f0, "frame": off + f0, "n_real": min(K, n - f0), "subtask": int(seg_of[f0]),
                          "split": role_of[ep]})
    # statistics: training tasks' policy + library frames
    rows = np.concatenate([np.arange(e["offset"], e["offset"] + e["length"]) for e in ix["episodes"]
                           if role_of[e["episode_index"]] in ("policy", "library")])
    stats = {"actions_min": acts[rows].min(0).tolist(), "actions_max": acts[rows].max(0).tolist(),
             "state_min": state[rows].min(0).tolist(), "state_max": state[rows].max(0).tolist(),
             "num_frames": int(len(rows)), "frames_from": "training tasks, splits policy + library",
             "method": "per-dimension min / max (VLA-0 dataset_stats); values outside are clipped to 0..1000"}
    return {"splits": splits, "segments": segments, "microdemos": demos, "stats": stats}


def episode_targets(acts: np.ndarray, off: int, n: int, f: int) -> np.ndarray:
    """K actions from frame f of the episode at offset off (length n); past the end, the last action repeats."""
    idx = np.minimum(np.arange(f, f + K), n - 1)
    return acts[off + idx]


def load(name: str):
    return json.load(open(DATA / f"{name}.json"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["build"])
    p.parse_args()
    from iv.build_index import load_index

    ix, fr = load_index()
    out = build(ix, fr)
    for name in ("splits", "segments", "microdemos", "stats"):
        json.dump(out[name], open(DATA / f"{name}.json", "w"), indent=None if name == "microdemos" else 1)
    sp = out["splits"]["tasks"]
    count = {}
    for d in out["microdemos"]:
        count[d["split"]] = count.get(d["split"], 0) + 1
    n_eps = {name: sum(len(v.get(name, [])) for v in sp.values()) for name in ("library", "retriever", "val",
                                                                                  "policy", "L_all")}
    print("episodes per split", n_eps, "micro-demos per split", count)


if __name__ == "__main__":
    main()
