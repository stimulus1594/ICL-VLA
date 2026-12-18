"""Paired single-RGB training. Only the loader sees task IDs, stages and perturbations."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from functools import lru_cache

import bc_batches
import bc_slots
import numpy as np
import runtime
from protocol import DEV, HELD, ROOT, ZW, asset, key_of, pairs, read, require

ROBOT = ZW / "contextflow_pi05/data/libero4"
EGO = ZW / "video_icl/data/ego_frames"
LL = ZW / "latent_e51/ll"


def human_path(key):
    _, suite, tid, demo = key.split("/")
    return EGO / suite / f"task{int(tid.removeprefix('task')):02d}" / (demo + ".npz")


def robot_path(key):
    kind, task, ep = key.split("/")
    require(kind == "robot" and ep.startswith("ep_") and ep[3:].isdecimal(), "episode key")
    return ROBOT / f"task_{int(task):03d}" / ep


def mmap(path, name):
    return np.load(path / (name + ".npy"), mmap_mode="r", allow_pickle=False)


@lru_cache(maxsize=128)
def clip(key):
    if key.startswith("human/"):
        with np.load(human_path(key), allow_pickle=False) as z:
            x = z["frames16"]
            index = z["idx16"] if "idx16" in z else np.rint(np.linspace(0, int(z["n_frames"]) - 1, 16))
    else:
        frames = mmap(robot_path(key), "top_image")
        index = np.rint(np.linspace(0, len(frames) - 1, 16)).astype(int)
        x = frames[index]
    require(x.dtype == np.uint8 and x.shape == (16, 224, 224, 3), "one video only")
    return np.ascontiguousarray(x), np.asarray(index, dtype=int)


class Support:
    """Same deterministic development support for all roles. No query or target clip in actor input."""

    def __init__(self, rows):
        self.keys = {}
        for task in DEV:
            dev = sorted(
                (r for r in rows if r["split"] == "dev" and key_of(r) == task),
                key=lambda r: r["target_episode"],
            )
            require(len(dev) >= 5, "insufficient dev supports")
            for rank, r in enumerate(dev[:5]):
                self.keys[task, "robot", rank] = r["target_key"]
                self.keys[task, "human", rank] = (
                    f"human/{r['suite']}/{int(r['task_id']):02d}/demo_{40 + rank:02d}"
                )
        require(
            not set(self.keys.values())
            & {r[k] for r in rows if r["split"] == "train" for k in ("target_key", "robot_key", "human_key")},
            "support overlap",
        )

    def rgb(self, scene):
        if scene["condition"] == "blank":
            return np.zeros((16, 224, 224, 3), np.uint8)
        return clip(self.keys[scene["support_task"], scene["source"], scene["rank"]])[0]


def target_at(folder, t, horizon=50):
    act = mmap(folder, "actions")
    state = mmap(folder, "state")
    top = mmap(folder, "top_image")
    wrist = mmap(folder, "wrist_image")
    require(0 <= t < len(act) == len(state) == len(top) == len(wrist), "unaligned action transition")
    n = min(horizon, len(act) - t)
    actions = np.zeros((horizon, 7), np.float32)
    actions[:n] = act[t : t + n, :7]
    return {
        "top": top[t].copy(),
        "wrist": wrist[t].copy(),
        "state": state[t].copy(),
        "actions": actions,
        "mask": np.arange(horizon) < n,
    }


def stage_pair(boundary, end, verb):
    return [
        {"verb": "grasp", "frame_start": 0, "frame_end": boundary},
        {"verb": verb, "frame_start": boundary, "frame_end": end},
    ]


@lru_cache(maxsize=4096)
def robot_stages(key, verb):
    # Weak train-only boundaries on the ACTUAL converted episode. Never use a
    # demo rank as a frame mapping. These events are not evaluation ground truth.
    s = mmap(robot_path(key), "state")
    width = np.abs(np.asarray(s[:, 6:8], dtype=float)).sum(1)
    require(np.isfinite(width).all(), "nonfinite gripper")
    if len(width) < 16 or np.ptp(width) < 0.008:
        return []
    threshold = (float(width.max()) + float(width.min())) * 0.5
    # Require sustained closure then reopening; mask ambiguous sequences.
    closed = width < threshold
    starts = np.flatnonzero(np.convolve(closed.astype(int), np.ones(4, int), "valid") == 4)
    if not len(starts):
        return []
    mid = int(starts[0]) + 3
    ends = np.flatnonzero(np.convolve((~closed).astype(int), np.ones(3, int), "valid") == 3)
    ends = ends[ends > mid + 3]
    if not len(ends) or mid < 4 or starts[-1] > ends[0]:
        return []
    return stage_pair(mid, min(int(ends[0]) + 2, len(width)), verb)


def pair_labels(r, human):
    task = key_of(r)
    if r["suite"] not in ("libero_object", "libero_spatial"):
        return None
    verb = "in" if r["suite"] == "libero_object" else "on"
    h = human.get((task, int(r["human_demo"])))
    if not h or not h.get("matched"):
        return None
    stages = h.get("subtasks", [])
    if [s["name"].split()[0] for s in stages] != ["grasp", verb]:
        return None
    mid = int(stages[0]["end"])
    end = int(stages[1]["end"])
    if not 0 < mid < end <= int(h["n_frames"]):
        return None
    rs = robot_stages(r["robot_key"], verb)
    ts = robot_stages(r["target_key"], verb)
    if not rs or not ts:
        return None
    return stage_pair(mid, end, verb), rs, ts


def human_labels():
    out = {}
    for f in (ROOT / "embodied_icl/outputs/subtasks/libero_ego").glob("libero_*/*.json"):
        s = f.parent.name
        if s not in ("libero_object", "libero_spatial"):
            continue
        # Only training tasks receive labels; no held-out actions or videos are loaded.
        d = read(f)
        k = s.removeprefix("libero_") + f"{int(d['task_id']):02d}"
        if k in HELD:
            continue
        for name, x in d["demos"].items():
            out[k, int(name.split("_")[-1])] = x
    return out


def retry_pair(row):
    require(row["split"] == "train" and 0 <= int(row["init"]) < 30 and key_of(row) not in HELD, "retry split")
    fmeta, tmeta = [(LL / row[k]).resolve() for k in ("failure_meta", "target_meta")]
    require(all((LL / "data/e51").resolve() in p.parents for p in (fmeta, tmeta)), "retry path")
    f, t = read(fmeta), read(tmeta)
    for field in ("suite", "task_id", "init_state", "scene", "theta_deg", "split"):
        require(f[field] == t[field], "unpaired E51 " + field)
    require(
        f["suite"] == row["suite"]
        and f["task_id"] == row["task_id"]
        and f["init_state"] == row["init"]
        and f["split"] == "train"
        and f["scene"] == row["scene_hash"]
        and f["theta_deg"] == row["theta_deg"],
        "wrong scene",
    )
    require(
        not f["success"]
        and not f["compensate"]
        and t["success"]
        and t["compensate"]
        and row["command_frame"] == "pre_rotation_policy_command",
        "not a failure and its compensation",
    )
    history = runtime.history_inputs(mmap(fmeta.parent, "actions"), mmap(fmeta.parent, "state"))
    require(history[2].any(), "empty failure")
    return tmeta.parent, history


def request_query(stages, length, i, rng):
    if i % 4 == 2:  # request a later stage before its prerequisite
        return rng.randrange(stages[0]["frame_end"]), 1
    if i % 4 == 3:  # request a stage already completed
        return rng.randrange(stages[0]["frame_end"], length), 0
    slot = i % 2
    return rng.randrange(stages[slot]["frame_start"], stages[slot]["frame_end"]), slot


def stack(items):
    if isinstance(items[0], dict):
        return {k: stack([r[k] for r in items]) for k in items[0]}
    if isinstance(items[0], tuple):
        return tuple(stack(list(v)) for v in zip(*items))
    return np.stack(items)


class Stream:
    def __init__(self, transform):
        self.transform = transform
        self.rows = [r for r in pairs() if r["split"] == "train"]
        self.bins = defaultdict(list)
        self.slot = []
        human = human_labels()
        for r in self.rows:
            self.bins[key_of(r)].append(r)
            label = pair_labels(r, human)
            if label:
                self.slot.append((r, label))
        d = asset("retries-r2", "retries.jsonl")
        self.retries = [json.loads(s) for s in d.read_text().splitlines() if s.strip()]
        require(len(self.retries) > 0 and self.slot, "no verified request/retry data")
        require(
            all(r["split"] == "train" and key_of(r) in self.bins for r in self.retries),
            "retry outside training",
        )
        self.human = human

    def pair(self, r, t, labels=None, request=-1, retry=None, history=None, angle=None):
        folder = robot_path(r["target_key"]) if retry is None else retry
        target = target_at(folder, t)
        current = self.transform.current(target["top"], target["wrist"], target["state"], "")
        y = self.transform.actions(target["actions"])
        h = history if history is not None else runtime.history_inputs()
        arms = []
        for i, key in enumerate(("human_key", "robot_key")):
            rgb, frames = clip(r[key])
            info, mask = bc_slots.supervision(
                labels[i] if labels else [],
                labels[2] if labels else [],
                frames,
                t,
                request,
                target["mask"],
                verified=labels is not None,
            )
            info.update(
                angle_valid=np.bool_(angle is not None),
                angle_vector=np.zeros(2, np.float32) if angle is None else np.asarray(angle, np.float32),
            )
            info = {
                k: np.asarray(v, dtype=np.int32) if k in ("count0", "active", "segments", "verbs") else v
                for k, v in info.items()
            }
            arms.append(
                {
                    "current": current,
                    "rgb": rgb,
                    "history": h,
                    "request": np.int32(request),
                    "actions": np.where(mask[:, None], y, 0.0).astype(np.float32),
                    "mask": mask,
                    "labels": info,
                    "groups": np.int32(r["semantic_group"]),
                }
            )
        return arms

    def batch(self, step, size=32):
        require(size >= 16 and size % 16 == 0, "batch divisible by 16")
        rng = random.Random(1222 + step * 1000003)
        groups = []
        for r, t in bc_batches.choose(self.rows, step, pairs=size // 4):
            groups.append(self.pair(r, t, pair_labels(r, self.human)))
        for j in range(size // 8):
            row, labels = rng.choice(self.slot)
            t, req = request_query(labels[2], int(row["target_length"]), step * size // 8 + j, rng)
            groups.append(self.pair(row, t, labels, req))
        for _ in range(size // 8):
            # Current RGB, state and action come ONLY from the matched compensating
            # episode. B supplies task-equivalent, independent single demo videos.
            pair = rng.choice(self.retries)
            folder, hist = retry_pair(pair)
            r = rng.choice(self.bins[key_of(pair)])
            groups.append(
                self.pair(
                    r,
                    rng.randrange(len(mmap(folder, "actions"))),
                    retry=folder,
                    history=hist,
                    angle=pair["supervision"]["angle_vector"],
                )
            )
        b = stack([pair[i] for i in range(2) for pair in groups])
        n = size // 2
        require(np.array_equal(b["groups"][:n], b["groups"][n:]) and len(set(b["groups"])) > 1, "paired halves")
        require(b["mask"].any() and b["history"][2].any() and (b["request"] >= 0).any(), "missing supervision")
        return b
