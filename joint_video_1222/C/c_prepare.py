"""Build C's dual-source timeline labels from existing LIBERO robot and human assets.

This module never opens a policy or simulator. It only consumes the frozen robot
subtask labels, LIBERO-Ego labels, task manifest and the already extracted RGB
frames. Robot label time is mapped to the actual LeRobot video length by a
monotonic endpoint-preserving ratio; the mapping is explicit and marked approx.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

HERE = Path(__file__).resolve().parents[1]
ZW_ROOT = Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam")).resolve()
EICL = ZW_ROOT / "embodied_icl"
VIDEO_ICL = ZW_ROOT / "video_icl"
EGO_ROOT = EICL / "data" / "LIBERO-Ego"
RAW_ROOT = EICL / "outputs" / "subtasks" / "libero_raw"
EGO_LABEL_ROOT = EICL / "outputs" / "subtasks" / "libero_ego"
TASKS_PATH = EGO_ROOT / "tasks.json"
MANIFEST_PATH = EGO_ROOT / "manifest.jsonl"
ROBOT_FRAMES = VIDEO_ICL / "data" / "ego_frames"
CONTRACT = "574b14ea3bce62d1ca415b2e76a8e8fad7ec7456037ba4ce0c629ca0abb0b0bc"
HELD = {"libero_spatial_task03", "libero_spatial_task08", "libero_object_task07", "libero_object_task05"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def req(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def rel(path: Path) -> str:
    return path.resolve().relative_to(ZW_ROOT).as_posix()


def frame_indices(n: int, count: int = 16) -> list[int]:
    req(n >= 2, f"video must have at least two frames: {n}")
    return [int(round(i * (n - 1) / (count - 1))) for i in range(count)]


def map_interval(start: int, end: int, source_n: int, video_n: int) -> tuple[int, int, bool]:
    """Map [start,end] from label states to [0,video_n), preserving endpoints."""
    req(source_n >= 2 and video_n >= 2, "bad timeline length")
    s = int(round(start * (video_n - 1) / (source_n - 1)))
    # Labels use inclusive end; the adapter uses exclusive frame_end.
    e = int(round(end * (video_n - 1) / (source_n - 1))) + 1
    return max(0, min(video_n - 1, s)), max(s + 1, min(video_n, e)), source_n != video_n


def verb(name: str) -> str:
    return name.strip().split()[0].lower() if name.strip() else "other"


def semantic_signature(name: str) -> tuple[str, str]:
    words = name.lower().split()
    return verb(name), " ".join(words[1:])


def load_inputs() -> tuple[list[dict], dict[str, dict], dict[str, dict]]:
    tasks = json.loads(TASKS_PATH.read_text())
    manifest = {}
    for line in MANIFEST_PATH.read_text().splitlines():
        row = json.loads(line)
        manifest[(row["suite"], int(row["task_id"]), row["file"].split("/")[-1].removesuffix(".hdf5"))] = row
    raw, ego = {}, {}
    for t in tasks:
        suite = t["suite"]
        bddl = Path(t["bddl"]).stem
        raw_path = RAW_ROOT / suite / f"{bddl}.json"
        ego_path = EGO_LABEL_ROOT / suite / f"{bddl}.json"
        req(raw_path.is_file(), f"missing robot label {raw_path}")
        req(ego_path.is_file(), f"missing human label {ego_path}")
        key = t["task"]
        raw[key], ego[key] = json.loads(raw_path.read_text()), json.loads(ego_path.read_text())
        t["raw_path"], t["ego_path"] = raw_path, ego_path
        t["bddl_stem"] = bddl
    return tasks, raw, ego


def task_rows(tasks: list[dict]) -> dict[tuple[str, int, int], dict]:
    rows = {}
    for line in MANIFEST_PATH.read_text().splitlines():
        r = json.loads(line)
        # A manifest row is the authoritative human video length and file path.
        rows[(r["suite"], int(r["task_id"]), int(Path(r["file"]).stem.split("_")[-1]))] = r
    return rows


def robot_episode_index(task_text: str, task_index: int, episode_meta: list[dict]) -> int | None:
    """Smallest and second-smallest LeRobot episode are the fixed support ranks."""
    candidates = [int(x["episode_index"]) for x in episode_meta if task_text in x.get("tasks", [])]
    return sorted(candidates)[task_index] if len(sorted(candidates)) > task_index else None


def load_episode_meta() -> list[dict]:
    p = Path(os.environ.get("FH_LEROBOT", "/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot")) / "meta/episodes.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []


def normalize_stage(stage: dict, source_n: int, video_n: int) -> dict:
    start, end, approx = map_interval(int(stage["start"]), int(stage["end"]), source_n, video_n)
    name = str(stage["name"])
    return {
        "index": -1,
        "name": name,
        "verb": verb(name),
        "semantic_signature": semantic_signature(name),
        "source": stage.get("source", "unknown"),
        "raw_start": int(stage["start"]),
        "raw_end": int(stage["end"]),
        "frame_start": start,
        "frame_end": end,
        "t_start": start / max(1, video_n - 1),
        "t_end": min(1., end / max(1, video_n - 1)),
        "approx": bool(approx),
    }


def align_stages(a: list[dict], b: list[dict]) -> tuple[list[dict], bool, str]:
    if len(a) != len(b):
        return [{"support_index": -1, "target_index": i, "matched": False} for i in range(len(b))], False, "count_mismatch"
    result = []
    exact = True
    for i, (x, y) in enumerate(zip(a, b)):
        same = x["semantic_signature"] == y["semantic_signature"]
        same_verb = x["verb"] == y["verb"]
        result.append({"support_index": i if same else (-1 if not same_verb else i),
                       "target_index": i, "matched": bool(same), "approx": bool(same_verb and not same)})
        exact &= same
    return result, exact, "exact" if exact else ("verb_only" if all(x["support_index"] >= 0 for x in result) else "unmatched")


def make_stage_labels(stages: list[dict], target_n: int, request: Any = None) -> list[dict]:
    out = []
    for step in range(target_n):
        active = -1
        for s in stages:
            if s["frame_start"] <= step < s["frame_end"]:
                active = s["index"]
                break
        if request is None or request == "AUTO":
            req_idx = -1
        elif isinstance(request, int) and not isinstance(request, bool):
            req_idx = request - 1
        else:
            req_idx = next((s["index"] for s in stages if s["name"].lower() == str(request).lower()), -2)
        valid = 0 <= req_idx < len(stages)
        ready = bool(valid and step >= stages[req_idx]["frame_start"] and (req_idx == 0 or step >= stages[req_idx - 1]["frame_end"]))
        done = bool(valid and step >= stages[req_idx]["frame_end"])
        status = "AUTO" if req_idx == -1 else ("INVALID" if req_idx == -2 or not valid else ("DONE" if done else ("EXECUTE" if ready else "NOT_READY")))
        out.append({"step": step, "active": active, "request": req_idx, "ready": ready, "done": done, "status": status,
                    "step_mask": bool(valid and ready and not done), "precondition_satisfied": bool(req_idx == 0 or (valid and step >= stages[req_idx - 1]["frame_end"]))})
    return out


def build_row(task: dict, raw: dict, ego: dict, source: str, demo: int, manifest: dict, episodes: list[dict]) -> dict:
    bddl = task["bddl_stem"]
    rdem = raw["demos"].get(f"demo_{demo}")
    hdem = ego["demos"].get(f"demo_{demo:02d}")
    req(rdem is not None and hdem is not None, f"missing demo {task['task']} {demo}")
    human_n = int(hdem["n_frames"])
    # The existing npz cache is the human RGB reader asset. Robot RGB is loaded from
    # the fixed LeRobot parquet episode selected by support rank.
    robot_npz = ROBOT_FRAMES / task["suite"] / f"task{int(task['task_id']):02d}" / f"demo_{demo:02d}.npz"
    req(robot_npz.is_file(), f"missing extracted robot/human frame asset {robot_npz}")
    try:
        import numpy as np
        with np.load(robot_npz, allow_pickle=False) as z:
            human_cache_n = int(z["n_frames"])
            human_frame_idx = z["idx16"].astype(int).tolist()
    except Exception as exc:
        raise ValueError(f"cannot read frame asset {robot_npz}: {exc}")
    # Existing ego_frames are the human source. The robot top-camera episode is a LeRobot parquet path.
    human_video = EGO_ROOT / hdem["file"]
    req(human_video.is_file(), f"missing human video {human_video}")
    source_n = int(rdem["T"])
    episode = robot_episode_index(task["language"], demo % 2, episodes)
    episode_row = next((x for x in episodes if int(x["episode_index"]) == episode), None)
    robot_video_n = int(episode_row["length"]) if episode_row else human_cache_n
    robot_stages = [normalize_stage(s, source_n, robot_video_n) for s in rdem.get("subtasks", [])]
    human_stages = [normalize_stage(s, human_n, human_n) for s in hdem.get("subtasks", [])]
    for i, s in enumerate(robot_stages): s["index"] = i
    for i, s in enumerate(human_stages): s["index"] = i
    support = robot_stages if source == "robot" else human_stages
    support_n = robot_video_n if source == "robot" else human_n
    target_n = robot_video_n
    aligned, matched, align_reason = align_stages(support, robot_stages)
    parquet = None
    if episode is not None:
        lerobot_root = Path(os.environ.get("FH_LEROBOT", "/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot"))
        parquet = lerobot_root / "data" / f"chunk-{episode // 1000:03d}" / f"episode_{episode:06d}.parquet"
        if not parquet.is_file(): parquet = None
    # A robot support can be supervised from the robot label even when the
    # corresponding human cycle detector could not align; human support must
    # pass the human matched flag itself. Never borrow a different task's stage.
    source_matched = True if source == "robot" else bool(hdem.get("matched", False))
    label_valid = bool(matched and (rdem.get("success_any", True)) and source_matched)
    return {
        "schema": "JV-1222-C-labels-v1", "task": task["task"], "suite": task["suite"], "task_id": int(task["task_id"]),
        "split": "held_out" if task["task"] in HELD else "train", "source": source, "demo": demo,
        "video_key": f"{source}/{task['suite']}/task{int(task['task_id']):02d}/demo_{demo:02d}",
        "target_key": f"robot/{task['suite']}/task{int(task['task_id']):02d}/demo_{demo:02d}",
        "human_video": rel(human_video), "human_frame_cache": rel(robot_npz),
        "robot_frame_cache": None, "robot_parquet": f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet" if episode is not None else None,
        "robot_episode_index": episode, "robot_label_path": rel(task["raw_path"]), "human_label_path": rel(task["ego_path"]),
        "target_n_frames": target_n, "support_n_frames": support_n,
        "target_frame_indices": frame_indices(target_n), "support_frame_indices": (frame_indices(robot_video_n) if source == "robot" else human_frame_idx),
        "robot_label_n": source_n, "human_label_n": human_n,
        "stages": support, "target_stages": robot_stages, "alignment": aligned,
        "matched": label_valid, "alignment_reason": align_reason, "approx": any(x["approx"] for x in support),
        "quality_flags": {"human_matched": bool(hdem.get("matched", False)), "robot_success_any": bool(rdem.get("success_any", True)),
                          "source_frame_ratio": bool(source == "robot" and source_n != robot_video_n), "short_segments": any(s["frame_end"] - s["frame_start"] < 3 for s in support),
                          "cross_domain_order_ok": matched, "unknown_alignment_masked": not label_valid},
        "timeline": make_stage_labels(robot_stages, target_n) if label_valid else [{"step": i, "active": -1, "request": -1, "ready": False, "done": False, "status": "UNKNOWN", "step_mask": False, "precondition_satisfied": False} for i in range(target_n)],
        "supervision": {"stage_count": len(robot_stages), "active_known": label_valid, "request_ordinals": [s["index"] + 1 for s in robot_stages] if label_valid else [],
                        "valid_action_steps": int(sum(x["step_mask"] for x in make_stage_labels(robot_stages, target_n))) if label_valid else 0},
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def build(out: Path, limit: int | None = None, sample: bool = False) -> dict:
    tasks, raw, ego = load_inputs(); episodes = load_episode_meta()
    rows = []
    for task in tasks:
        for demo in range(50):
            for source in ("human", "robot"):
                if sample and not (task["task"] in HELD and demo == 0): continue
                rows.append(build_row(task, raw[task["task"]], ego[task["task"]], source, demo, task_rows(tasks), episodes))
                if limit and len(rows) >= limit: break
            if limit and len(rows) >= limit: break
        if limit and len(rows) >= limit: break
    out.mkdir(parents=True, exist_ok=True)
    with (out / "labels.jsonl").open("w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
    manifest = {"schema": "JV-1222-C-labels-v1", "role": "C", "contract": CONTRACT,
                "code_sha256": sha(Path(__file__)), "rows": len(rows), "tasks": len({r["task"] for r in rows}),
                "sources": {s: sum(r["source"] == s for r in rows) for s in ("human", "robot")},
                "matched": sum(bool(r["matched"]) for r in rows), "approx": sum(bool(r["approx"]) for r in rows),
                "unknown_masked": sum(bool(r["quality_flags"]["unknown_alignment_masked"]) for r in rows),
                "inputs": {"tasks": sha(TASKS_PATH), "manifest": sha(MANIFEST_PATH)}, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--sample", action="store_true"); ap.add_argument("--limit", type=int)
    args = ap.parse_args(); print(json.dumps(build(args.out, args.limit, args.sample), ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
