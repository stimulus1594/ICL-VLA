"""Build B's RGB-only human/robot pair table from the frozen local assets.

No model is imported here.  Robot targets keep the current top/wrist RGB, state
and action arrays in the adapter; human supports expose only pre-extracted RGB.
The training manifest contains only the 36 text-train tasks.  Held-out assets
are checked and described in a separate evaluation map and never opened by the
training dataset.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
J22 = Path(__file__).resolve().parents[1]
ZW = Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam")).resolve()
CF = Path(os.environ.get("CF_ROOT", ZW / "contextflow_pi05")).resolve()
EGO = ZW / "embodied_icl/data/LIBERO-Ego"
EGO_FRAMES = ZW / "video_icl/data/ego_frames"
ROBOT = CF / "data/libero4"

HELD_NAMES = ("S1", "S2", "O1", "O2")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(s: str) -> str:
    return " ".join(s.lower().replace("_", " ").split())


def uniform_indices(length: int, n: int) -> np.ndarray:
    return np.round(np.linspace(0, length - 1, n)).astype(np.int64)


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def load_table():
    splits = json.loads((CF / "data/splits.json").read_text())
    suite_map = json.loads((CF / "data/libero4/suite_map.json").read_text())
    by_task = {x["task_index"]: x for x in suite_map}
    held = {x["task_index"]: name for name, x in splits["held_out"].items()}
    train_ids = set(splits["text_train_task_indices"])
    assert len(train_ids) == 36 and len(held) == 4 and not train_ids & set(held)
    rows = []
    for x in suite_map:
        ti = x["task_index"]
        rows.append({**x, "role": held.get(ti, "train"), "cf_task_id": 100 + ti})
    return splits, rows, {x["task_index"]: x for x in rows}


def human_task_path(row):
    return EGO_FRAMES / row["suite"] / f"task{row['suite_task_id']:02d}"


def human_files(row):
    return sorted(human_task_path(row).glob("demo_*.npz"), key=lambda p: int(p.stem.split("_")[1]))


def robot_files(row):
    d = ROBOT / f"task_{row['cf_task_id']:03d}"
    return sorted(d.glob("ep_*/meta.json"), key=lambda p: int(p.parent.name.split("_")[1]))


def scene_signature(row):
    """Hash the BDDL scene/init section, excluding the goal predicates."""
    # LIBERO's BDDL filename is the task instruction; task metadata has the
    # problem folder.  Read the local BDDL without importing a simulation.
    bddl_root = Path(os.environ.get("LIBERO_ROOT", "/high_perf_store3/evad-autolabeling/fuhu/shared/libero/LIBERO")) / "libero/libero/bddl_files"
    p = bddl_root / row["suite"] / (row["bddl_file"] if "bddl_file" in row else "")
    if not p.is_file():
        # The suite map stores the instruction but not bddl_file.  Derive the
        # exact filename from normalized instruction for the static BDDL tree.
        fn = norm(row["instruction"]).replace(" ", "_") + ".bddl"
        p = bddl_root / row["suite"] / fn
    if not p.is_file():
        return None
    text = p.read_text()
    # Goal BDDL files have task-specific headers and goals but the shared scene
    # is represented by the domain/object/init block.  Hash that block only.
    m = re.search(r"\(:init(.*?)(?:\(:goal|\)\s*\)\s*$)", text, flags=re.S | re.I)
    if m is None:
        return None
    return hashlib.sha256(" ".join(m.group(1).split()).encode()).hexdigest()


def robot_meta(path: Path) -> dict:
    meta = json.loads(path.read_text())
    ep = path.parent
    length = int(meta["length"])
    out = {"path": ep.relative_to(ROBOT).as_posix(), "length": length,
           "prompt": meta.get("prompt", ""),
           "top_image": (ep / "top_image.npy").relative_to(ZW).as_posix(),
           "wrist_image": (ep / "wrist_image.npy").relative_to(ZW).as_posix(),
           "state": (ep / "state.npy").relative_to(ZW).as_posix(),
           "actions": (ep / "actions.npy").relative_to(ZW).as_posix()}
    for k in ("top_image", "wrist_image", "state", "actions"):
        q = ZW / out[k]
        assert q.exists(), q
    return out


def robot_source_fingerprint(path: Path) -> str:
    """Fingerprint robot RGB/state/action content without copying large arrays."""
    ep = path.parent
    h = hashlib.sha256((ep / "meta.json").read_bytes())
    for name in ("top_image.npy", "wrist_image.npy", "state.npy", "actions.npy"):
        x = np.load(ep / name, mmap_mode="r")
        h.update(name.encode() + str(x.shape).encode() + str(x.dtype).encode())
        h.update(np.ascontiguousarray(x[0]).tobytes())
        h.update(np.ascontiguousarray(x[-1]).tobytes())
    return h.hexdigest()


def npz_meta(path: Path) -> dict:
    with np.load(path) as z:
        shape = tuple(z["frames16"].shape)
        dtype = z["frames16"].dtype
        assert shape == (16, 224, 224, 3)
        assert dtype == np.uint8
        n = int(z["n_frames"])
    return {"path": path.relative_to(ZW).as_posix(), "frames16": list(shape), "n_frames": n,
            "sha256": sha256(path)}


def write_adapter(code_dir: Path) -> None:
    code_dir.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).with_name("adapter.py")
    shutil.copy2(src, code_dir / "adapter.py")


def build(out: Path, revision: str) -> None:
    splits, table, by_index = load_table()
    out.mkdir(parents=True, exist_ok=True)
    train_rows = [r for r in table if r["role"] == "train"]
    held_rows = [r for r in table if r["role"] in HELD_NAMES]
    human_cache, robot_cache = {}, {}
    pair_rows = []
    source_rows_train = []
    source_rows_eval = []
    eval_rows = []
    strict_count = 0
    ordinary_hard = 0
    missing = []

    def ensure_human(row):
        key = row["task_index"]
        if key not in human_cache:
            files = human_files(row)
            if len(files) < 50:
                missing.append({"kind": "human", "task": key, "files": len(files)})
            human_cache[key] = files
        return human_cache[key]

    def ensure_robot(row):
        key = row["task_index"]
        if key not in robot_cache:
            files = robot_files(row)
            if len(files) < 2:
                missing.append({"kind": "robot", "task": key, "files": len(files)})
            robot_cache[key] = files
        return robot_cache[key]

    for row in train_rows + held_rows:
        hs = ensure_human(row); rs = ensure_robot(row)
        source = {"task_index": row["task_index"], "cf_task_id": row["cf_task_id"], "suite": row["suite"],
                  "suite_task_id": row["suite_task_id"], "role": row["role"],
                  "human_count": len(hs), "robot_count": len(rs),
                  "human_sha256": [npz_meta(p) for p in hs],
                  "robot_meta": [robot_meta(p) for p in rs]}
        (source_rows_train if row["role"] == "train" else source_rows_eval).append(source)

    # Full train manifest: robot episodes split by original within-task order.
    for row in train_rows:
        hs = human_cache[row["task_index"]]
        rs = robot_cache[row["task_index"]]
        n = len(rs); dev_start = max(1, math.ceil(n * 0.8))
        sig = scene_signature(row)
        # A same-scene candidate is only strict when the static BDDL scene
        # signature agrees; no pixels or actions are copied to make a pair.
        scene_peers = [x for x in train_rows if x["task_index"] != row["task_index"] and scene_signature(x) == sig and sig]
        for rank, meta_path in enumerate(rs):
            ep = int(meta_path.parent.name.split("_")[1])
            split = "dev" if rank >= dev_start else "train"
            hidx = rank % 40 if split == "train" else 40 + (rank % 10)
            human_path = next((p for p in hs if int(p.stem.split("_")[1]) == hidx), None)
            if human_path is None: continue
            support_path = rs[(rank + 1) % n] if n > 1 else rs[rank]
            support_ep = int(support_path.parent.name.split("_")[1])
            neg_ep = int(rs[(rank + 2) % n].parent.name.split("_")[1]) if n > 2 else None
            neg = f"robot/{row['cf_task_id']}/ep_{neg_ep:02d}" if neg_ep is not None else None
            strict = False; strict_key = None; strict_reason = "no_verified_shared_initial_scene"
            if scene_peers:
                peer = sorted(scene_peers, key=lambda x: x["task_index"])[0]
                prs = robot_cache[peer["task_index"]]
                if prs:
                    pe = int(prs[rank % len(prs)].parent.name.split("_")[1])
                    strict_key = f"robot/{peer['cf_task_id']}/ep_{pe:02d}"
                    strict_reason = "shared_static_bddl_scene; initial_frame_state_equivalence_requires_followup"
                    ordinary_hard += 1
            human_key = f"human/{row['suite']}/{row['suite_task_id']:02d}/demo_{hidx:02d}"
            robot_key = f"robot/{row['cf_task_id']}/ep_{support_ep:02d}"
            target_key = f"robot/{row['cf_task_id']}/ep_{ep:02d}"
            pair = {"split": split, "pair_key": f"{split}/{row['suite']}/{row['suite_task_id']:02d}/ep_{ep:02d}",
                    "suite": row["suite"], "task_id": row["suite_task_id"], "cf_task_id": row["cf_task_id"],
                    "task_index": row["task_index"], "semantic_group": row["task_index"],
                    "human_key": human_key, "robot_key": robot_key, "target_key": target_key,
                    "target_length": int(json.loads(meta_path.read_text())["length"]),
                    "negative_key": neg, "hard_negative_key": strict_key,
                    "strict_pair": strict, "strict_reason": strict_reason,
                    "source_role": "text_train", "support_episode": support_ep, "target_episode": ep,
                    "human_demo": hidx, "human_sha256": sha256(human_path),
                    "robot_source": robot_meta(support_path), "target_source": robot_meta(meta_path),
                    "robot_source_sha256": robot_source_fingerprint(support_path),
                    "target_source_sha256": robot_source_fingerprint(meta_path),
                    "scene_signature": sig,
                    "source_verified": True}
            pair_rows.append(pair)
    # Evaluation support map is separate from the training pair table.
    for row in held_rows:
        hs = human_cache[row["task_index"]]; rs = robot_cache[row["task_index"]]
        eval_rows.append({"task": row["task_index"], "name": next((k for k,v in splits["held_out"].items() if v["task_index"]==row["task_index"]),None),
                          "suite": row["suite"], "suite_task_id": row["suite_task_id"],
                          "human_support": [f"human/{row['suite']}/{row['suite_task_id']:02d}/demo_{i:02d}" for i in (0,1)],
                          "robot_support": [f"robot/{row['cf_task_id']}/ep_{int(p.parent.name.split('_')[1]):02d}" for p in rs[:2]],
                          "human_sha256": [sha256(p) for p in hs[:2]],
                          "robot_episodes": [robot_meta(p) for p in rs[:2]],
                          "training_excluded": True})
    assert not missing, missing
    # Pair key uniqueness and no held task in train manifest are hard gates.
    assert len({p["pair_key"] for p in pair_rows}) == len(pair_rows)
    assert not {p["task_index"] for p in pair_rows} & {x["task_index"] for x in held_rows}
    (out / "pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n" for p in pair_rows))
    dump(out / "source_map_train.json", {"role": "B", "split": "train+dev", "tasks": source_rows_train,
                                          "held_out_excluded": True, "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
    dump(out / "source_map_eval.json", {"role": "B", "split": "evaluation_only", "tasks": source_rows_eval,
                                         "support_map": eval_rows, "training_rows_do_not_load": True})
    dump(out / "boundary.json", {"text_train_task_indices": sorted(int(x) for x in splits["text_train_task_indices"]),
                                  "held_out": splits["held_out"], "strict_pair_count": strict_count,
                                  "hard_negative_candidates": ordinary_hard,
                                  "strict_pair_note": "No strict_pair is asserted without verified same initial scene/state; candidate keys are retained for follow-up."})
    write_adapter(out / "code")
    print(json.dumps({"pairs": len(pair_rows), "train": sum(p["split"] == "train" for p in pair_rows),
                      "dev": sum(p["split"] == "dev" for p in pair_rows), "train_tasks": len(train_rows),
                      "held_tasks": len(held_rows), "strict_pairs": strict_count,
                      "hard_negative_candidates": ordinary_hard}, indent=2))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--revision", default="r1")
    a = ap.parse_args(); build(a.out.resolve(), a.revision)


if __name__ == "__main__": main()
