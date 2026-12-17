"""Build D's read-only E5.1 interaction-history manifest."""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
LL = Path(os.environ.get("D_LL", "/high_perf_store3/users/fuhu/zero-wam/latent_e51/ll")).resolve()
E51 = LL / "data/e51"
OUT = Path(os.environ.get("D_OUT", "/high_perf_store3/users/fuhu/zero-wam/joint_video_release_1222/D/snap/retries-r0")).resolve()
TASKS = {"libero_goal_07": ("libero_goal", 7), "libero_goal_08": ("libero_goal", 8), "libero_object_04": ("libero_object", 4), "libero_object_09": ("libero_object", 9), "libero_spatial_04": ("libero_spatial", 4), "libero_spatial_06": ("libero_spatial", 6)}
def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""): h.update(b)
    return h.hexdigest()
def arr_digest(path: Path) -> dict:
    a = np.load(path, mmap_mode="r")
    return dict(path=str(path.relative_to(LL)), shape=list(a.shape), dtype=str(a.dtype), sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())
def parse_cells():
    data = json.loads((E51 / "index.json").read_text()); rows = []
    for scene in data["scenes"]:
        if scene["kind"] != "l2" or scene["split"] != "train" or not scene["failures"] or not scene["targets"]: continue
        suite_key = scene["scene_id"].split("/")[1]
        if suite_key not in TASKS: continue
        key = suite_key.replace("libero_", "").replace("_", "")
        targets = [scene["attempts"][j] for j in scene["targets"] if scene["attempts"][j].get("dir") and scene["attempts"][j].get("compensate") and scene["attempts"][j].get("success")]
        failures = [scene["attempts"][j] for j in scene["failures"] if scene["attempts"][j].get("dir") and not scene["attempts"][j].get("compensate") and not scene["attempts"][j].get("success")]
        if not targets: continue
        target = targets[0]; target_dir = E51 / target["dir"]
        for failure in failures:
            failure_dir = E51 / failure["dir"]; theta = float(json.loads((failure_dir / "meta.json").read_text())["theta_deg"])
            rows.append(dict(split="train", pair_key=f"{key}/i{scene['init_state']}/fail{failure['attempt']}", suite=TASKS[suite_key][0], task_id=TASKS[suite_key][1], target_key=f"robot/{key}/i{scene['init_state']}/target{target['attempt']}", failure_key=f"e51/{scene['scene_id']}/a{failure['attempt']}", scene_hash=scene["scene"], source_policy="E51-B0-real-failure", init=scene["init_state"], theta_deg=theta, command_frame="pre_rotation_policy_command", failure_dir=failure["dir"], target_dir=target["dir"], failure_meta=str(failure_dir.relative_to(LL) / "meta.json"), target_meta=str(target_dir.relative_to(LL) / "meta.json"), failure_arrays={k: arr_digest(failure_dir / f"{k}.npy") for k in ("state", "actions")}, target_arrays={k: arr_digest(target_dir / f"{k}.npy") for k in ("state", "actions")}, supervision=dict(angle_vector=[float(np.sin(np.deg2rad(theta))), float(np.cos(np.deg2rad(theta)))], angle_valid=True), model_input_whitelist=["video_key", "top", "wrist", "state", "history_commands", "history_states", "request"]))
    return rows
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); args = ap.parse_args()
    rows = parse_cells(); rows = rows[:args.limit] if args.limit else rows; OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "retries.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    manifest = dict(role="D", version="retries-r0", source="latent_e51/ll/data/e51/index.json", source_sha256=digest(E51 / "index.json"), rows=len(rows), splits=["train"], excluded_splits=["val", "test"], angle_isolation="supervision-only; never returned by adapter model inputs", model_inputs=["video_key", "top", "wrist", "state", "history_commands", "history_states", "request"], failure_policy="real E51 B0 failure", target_policy="same-scene compensated expert", ll_root=str(LL))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n"); print(json.dumps(manifest, indent=2))
if __name__ == "__main__": main()
