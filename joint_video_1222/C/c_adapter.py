"""Read-only C labels adapter for A's joint-video loader.

The adapter exposes labels and RGB support only. No task/scene metadata is sent
to the policy-facing video reader; metadata remains in the audit record.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

NAMES = ("grasp", "on", "in", "open", "close", "turnon", "turnoff", "other")
ALIASES = {"抓取": "grasp", "放到上面": "on", "放入": "in", "打开": "open", "关闭": "close", "开启开关": "turnon", "关闭开关": "turnoff"}

class CLabelsDataset:
    def __init__(self, zw_root, manifest_path):
        self.zw_root = Path(zw_root).resolve()
        self.manifest_path = Path(manifest_path).resolve()
        self.root = self.manifest_path.parent
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self._rows = {}
        for line in (self.root / "labels.jsonl").read_text().splitlines():
            row = json.loads(line)
            self._rows[(row["video_key"], row["target_key"])] = row
        self.schema = self.manifest["schema"]

    def keys(self): return tuple(sorted({x[0] for x in self._rows}))

    def _row(self, video_key, target_key=None):
        target_key = target_key or video_key.replace("human/", "robot/")
        try: return self._rows[(video_key, target_key)]
        except KeyError as exc: raise KeyError(f"unknown C label pair: {video_key}, {target_key}") from exc

    @staticmethod
    def _stage_for(row, request):
        stages = row["target_stages"]
        if request is None or (isinstance(request, str) and request.upper() == "AUTO"):
            return -1
        if isinstance(request, int) and not isinstance(request, bool) and 1 <= request <= len(stages): return request - 1
        if isinstance(request, str):
            wanted = ALIASES.get(request, request.lower())
            hits = [s["index"] for s in stages if s["verb"] == wanted or s["name"].lower() == wanted]
            if len(hits) == 1: return hits[0]
        return -2

    def labels(self, video_key, target_key, step, request=None):
        row = self._row(video_key, target_key)
        step = int(step); stages = row["target_stages"]
        active = next((s["index"] for s in stages if s["frame_start"] <= step < s["frame_end"]), -1) if row["matched"] else -1
        idx = self._stage_for(row, request)
        valid = 0 <= idx < len(stages) and row["matched"]
        ready = bool(valid and step >= stages[idx]["frame_start"] and (idx == 0 or step >= stages[idx - 1]["frame_end"]))
        done = bool(valid and step >= stages[idx]["frame_end"])
        if idx == -1: status = "AUTO"
        elif idx == -2 or not valid: status = "INVALID"
        elif done: status = "DONE"
        elif ready: status = "EXECUTE"
        else: status = "NOT_READY"
        return {"active": active, "request": idx, "ready": ready, "done": done, "status": status,
                "step_mask": bool(valid and ready and not done), "precondition_satisfied": bool(idx == 0 or (valid and step >= stages[idx - 1]["frame_end"])),
                "matched": bool(row["matched"]), "alignment_reason": row["alignment_reason"],
                "support_stage": row["alignment"][idx]["support_index"] if valid and idx < len(row["alignment"]) else -1,
                "target_stage": idx}

    def video(self, key):
        row = next((x for x in self._rows.values() if x["video_key"] == key), None)
        if row is None: raise KeyError(key)
        if row["source"] == "human":
            path = self.zw_root / row["human_frame_cache"]
            with np.load(path, allow_pickle=False) as z:
                frames = z["frames16"].astype(np.uint8, copy=True)
        else:
            if not row.get("robot_parquet"):
                raise FileNotFoundError(f"no robot episode for {key}")
            import pyarrow.parquet as pq
            from PIL import Image
            import io
            path = Path(__import__("os").environ.get("FH_LEROBOT", "/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot")) / row["robot_parquet"]
            table = pq.read_table(path, columns=["image"])
            images = table.column("image").combine_chunks().to_pylist()
            indices = row["support_frame_indices"]
            frames = np.stack([np.asarray(Image.open(io.BytesIO(images[i]["bytes"])).convert("RGB").resize((224,224))) for i in indices], axis=0).astype(np.uint8)
        if frames.shape != (16, 224, 224, 3): raise ValueError(f"bad support tensor {path}: {frames.shape}")
        return frames

    def target(self, key, step, horizon):
        row = next((x for x in self._rows.values() if x["target_key"] == key), None)
        if row is None: raise KeyError(key)
        if not row.get("robot_parquet"): raise FileNotFoundError(f"no robot episode for {key}")
        try:
            import pyarrow.parquet as pq
        except ImportError as exc: raise RuntimeError("pyarrow is required for robot target loading") from exc
        import os
        lerobot = Path(os.environ.get("FH_LEROBOT", "/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot"))
        table = pq.read_table(lerobot / row["robot_parquet"], columns=["state", "actions", "frame_index"])
        data = table.to_pydict(); start = max(0, int(step)); end = min(len(data["actions"]), start + int(horizon))
        states = np.asarray(data["state"][start:end], dtype=np.float32)
        actions = np.asarray(data["actions"][start:end], dtype=np.float32)
        mask = np.ones(len(actions), dtype=bool)
        if len(actions) < horizon:
            pad = horizon - len(actions); states = np.pad(states, ((0, pad), (0, 0))); actions = np.pad(actions, ((0, pad), (0, 0))); mask = np.pad(mask, (0, pad))
        return {"top": None, "wrist": None, "state": states, "actions": actions, "step_mask": mask}

    def support(self, suite, task_id, rank, source):
        prefix = f"{source}/{suite}/task{int(task_id):02d}/demo_{int(rank):02d}"
        return self.video(prefix)

    def supervision(self, video_key, target_key, step, request=None):
        return self.labels(video_key, target_key, step, request)

    def sample(self, video_key, target_key, step, horizon=10, request=None):
        """Whitelist-only training sample: RGB support, robot target, and C labels."""
        return {"rgb": self.video(video_key), "target": self.target(target_key, step, horizon),
                "labels": self.labels(video_key, target_key, step, request)}

def open_dataset(zw_root, manifest_path):
    return CLabelsDataset(zw_root, manifest_path)

