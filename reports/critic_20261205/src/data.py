"""Inputs of the critic visual report (all read only).

  critic/outputs/eval/metrics.json              all metrics of the critic, baselines, ablations (seen, unseen, per task)
  critic/outputs/eval/curves/<method>.json      per-episode progress curve p, detected boundaries det, success value
  critic/outputs/features/bank/episodes.json    episode table (source, task, demo, length, subtask ends)
  critic/outputs/features/manifest.json         data counts
  critic/outputs/eval/{pu_selection,fork_rung_prior,source_probe,image_check,start_state_diff}.json
  critic/outputs/models/<name>/train_log.jsonl  training curves
  shared/datasets/libero_original_hdf5          frames for the thumbnails (agentview, raw robosuite orientation)
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
CR = ZW / "critic"
OUT = CR / "outputs"
HDF5 = pathlib.Path("/high_perf_store3/users/fuhu/shared/datasets/libero_original_hdf5")
HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}
CURVES = ("critic", "progress_reg", "time", "siglip_cos", "value_dgac")
NAME = {"critic": "critic（主模型）", "critic@act": "critic，带动作读出", "critic_thr": "critic，任务书原文的阈值读出",
        "critic_no_act": "消融：去掉动作对比", "critic_no_sub": "消融：去掉子目标正样本", "critic_no_val": "消融：去掉成功概率头",
        "critic_s2k": "变体：只训 2,000 步", "critic_reg": "变体：dropout 0.3、wd 1e-3", "time": "基线：t/T",
        "progress_reg": "基线：监督进度回归", "siglip_cos": "基线：SigLIP 余弦", "value_dgac": "基线：DGAC 价值"}
G1 = {"seen": {"boundary_f1@10": 0.8, "auc_final_progress": 0.85, "fork_rank": 0.8},
      "unseen": {"boundary_f1@10": 0.7, "auc_final_progress": 0.8}}


def rel(p) -> str:
    return str(pathlib.Path(p).relative_to(ZW))


def jload(p):
    return json.loads(pathlib.Path(p).read_text())


def task_map() -> dict[str, list[str]]:
    import sys

    sys.path.insert(0, str(CR / "lib"))
    from crit import data as D  # read-only import; PYTHONDONTWRITEBYTECODE=1 keeps critic/lib clean

    return D.task_map()


def load() -> dict:
    eps = jload(OUT / "features/bank/episodes.json")
    for i, e in enumerate(eps):
        e["id"] = i
    curves = {m: jload(OUT / f"eval/curves/{m}.json") for m in CURVES}
    logs = {}
    for m in ("critic", "critic_no_act", "critic_no_sub", "critic_no_val"):
        logs[m] = [json.loads(line) for line in (OUT / f"models/{m}/train_log.jsonl").read_text().splitlines() if line.strip()]
    return {"eps": eps, "metrics": jload(OUT / "eval/metrics.json"), "curves": curves, "logs": logs,
            "manifest": jload(OUT / "features/manifest.json"), "pu": jload(OUT / "eval/pu_selection.json"),
            "fork_prior": jload(OUT / "eval/fork_rung_prior.json"), "source_probe": jload(OUT / "eval/source_probe.json"),
            "image_check": jload(OUT / "eval/image_check.json"), "start_state": jload(OUT / "eval/start_state_diff.json"),
            "tasks": task_map()}


def find_hdf5(d, suite, task, demo):
    return next(e for e in d["eps"] if e["source"] == "hdf5" and e["suite"] == suite and e["task"] == task and e["demo"] == demo)


def ref_of(d, e):
    """Reference demo of an episode (the evaluation's rule): demo 0 of the task, demo 1 for demo 0 itself."""
    return find_hdf5(d, e["suite"], e["task"], 1 if e.get("demo") == 0 and e["source"] == "hdf5" else 0)


def first_gx(d, suite, task, split):
    c = [e for e in d["eps"] if e["source"] == "gxllll" and e["suite"] == suite and e["task"] == task and e["split"] == split]
    return min(c, key=lambda e: e["episode_index"]) if c else None


def label_progress(T: int, ends: list[int]) -> np.ndarray:
    """Same definition as critic/lib/crit/data.progress_from_subtasks."""
    p = np.zeros(T, np.float32)
    M = len(ends)
    start = 0
    for k, e in enumerate(ends):
        if e > start:
            p[start:e] = (k + (np.arange(start, e) - start) / (e - start)) / M
        start = e
    p[ends[-1]:] = 1.0
    return p


def frames(suite: str, task: str, demo: int, idx: list[int]) -> list[np.ndarray]:
    """Agentview frames (rotated 180 degrees for display) of one hdf5 demo."""
    import h5py

    with h5py.File(HDF5 / suite / f"{task}_demo.hdf5", "r") as h:
        a = h[f"data/demo_{demo}/obs/agentview_rgb"]
        n = a.shape[0]
        return [a[min(max(0, int(i)), n - 1)][::-1, ::-1] for i in idx]


def short(task: str) -> str:
    t = task
    for p in ("KITCHEN_SCENE", "LIVING_ROOM_SCENE", "STUDY_SCENE"):
        if t.startswith(p):
            t = t.split("_", 2)[2] if t.count("_") > 2 else t
    return t.replace("_", " ")
