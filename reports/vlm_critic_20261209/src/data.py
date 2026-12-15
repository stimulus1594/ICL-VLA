"""Readers of the vlm_critic results (read only). Nothing here imports the vc package (its paths module points at the old
shared directory); the files are read directly."""

from __future__ import annotations

import functools
import json
import os

import numpy as np

from common import VA, VB, VR, VC, decode_jpeg, rel

# method id, display name, family; the order of the merged report (vlm_critic/report/REPORT.md)
METHODS = [
    ("critic", "critic（最终进度）", "critic 和基线"),
    ("critic@head", "critic（成功概率头）", "critic 和基线"),
    ("critic_s2k", "critic 第 2,000 步", "critic 和基线"),
    ("value_dgac", "DGAC 价值（最终进度）", "critic 和基线"),
    ("value_dgac@head", "DGAC 价值（成功概率头）", "critic 和基线"),
    ("progress_reg", "进度回归", "critic 和基线"),
    ("siglip_cos", "SigLIP 余弦", "critic 和基线"),
    ("time", "t/T", "critic 和基线"),
    ("zs_qwen3vl8b", "Qwen3-VL-8B 只答", "零样本"),
    ("zs_qwen3vl8b_cot", "Qwen3-VL-8B 推理", "零样本"),
    ("zs_roboreward", "RoboReward-8B", "零样本"),
    ("zs_sole", "SOLE-R1-8B", "零样本"),
    ("zs_robometer", "Robometer-4B（可能见过）", "零样本"),
    ("zs_robometer@progress", "Robometer-4B 进度头（可能见过）", "零样本"),
    ("zs_qwen35_9b", "Qwen3.5-9B 只答", "零样本"),
    ("sft_demo", "sft_demo（只用示范）", "SFT"),
    ("sft_x", "sft_x（示范 + gxllll 失败）", "SFT"),
    ("sft_s", "sft_s（示范 + 同来源回合）", "SFT"),
    ("rl_base", "rl_base（底座直接 GRPO）", "GRPO"),
    ("rl_sft", "rl_sft（sft_s 再 GRPO）", "GRPO"),
]
NAME = {m: n for m, n, _ in METHODS}
FAMILY = {m: f for m, _, f in METHODS}
FAMILY_COLOR = {"critic 和基线": "#7f7f7f", "零样本": "#1f77b4", "SFT": "#2ca02c", "GRPO": "#d62728"}
B_METHODS = {"sft_demo", "sft_x", "sft_s", "rl_base", "rl_sft"}
HELD = ("S1", "S2", "O1", "O2")
OBJ_ZH = {"akita_black_bowl_1": "黑碗", "akita_black_bowl_2": "另一只黑碗", "cream_cheese_1": "奶油奶酪",
          "milk_1": "牛奶", "tomato_sauce_1": "番茄酱罐", "butter_1": "黄油", "orange_juice_1": "橙汁",
          "chocolate_pudding_1": "巧克力布丁", "bbq_sauce_1": "烧烤酱", "ketchup_1": "番茄酱瓶",
          "alphabet_soup_1": "字母汤", "salad_dressing_1": "沙拉酱", "cookies_1": "饼干盒",
          "glazed_rim_porcelain_ramekin_1": "小瓷碗", "plate_1": "盘子", "basket_1": "篮子"}


# ---------------------------------------------------------------------------------------------------------------------
# merged report numbers (vlm_critic/report/numbers.json, 839 entries: value, ci95, source)

NUMBERS_PATH = f"{VR}/numbers.json"


@functools.lru_cache(maxsize=1)
def numbers() -> dict:
    return json.load(open(NUMBERS_PATH))


def nv(key: str):
    e = numbers().get(key)
    if e is None:
        return None
    return e.get("value")


def nci(key: str):
    e = numbers().get(key)
    return None if e is None else e.get("ci95")


def nsrc(key: str) -> str:
    e = numbers().get(key)
    return f"vlm_critic/report/numbers.json[{key}]" + (f" ← {e['source']}" if e and e.get("source") else "")


def paired(a: str, b: str, setname: str, role: str, metric: str):
    """(diff, ci95, verdict) of numbers.json paired/<a>-<b>/<set>/<role>/<metric>, or None."""
    e = nv(f"paired/{a}-{b}/{setname}/{role}/{metric}")
    if e is None:
        return None
    return e["diff"], e["ci95"], e.get("verdict")


# ---------------------------------------------------------------------------------------------------------------------
# metrics files

def metrics_path(m: str) -> str:
    return f"{VB}/outputs/metrics_final/{m}.json" if m in B_METHODS else f"{VA}/outputs/metrics/{m}.json"


@functools.lru_cache(maxsize=64)
def metrics(m: str) -> dict:
    return json.load(open(metrics_path(m)))


def role_metrics(m: str, setname: str = "rollout", role: str = "test_unseen") -> dict:
    return metrics(m)["sets"].get(setname, {}).get("roles", {}).get(role, {})


# ---------------------------------------------------------------------------------------------------------------------
# queries, predictions, episodes

def query_path(qfile: str) -> str:
    return f"{VA}/data/queries/{qfile}.jsonl"


def pred_path(m: str, qfile: str) -> str:
    root = f"{VB}/outputs/predictions" if m in B_METHODS else f"{VA}/outputs/predictions"
    return f"{root}/{m}/{qfile}.jsonl"


@functools.lru_cache(maxsize=64)
def preds(m: str, qfile: str) -> dict:
    out = {}
    with open(pred_path(m, qfile)) as f:
        for line in f:
            r = json.loads(line)
            out[r["qid"]] = r.get("score")
    return out


@functools.lru_cache(maxsize=8)
def queries(qfile: str) -> list:
    with open(query_path(qfile)) as f:
        return [json.loads(line) for line in f]


@functools.lru_cache(maxsize=1)
def episodes() -> dict:
    out = {}
    with open(f"{VA}/data/episodes.jsonl") as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r
    return out


def last_done(qfile: str = "rollout_test_unseen_done") -> dict:
    """episode id -> the episode's last-frame done query"""
    return {q["episode"]: q for q in queries(qfile) if q.get("is_last")}


# ---------------------------------------------------------------------------------------------------------------------
# frames (unified JPEG bytes written by A: rollout .npz files and A's frame cache)

@functools.lru_cache(maxsize=32)
def _npz(path: str) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def rollout_frame(eid: str, cam: str, f: int) -> np.ndarray:
    z = _npz(episodes()[eid]["path"])
    buf, off = z[f"{cam}_jpeg"], z[f"{cam}_off"]
    return decode_jpeg(bytes(buf[off[f]:off[f + 1]]))


def cache_frame(eid: str, cam: str, f: int) -> np.ndarray:
    """Frame of an HDF5 / gxllll / Minhao episode from A's unified frame cache; KeyError if the frame is not cached."""
    p = f"{VA}/data/frames/{eid.replace(':', '/')}.npz"
    z = _npz(p)
    idx = z[f"{cam}_idx"].tolist()
    if f not in idx:
        raise KeyError(f"{eid} {cam} frame {f} not in the cache {p}")
    i = idx.index(f)
    buf, off = z[f"{cam}_jpeg"], z[f"{cam}_off"]
    return decode_jpeg(bytes(buf[off[i]:off[i + 1]]))


def frame(eid: str, cam: str, f: int) -> np.ndarray:
    return rollout_frame(eid, cam, f) if eid.startswith("rollout:") else cache_frame(eid, cam, f)


def layout_trial(eid: str) -> dict:
    """The layout_eval record of a rollout trial (A/data/rollouts/.../task_XX.layout.json)."""
    path = episodes()[eid]["path"]
    cell = os.path.dirname(os.path.dirname(path))
    tid = os.path.basename(os.path.dirname(path))
    init = episodes()[eid]["init_state"]
    d = json.load(open(f"{cell}/{tid}.layout.json"))
    return next(t for t in d["trials"] if t["init_state"] == init)


# ---------------------------------------------------------------------------------------------------------------------
# B training logs

def run_json(m: str) -> dict:
    return json.load(open(f"{VB}/outputs/checkpoints/{m}/run.json"))


def log_history(m: str) -> list:
    with open(f"{VB}/outputs/checkpoints/{m}/log_history.jsonl") as f:
        return [json.loads(line) for line in f]


def sweep(m: str) -> dict:
    return json.load(open(f"{VB}/outputs/sweeps/{m}/summary.json"))


def train_summary() -> dict:
    return json.load(open(f"{VB}/data/train_queries/summary.json"))


SOURCES = {
    "numbers": rel(NUMBERS_PATH),
    "episodes": rel(f"{VA}/data/episodes.jsonl"),
    "queries": rel(f"{VA}/data/queries/"),
    "goal": rel(f"{VC}/GOAL.md"),
}
