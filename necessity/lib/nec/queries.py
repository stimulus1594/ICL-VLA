"""Shared query frames and demo choices (necessity/GOAL.md section 4), written to outputs/loss/queries.json.

Query frames (every model uses the same list):
  train  36 training tasks (splits.json text_train_task_indices), 10 converted episodes per task drawn with
         np.random.default_rng([SEED, task_id]), 8 frames per episode: 2,880 frames.
  held   S1, S2, O1, O2: converted episodes 1-3 with the 24 frames of demo_swap/outputs/probe/cf_a2.json, then
         converted episodes 4-10, 8 frames each: 80 frames per task. Converted episode 0 is the A8 test demo (its
         LeRobot index is checked against splits.json) and is never a query.
  Frames of an episode: np.linspace(5, length - 10, 8).astype(int), the rule of the demo_swap / video_icl probes
  (it reproduces the 24 probe frames). The target is the 50-step action chunk from that frame, as in training.

A group is one query episode (8 frames). Every group has one demo per condition, shared by its 8 frames:
  train  correct      another converted episode of the same task (robot demo / top camera video) and one of the
                      task's 50 LIBERO-Ego videos (human-video models), both uniform with the group's generator
         swap_random  a uniformly drawn other training task; a uniform episode and LIBERO-Ego video of it
         swap_scene   only for tasks that share their scene with other training tasks (the 10 LIBERO-Goal tasks; the
                      two LIBERO-10 LIVING_ROOM_SCENE2 tasks): another task of the same scene, uniform; a uniform
                      episode and LIBERO-Ego video of it
         none         no demo (masked)
  held   correct      the A8 test demo (S1 1278, S2 1280, O1 814, O2 821; converted episode 0) / LIBERO-Ego demo_00
         swap         the paired held-out task's (splits.json mismatch: S1<->S2, O1<->O2) A8 demo / demo_00
         none         no demo (masked)
The group's generator is np.random.default_rng([SEED, task_id, episode]).

Noise: query qid uses the K = 8 keys jax.random.split(jax.random.fold_in(jax.random.PRNGKey(NOISE_SEED), qid), 8);
each key is the rng argument of the model's own compute_loss (batch of one), which draws (epsilon, tau) from it
exactly as in training (tau ~ Beta(1.5, 1) * 0.999 + 0.001). Same keys for every model and condition.
"""

from __future__ import annotations

import json
import pathlib
import re

import numpy as np

from nec.registry import CF_ROOT, DS_ROOT, VID_ROOT

SEED = 20261202
NOISE_SEED = 20261203
NUM_NOISE = 8
FRAMES_PER_EP = 8
TRAIN_EPS_PER_TASK = 10
HELD_EXTRA_EPS = list(range(4, 11))  # converted episodes 4-10
DATA_DIR = f"{CF_ROOT}/data/libero4"
EGO_DIR = f"{VID_ROOT}/data/ego_frames"
QUERIES_JSON = "/high_perf_store3/users/fuhu/zero-wam/necessity/outputs/loss/queries.json"
TRAIN_CONDS = ("correct", "swap_random", "swap_scene", "none")
HELD_CONDS = ("correct", "swap", "none")
# tasks sharing their scene (BDDL: the 10 libero_goal files use one scene; libero_10 suite_task_id 0 and 1 are both
# LIVING_ROOM_SCENE2); checked against the BDDL file names in build()
SCENE_GROUPS = {"libero_goal": "libero_goal", ("libero_10", 0): "LIVING_ROOM_SCENE2", ("libero_10", 1): "LIVING_ROOM_SCENE2"}
BDDL_DIR = "/high_perf_store3/users/fuhu/shared/libero/LIBERO/libero/libero/bddl_files"


def frame_rule(length: int) -> list[int]:
    return [int(s) for s in np.linspace(5, length - 10, FRAMES_PER_EP).astype(int)]


def _episodes(task_id: int) -> list[dict]:
    d = pathlib.Path(DATA_DIR) / f"task_{task_id}"
    src = json.loads((d / "summary.json").read_text())["src_episodes"]
    out = []
    for i, e in enumerate(sorted(d.glob("ep_*"))):
        assert int(e.name.split("_")[1]) == i
        m = json.loads((e / "meta.json").read_text())
        out.append({"ep": i, "lerobot_episode": int(src[i]), "length": int(m["length"]), "prompt": m["prompt"]})
    assert len(out) == len(src)
    return out


def _scene(o: dict) -> str | None:
    if o["suite"] == "libero_goal":
        return "libero_goal"
    return SCENE_GROUPS.get((o["suite"], o["suite_task_id"]))


def _check_scenes(suite_map: list[dict]) -> None:
    """The scene groups above against the LIBERO BDDL files: libero_10 file names start with the scene name, and all
    libero_goal files declare the same objects."""
    l10 = {}
    for f in pathlib.Path(BDDL_DIR, "libero_10").glob("*.bddl"):
        scene = re.match(r"^([A-Z_]+_SCENE\d+)_", f.name).group(1)
        l10.setdefault(scene, []).append(f.name)
    shared = {s for s, v in l10.items() if len(v) > 1}
    assert shared == {"LIVING_ROOM_SCENE2"}, shared
    names = {o["instruction"].replace(" ", "_") for o in suite_map if o["suite"] == "libero_10" and o["suite_task_id"] in (0, 1)}
    assert names == {n[len("LIVING_ROOM_SCENE2_"):-5] for n in l10["LIVING_ROOM_SCENE2"]}, names
    objs = set()
    for f in pathlib.Path(BDDL_DIR, "libero_goal").glob("*.bddl"):
        t = f.read_text()
        objs.add(t[t.index("(:objects"): t.index(")", t.index("(:objects"))])
    assert len(objs) == 1, objs


def _ego(o: dict, i: int) -> str:
    p = f"{o['suite']}/task{o['suite_task_id']:02d}/demo_{i:02d}"
    assert pathlib.Path(EGO_DIR, p + ".npz").exists(), p
    return p


def _num_ego(o: dict) -> int:
    return len(list(pathlib.Path(EGO_DIR, o["suite"], f"task{o['suite_task_id']:02d}").glob("demo_*.npz")))


def build() -> dict:
    splits = json.load(open(f"{CF_ROOT}/data/splits.json"))
    suite_map = json.load(open(f"{DATA_DIR}/suite_map.json"))
    by_id = {o["cf_task_id"]: o for o in suite_map}
    _check_scenes(suite_map)
    train_ids = [100 + i for i in splits["text_train_task_indices"]]
    assert len(train_ids) == 36
    eps = {t: _episodes(t) for t in by_id}
    scene_of = {t: _scene(by_id[t]) for t in train_ids}
    queries, groups = [], []

    def demo(t: int, ep: int, ego: int) -> dict:
        o = by_id[t]
        return {"task": t, "task_index": o["task_index"], "ep": ep, "lerobot_episode": eps[t][ep]["lerobot_episode"],
                "ego": _ego(o, ego)}

    def add_group(split, t, e, name, frames, demos):
        o, info = by_id[t], eps[t][e]
        gid = len(groups)
        qids = []
        for s in frames:
            assert 0 <= s < info["length"]
            qids.append(len(queries))
            queries.append({"qid": len(queries), "split": split, "task": t, "task_index": o["task_index"], "name": name,
                            "suite": o["suite"], "suite_task_id": o["suite_task_id"], "prompt": info["prompt"], "ep": e,
                            "lerobot_episode": info["lerobot_episode"], "frame": int(s), "length": info["length"],
                            "group": gid})
        groups.append({"gid": gid, "split": split, "task": t, "name": name, "ep": e, "qids": qids, "demos": demos})

    for t in train_ids:
        o = by_id[t]
        n_eps, n_ego = len(eps[t]), _num_ego(o)
        chosen = sorted(int(x) for x in np.random.default_rng([SEED, t]).choice(n_eps, TRAIN_EPS_PER_TASK, replace=False))
        for e in chosen:
            rng = np.random.default_rng([SEED, t, e])
            others = [x for x in range(n_eps) if x != e]
            demos = {"correct": demo(t, int(rng.choice(others)), int(rng.integers(n_ego)))}
            t2 = int(rng.choice([x for x in train_ids if x != t]))
            demos["swap_random"] = demo(t2, int(rng.integers(len(eps[t2]))), int(rng.integers(_num_ego(by_id[t2]))))
            same = [x for x in train_ids if x != t and scene_of[t] is not None and scene_of[x] == scene_of[t]]
            if same:
                t3 = int(rng.choice(same))
                demos["swap_scene"] = demo(t3, int(rng.integers(len(eps[t3]))), int(rng.integers(_num_ego(by_id[t3]))))
                demos["swap_scene"]["scene"] = scene_of[t]
            demos["none"] = None
            add_group("train", t, e, None, frame_rule(eps[t][e]["length"]), demos)

    probe = json.load(open(f"{DS_ROOT}/outputs/probe/cf_a2.json"))
    for name in ("S1", "S2", "O1", "O2"):
        h = splits["held_out"][name]
        t = h["cf_task_id"]
        assert eps[t][0]["lerobot_episode"] == h["demo_lerobot_episode_index"], (name, eps[t][0])
        pair = splits["held_out"][splits["mismatch"][name]]
        assert pair["cf_task_id"] != t
        assert eps[pair["cf_task_id"]][0]["lerobot_episode"] == pair["demo_lerobot_episode_index"]
        demos = {"correct": demo(t, 0, 0), "swap": demo(pair["cf_task_id"], 0, 0), "none": None}
        demos["swap"]["pair"] = splits["mismatch"][name]
        pf = probe["tasks"][name]["query_frames"]
        assert len(pf) == 24
        lerobot_to_ep = {x["lerobot_episode"]: x["ep"] for x in eps[t]}
        probe_eps = []
        for f in pf:
            e = lerobot_to_ep[f["lerobot_episode"]]
            if e not in probe_eps:
                probe_eps.append(e)
        assert probe_eps == [1, 2, 3], probe_eps
        for e in probe_eps:
            frames = [f["frame"] for f in pf if lerobot_to_ep[f["lerobot_episode"]] == e]
            assert frames == frame_rule(eps[t][e]["length"]), (name, e, frames)
            add_group("held", t, e, name, frames, demos)
        for e in HELD_EXTRA_EPS:
            add_group("held", t, e, name, frame_rule(eps[t][e]["length"]), demos)

    n_train = sum(q["split"] == "train" for q in queries)
    n_held = sum(q["split"] == "held" for q in queries)
    assert n_train == 36 * TRAIN_EPS_PER_TASK * FRAMES_PER_EP == 2880, n_train
    assert n_held == 4 * 80, n_held
    for g in groups:  # no demo is the query episode itself
        for c, d in g["demos"].items():
            if d is not None:
                assert (d["task"], d["ep"]) != (g["task"], g["ep"]), (g["gid"], c)
    return {
        "seed": SEED, "noise_seed": NOISE_SEED, "num_noise": NUM_NOISE,
        "noise_rule": "keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(noise_seed), qid), num_noise); "
                      "each key is the rng of one compute_loss call with batch 1",
        "frame_rule": "np.linspace(5, length - 10, 8).astype(int)",
        "train_conditions": list(TRAIN_CONDS), "held_conditions": list(HELD_CONDS),
        "scene_groups": {"libero_goal": [t for t in train_ids if scene_of[t] == "libero_goal"],
                         "LIVING_ROOM_SCENE2": [t for t in train_ids if scene_of[t] == "LIVING_ROOM_SCENE2"]},
        "counts": {"train": n_train, "held": n_held, "groups": len(groups),
                   "train_swap_scene": sum(len(g["qids"]) for g in groups if "swap_scene" in g["demos"])},
        "doc": __doc__,
        "queries": queries,
        "groups": groups,
    }


def load(path: str = QUERIES_JSON) -> dict:
    return json.load(open(path))
