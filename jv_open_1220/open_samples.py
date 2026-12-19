"""Training-only RGB pairs with shuffled query images. No class IDs enter the matcher."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import splits
from protocol import OUT, ROOT, array_hash, atomic, read, require

CLASSES = (
    "alphabet_soup",
    "cream_cheese",
    "salad_dressing",
    "bbq_sauce",
    "ketchup",
    "tomato_sauce",
    "butter",
    "milk",
    "chocolate_pudding",
    "orange_juice",
)
TRAIN_IDS = (0, 1, 2, 3, 4, 5, 7, 8)
UNSEEN = (6, 9)
LAYOUTS = (2, 3, 4)
SOURCES = ("human", "robot")


def cases():
    return [(i, k) for i in range(30) for k in LAYOUTS]


@lru_cache(None)
def bank():
    from protocol import pairs

    data = pairs()
    known, part = splits.support()
    keys = {}
    for i in TRAIN_IDS:
        for sp in ("train", "val"):
            for src in SOURCES:
                if i in splits.IDS["known"]:
                    seq = [known[src, i][j] for j in part[sp]]
                else:
                    rows = sorted(
                        (
                            r
                            for r in data
                            if r["suite"] == "libero_object"
                            and int(r["task_id"]) == i
                            and r["split"] == ("train" if sp == "train" else "dev")
                        ),
                        key=lambda r: r["target_episode"],
                    )
                    field = "human_key" if src == "human" else "target_key"
                    seq = list(dict.fromkeys(r[field] for r in rows))
                require(len(seq) >= 2, "too few supports")
                keys[i, src, sp] = seq
    train = {x for (i, src, sp), seq in keys.items() if sp == "train" for x in seq}
    val = {x for (i, src, sp), seq in keys.items() if sp == "val" for x in seq}
    require(not train & val, "support overlap")
    return keys


@lru_cache(None)
def task(k):
    import simulator
    import torch

    require(k in LAYOUTS, "training layout")
    spec = simulator.bench("libero_object").get_task(k)
    file = (
        ROOT
        / "cf_official/code_official/third_party/libero/libero/libero/init_files"
        / spec.problem_folder
        / spec.init_states_file
    )
    with torch.serialization.safe_globals(
        [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("float32")),
            type(np.dtype("float64")),
        ]
    ):
        x = torch.load(file, weights_only=True, map_location="cpu")
    require(len(x) >= 30 and np.isfinite(np.asarray(x)).all(), "invalid training scenes")
    return spec, x


def view(i, k):
    from libero_icl import common
    from robosuite.macros import IMAGE_CONVENTION
    from robosuite.utils.camera_utils import get_camera_transform_matrix

    require(0 <= i < 30 and k in LAYOUTS, "training only")
    spec, states = task(k)
    rng = np.random.default_rng(201222 + k * 1000 + i)
    env = common.make_env(spec, common.LIBERO_ENV_RESOLUTION, seed=7)
    try:
        np.random.seed(201222 + k * 1000 + i)
        env.reset()
        names = sorted(set(env.env.objects_dict) - {"basket_1"})
        ids = [CLASSES.index(x.removesuffix("_1")) for x in names]
        require(len(ids) == 6 and set(ids) <= set(TRAIN_IDS), "category leakage")
        state = states[i].copy()
        require(
            np.array_equal(env.get_sim_state()[1 : 1 + env.sim.model.nq], env.sim.data.qpos), "state layout"
        )
        addr = []
        for name in names:
            a, b = env.sim.model.get_joint_qpos_addr(env.env.objects_dict[name].joints[0])
            require(b - a == 7, "joint")
            addr.append([a + 1, a + 2])
        ix = np.asarray(addr)
        state[ix] = state[ix][rng.permutation(len(ids))] + rng.uniform(-0.012, 0.012, (6, 2))
        obs = env.set_init_state(state)
        for _ in range(common.NUM_STEPS_WAIT):
            obs, _, done, _ = env.step(common.DUMMY_ACTION)
            require(not done, "bad initial pose")
        xyz = np.stack([env.sim.data.body_xpos[env.env.obj_body_id[n]].copy() for n in names])
        mat = get_camera_transform_matrix(env.sim, "agentview", 256, 256)
        uv = np.column_stack((xyz, np.ones(len(xyz)))) @ mat.T
        uv = uv[:, :2] / uv[:, 2:3] / 256
        uv[:, 0] = 1 - uv[:, 0]
        if IMAGE_CONVENTION == "opencv":
            uv[:, 1] = 1 - uv[:, 1]
        require(((uv > 0.02) & (uv < 0.98)).all() and np.isfinite(xyz).all(), "off camera")
        top = common.obs_to_images(obs)[0].copy()
        require(top.std() > 1 and top.shape == (224, 224, 3), "image")
        return top, ids, uv.astype(np.float32), xyz.astype(np.float32)
    finally:
        env.close()


def extract(actor, rank, local, emit, workers=4):
    import heads
    from batches import clip
    from visual_match import descriptor, grid_features

    keys = bank()
    cache = {}
    for idx, (i, k) in enumerate(cases()):
        if idx % workers != rank:
            continue
        folder = local / f"example{idx:03d}"
        folder.mkdir(exist_ok=True)
        stamp = folder / "summary.json"
        if not stamp.exists():
            top, ids, uv, xyz = view(i, k)
            sp = "train" if i < 24 else "val"
            scene = grid_features(actor.vision(top[None])[0])
            vectors = []
            hashes = []
            for source in SOURCES:
                v = []
                for label in ids:
                    choices = keys[label, source, sp]
                    # Different category-conditioned support, no alignment of demonstrations in time.
                    name = choices[(i + 3 * k + label + (1 if source == "robot" else 0)) % len(choices)]
                    if name not in cache:
                        rgb = clip(name)[0]
                        cache[name] = (descriptor(actor.vision(rgb), rgb, 0.0, 1.0), array_hash(rgb))
                    feature, digest = cache[name]
                    require(digest != array_hash(top), "self support")
                    hashes.append(digest)
                    v.append(feature)
                vectors.append(v)
            order = np.random.default_rng(idx + 302).permutation(len(ids))
            heads.save(
                folder / "sample.npz",
                {
                    "scene": scene.astype(np.float16),
                    "demo": np.asarray(vectors, np.float16)[:, order],
                    "uv": uv[order],
                    "xyz": xyz[order],
                },
            )
            atomic(
                stamp,
                {
                    "index": idx,
                    "split": sp,
                    "hashes": hashes,
                    "scene": array_hash(top),
                    "labels": sorted(ids),
                },
            )
        emit(1, 1, 12)


def dataset(workers=4):
    rows = []
    hashes = {"train": set(), "val": set()}
    views = {k: set() for k in hashes}
    counts = {}
    for idx, (i, k) in enumerate(cases()):
        folder = OUT / f"slot{idx % workers}" / f"example{idx:03d}"
        info = read(folder / "summary.json")
        sp = "train" if i < 24 else "val"
        require(
            info["index"] == idx and info["split"] == sp and set(info["labels"]) <= set(TRAIN_IDS), "split"
        )
        hashes[sp].update(info["hashes"])
        views[sp].add(info["scene"])
        for label in info["labels"]:
            counts[label] = counts.get(label, 0) + 1
        with np.load(folder / "sample.npz", allow_pickle=False) as f:
            rows.append(dict(**{k: f[k].astype(np.float32) for k in f.files}, validation=sp == "val"))
    require(not hashes["train"] & hashes["val"] and not views["train"] & views["val"], "cross-split input")
    require(set(counts) == set(TRAIN_IDS), "category coverage")
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}, {
        "supports": {k: sorted(v) for k, v in hashes.items()},
        "target_counts": counts,
        "held_targets": list(UNSEEN),
    }
