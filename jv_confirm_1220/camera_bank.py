"""Supervised calibration data. This is never imported by the policy."""

from __future__ import annotations

import dual
import heads
import numpy as np
import open_samples as source
import verify_rgb as rgb
from protocol import OUT, array_hash, atomic, read, require

WORKERS = 4


def physical_cases():
    # Three complementary target choices per six-object scene. Assignments are balanced across initial states.
    return [(i, k, j) for i, k in source.cases() for j in range(i % 2, 6, 2)]


def capture(i, k, j, *, offset=0.01, turn=0.0, trial=0, details=False):
    from libero_icl import common

    require(k in source.LAYOUTS and 0 <= i < 30 and 0 <= j < 6, "non-training scene")
    spec, states = source.task(k)
    seed = 201227 + k * 1000 + i + 10000 * trial
    rng = np.random.default_rng(seed)
    env = common.make_env(spec, common.LIBERO_ENV_RESOLUTION, seed=7)
    try:
        np.random.seed(seed)
        env.reset()
        inner = env.env
        names = sorted(set(inner.objects_dict) - {"basket_1"})
        ids = [source.CLASSES.index(x.removesuffix("_1")) for x in names]
        require(len(ids) == 6 and set(ids) <= set(source.TRAIN_IDS), "held category")
        state = states[i].copy()
        require(np.array_equal(env.get_sim_state()[1 : 1 + env.sim.model.nq], env.sim.data.qpos), "qpos")
        addresses = []
        for name in names:
            lo, hi = env.sim.model.get_joint_qpos_addr(inner.objects_dict[name].joints[0])
            require(hi - lo == 7, "joint")
            addresses.append([lo + 1, lo + 2])
        ix = np.asarray(addresses)
        state[ix] = state[ix][rng.permutation(6)] + rng.uniform(-0.012, 0.012, (6, 2))
        obs = env.set_init_state(state)
        for _ in range(common.NUM_STEPS_WAIT):
            obs, _, done, _ = env.step(common.DUMMY_ACTION)
            require(not done, "initial")
        start = array_hash(env.get_sim_state())
        goal = names[j]
        xyz = env.sim.data.body_xpos[inner.obj_body_id[goal]].copy()
        frames = []
        labels = []
        hand = inner.robots[0].gripper
        streak = np.zeros(6, int)
        t = 0
        for z, grip, duration in ((0.17, -1, 44), (offset, -1, 40), (offset, 1, 13), (0.11, 1, 27)):
            for _ in range(duration):
                dp = np.clip((xyz + [0, 0, z] - obs["robot0_eef_pos"]) * 8, -0.6, 0.6)
                obs, _, end, _ = env.step([*dp, 0.0, 0.0, turn if t < 8 else 0.0, grip])
                t += 1
                if end:
                    break
                if t >= 74:
                    held = np.array([inner._check_grasp(hand, inner.objects_dict[n]) for n in names], bool)
                    streak = (streak + 1) * held
                    if t in (80, 100, 106, 115, 120):
                        if int(held.sum()) == 1 and streak.max() >= 3:
                            label = source.TRAIN_IDS.index(ids[int(streak.argmax())])
                        elif not held.any() and t in (80, 115):
                            label = rgb.EMPTY
                        else:
                            continue
                        frames.append(common.obs_to_images(obs)[1].copy())
                        labels.append(label)
            if end:
                break
        if details:
            return frames, labels, start, source.TRAIN_IDS.index(ids[j])
        return frames, labels, start
    finally:
        env.close()


def supports():
    bank = source.bank()
    seq = []
    for (i, domain, part), keys in sorted(bank.items()):
        require(i in source.TRAIN_IDS and domain in source.SOURCES, "support classes")
        for n, key in enumerate(keys[: 20 if part == "train" else 4]):
            other = source.TRAIN_IDS[(source.TRAIN_IDS.index(i) + 1 + n % 7) % 8]
            pool = bank[other, domain, part]
            seq.append((part, i, key, pool[(n + 3) % len(pool)]))
    return seq


def video_features(actor, example):
    from batches import clip

    part, i, key, other = example
    a, b = clip(key)[0], clip(other)[0]
    require(array_hash(a) != array_hash(b), "duplicate requests")
    clips = dual.compose(a, b)
    # Train on a full demonstration and two opposite orders. Runtime uses only predicted spans.
    data = [
        (a, [(0.0, 1.0)]),
        (clips["AB"], [(0.0, 0.47), (0.0, 0.6), (0.0, 0.71)]),
        (clips["BA"], [(0.51, 1.0), (0.38, 1.0), (0.28, 1.0)]),
    ]
    vectors = []
    for vid, spans in data:
        grid = actor.vision(vid)
        vectors.extend(rgb.demo(grid, vid, span) for span in spans)
    return (
        part,
        np.stack(vectors),
        [source.TRAIN_IDS.index(i)] * len(vectors),
        [array_hash(a), array_hash(b), *(array_hash(v) for v in clips.values())],
    )


def build(actor, rank, local, emit):
    for domain, examples in [("wrist", physical_cases()), ("demo", supports())]:
        for idx in range(rank, len(examples), WORKERS):
            tag = local / f"{domain}-{idx:04}"
            meta = tag.with_suffix(".json")
            if not meta.exists():
                ex = examples[idx]
                if domain == "wrist":
                    frames, y, digest = capture(*ex)
                    part = "train" if ex[0] < 24 else "val"
                    hashes = [digest]
                    x = rgb.wrist(actor.vision(np.stack(frames))) if frames else None
                else:
                    part, x, y, hashes = video_features(actor, ex)
                if y:
                    heads.save(tag.with_suffix(".npz"), {"x": x, "y": np.asarray(y, np.int32)})
                atomic(meta, {"part": part, "n": len(y), "hashes": hashes, "idx": idx, "domain": domain})
            emit(read(meta)["n"])


def dataset():
    pools = {part: {name: [] for name in ("wrist", "demo")} for part in ("train", "val")}
    digests = {k: {part: set() for part in pools} for k in ("wrist", "demo")}
    for name, examples in [("wrist", physical_cases()), ("demo", supports())]:
        for idx, ex in enumerate(examples):
            tag = OUT / f"slot{idx % WORKERS}" / f"{name}-{idx:04}"
            d = read(tag.with_suffix(".json"))
            part = ("train" if ex[0] < 24 else "val") if name == "wrist" else ex[0]
            require(d["idx"] == idx and d["domain"] == name and d["part"] == part, "guard split")
            digests[name][part].update(d["hashes"])
            if not d["n"]:
                continue
            with np.load(tag.with_suffix(".npz"), allow_pickle=False) as z:
                require(len(z["x"]) == len(z["y"]) == d["n"], "guard rows")
                pools[part][name].append((z["x"], z["y"]))
    for group in digests.values():
        require(not group["train"] & group["val"], "calibration leakage")
    data = [
        {k: tuple(np.concatenate(q) for q in zip(*blocks, strict=True)) for k, blocks in by.items()}
        for by in pools.values()
    ]
    return data, {k: sorted(v) for k, v in digests["demo"].items()}
