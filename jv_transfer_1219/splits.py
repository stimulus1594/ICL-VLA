"""Episode-level partitions and evaluation-only geometry."""

from __future__ import annotations

from functools import lru_cache, partial

import dual
import numpy as np
import plan
from protocol import array_hash, read, require

SOURCES = ("human", "robot")
NAMES = {"known": dual.OBJECTS, "extra": ("butter_1", "orange_juice_1")}
IDS = {"known": (5, 7), "extra": (6, 9)}
TRAIN_LIMIT = 20
EVAL_RANKS = 8
VAL_COUNT = 4
MODES = ("baseline", "gate", "aligned", "combined")
WINDOW = 125


def partition(n):
    require(n >= EVAL_RANKS + VAL_COUNT + 8, "too few paired demonstrations")
    end = min(n - VAL_COUNT, EVAL_RANKS + TRAIN_LIMIT)
    return {
        "evaluation": list(range(EVAL_RANKS)),
        "train": list(range(EVAL_RANKS, end)),
        "val": list(range(end, end + VAL_COUNT)),
    }


@lru_cache(None)
def support():
    from batches import EGO, ROBOT

    catalog = read(ROBOT / "suite_map.json")
    groups = {}
    for task in IDS["known"]:
        entry = next(r for r in catalog if r["suite"] == "libero_object" and int(r["suite_task_id"]) == task)
        tid = int(entry.get("cf_task_id", 100 + int(entry["task_index"])))
        paths = sorted(
            (p for p in (ROBOT / f"task_{tid:03d}").glob("ep_*") if (p / "top_image.npy").is_file()),
            key=lambda p: int(p.name[3:]),
        )
        humans = sorted(
            (EGO / "libero_object" / f"task{task:02d}").glob("demo_*.npz"), key=lambda p: int(p.stem[5:])
        )
        require([f.stem for f in humans[:2]] == ["demo_00", "demo_01"], "prior human clips")
        groups["human", task] = [f"human/libero_object/{task:02d}/{p.stem}" for p in humans]
        groups["robot", task] = [f"robot/{tid}/{p.name}" for p in paths]
    parts = partition(min(map(len, groups.values())))
    for group in groups.values():
        require(len(group) == len(set(group)), "repeated clip")
    return groups, parts


@lru_cache(None)
def extra():
    from protocol import pairs

    d = pairs()
    out = {}
    for i in IDS["extra"]:
        items = sorted(
            [
                r
                for r in d
                if r["suite"] == "libero_object" and int(r["task_id"]) == i and r["split"] == "dev"
            ],
            key=lambda r: r["target_episode"],
        )
        for source, field in (("human", "human_key"), ("robot", "target_key")):
            out[source, i] = list(dict.fromkeys(x[field] for x in items))
            require(len(out[source, i]) >= 2, "new supports missing")
    return out


def rgb_pair(source, rank, kind="known", part="evaluation"):
    from batches import clip

    require(source in SOURCES and kind in IDS, "clip type")
    if kind == "known":
        bank, parts = support()
        require(rank in parts[part], "wrong partition")
        pos = rank
    else:
        require(part == "evaluation", "out-of-category support in training")
        bank = extra()
        pos = rank % min(len(bank[source, i]) for i in IDS[kind])
    frames = [clip(bank[source, i][pos])[0] for i in IDS[kind]]
    require(array_hash(frames[0]) != array_hash(frames[1]), "same videos")
    return frames


def scenes(role):
    if role in SOURCES:
        for i in range(35, 50):
            for layout in dual.TASKS:
                for rank in (i % 2, 2 + (i - 35) % 6):
                    yield dict(plan.scene(layout, i, role), kind="known", shift=False, support_rank=rank)
    elif role == "stress":
        for i in range(10, 16):
            for layout in dual.TASKS:
                for kind in NAMES:
                    for source in SOURCES:
                        yield dict(
                            plan.scene(layout, i, source), kind=kind, shift=True, support_rank=2 + i - 10
                        )
    else:
        raise ValueError("role")


def codes(mode):
    # A status-only change has no effect on AUTO or the explicit bypass.
    if mode in ("baseline", "aligned"):
        for code in ("singleA", "singleB", "oracleA", "oracleB"):
            yield "auto", code
        for code in ("AB1", "AB2", "BA1", "BA2"):
            yield "free", code
    for code in ("singleA", "singleB", "AB1", "AB2", "BA1", "BA2"):
        yield "learned", code


def place(env, initial, *, names, reverse, seed):
    sim = env.sim
    require(
        len(initial) == 1 + sim.model.nq + sim.model.nv
        and np.array_equal(env.get_sim_state()[1 : sim.model.nq + 1], sim.data.qpos),
        "state layout",
    )
    addr = []
    for name in names:
        obj = env.env.objects_dict[name]
        i, j = sim.model.get_joint_qpos_addr(obj.joints[0])
        require(j - i == 7, "not movable")
        addr.append([1 + i, 2 + i])
    ix = np.array(addr)
    rng = np.random.default_rng(seed + 3521)
    xy = np.array([[-0.045, -0.152], [-0.005, 0.052]]) + rng.uniform(-0.012, 0.012, (2, 2))
    out = initial.copy()
    out[ix] = xy[::-1] if reverse else xy
    return out


def edit(c, position):
    import fixtures

    if not c["shift"]:
        return fixtures.edit(position)
    return partial(place, names=NAMES[c["kind"]], reverse=position == "swapped", seed=c["reset_seed"])


def geometry(c, position):
    import arena

    with arena.scene(c, render=False, initial_edit=edit(c, position)) as (env, o, judge):
        inner = env.env
        poses = {
            x: inner.sim.data.body_xpos[inner.obj_body_id[x]].copy()
            for x in inner.objects_dict
            if x in inner.obj_body_id
        }
        require(
            not env.check_success()
            and all(not inner._check_grasp(judge.gripper, inner.objects_dict[k]) for k in NAMES[c["kind"]]),
            "invalid initial grip",
        )
        return array_hash(env.get_sim_state()), poses, np.asarray(o["robot0_eef_pos"]).copy()


def certify(c):
    names = NAMES[c["kind"]]
    data = {}
    poses = {}
    arms = {}
    truth = {}
    for pos in ("native", "swapped"):
        digest, poses[pos], arms[pos] = geometry(c, pos)
        checks = [dual.probe(c, name, initial_edit=edit(c, pos)) for name in names]
        require(all(a == digest for a, _ in checks), "unpaired feasibility")
        data[pos] = {"state": digest, "a": checks[0][1], "b": checks[1][1]}
        truth[pos] = np.stack([poses[pos][name] for name in names])
    a, b = truth["native"], truth["swapped"]
    error = float(np.linalg.norm(a[:, :2] - b[::-1, :2], axis=1).max())
    drift = max(
        float(np.linalg.norm(poses["native"][k] - poses["swapped"][k]))
        for k in poses["native"]
        if k not in names
    )
    height = float(np.max(abs(a[:, 2] - b[:, 2])))
    arm = float(np.linalg.norm(arms["native"] - arms["swapped"]))
    ok = max(error, drift, height) <= 0.005 and arm < 1e-5 and np.linalg.norm(a[0, :2] - a[1, :2]) > 0.08
    data.update(
        clean=bool(ok),
        swap_error=error,
        other_drift=drift,
        height_change=height,
        arm_change=arm,
        eligible=bool(ok and all(data[z][k] for z in truth for k in ("a", "b"))),
    )
    return data, truth
