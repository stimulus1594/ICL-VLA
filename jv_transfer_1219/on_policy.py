"""Data from the unmodified deployed action policy, with simulator labels retained on the data side."""

from __future__ import annotations

import dual
import heads
import numpy as np
import plan
import splits
from protocol import OUT, array_hash, atomic, read, require

STEPS = 1000


def observations(state, history, wrist):
    # Elapsed step, physical truth, object names, and actor status scores are not features.
    require(wrist.shape == (224, 224, 3) and state.shape == (8,), "observation")
    s = np.asarray(state, np.float32)
    a = history[-1] if history else s
    b = history[-2] if len(history) > 1 else a
    frame = wrist.reshape(4, 56, 4, 56, 3).mean((1, 3)).astype(np.float32) / 255
    width = lambda x: float(np.abs(x[6:8]).sum())
    trace = np.array([width(s), width(a), width(b), width(s) - width(a), width(a) - width(b)], np.float32)
    return np.concatenate([s, s - a, a - b, trace, frame.flatten()])


def feature(obs, goal):
    d = np.asarray(goal, np.float32) - obs[:3]
    return np.concatenate(
        [obs, d, np.abs(d), np.array([np.linalg.norm(d[:2]), np.linalg.norm(d)], np.float32)]
    )


def cases():
    # Never use the held execution layouts, videos 0..7, or previously measured test trajectories.
    for init in (*range(20), *range(24, 30)):
        for task in ("object00", "object01"):
            for src in splits.SOURCES:
                c = plan.scene(task, init, src)
                c["reset_seed"] += 71000
                c["first_seed"] += 71000
                yield dict(c, part="train" if init < 20 else "val")


def examples(case):
    period = splits.support()[1][case["part"]]
    rank = period[(case["init"] + 3 * int(case["task"][-1])) % len(period)]
    a, b = splits.rgb_pair(case["source"], rank, part=case["part"])
    # Independent clips or two requests on the same ordered video.
    k = (case["init"] + int(case["task"][-1])) % 4
    if k < 2:
        return [(a, 1), (b, 1)]
    order = "AB" if k == 2 else "BA"
    rgb = dual.compose(a, b)[order]
    return [(rgb, order.index(key) + 1) for key in "AB"]


def rollout(actor, c, video, request, folder):
    import actor as router
    import jax
    import runtime
    import teachers
    from libero_icl import common

    actor.enabled = True
    actor.use_adapter = True
    actor.auto_mode = False
    actor.set_demo(video, True)
    hist = runtime.history_inputs()
    key = jax.random.key(c["first_seed"])
    with teachers.scene(c, bool(c["init"] % 2), True) as (env, obs, judge):
        sensor = dual.Contacts(env, judge)
        top, wrist = common.obs_to_images(obs)
        start = array_hash(env.get_sim_state())
        state = common.obs_to_state(obs)
        top, wrist, state, noise0 = dual.shared_start(
            folder / "initial.npz",
            c,
            start,
            top,
            wrist,
            state,
            jax.random.normal(jax.random.split(key)[1], (1, 50, 32)),
        )
        slot = None
        features = []
        contacts = []
        states = []
        commands = []
        observed = []
        positions = []
        for t in range(0, teachers.HORIZON, 5):
            actor.clock(t)
            key, key0 = jax.random.split(key)
            noise = jax.device_put(noise0) if t == 0 else jax.random.normal(key0, (1, 50, 32))
            if t == 0:
                _, info = actor.query(top, wrist, state, hist, -1, noise)
                slot = router.resolve(request, info)
                if slot < 0:
                    return None
            chunk, info = actor.query(top, wrist, state, hist, slot, noise)
            if not bool(info["request_valid"][0]):
                return None
            features.append(observations(state, states, wrist))
            states.append(state.copy())
            positions.append(t)
            contacts.append(sensor.last[0] if len(sensor.last) == 1 else "other" if sensor.last else "empty")
            observed.append(np.asarray(info["status_logits"][0], np.float32))
            # Bypass status *only* during collection. Every command comes from GroundPolicy.
            for a in chunk:
                obs, _, end, _ = env.step(a.tolist())
                commands.append(a.copy())
                sensor.update(len(commands))
                if end:
                    break
            if end:
                break
            top, wrist = common.obs_to_images(obs)
            state = common.obs_to_state(obs)
        require(actor.target is not None and len(commands) > 0, "no on-policy rollout")
        return {
            "obs": np.stack(features),
            "held": np.array(contacts),
            "state": np.stack(states),
            "actions": np.stack(commands),
            "logits": np.stack(observed),
            "goal": np.asarray(actor.target),
            "step": np.array(positions),
            "start": np.asarray(start),
            "support": np.asarray(array_hash(video)),
        }


def annotations(traces):
    # Own requests include successes and failures. Opposite goals on the same holding observations
    # provide hard negatives without executing another action or inventing a state.
    features = []
    target = []
    original = []
    episode = []
    for i, r in enumerate(traces):
        for j, (x, held) in enumerate(zip(r["obs"], r["held"])):
            for goal in (i,) if held == "empty" else (i, 1 - i):
                features.append(feature(x, traces[goal]["goal"]))
                target.append([held == "empty", held == dual.OBJECTS[goal]])
                original.append(i == goal)
                episode.append(i)
    return {
        "x": np.array(features, np.float32),
        "y": np.array(target, np.float32),
        "actual": np.array(original, bool),
        "episode": np.array(episode, np.int32),
    }


def collect(actor, rank, local, emit):
    for i, c in enumerate(cases()):
        if i % 8 != rank:
            continue
        folder = local / f"status{i:03d}"
        folder.mkdir(exist_ok=True)
        stamp = folder / "audit.json"
        if not stamp.exists():
            requests = examples(c)
            traces = [rollout(actor, c, video, q, folder) for video, q in requests]
            meta = {"case": c, "eligible": all(t is not None for t in traces), "steps": 0}
            if meta["eligible"]:
                require(
                    str(traces[0]["start"]) == str(traces[1]["start"])
                    and np.array_equal(traces[0]["obs"][0], traces[1]["obs"][0]),
                    "unpaired starting frame",
                )
                data = annotations(traces)
                for j, r in enumerate(traces):
                    heads.save(folder / f"trace{j}.npz", r)
                heads.save(folder / "cache.npz", data)
                meta.update(
                    steps=sum(len(t["actions"]) for t in traces),
                    samples=len(data["x"]),
                    support=[str(t["support"]) for t in traces],
                    hits=sum(dual.OBJECTS[j] in t["held"] for j, t in enumerate(traces)),
                )
            atomic(stamp, meta)
        m = read(stamp)
        require(m["case"] == c, "stale trajectory")
        emit(1, 2 * int(m["eligible"]), m["steps"])


def dataset():
    rec = []
    ex = []
    stats = {}
    hashes = {"train": set(), "val": set()}
    for i, c in enumerate(cases()):
        folder = OUT / f"slot{i % 8}" / f"status{i:03d}"
        m = read(folder / "audit.json")
        require(m["case"] == c, "manifest")
        if not m["eligible"]:
            ex.append(i)
            continue
        hashes[c["part"]].update(m["support"])
        key = c["part"] + "_" + c["source"]
        z = stats.setdefault(key, {"rollouts": 0, "hits": 0, "steps": 0})
        z["rollouts"] += 2
        z["hits"] += m["hits"]
        z["steps"] += m["steps"]
        with np.load(folder / "cache.npz", allow_pickle=False) as data:
            rec.append(
                {
                    "x": data["x"],
                    "y": data["y"],
                    "validation": np.full(len(data["x"]), c["part"] == "val"),
                    "actual": data["actual"],
                    "episode": data["episode"] + 2 * i,
                }
            )
    require(not hashes["train"] & hashes["val"] and len(stats) == 4, "leak or missing source")
    return {k: np.concatenate([r[k] for r in rec]) for k in rec[0]}, {
        "coverage": stats,
        "excluded": ex,
        "supports": {k: sorted(v) for k, v in hashes.items()},
    }


def metrics(z, y, actual, episode):
    score = 1 / (1 + np.exp(-np.clip(z, -50, 50)))
    done = score[:, 1] >= 0.70
    go = (score[:, 0] >= 0.60) & ~done
    ok = (go == y[:, 0]) & (done == y[:, 1])
    groups = np.unique(episode)
    timely = positive = early = starts = 0
    for g in groups:
        ix = np.flatnonzero(actual & (episode == g))
        starts += int(go[ix[0]])
        active = ix[y[ix, 1] > 0]
        if len(active):
            positive += 1
            t = active[0]
            timely += int(done[t] and np.all(go[ix[ix < t]]))
        early += int(np.any((~go[ix]) & (y[ix, 0] > 0)))
    rate = lambda m: float(ok[m].mean()) if m.any() else 0.0
    return {
        "rollouts": len(groups),
        "starts": starts,
        "positive": positive,
        "timely": timely,
        "early": early,
        "ready_recall": rate(y[:, 0] > 0),
        "done_recall": rate(y[:, 1] > 0),
        "wrong_recall": rate(y.sum(1) == 0),
        "bce": float(np.mean(np.logaddexp(0, z) - z * y)),
    }


def train(data, notify, steps=STEPS):
    import jax
    import jax.numpy as j
    import optax

    train = ~data["validation"]
    x, y = data["x"][train], data["y"][train]
    require(
        np.isfinite(x).all() and (y[:, 1] > 0).sum() >= 8 and (y[:, 0] > 0).sum() >= 32,
        "insufficient actual contacts",
    )
    # Do not amplify nearly constant joints or subtle background variation as much as contact cues.
    floor = np.full(x.shape[1], 0.02, np.float32)
    floor[24:29] = 0.01  # finger separation and its differences, metres
    floor[29:77] = 32.0  # 4x4 RGB wrist averages, 8-bit scale
    norm = {"mean": x.mean(0), "scale": np.maximum(x.std(0), floor)}
    rng = np.random.default_rng(191226)

    def weight(i, k):
        return (rng.normal(size=(i, k)) * np.sqrt(2 / i)).astype(np.float32)

    p = {
        "w1": weight(x.shape[1], 96),
        "b1": np.zeros(96, np.float32),
        "w2": weight(96, 48),
        "b2": np.zeros(48, np.float32),
        "out": weight(48, 2),
        "bias": np.zeros(2, np.float32),
    }
    tx = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(0.001, weight_decay=0.001))
    opt = tx.init(p)

    @jax.jit
    def step(p, o, x, y):
        def loss(w):
            return optax.sigmoid_binary_cross_entropy(heads.apply(w, norm, x, j), y).mean()

        val, grad = jax.value_and_grad(loss)(p)
        update, o = tx.update(grad, o, p)
        return optax.apply_updates(p, update), o, val

    strata = [np.flatnonzero(v) for v in (y[:, 0] > 0, y[:, 1] > 0, y.sum(1) == 0)]
    require(all(len(q) > 0 for q in strata), "missing negative controls")
    history = []
    best = None
    saved = None
    for i in range(1, steps + 1):
        pick = np.concatenate([rng.choice(q, 64) for q in strata])
        p, opt, loss = step(p, opt, x[pick], y[pick])
        if i == 1 or i % 50 == 0 or i == steps:
            params = jax.device_get(p)
            z = heads.apply(params, norm, data["x"][~train])
            d = metrics(z, data["y"][~train], data["actual"][~train], data["episode"][~train])
            quality = (
                d["timely"] / max(1, d["positive"])
                + 0.3 * d["wrong_recall"]
                - 0.5 * d["early"] / d["rollouts"]
                - 0.1 * d["bce"]
            )
            require(np.isfinite(quality) and np.isfinite(float(loss)), "nonfinite status")
            history.append(dict(step=i, selection=quality, loss=float(loss), **d))
            if best is None or quality > best["selection"]:
                saved = {**params, **norm}
                best = history[-1]
            notify(i, d)
    return saved, {
        "best": best,
        "history": history,
        "steps": steps,
        "train_samples": len(x),
        "actual_samples": int(data["actual"][train].sum()),
        "validation_samples": len(z),
        "strata": [len(q) for q in strata],
    }
