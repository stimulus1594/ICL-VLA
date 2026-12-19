"""A four-state classifier with causal transition constraints and physical supervision."""

from __future__ import annotations

import dual
import heads
import numpy as np
import on_policy
from protocol import OUT, array_hash, atomic, read, require

STATES = ("NOT_READY", "READY", "EXECUTING", "DONE")
STEPS = 1000


class Lift:
    """Scorer and training labels only. Never accessed by decide() or the policy."""

    def __init__(self, env, judge):
        self.contact = dual.Contacts(env, judge)
        self.streak = dict.fromkeys(self.contact.ids, 0)
        self.at = {}

    def update(self, t):
        self.contact.update(t)
        s = self.contact
        for k, i in s.ids.items():
            held = s.counts[k] > 0
            high = s.inner.sim.data.body_xpos[i][2] - s.heights[k] > 0.02
            self.streak[k] = self.streak[k] + 1 if held and high else 0
            if self.streak[k] >= 3 and s.last == [k]:
                self.at.setdefault(k, t)

    def observation(self):
        names = self.contact.last
        name = names[0] if len(names) == 1 else "other" if names else "empty"
        return name, bool(self.streak.get(name, 0) >= 3)


def label(held, elevated, goal, started, lost=False):
    if held == "empty":
        if lost:
            return 0
        return 2 if started else 1
    if held != goal:
        return 0
    return 3 if elevated else 2


def signals(state, recent, wrist):
    f = on_policy.observations(state, recent, wrist)
    low = min([float(s[2]) for s in recent] + [float(state[2])])
    rise = float(state[2]) - low
    return np.concatenate([f, np.array([bool(recent), rise], np.float32)])


def vector(x, goal):
    return np.concatenate([on_policy.feature(x[:-2], goal), x[-2:]])


def softmax(logits):
    a = np.exp(logits - logits.max(-1, keepdims=True))
    return a / a.sum(-1, keepdims=True)


def decide(probs, started, rise, rejects):
    """Only policy-visible features. One decision per physical replan."""
    require(
        probs.shape == (4,) and np.isfinite(probs).all() and np.isclose(probs.sum(), 1.0), "probabilities"
    )
    if not started:
        return ("READY" if probs[1] >= 0.50 else "NOT_READY"), 0
    # A drop in readiness is normal after the fingers close. A transient low score
    # cannot interrupt the carry phase. The rise is measured from robot proprioception.
    if probs[3] >= 0.65 and rise >= 0.018:
        return "DONE", 0
    rejects = rejects + 1 if probs[0] >= 0.85 else 0
    return ("NOT_READY" if rejects >= 2 else "EXECUTING"), rejects


def capture(model, c, video, request, folder):
    import actor
    import jax
    import runtime
    import teachers
    from libero_icl import common

    model.select("combined")
    model.enabled = True
    model.auto_mode = False
    model.set_demo(video, True)
    hist = runtime.history_inputs()
    key = jax.random.key(c["first_seed"])
    with teachers.scene(c, bool(c["init"] % 2), True) as (env, obs, judge):
        sensor = Lift(env, judge)
        start = array_hash(env.get_sim_state())
        top, wrist = common.obs_to_images(obs)
        top, wrist, s, n0 = dual.shared_start(
            folder / "start.npz",
            c,
            start,
            top,
            wrist,
            common.obs_to_state(obs),
            jax.random.normal(jax.random.split(key)[1], (1, 50, 32)),
        )
        states = []
        actions = []
        features = []
        held = []
        elevated = []
        logits = []
        for t in range(0, teachers.HORIZON, 5):
            model.clock(t)
            key, key0 = jax.random.split(key)
            noise = jax.device_put(n0) if t == 0 else jax.random.normal(key0, (1, 50, 32))
            if t == 0:
                _, info = model.query(top, wrist, s, hist, -1, noise)
                slot = actor.resolve(request, info)
                if slot < 0:
                    return None
            cmd, info = model.query(top, wrist, s, hist, slot, noise)
            if not bool(info["request_valid"][0]):
                return None
            logits.append(np.asarray(info["status_logits"][0], np.float32))
            features.append(signals(s, states, wrist))
            name, high = sensor.observation()
            held.append(name)
            elevated.append(high)
            states.append(s.copy())
            # Collect the complete real policy rollout, including the part formerly cut off.
            for u in cmd:
                obs, _, end, _ = env.step(u.tolist())
                actions.append(u.copy())
                sensor.update(len(actions))
                if end:
                    break
            if end:
                break
            top, wrist = common.obs_to_images(obs)
            s = common.obs_to_state(obs)
        require(model.target is not None, "no predicted object")
        return {
            "x": np.stack(features),
            "held": np.array(held),
            "high": np.array(elevated),
            "start": np.asarray(start),
            "actions": np.stack(actions),
            "proprio": np.stack(states),
            "old_logits": np.stack(logits),
            "goal": np.asarray(model.target),
            "support": np.asarray(array_hash(video)),
        }


def annotations(pair):
    x = []
    y = []
    own = []
    episodes = []
    for i, r in enumerate(pair):
        previous_contact = False
        for t, (signal, name, high) in enumerate(zip(r["x"], r["held"], r["high"])):
            for j in (i,) if name == "empty" else (i, 1 - i):
                x.append(vector(signal, pair[j]["goal"]))
                y.append(label(name, high, dual.OBJECTS[j], t > 0, previous_contact and name == "empty"))
                own.append(i == j)
                episodes.append(i)
            # A fresh request while the hand is already holding another object.
            # Reset the history fields, keep the real wrist image and joint measurements.
            if name != "empty" and not previous_contact:
                other = 1 if name == dual.OBJECTS[0] else 0
                reset = signal.copy()
                reset[8:24] = 0
                reset[25:27] = reset[24]
                reset[27:29] = 0
                reset[-2:] = 0
                x.append(vector(reset, pair[other]["goal"]))
                y.append(0)
                own.append(False)
                episodes.append(i)
            previous_contact |= name != "empty"
    return {
        "x": np.array(x, np.float32),
        "y": np.array(y, np.int32),
        "actual": np.array(own, bool),
        "episode": np.array(episodes, np.int32),
    }


def collect(model, rank, local, emit):
    for i, c0 in enumerate(on_policy.cases()):
        if i % 8 != rank:
            continue
        c = dict(c0, reset_seed=c0["reset_seed"] + 200000, first_seed=c0["first_seed"] + 200000)
        folder = local / f"traj{i:03d}"
        folder.mkdir(exist_ok=True)
        path = folder / "audit.json"
        if not path.exists():
            pair = [capture(model, c, v, q, folder) for v, q in on_policy.examples(c)]
            info = {"case": c, "eligible": all(z is not None for z in pair), "steps": 0}
            if info["eligible"]:
                require(
                    str(pair[0]["start"]) == str(pair[1]["start"])
                    and np.array_equal(pair[0]["x"][0], pair[1]["x"][0]),
                    "pair drift",
                )
                for j, trace in enumerate(pair):
                    heads.save(folder / f"trace{j}.npz", trace)
                data = annotations(pair)
                heads.save(folder / "features.npz", data)
                info.update(
                    support=[str(r["support"]) for r in pair],
                    steps=sum(len(r["actions"]) for r in pair),
                    lifted=sum(
                        bool(((r["held"] == dual.OBJECTS[j]) & r["high"]).any()) for j, r in enumerate(pair)
                    ),
                )
            atomic(path, info)
        info = read(path)
        require(c == info["case"], "stale")
        emit(1, 2 * int(info["eligible"]), info["steps"])


def dataset():
    hashes = {"train": set(), "val": set()}
    blocks = []
    stats = {}
    missing = []
    for i, c in enumerate(on_policy.cases()):
        folder = OUT / f"slot{i % 8}" / f"traj{i:03d}"
        info = read(folder / "audit.json")
        require(
            info["case"] == dict(c, reset_seed=c["reset_seed"] + 200000, first_seed=c["first_seed"] + 200000),
            "split",
        )
        if not info["eligible"]:
            missing.append(i)
            continue
        hashes[c["part"]].update(info["support"])
        v = stats.setdefault(c["part"] + "_" + c["source"], {"rollouts": 0, "lifted": 0})
        v["rollouts"] += 2
        v["lifted"] += info["lifted"]
        with np.load(folder / "features.npz", allow_pickle=False) as d:
            blocks.append(
                {
                    "x": d["x"],
                    "y": d["y"],
                    "actual": d["actual"],
                    "episode": d["episode"] + i * 2,
                    "validation": np.full(len(d["x"]), c["part"] == "val"),
                }
            )
    require(len(stats) == 4 and not hashes["train"] & hashes["val"], "coverage")
    return {k: np.concatenate([z[k] for z in blocks]) for k in blocks[0]}, {
        "supports": {k: sorted(v) for k, v in hashes.items()},
        "coverage": stats,
        "excluded": missing,
    }


def metrics(logits, x, y, episodes, actual):
    p = softmax(logits)
    starts = timely = early = positive = 0
    for i in np.unique(episodes):
        ix = np.flatnonzero((episodes == i) & actual)
        success = np.flatnonzero(y[ix] == 3)
        positive += int(bool(len(success)))
        rejects = 0
        for j, at in enumerate(ix):
            state, rejects = decide(p[at], j > 0, float(x[at, -1]), rejects)
            if j == 0:
                starts += int(state == "READY")
            if state in ("DONE", "NOT_READY"):
                timely += int(state == "DONE" and y[at] == 3 and len(success) > 0 and j <= success[0] + 1)
                early += int((state == "DONE" and y[at] != 3) or (state == "NOT_READY" and y[at] != 0))
                break
    return {
        "rollouts": len(np.unique(episodes)),
        "positive": positive,
        "starts": starts,
        "timely": timely,
        "early": early,
        "ce": float(-np.log(np.maximum(p[np.arange(len(y)), y], 1.0e-7)).mean()),
        "recall": [float((p[y == k].argmax(1) == k).mean()) if (y == k).any() else None for k in range(4)],
    }


def train(d, notify, steps=STEPS):
    import jax
    import jax.numpy as j
    import optax

    v = d["validation"]
    x = d["x"][~v]
    y = d["y"][~v]
    groups = [np.flatnonzero(y == k) for k in range(4)]
    require(all(len(g) >= 4 for g in groups) and (d["y"][v] == 3).any(), "insufficient classes")
    floor = np.full(x.shape[1], 0.02, np.float32)
    floor[24:29] = 0.01
    floor[29:77] = 32.0 / 255.0  # on_policy.observations returns wrist RGB in [0, 1]
    floor[-1] = 0.01
    norm = {"mean": x.mean(0), "scale": np.maximum(floor, x.std(0))}
    rng = np.random.default_rng(201225)

    def weight(n, k):
        return (rng.normal(size=(n, k)) * np.sqrt(2 / n)).astype(np.float32)

    p = {
        "w1": weight(x.shape[1], 96),
        "b1": np.zeros(96, np.float32),
        "w2": weight(96, 48),
        "b2": np.zeros(48, np.float32),
        "out": weight(48, 4),
        "bias": np.zeros(4, np.float32),
    }
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(0.001, weight_decay=0.001))
    state = opt.init(p)

    @jax.jit
    def step(p, o, x, y):
        def loss(w):
            return optax.softmax_cross_entropy_with_integer_labels(heads.apply(w, norm, x, j), y).mean()

        lossval, grad = jax.value_and_grad(loss)(p)
        update, o = opt.update(grad, o, p)
        return optax.apply_updates(p, update), o, lossval

    best = None
    saved = None
    history = []
    for i in range(1, steps + 1):
        ids = np.concatenate([rng.choice(g, 48) for g in groups])
        p, state, l = step(p, state, x[ids], y[ids])
        if i % 50 == 0 or i == steps or i == 1:
            w = jax.device_get(p)
            z = metrics(
                heads.apply(w, norm, d["x"][v]), d["x"][v], d["y"][v], d["episode"][v], d["actual"][v]
            )
            quality = z["timely"] / max(1, z["positive"]) - 0.7 * z["early"] / z["rollouts"] - 0.15 * z["ce"]
            require(np.isfinite(quality) and np.isfinite(float(l)), "phase fit")
            history.append(dict(z, step=i, quality=quality, loss=float(l)))
            if best is None or quality > best["quality"]:
                saved = {**w, **norm}
                best = history[-1]
            notify(i, z)
    return saved, {
        "best": best,
        "history": history,
        "steps": steps,
        "classes": STATES,
        "train_counts": list(map(len, groups)),
        "actual_samples": int(d["actual"][~v].sum()),
        "val_samples": int(v.sum()),
    }
