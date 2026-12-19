"""Two feasible objects, two orders and two requests. Targets are evaluator-only."""

from __future__ import annotations

import numpy as np
import plan
from protocol import array_hash, require

OBJECTS = ("tomato_sauce_1", "milk_1")
TASKS = ("object05", "object07")
ORDERS = ("AB", "BA")
MODES = ("original", "free", "learned")
# Each half samples a fixed RGB prefix of a different pick-and-place demo.
RGB_INDICES = [0, 1, 3, 4, 6, 7, 9, 10]


def cases(source):
    require(source in ("human", "robot"), "source")
    for init in range(35, 50):
        for task in TASKS:
            for rank in (0, 1):
                yield dict(plan.scene(task, init, source), support_rank=rank)


def compose(a, b):
    require(a.shape == b.shape == (16, 224, 224, 3) and a.dtype == b.dtype == np.uint8, "video shape")
    x, y = a[RGB_INDICES], b[RGB_INDICES]
    require(not np.array_equal(x, y), "identical sources")
    return {"AB": np.concatenate([x, y]), "BA": np.concatenate([y, x])}


def target(order, ordinal):
    require(order in ORDERS and ordinal in (1, 2), "request")
    return OBJECTS["AB".index(order[ordinal - 1])]


def probe(case, name, *, initial_edit=None):
    import arena

    with arena.scene(case, render=False, initial_edit=initial_edit) as (env, obs, judge):
        inner = env.env
        require(name in inner.objects_dict, "absent object")
        scene_sha = array_hash(env.get_sim_state())
        p = inner.sim.data.body_xpos[inner.obj_body_id[name]].copy()
        run = 0

        def held():
            return inner._check_grasp(judge.gripper, inner.objects_dict[name])

        require(not held(), "initial grasp")
        for z, grip, duration in ((0.17, -1, 44), (0.01, -1, 40), (0.01, 1, 13), (0.11, 1, 27)):
            for _ in range(duration):
                dp = np.clip((p + np.array([0, 0, z]) - obs["robot0_eef_pos"]) * 8, -0.6, 0.6)
                obs, _, done, _ = env.step([*dp, 0.0, 0.0, 0.0, grip])
                if done:
                    return scene_sha, False
                run = run + 1 if held() else 0
        lift = inner.sim.data.body_xpos[inner.obj_body_id[name]][2] - p[2]
        return scene_sha, bool(run >= 3 and lift > 0.02 and not env.check_success())


def certify(case, *, initial_edit=None):
    a, b = [probe(case, x, initial_edit=initial_edit) for x in OBJECTS]
    require(a[0] == b[0], "mismatched feasibility reset")
    return {"state": a[0], "a": a[1], "b": b[1]}


class Contacts:
    def __init__(self, env, judge):
        self.inner = env.env
        self.hand = judge.gripper
        self.ids = {
            k: self.inner.obj_body_id[k] for k in self.inner.objects_dict if k in self.inner.obj_body_id
        }
        require(all(k in self.ids for k in OBJECTS), "objects")
        self.heights = {k: self.inner.sim.data.body_xpos[i][2] for k, i in self.ids.items()}
        self.counts = dict.fromkeys(self.ids, 0)
        self.first = self.at = self.lift = None
        self.last = []

    def update(self, t):
        self.last = []
        for k in self.ids:
            h = self.inner._check_grasp(self.hand, self.inner.objects_dict[k])
            self.counts[k] = self.counts[k] + 1 if h else 0
            if self.counts[k] >= 3:
                self.last.append(k)
        if self.at is None and self.last:
            self.first = self.last[0] if len(self.last) == 1 else "ambiguous"
            self.at = t
        if (
            self.first in self.last
            and self.lift is None
            and self.inner.sim.data.body_xpos[self.ids[self.first]][2] - self.heights[self.first] > 0.02
        ):
            self.lift = t


def shared_start(path, case, state_hash, top, wrist, state, noise):
    """One observation per physical fixture. Never select a frame using a policy outcome."""
    from heads import save

    tag = array_hash(state_hash, case["first_seed"], case["reset_seed"], case["task"], case["init"])
    if not path.exists():
        save(path, {"tag": tag, "top": top, "wrist": wrist, "state": state, "noise": np.asarray(noise)})
    with np.load(path, allow_pickle=False) as f:
        require(str(f["tag"]) == tag, "physical state or seed mismatch")
        a, b, x, e = (f[k] for k in ("top", "wrist", "state", "noise"))
    require(np.array_equal(x, state), "proprioception mismatch")
    require(np.array_equal(e, np.asarray(noise)), "first noise mismatch")
    for image in (a, b):
        require(
            image.shape == (224, 224, 3) and image.dtype == np.uint8 and image.std() > 1, "bad shared camera"
        )
    return a, b, x, e


def run_one(
    policy,
    case,
    video,
    request,
    mode,
    fixture,
    private,
    *,
    initial_edit=None,
    score_bypassed_head=False,
    max_steps=None,
    step_callback=None,
):
    import actor
    import arena
    import jax
    import runtime
    from libero_icl import common
    from trials import store

    auto = mode == "auto"
    require((mode in MODES and request in (1, 2)) or (auto and request is None), "trial")
    policy.enabled = mode == "learned" or (mode == "free" and score_bypassed_head)
    with arena.scene(case, initial_edit=initial_edit) as (env, obs, judge):
        require(array_hash(env.get_sim_state()) == fixture["state"], "feasibility state drift")
        start, raw_view = arena.initial_digest(env, obs)
        sensor = Contacts(env, judge)
        key = jax.random.key(case["first_seed"])
        hist = runtime.history_inputs()
        policy.set_demo(video, True)
        top0, wrist0 = common.obs_to_images(obs)
        top0, wrist0, x0, e0 = shared_start(
            private.parent / "initial.npz",
            case,
            fixture["state"],
            top0,
            wrist0,
            common.obs_to_state(obs),
            jax.random.normal(jax.random.split(key)[1], (1, 50, 32)),
        )
        view = array_hash(top0, wrist0, x0)
        state = [x0]
        actions = []
        probs = []
        streak = 0
        done = False
        slot = None
        limit = common.MAX_STEPS["libero_object"]
        if max_steps is not None:
            require(0 < max_steps <= limit, "invalid trial horizon")
            limit = max_steps
        while not done and len(actions) < limit:
            if step_callback is not None:
                step_callback(len(actions))
            top, wrist = common.obs_to_images(obs) if actions else (top0, wrist0)
            key, k = jax.random.split(key)
            noise = jax.random.normal(k, (1, 50, 32))
            if slot is None:
                noise = jax.device_put(e0)
                noise_sha = array_hash(noise)
                preview, info = policy.query(top, wrist, state[-1], hist, -1, noise)
                predicted = int(info["count"][0])
                verbs = [runtime.NAMES[int(v.argmax())] for v in info["verb_logits"][0, :predicted]]
                slot = actor.resolve(request, info)
                proposal = None
                if slot < 0 and not auto:
                    first = status = "INVALID"
                    break
            if auto and not probs:
                chunk = preview
            else:
                chunk, info = policy.query(top, wrist, state[-1], hist, slot, noise)
            raw, streak = actor.gate(slot, info, streak)
            status = raw
            if mode == "free" and raw != "INVALID":
                status = "EXECUTE"
                streak = 0
            if not probs:
                first = status
                proposal = array_hash(chunk)
            probs.append([len(actions), *map(float, info["status_logits"][0])])
            if status == "CHECK":
                require(streak == 1, "repeat gate")
                continue
            if status not in ("EXECUTE", "AUTO"):
                break
            for command in chunk:
                obs, _, done, _ = env.step(command.tolist())
                actions.append(command.copy())
                state.append(common.obs_to_state(obs))
                sensor.update(len(actions))
                if done or len(actions) == limit:
                    break
        cmd = np.asarray(actions, np.float32).reshape(-1, 7)
        poses = np.asarray(state, np.float32)
        require(np.isfinite(cmd).all() and np.isfinite(poses).all(), "nonfinite")
        store(private, {"commands": cmd, "states": poses, "logits": np.asarray(probs)})
        stopped = bool(
            sensor.at is not None
            and status == "DONE"
            and sensor.first in sensor.last
            and len(actions) - sensor.at <= 5
            and not done
        )
        return {
            "scene": start,
            "view": view,
            "raw_view": raw_view,
            "noise": noise_sha,
            "support": array_hash(video),
            "predicted": predicted,
            "verbs": verbs,
            "slot": slot,
            "proposal": proposal,
            "first_status": first,
            "status": status,
            "steps": len(actions),
            "first_object": sensor.first,
            "grasp_step": sensor.at,
            "lift_step": sensor.lift,
            "stopped": stopped,
            "env_done": bool(done),
            "initial_logits": probs[0][1:] if probs else None,
            "trajectory": array_hash(cmd, poses),
        }


def score(arms):
    require(set(arms) == {"AB1", "AB2", "BA1", "BA2"}, "quartet")
    require(len({a["scene"] for a in arms.values()}) == 1, "scene mismatch")
    require(len({a["view"] for a in arms.values()}) == 1, "camera mismatch")
    require(len({a["noise"] for a in arms.values()}) == 1, "noise mismatch")
    for order in ORDERS:
        require(arms[order + "1"]["support"] == arms[order + "2"]["support"], "video changed")
    require(arms["AB1"]["support"] != arms["BA1"]["support"], "order ignored")
    hit = {}
    valid = {}
    for key, a in arms.items():
        req = int(key[2])
        require(a["slot"] in (req - 1, -2), "wrong slot")
        valid[key] = a["slot"] == req - 1 and a["first_status"] != "INVALID"
        require(valid[key] or a["steps"] == 0, "invalid branch moved")
        hit[key] = valid[key] and a["first_object"] == target(key[:2], req)
    return {
        "hits": sum(hit.values()),
        "rerender_differences": sum(a.get("raw_view", a["view"]) != a["view"] for a in arms.values()),
        "valid": sum(valid.values()),
        "no_grasp": sum(a["first_object"] is None for a in arms.values()),
        "other_object": sum(a["first_object"] is not None and not hit[k] for k, a in arms.items()),
        "paired_orders": sum(hit[o + "1"] and hit[o + "2"] for o in ORDERS),
        "follows_order": sum(hit["AB" + j] and hit["BA" + j] for j in ("1", "2")),
        "correct_lifts": sum(hit[k] and a["lift_step"] is not None for k, a in arms.items()),
        "all_four": all(hit.values()),
        "strict_four": all(hit[k] and a["stopped"] for k, a in arms.items()),
        "two_slots": sum(a["predicted"] == 2 for a in arms.values()),
        "two_grasp_verbs": sum(a["verbs"] == ["grasp", "grasp"] for a in arms.values()),
    }


def evaluate(policy, case, held, fixture, mode, private):
    import random

    import frozen

    # Only a single RGB array and the requested integer reach the actor.
    videos = compose(*(frozen.video_for(held, dict(case, task=t), "correct") for t in TASKS))
    order = [(o, j) for o in ORDERS for j in (1, 2)]
    random.Random(case["first_seed"] + case["support_rank"]).shuffle(order)
    arms = {}
    for o, j in order:
        arms[o + str(j)] = run_one(
            policy, case, videos[o], j, mode, fixture, private / (mode + o + str(j) + ".npz")
        )
    measured = score(arms)
    if mode == "free":
        measured["strict_four"] = None
    return {"branches": arms, "score": measured}
