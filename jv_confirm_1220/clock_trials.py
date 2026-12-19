"""LIBERO scoring harness. Stop branches are absorbing decisions on common physical prefixes."""

from __future__ import annotations

import dual
import heads
import numpy as np
import object_plan as op
import phase4
import pick
import splits
import verify_rgb
from confirm_control import DELAYS, LABELS, Confirmation, finalize, fresh
from protocol import array_hash, atomic, read, require

ARMS = ("phase", "open", "true_xy", "true_xyz", "foil_xyz")
CODES = ("singleA", "singleB", "AB1", "AB2", "BA1", "BA2")


def cases(role):
    group, src = role.split("-")
    require(src in splits.SOURCES and group in ("confirm", "oracle"), "role")
    regular = list(splits.scenes(src))
    stress = [x for x in splits.scenes("stress") if x["source"] == src]
    # Start both new-position groups immediately. Oracle has a fixed regular positive-control subset.
    return stress + (regular if group == "confirm" else regular[::5])


def arms(role):
    return ARMS if role.startswith("oracle-") else ARMS[:1]


def scene_group(c):
    return "regular" if not c["shift"] else "novel" if c["kind"] == "extra" else "shift"


def inputs(which, locations, goal, names):
    require(which in ARMS and goal in names, "intervention")
    if which in ("phase", "open"):
        return ("both" if which == "open" else "phase"), None, 0
    other = names[1 - names.index(goal)]
    xyz = np.asarray(locations[other if which == "foil_xyz" else goal], dtype=np.float32)
    return "phase", xyz, 2 if which == "true_xy" else 3


def terminal(monitor, commands, states, status, clock):
    sensor = monitor.contact
    obj = sensor.first
    name, high = monitor.observation()
    return {
        "status": status,
        "t": len(commands),
        "first": obj,
        "grasp": sensor.at,
        "lift": monitor.at.get(obj),
        "held_high": bool(obj is not None and obj == name and high),
        "prefix": array_hash(np.asarray(commands, np.float32).reshape(-1, 7), np.asarray(states, np.float32)),
        "candidate": clock.first if clock else None,
        "confirm_from": clock.confirmed_from if clock else None,
        "revoked": clock.cancelled if clock else 0,
    }


def rollout(model, c, frames, request, pos, fixture, goal_xyz, intervention, path):
    import actor
    import arena
    import jax
    import runtime
    from libero_icl import common

    variant, oracle, axes = intervention
    model.start(frames, variant, point=oracle, axes=axes)
    hist = runtime.history_inputs()
    key = jax.random.key(c["first_seed"])
    with arena.scene(c, initial_edit=splits.edit(c, pos)) as (env, obs, judge):
        require(array_hash(env.get_sim_state()) == fixture["state"], "physical reset")
        monitor = phase4.Lift(env, judge)
        top, wrist = common.obs_to_images(obs)
        top, wrist, x0, eps = dual.shared_start(
            path.parent / "initial.npz",
            c,
            fixture["state"],
            top,
            wrist,
            common.obs_to_state(obs),
            jax.random.normal(jax.random.split(key)[1], (1, 50, 32)),
        )
        first_view = array_hash(top, wrist, x0)
        guard = getattr(model, "verifier", None)
        clocks = {LABELS[n]: Confirmation(n) for n in DELAYS}
        states = [x0]
        commands = []
        physical = []
        events = []
        probs = []
        answers = {}
        evidence = {}
        slot = None
        proposal = None
        end = False

        def step(names, raw, prob, image):
            t = len(commands)
            events.append((t, raw))
            probs.append(np.asarray(prob, np.float32))
            for name in names:
                obj = clocks[name]
                status = obj.advance(t, raw)
                if status == "CONTINUE":
                    continue
                answers[name] = terminal(monitor, commands, states, status, obj)
                if status == "DONE":
                    if "query" not in evidence:
                        digest = array_hash(frames)
                        grid = model.cache_rgb[digest] if digest in model.cache_rgb else model.vision(frames)
                        evidence["query"] = verify_rgb.demo(grid, frames, model.debug["span"])
                    tag = "w" + str(t)
                    if tag not in evidence:
                        evidence[tag] = verify_rgb.wrist(model.vision(image[None]))[0]
                    if guard is not None:
                        answers[name]["online_status"] = finalize(
                            status, guard, evidence["query"], evidence[tag]
                        )[0]

        while len(commands) < splits.WINDOW and not end:
            t = len(commands)
            model.clock(t)
            key, nk = jax.random.split(key)
            noise = jax.random.normal(nk, (1, 50, 32)) if t else jax.device_put(eps)
            if t:
                top, wrist = common.obs_to_images(obs)
            if slot is None:
                _, info = model.query(top, wrist, states[-1], hist, -1, noise)
                slot = actor.resolve(request, info)
                if slot < 0:
                    step(list(clocks), "INVALID", np.zeros(4), wrist)
                    break
            chunk, info = model.query(top, wrist, states[-1], hist, slot, noise)
            if proposal is None:
                proposal = array_hash(chunk)
            active = [name for name in clocks if name not in answers]
            if not bool(info["request_valid"][0]):
                step(active, "INVALID", np.zeros(4), wrist)
                break
            require(int(np.argmax(info["selected_weight"][0])) == slot, "request")
            if active:
                raw, p = model.decision(states[-1], wrist)
                step(active, raw, p, wrist)
            # This continued simulation supplies the independent no-stop control. Completed
            # endpoints above are immutable. No later observation enters a stopped branch.
            for u in chunk:
                obs, _, end, _ = env.step(u.tolist())
                commands.append(u.copy())
                states.append(common.obs_to_state(obs))
                now = len(commands)
                monitor.update(now)
                physical.append(monitor.observation())
                due = [k for k, b in clocks.items() if b.pending is not None and b.pending + b.delay == now]
                if due and (now % 5 or now == splits.WINDOW or end):
                    image = common.obs_to_images(obs)[1]
                    raw, p = fresh(model.four, states, image, model.target)
                    step(due, raw, p, image)
                if end or now >= splits.WINDOW:
                    break
        for name, obj in clocks.items():
            if name not in answers:
                answers[name] = terminal(monitor, commands, states, "END" if end else "TIMEOUT", obj)
        answers["free"] = terminal(
            monitor, commands, states, "INVALID" if not commands else "END" if end else "TIMEOUT", None
        )
        heads.save(
            path.with_suffix(".npz"),
            {
                "commands": np.asarray(commands),
                "states": np.asarray(states),
                "events": np.asarray(events),
                "scores": np.stack(probs),
                "physical": np.asarray(physical),
            },
        )
        if evidence:
            heads.save(path.with_suffix(".features.npz"), evidence)
        target = model.debug
        diag = None
        if target is not None:
            used = np.asarray(target["used_xyz"])
            pred = np.asarray(target["predicted_xyz"])
            if axes:
                require(np.allclose(used[:axes], oracle[:axes], atol=1e-6, rtol=0), "failed override")
            require(np.array_equal(used[axes:], pred[axes:]), "unexpected correction")
            diag = {
                "base": target["base_proposal"],
                "span": target["span"],
                "original": array_hash(pred),
                "used": array_hash(used),
                "xy_cm": float(np.linalg.norm(used[:2] - goal_xyz[:2]) * 100),
                "z_cm": float(abs(used[2] - goal_xyz[2]) * 100),
            }
        return {
            "scene": fixture["state"],
            "view": first_view,
            "support": array_hash(frames),
            "noise": array_hash(eps),
            "slot": slot,
            "proposal": proposal,
            "axes": axes,
            "location": diag,
            "stops": answers,
        }


def paths(folder, pos, which, code):
    return folder / pos / (which + "_" + code + ".json")


def collect(role, model, c, folder, forbidden, emit):
    fx, _ = splits.certify(c)
    videos = op.clips(*splits.rgb_pair(c["source"], c["support_rank"], c["kind"]))
    hashes = {k: array_hash(v) for k, v in videos.items()}
    require(not set(hashes.values()) & forbidden, "fit video")
    meta = {"case": c, "fixture": fx, "videos": hashes}
    p = folder / "case.json"
    if p.exists():
        require(read(p) == meta, "stale case")
    else:
        atomic(p, meta)
    if not fx["eligible"]:
        return
    for pos in pick.POSITIONS:
        (folder / pos).mkdir(exist_ok=True)
        state, locations, _ = splits.geometry(c, pos)
        require(state == fx[pos]["state"], "changed start")
        for code in CODES:
            clip, query = op.request("learned", code)
            goal = pick.target(c, code)
            for which in arms(role):
                path = paths(folder, pos, which, code)
                if not path.exists():
                    data = rollout(
                        model,
                        c,
                        videos[clip],
                        query,
                        pos,
                        fx[pos],
                        locations[goal],
                        inputs(which, locations, goal, splits.NAMES[c["kind"]]),
                        path,
                    )
                    atomic(path, data)
                emit(read(path)["stops"]["free"]["t"])


def add_checks(trace, path, params):
    stops = trace["stops"]
    x = {}
    if any(stops[name]["status"] == "DONE" for name in LABELS.values()):
        with np.load(path.with_suffix(".features.npz"), allow_pickle=False) as f:
            x = {k: f[k] for k in f.files}
    for name in LABELS.values():
        r = stops[name]
        status, reason = finalize(r["status"], params, x.get("query"), x.get("w" + str(r["t"])))
        require(r.get("online_status", status) == status, "guard replay drift")
        r.update(guarded=status, verifier=reason)
    return trace


def assemble(role, c, folder, params, forbidden):
    meta = read(folder / "case.json")
    require(c == meta["case"] and not set(meta["videos"].values()) & forbidden, "guard overlap")
    rows = {}
    if meta["fixture"]["eligible"]:
        for pos in pick.POSITIONS:
            for code in CODES:
                k = op.branch(pos, "learned", code)
                for v in arms(role):
                    p = paths(folder, pos, v, code)
                    rows.setdefault(v, {})[k] = add_checks(read(p), p, params)
    return dict(meta, rows=rows)
