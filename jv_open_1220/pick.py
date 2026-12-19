"""Run fresh matched episodes. All ground truth is read by the scorer only."""

from __future__ import annotations

import dual
import numpy as np
import object_plan as op
import phase4
import splits
from protocol import array_hash, atomic, read, require

VARIANTS = ("previous", "phase", "match", "both")
POSITIONS = ("native", "swapped")
FAMILIES = {"single": ("singleA", "singleB"), "dual": op.COMPOSITE, "oracle": ("oracleA", "oracleB")}


def options(v):
    return splits.codes("baseline" if v in ("previous", "match") else "gate")


def target(c, code):
    return splits.NAMES[c["kind"]][int(op.expected(code) == dual.OBJECTS[1])]


def prediction(debug, locations):
    if debug is None:
        return None
    xyz = np.asarray(debug["predicted_xyz"])
    other = [k for k in locations if k != "basket_1"]
    nearest = min(other, key=lambda name: np.linalg.norm(xyz[:2] - locations[name][:2]))
    return {
        "nearest": nearest,
        "span": debug["span"],
        "patch": debug["peak_patch"],
        "base": debug["base_proposal"],
        "distance_cm": {k: float(100 * np.linalg.norm(xyz[:2] - locations[k][:2])) for k in other},
    }


def rollout(model, c, frames, request, mode, pos, fx, locations, private):
    import actor
    import arena
    import jax
    import runtime
    from libero_icl import common
    from trials import store

    model.auto_mode = mode == "auto"
    model.enabled = not model.auto_mode
    model.set_demo(frames, True)
    model.clock(0)
    history = runtime.history_inputs()
    key = jax.random.key(c["first_seed"])
    with arena.scene(c, initial_edit=splits.edit(c, pos)) as (env, obs, judge):
        require(array_hash(env.get_sim_state()) == fx["state"], "physical reset")
        monitor = phase4.Lift(env, judge)
        sensor = monitor.contact
        top, wrist = common.obs_to_images(obs)
        top, wrist, first_state, first_noise = dual.shared_start(
            private.parent / "initial.npz",
            c,
            fx["state"],
            top,
            wrist,
            common.obs_to_state(obs),
            jax.random.normal(jax.random.split(key)[1], (1, 50, 32)),
        )
        view = array_hash(top, wrist, first_state)
        states = [first_state]
        commands = []
        labels = []
        scores = []
        physical = []
        slot = None
        proposal = None
        streak = 0
        end = False
        first_status = None
        while len(commands) < splits.WINDOW and not end:
            t = len(commands)
            model.clock(t)
            key, nk = jax.random.split(key)
            noise = jax.random.normal(nk, (1, 50, 32))
            if t:
                top, wrist = common.obs_to_images(obs)
            if slot is None:
                noise = jax.device_put(first_noise)
                preview, info = model.query(top, wrist, states[-1], history, -1, noise)
                slot = actor.resolve(request, info)
                if slot == -2 or (slot == -1 and not model.auto_mode):
                    first_status = decision = "INVALID"
                    break
            if model.auto_mode and not labels:
                chunk = preview
            else:
                chunk, info = model.query(top, wrist, states[-1], history, slot, noise)
            if proposal is None:
                proposal = array_hash(chunk)
            raw, streak = actor.gate(slot, info, streak)
            decision = raw
            values = np.asarray(info["status_logits"][0], np.float32)
            if raw != "INVALID" and mode == "free":
                decision = "EXECUTE"
                streak = 0
            elif raw != "INVALID" and mode == "learned" and model.four_on:
                decision, values = model.decision(states[-1], wrist)
                streak = 0
            if first_status is None:
                first_status = decision
            labels.append((t, decision))
            scores.append(values.copy())
            if decision == "CHECK":
                require(streak == 1, "confirmation")
                continue
            if decision not in ("EXECUTE", "AUTO", "READY", "EXECUTING"):
                break
            for command in chunk:
                obs, _, end, _ = env.step(command.tolist())
                commands.append(command.copy())
                states.append(common.obs_to_state(obs))
                monitor.update(len(commands))
                physical.append(monitor.observation())
                if end or len(commands) >= splits.WINDOW:
                    break
        cmds = np.asarray(commands, np.float32).reshape(-1, 7)
        poses = np.asarray(states, np.float32)
        require(len(poses) == len(cmds) + 1 and np.isfinite(cmds).all() and np.isfinite(poses).all(), "trace")
        store(
            private,
            {
                "commands": cmds,
                "states": poses,
                "decisions": np.asarray(labels),
                "physical": np.asarray(physical),
                "status": np.asarray(scores, dtype=np.float32),
            },
        )
        first = sensor.first
        lifted = monitor.at.get(first)
        final_name, high = monitor.observation()
        done_ok = bool(
            decision == "DONE"
            and first is not None
            and final_name == first
            and high
            and lifted is not None
            and len(commands) - lifted <= 10
        )
        return {
            "state": fx["state"],
            "view": view,
            "noise": array_hash(first_noise),
            "support": array_hash(frames),
            "slot": slot,
            "proposal": proposal,
            "first_status": first_status,
            "status": decision,
            "steps": len(commands),
            "first": first,
            "grasp_step": sensor.at,
            "lift_step": lifted,
            "stopped": done_ok,
            "held_high_at_end": bool(high and first == final_name),
            "environment_success": bool(end),
            "predicted": prediction(model.debug, locations),
            "trajectory": array_hash(cmds, poses),
        }


def sample(c, model, folder, variants, forbidden, emit):
    fx, _ = splits.certify(c)
    videos = op.clips(*splits.rgb_pair(c["source"], c["support_rank"], c["kind"]))
    hashes = {k: array_hash(x) for k, x in videos.items()}
    require(not (set(hashes.values()) & forbidden), "training clip overlap")
    meta = {"case": c, "fixture": fx, "videos": hashes}
    path = folder / "manifest.json"
    if path.is_file():
        require(read(path) == meta, "fixture drift")
    else:
        atomic(path, meta)
    result = dict(meta, rows={})
    if fx["eligible"]:
        truth = {}
        for pos in POSITIONS:
            state, truth[pos], _ = splits.geometry(c, pos)
            require(state == fx[pos]["state"], "changed scorer state")
        for v in variants:
            model.variant(v)
            rows = result["rows"][v] = {}
            allowed = set(options(v))
            for pos, m, code in op.schedule(c):
                if (m, code) not in allowed:
                    continue
                name = op.branch(pos, m, code)
                sub = folder / pos
                sub.mkdir(exist_ok=True)
                record = sub / (v + "_" + name + ".json")
                if record.exists():
                    x = read(record)
                else:
                    clip, q = op.request(m, code)
                    x = rollout(
                        model, c, videos[clip], q, m, pos, fx[pos], truth[pos], record.with_suffix(".npz")
                    )
                    atomic(record, x)
                rows[name] = x
                emit(x["steps"])
    return result
