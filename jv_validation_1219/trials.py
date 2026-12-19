"""Paired evaluation. Metadata, scoring and physical perturbations remain outside the actor."""

from __future__ import annotations

import itertools
import json
import random
from functools import lru_cache

import actor
import batches
import jax
import numpy as np
import runtime
from arena import initial_digest, prefix_for, rotate, scene, task_parts
from frozen import mismatched, video_for
from libero_icl import common
from protocol import array_hash, pairs, require


@lru_cache(maxsize=1)
def clock_threshold():
    marks = []
    for r in pairs():
        if r["split"] != "train" or r["suite"] not in ("libero_object", "libero_spatial"):
            continue
        lab = batches.robot_stages(r["target_key"], "in" if r["suite"] == "libero_object" else "on")
        if lab:
            marks.append(lab[0]["frame_end"])
    require(len(marks) > 0, "no training-only timing baseline")
    return int(np.median(marks))


def boundary_stats(predicted, actual, tolerance=10):
    def transitions(seq):
        return [(i * 5, a, b) for i, (a, b) in enumerate(itertools.pairwise(seq), 1) if a != b]

    ref = transitions(actual)
    pred = transitions(predicted)
    pool = ref.copy()
    tp = 0
    for t, a, b in pred:
        candidates = [item for item in pool if item[1:] == (a, b) and abs(item[0] - t) <= tolerance]
        if candidates:
            pool.remove(min(candidates, key=lambda z: abs(z[0] - t)))
            tp += 1
    return {"boundary_tp": tp, "boundary_pred": len(pred), "boundary_ref": len(ref)}


def auto_metrics(query, threshold):
    y = [x["truth"] for x in query]
    pred = [x["stage"] for x in query]
    res = dict(
        n=len(y),
        correct=sum(a == b for a, b in zip(y, pred)),
        clock=sum(x["truth"] == int(x["step"] >= threshold) for x in query),
        premature=sum(a == 0 and b > 0 for a, b in zip(y, pred)),
        clock_step=threshold,
        count_ok=int(query[0]["count"] == 2),
        **boundary_stats(pred, y),
    )
    for k in (0, 1):
        res[f"intersection_{k}"] = sum(a == k and b == k for a, b in zip(y, pred))
        res[f"union_{k}"] = sum(a == k or b == k for a, b in zip(y, pred))
    return res


def paired(arms):
    for field in ("scene_sha", "observation_sha", "noise_sha"):
        require(len({v[field] for v in arms.values()}) == 1, "paired start mismatch " + field)


def attempt(
    model,
    case,
    rgb,
    history,
    seed,
    *,
    present=True,
    request=None,
    prefix=None,
    annotate=False,
    ablate=False,
    gate_study=None,
):
    suite, _ = task_parts(case["task"])
    limit = common.MAX_STEPS[suite]
    manual = request is not None
    require(
        gate_study is None or (manual and not ablate and present and not history[2].any()),
        "gate ablation is only for explicit simulator requests without history",
    )
    with scene(case, prefix=prefix, index_fixture=manual) as (env, obs, judge):
        scene_sha, observation_sha = initial_digest(env, obs)
        model.set_demo(rgb, present)
        key = jax.random.key(seed)
        commands = []
        states = [common.obs_to_state(obs)]
        sent = []
        queries = []
        done = False
        streak = 0
        reach = None
        req = None
        action_slot = None
        held = 3 if prefix is not None else 0
        status = "AUTO"
        local_mae = None
        invalid_probe = None
        while len(commands) < limit and not done:
            step = len(commands)
            top, wrist = common.obs_to_images(obs)
            key, key0 = jax.random.split(key)
            noise = jax.random.normal(key0, (1, 50, 32))
            if step == 0 and not queries:
                noise_sha = array_hash(noise)
            if req is None:
                chunk, info = model.query(top, wrist, states[-1], history, -1, noise)
                predicted = int(info["count"][0])
                verbs = [runtime.NAMES[int(a.argmax())] for a in info["verb_logits"][0, :predicted]]
                spans = np.asarray(info["spans"][0, :predicted], float).tolist()
                invalid_probe = all(
                    actor.resolve(bad, info) == -2
                    for bad in [0, 5, "unknown"] + [v for v in set(verbs) if verbs.count(v) > 1]
                )
                req = actor.resolve(request, info)
                if req >= 0:
                    chunk, info = model.query(top, wrist, states[-1], history, req, noise)
                if ablate:
                    native, _ = model.query(top, wrist, states[-1], history, -1, noise, True)
                    local_mae = float(np.abs(chunk - native).mean())
            else:
                chunk, info = model.query(top, wrist, states[-1], history, req, noise)
            status, streak = actor.gate(req, info, streak)
            if gate_study is not None:
                # Always resolve and run the original controller first. The experimental
                # decision receives no privileged simulator measurements.
                raw_status = status
                status, streak = gate_study.apply(raw_status, streak)
                gate_study.observe(step, req, info, raw_status, status, held, judge, chunk, noise)
            if action_slot is None:
                action_slot = status
            queries.append(
                {
                    "step": step,
                    "count": predicted,
                    "stage": int(np.argmax(info["auto"][0])),
                    "truth": int(held >= 3) if annotate else -1,
                    "status": status,
                    "probs": np.asarray(info["auto"][0], float).tolist(),
                }
            )
            if status == "CHECK":
                # Check a second actual forward at the unchanged observation without advancing the scene.
                require(streak == 1, "bad done confirmation")
                continue
            if status not in ("EXECUTE", "AUTO"):
                break
            for a in chunk:
                actual = rotate(a, case["angle"])
                obs, _, done, _ = env.step(actual)
                done = bool(done)
                commands.append(a.copy())
                sent.append(actual)
                states.append(common.obs_to_state(obs))
                if judge is not None and (manual or annotate):
                    held = held + 1 if judge.held() else 0
                if gate_study is not None:
                    gate_study.transition(len(commands), held, judge, done)
                if (
                    manual
                    and reach is None
                    and ((case["ordinal"] == 1 and held >= 3) or (case["ordinal"] == 2 and done))
                ):
                    reach = len(commands)
                if done or len(commands) == limit:
                    break
        cmd = np.asarray(commands, np.float32).reshape(-1, 7)
        state = np.asarray(states, np.float32)
        actual = np.asarray(sent, np.float64).reshape(-1, 7)
        require(
            len(state) == len(cmd) + 1 and np.isfinite(state).all() and np.isfinite(cmd).all(),
            "invalid trajectory",
        )
        if not manual:
            require(len(cmd) > 0, "auto issued no command")
        if manual:
            stop_ok = bool(
                reach is not None
                and (
                    (
                        case["ordinal"] == 1
                        and status == "DONE"
                        and held >= 3
                        and not done
                        and len(cmd) - reach <= 5
                    )
                    or (case["ordinal"] == 2 and done)
                )
            )
        else:
            stop_ok = done
        summary = {
            "scene_sha": scene_sha,
            "observation_sha": observation_sha,
            "noise_sha": noise_sha,
            "first_sha": array_hash(cmd[:5]),
            "trajectory_sha": array_hash(cmd, state),
            "steps": len(cmd),
            "success": stop_ok,
            "task_success": done,
            "reached": reach is not None,
            "reached_step": reach,
            "first_status": action_slot,
            "status": status,
            "slot": req,
            "invalid_probe": invalid_probe,
            "local_mae": local_mae,
            "predicted_count": predicted,
            "verbs": verbs,
            "spans": spans,
            "history_n": int(history[2].sum()),
        }
        if annotate:
            summary["auto"] = auto_metrics(queries, clock_threshold())
        return summary, {
            "commands": cmd,
            "states": state,
            "executed": actual,
            "queries": np.asarray(json.dumps(queries, separators=(",", ":"))),
        }


def store(dest, trace):
    np.savez_compressed(dest, **trace)


def run_video(model, c, keys, folder):
    arms = {}
    for condition in c["conditions"]:
        rgb = video_for(keys, c, condition)
        m, tr = attempt(
            model,
            c,
            rgb,
            runtime.history_inputs(),
            c["first_seed"],
            present=condition != "blank",
            annotate=condition == "correct",
            ablate=condition == "correct",
        )
        store(folder / (condition + ".npz"), tr)
        m["support_sha"] = array_hash(rgb)
        arms[condition] = m
    paired(arms)
    good = arms["correct"]
    require(len({v["support_sha"] for v in arms.values()}) == 3, "support did not change")
    return dict(
        c,
        support_sha=good["support_sha"],
        wrong_sha=arms["wrong"]["support_sha"],
        scene_sha=good["scene_sha"],
        first_sha=good["first_sha"],
        detail=arms,
        **{k: v["success"] for k, v in arms.items()},
    )


def run_index(model, c, keys, folder):
    rgb = video_for(keys, c, "correct")
    prefix = None
    if c["ordinal"] == 2:
        prefix = prefix_for(c["task"], c["init"], c["reset_seed"])
        if prefix is None:
            return dict(c, support_sha=array_hash(rgb), eligible=False, why="no_verified_grasp")
    verb = "in" if c["task"].startswith("object") else "on"
    names = {
        "requested": c["ordinal"],
        "name": ("grasp", verb)[c["ordinal"] - 1],
        "wrong_ordinal": 3 - c["ordinal"],
    }
    arms = {}
    for cond, value in names.items():
        m, tr = attempt(
            model, c, rgb, runtime.history_inputs(), c["first_seed"], request=value, prefix=prefix
        )
        store(folder / (cond + ".npz"), tr)
        arms[cond] = m
    paired(arms)
    first = arms["requested"]
    return dict(
        c,
        support_sha=array_hash(rgb),
        scene_sha=first["scene_sha"],
        eligible=True,
        prefix_sha=first["scene_sha"] if prefix is None else array_hash(prefix),
        detail=arms,
        **{k: v["success"] for k, v in arms.items()},
    )


def run_retry(model, c, keys, folder):
    rgb = video_for(keys, c, "correct")
    first, trace = attempt(model, c, rgb, runtime.history_inputs(), c["first_seed"])
    store(folder / "initial.npz", trace)
    arms = {}
    if not first["success"]:
        history = runtime.history_inputs(trace["commands"], trace["states"])
        require(history[2].any(), "no causal transitions")
        options = {"history": history, "reset": runtime.history_inputs(), "mismatch": mismatched(history)}
        order = list(c["retries"])
        random.Random(c["retry_seed"]).shuffle(order)
        for condition in order:
            m, tr = attempt(model, c, rgb, options[condition], c["retry_seed"])
            store(folder / (condition + ".npz"), tr)
            require(
                first["scene_sha"] == m["scene_sha"] and first["observation_sha"] == m["observation_sha"],
                "different reset",
            )
            arms[condition] = m
        paired(arms)
    return dict(
        c,
        first_success=first["success"],
        scene_sha=first["scene_sha"],
        first_sha=first["first_sha"],
        support_sha=array_hash(rgb),
        initial=first,
        detail=arms,
        arms={k: v["success"] for k, v in arms.items()},
    )


def run_case(role, model, case, keys, folder):
    work = run_video if role == "video" else run_index if role == "index" else run_retry
    folder.mkdir(exist_ok=True, parents=True)
    return work(model, case, keys, folder)
