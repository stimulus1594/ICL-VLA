"""Paired development rollouts. No label, task ID, language or history reaches the actor."""

from __future__ import annotations

import argparse
import os
import time
from functools import lru_cache

import jax
import network
import numpy as np
from batches import Support
from libero_icl import common
from protocol import (
    MARKERS,
    OUT,
    ROLES,
    array_hash,
    atomic,
    candidate,
    compare,
    file_hash,
    identity,
    pairs,
    progress,
    read,
    report_dir,
    require,
    scenarios,
    summarize,
)


@lru_cache(maxsize=2)
def bench(suite):
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()[suite]()


def rollout(actor, scene, rgb, ref, namespace):
    key = scene["task"]
    suite = "libero_" + key[:-2]
    index = int(key[-2:])
    group = bench(suite)
    task = group.get_task(index)
    initial = group.get_task_init_states(index)[scene["init"]]
    limit = common.MAX_STEPS[suite]
    env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=7)
    try:
        np.random.seed(scene["reset_seed"])
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(common.NUM_STEPS_WAIT):
            obs, _, done, _ = env.step(common.DUMMY_ACTION)
            require(not done, "success during settling")
        present = scene["condition"] != "blank"
        kv = actor.demo(rgb, present)
        rng = jax.random.key(scene["first_seed"])
        info = dict(scene, support_sha=array_hash(rgb), norm_sha=namespace)
        steps = 0
        success = False
        while steps < limit and not success:
            top, wrist = common.obs_to_images(obs)
            state = common.obs_to_state(obs)
            rng, key0 = jax.random.split(rng)
            noise = jax.random.normal(key0, (1, 50, 32))
            norm, actions = actor.act(top, wrist, state, kv, noise)
            if steps == 0:
                info.update(
                    scene_sha=array_hash(top, wrist, state),
                    noise_sha=array_hash(noise),
                    normalized_sha=array_hash(norm),
                    first_sha=array_hash(actions),
                    first5=actions.tolist(),
                )
                if ref is not None:
                    other = ref.demo(rgb, present)
                    original, cmd = ref.act(top, wrist, state, other, noise)
                    info.update(
                        zero_max_norm=float(np.abs(original - norm).max()),
                        zero_max_sent=float(np.abs(cmd - actions).max()),
                    )
            for a in actions:
                obs, _, done, _ = env.step(a.tolist())
                steps += 1
                if done:
                    success = True
                    break
                if steps >= limit:
                    break
        return dict(info, steps=steps, success=success, finite=True)
    finally:
        env.close()


def original_probe():
    g, s = network.load_policy("original")
    return network.Inference(g, s, True, False)


def first_probe(role):
    """Use actual RGB/observation and the exact same noise on both paths before training."""
    from batches import clip, robot_path, target_at

    rows = pairs()
    r = next(x for x in rows if x["split"] == "train" and x["suite"] == "libero_object")
    target = target_at(robot_path(r["target_key"]), 0)
    g, s = network.load_policy("strict")
    joint = network.Inference(g, s, False, True)
    native = original_probe()
    m = {}
    for source in ("robot", "human"):
        rgb = clip(r[source + "_key"])[0]
        noise = jax.random.normal(jax.random.key(1222), (1, 50, 32))

        def call(actor, rgb=rgb, noise=noise):
            return actor.act(target["top"], target["wrist"], target["state"], actor.demo(rgb, True), noise)

        n0, a0 = call(native)
        n1, a1 = call(joint)
        m[source] = {
            "support_sha": array_hash(rgb),
            "original_sha": array_hash(a0),
            "joint_sha": array_hash(a1),
            "max_abs_norm": float(np.abs(n0 - n1).max()),
            "max_abs_env": float(np.abs(a0 - a1).max()),
        }
    atomic(report_dir(role) / "step0_probe.json", m)
    require(
        max(v["max_abs_norm"] for v in m.values()) <= 1e-4, "step-zero mismatch; diagnose before optimizing"
    )


def evaluate(role, version, step):
    from eicl.cf_colorspace_eval import patch_texture_colorspace

    patch_texture_colorspace()
    out = report_dir(role)
    info = identity(role)
    checkpoint = None
    if role in ("full", "partial"):
        checkpoint = OUT / "checkpoints" / role / str(step)
        saved = read(checkpoint / "manifest.json")
        require(
            saved["step"] == step
            and saved["role"] == role
            and saved["norm_sha"] == info["norm_sha"] == file_hash(checkpoint / "norm_stats.json"),
            "checkpoint identity",
        )
        info["inputs_sha"] = saved["inputs_sha"]
    graph, state = network.load_policy(version, checkpoint)
    if version in ("strict", "final2_off"):
        hashes = network.fingerprints(state)
        origin = network.fingerprints(network.base_params())
        require(hashes.keys() == origin.keys(), "backbone structure changed")
        changed = [k for k, v in hashes.items() if v != origin[k]]
        atomic(
            out / (version + "_inheritance.json"),
            {
                "n": len(origin),
                "different": changed,
                "reference": origin,
                "restored": hashes,
                "compare": "raw shape dtype and bytes",
            },
        )
        if version == "strict":
            require(not changed, "non-joint leaves changed")
    if version.startswith("final2"):
        info["reference_tree_sha"] = read(MARKERS / "candidate-final2.json")["tree_sha256"]
        if version == "final2_off":
            for k, v in read(MARKERS / "candidate-final2.json")["files"].items():
                if k.startswith("params/"):
                    require(file_hash(candidate() / k) == v["sha256"], "final2 parameter checksum mismatch")
    actor = network.Inference(graph, state, version == "original", version in ("strict", "final2_off"))
    ref = original_probe() if version == "strict" else None
    support = Support(pairs())
    plan = list(scenarios(("correct",), ("robot",))) if version.startswith("final2") else list(scenarios())
    results = []
    start = time.monotonic()
    for case in plan:
        r = rollout(actor, case, support.rgb(case), ref, info["norm_sha"])
        results.append(r)
        progress(
            phase=4,
            steps=step,
            training=0,
            episodes=len(results),
            expected=len(plan),
            success=sum(x["success"] for x in results),
        )
        if len(results) % 4 == 0 or len(results) == len(plan):
            atomic(OUT / (version + "_episodes.json"), results)
            print(version, len(results), len(plan), round(time.monotonic() - start, 1), flush=True)
    summary = summarize(results, plan)
    if version == "strict":
        summary["same_obs_max_norm"] = max(x["zero_max_norm"] for x in results)
        summary["same_obs_max_sent"] = max(x["zero_max_sent"] for x in results)
    if version == "final2_on":
        summary["off_vs_on"] = compare(results, read(OUT / "final2_off_episodes.json"))
    full = dict(info, version=version, steps=step, episodes=len(results), **summary)
    atomic(out / (version + "_scores.json"), full)
    atomic(out / (version + "_trials.json"), results)
    if version == "strict":
        require(summary["same_obs_max_norm"] <= 1e-4, "paired original vs zero mismatch")
    print(full, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=ROLES)
    parser.add_argument(
        "version", choices=["original", "strict", "final2_off", "final2_on", "full", "partial", "probe"]
    )
    parser.add_argument("--step", type=int, default=0)
    args = parser.parse_args()
    require(
        jax.default_backend() == "gpu" and jax.device_count() == int(os.environ["FLEET_GPU_COUNT"]),
        "CUDA allocation",
    )
    if args.version == "probe":
        first_probe(args.role)
    else:
        evaluate(args.role, args.version, args.step)
