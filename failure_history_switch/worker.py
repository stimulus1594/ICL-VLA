"""Paired switching at the sixth policy call. Does not change the E5.1 checkout."""

from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import socket
from types import SimpleNamespace
import numpy as np

from protocol import (
    MODES,
    TASKS,
    REPLAN,
    SWITCH,
    arms,
    grids,
    indices,
    load,
    order,
    path,
    require,
    save_json,
    token_mask,
    version,
)
from experiment import array_hash, ll_root, preflight, source_hashes


def masked_embedding(original):
    """Apply per-token masks before demo self-attention, not after the cache was built."""

    def embed(self, obs):
        mask = obs.demo_mask
        if mask.ndim == 1:
            return original(self, obs)
        require(mask.ndim == 2 and mask.shape[1] == 128, "Expected [batch,128] history mask")
        tokens, _ = original(self, obs.replace(demo_mask=mask.any(axis=1)))
        require(tokens.shape[:2] == mask.shape, "Token layout changed")
        return tokens, mask

    return embed


def build_inputs(raw, history, norm, codes):
    """Resample first, then assemble channels so a vector change cannot change image times."""
    ids = grids(len(raw["state"]))

    def ctx(kind):
        a = (
            raw
            if kind == "full"
            else {k: raw[k][ids["sparse25"]] for k in ("top", "wrist", "actions", "state")}
        )
        return history.attempt_context(a, norm, frames=8, steps=128)

    inputs = {"full": ctx("full"), "sparse": ctx("sparse")}
    answer = {}
    for code in codes:
        if code == "E":
            continue
        image, vector, names = MODES[code]
        d = dict(inputs[vector], demo_images=inputs[image]["demo_images"])
        if names != "VQU":
            d["demo_mask"] = np.asarray(token_mask(code), dtype=bool)
        answer[code] = d
    return answer


def make_caches(policy, raw, codes):
    from contextflow import history

    cfg = policy.mc
    require(
        (cfg.demo_frames, cfg.demo_steps, cfg.num_queries) == (8, 128, 32),
        "Wrong E5.1 model configuration",
    )
    rng = policy._rng
    contexts = build_inputs(raw, history, policy.norm_stats, codes)
    result = {}
    for code in sorted(codes):
        d = policy.empty_context() if code == "E" else contexts[code]
        policy._set_context(d, {})
        valid = np.asarray(policy.cache[1])
        require(
            valid.shape == (1, 128) and np.array_equal(valid[0], token_mask(code)),
            f"Attention mask was not applied for {code}",
        )
        result[code] = policy.cache
    require(policy._rng is rng, "Building caches consumed policy noise")
    return result


class SwitchPolicy:
    """Expose only reseeding and inference. The original runner cannot overwrite prebuilt caches."""

    def __init__(self, base, m, caches, schedule):
        self.base, self.m, self.caches, self.schedule = base, m, caches, schedule
        self.calls = []
        self.prefix_commands = []
        self.query_hashes = []

    def reseed(self, seed):
        self.m.policy_reseed(self.base, seed)

    def infer(self, image, wrist, state, prompt):
        start = len(self.calls) * REPLAN
        code = self.schedule[int(start >= SWITCH)]
        self.base.cache = self.caches[code]
        self.calls.append(code)
        if start <= SWITCH:
            self.query_hashes.append([array_hash(x) for x in (image, wrist, state)])
        cmds, info = self.base.infer(image, wrist, state, prompt)
        if start <= SWITCH:
            block = np.asarray(cmds[:REPLAN], dtype=np.float64)
            require(block.shape == (REPLAN, 7) and np.isfinite(block).all(), "invalid action chunk")
            self.prefix_commands.extend(block.tolist())
        return cmds, info


def trial(m, t, phase, idx, cache_fn=make_caches):
    from analyze import check_pairing

    p = t.policy
    before = np.random.get_state()
    nprops = m.n_property_initializers(t.env)
    first = m.run_attempt(t, idx, 1, None, [], None, None, [])
    row = {"init": idx, "first": first, "arms": {}}
    if first["success"]:
        return row
    after = np.random.get_state()
    key_after = m.policy_rng_get(p)
    raw = t.last_arrays
    require(
        all(len(raw[k]) == first["steps"] for k in ("state", "actions", "top", "wrist")),
        "short first record",
    )
    row["source_sha256"] = {k: array_hash(raw[k]) for k in ("state", "actions", "top", "wrist")}
    row["grids"] = grids(first["steps"])
    schedules = arms(phase)
    codes = set(code for pair in schedules.values() for code in pair)
    seed = m.attempt_seed(t.suite, t.task_id, idx, 2)
    row["order"] = order(seed, phase)
    old_stop = t.stop_fn
    require(old_stop is None, "This trial expects no early stopping hook")
    try:
        caches = cache_fn(p, raw, codes)
        for arm in row["order"]:
            np.random.set_state(before)
            m.truncate_property_initializers(t.env, nprops)
            probe = SwitchPolicy(p, m, caches, schedules[arm])
            t.policy = probe
            state_hashes = []

            def track(rec):
                if rec["step"] < SWITCH:
                    state_hashes.append(m.scene_digest(rec["env"]))
                return False

            t.stop_fn = track
            # One continuous attempt. No simulator reset or extra policy query at step 25.
            retry = m.run_attempt(t, idx, 2, seed, [], arm, None, [])
            n = len(retry["eef_path"]) - 1
            retry.update(
                executed=n,
                cache_path=probe.calls,
                query_sha256=probe.query_hashes,
                state_prefix=state_hashes,
                commands=probe.prefix_commands[:n],
            )
            row["arms"][arm] = retry
        check_pairing(t.suite, t.task_id, phase, row)
    finally:
        t.policy = p
        t.stop_fn = old_stop
        np.random.set_state(after)
        m.policy_rng_set(p, key_after)
    return row


def run(job, out):
    from analyze import verify

    name, theta, phase = job
    ll = ll_root()
    suite, tid = TASKS[name]
    ck = ll / "outputs/checkpoints/e51_h/run/9999"
    f = path(out, job)
    code = source_hashes(ll)

    for sub in ["code_cf/contextflow/model.py", "code_cf/contextflow/data.py"]:
        code[sub] = hashlib.sha256((ll / sub).read_bytes()).hexdigest()
    if f.exists():
        old = load(f)
        verify(job, old)
        require(
            old["checkpoint"] == str(ck) and old["code"] == code,
            "source changed, use a new output directory",
        )
        print("Verified cached job", job)
        return
    m, cm, ev = preflight()
    a = SimpleNamespace(
        policy="contextflow",
        config="e51_h",
        demo="history",
        seed=7,
        no_prompt=0,
        checkpoint=str(ck),
        suite=suite,
        replan_steps=5,
    )
    np.random.seed(a.seed)
    from contextflow import policy as cf_policy
    from contextflow import model

    if os.getenv("FH_LEROBOT"):
        cf_policy.ROOT = os.environ["FH_LEROBOT"]
    # Only this process sees the rank-2 history mask extension.
    model.ContextFlow.embed_demo = masked_embedding(model.ContextFlow.embed_demo)
    policy = ev.build_policy(a, tid)
    tasks = cm.get_suite(suite)
    task = tasks.get_task(tid)
    states = tasks.get_task_init_states(tid)
    env = cm.make_env(task, cm.LIBERO_ENV_RESOLUTION, seed=a.seed)
    try:
        policy.set_task(suite, tid)
        opts = m.Options(attempts=2, theta=float(theta))
        l1, l2 = m.build_latent(opts, env, suite, tid)
        t = m.Task(env, policy, a, opts, suite, tid, task, states, l1, l2)
        rows = []
        for i in indices(phase):
            r = trial(m, t, phase, i)
            rows.append(r)
            print(
                job,
                i,
                "first",
                int(r["first"]["success"]),
                {k: int(b["success"]) for k, b in r["arms"].items()},
                flush=True,
            )
        data = dict(
            version=version(),
            task=name,
            suite=suite,
            tid=tid,
            theta=theta,
            phase=phase,
            seed=7,
            replan_steps=5,
            render=ev.render_mode(),
            checkpoint=str(ck),
            code=code,
            cuda=os.getenv("CUDA_VISIBLE_DEVICES"),
            egl=os.getenv("MUJOCO_EGL_DEVICE_ID"),
            host=socket.gethostname(),
            trials=rows,
        )
        verify(job, data)
        f.parent.mkdir(exist_ok=True, parents=True)
        save_json(f, data)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("theta", type=int, choices=(45, -45))
    p.add_argument("phase", choices=("test", "mirror", "replica"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run((args.task, args.theta, args.phase), args.out)
