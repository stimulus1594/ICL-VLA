"""Frozen E51-H evaluation. Reuse the previous round's runner, seeds and camera protocol."""

import argparse
import os
from pathlib import Path
import socket
from types import SimpleNamespace

import numpy as np
from protocol import (
    ANGLES,
    MASKS,
    TASKS,
    indices,
    load,
    mask_slots,
    path,
    require,
    save_json,
    version,
    window_spec,
    windows,
)
from experiment import Probe, array_hash, ll_root, preflight, source_hashes


def position_lookup(original):
    # Only vector compressors in validation ever have these compact lengths.
    # Preserve their indices on the pretrained 128-position table.
    def positions(table, n):
        if table.shape[0] == 128 and n in MASKS.values():
            return table[np.asarray(mask_slots(n), dtype=np.int32)]
        return original(table, n)

    return positions


def compact(d, slots):
    """Drop invalid K/V rows before attention. Images and the final demo-token mask are untouched."""
    result = dict(d)
    for field in ("demo_state", "demo_actions"):
        require(d[field].shape[0] == 128, "unexpected compressor input")
        result[field] = d[field][slots]
    return result


class TemporalProbe(Probe):
    def set_context_arrays(self, attempt):
        if self.arm not in MASKS:
            return self.base.set_context_arrays(attempt)
        from contextflow.history import attempt_context

        length = MASKS[self.arm]
        require(
            length == len(attempt["state"])
            and self.base.mc.demo_steps == 128
            and self.base.mc.demo_frames == 8,
            "mask shape mismatch",
        )
        full = attempt_context(attempt, self.base.norm_stats, frames=8, steps=128)
        self.base._set_context(
            compact(full, mask_slots(length)),
            {
                "context_attempt": 1,
                "context_branch": None,
                "context_steps": length,
                "context_source": "mask",
            },
        )


def slice_history(raw, ids):
    # No metadata about the angle, task label, outcome or event is part of the history features.
    return dict(
        attempt=1,
        branch=None,
        success=None,
        **{k: raw[k][ids] for k in ("state", "actions", "top", "wrist")},
    )


def trial(m, t, key, theta, phase, idx):
    policy = t.policy
    before = np.random.get_state()
    nprops = m.n_property_initializers(t.env)
    first = m.run_attempt(t, idx, 1, None, [], None, None, [])
    row = dict(init=idx, first=first, arms={})
    if first["success"]:
        return row
    after = np.random.get_state()
    policy_after = m.policy_rng_get(policy)
    raw = t.last_arrays
    total = first["steps"]
    require(
        all(len(raw[k]) == total for k in ["top", "wrist", "actions", "state"]),
        "incomplete first failure",
    )
    close = (first["first_close"] or {}).get("step")
    flips = np.flatnonzero((raw["actions"][:, -1] > 0) & np.r_[True, raw["actions"][:-1, -1] <= 0])
    require(close == (int(flips[0]) if flips.size else None), "wrong gripper event")
    ws = windows(key, idx, total, close, phase)
    row["source_sha256"] = {k: array_hash(raw[k]) for k in ("state", "actions", "top", "wrist")}
    retry_seed = m.attempt_seed(t.suite, t.task_id, idx, 2)
    row["order"] = list(ws)
    np.random.default_rng([20261215, retry_seed, theta]).shuffle(row["order"])
    try:
        for arm in row["order"]:
            ids = ws[arm]
            np.random.set_state(before)
            m.truncate_property_initializers(t.env, nprops)
            probe = TemporalProbe(policy, m)
            probe.arm = arm
            t.policy = probe
            bank = None
            if arm not in ("empty", "A6"):
                bank = dict(entry={"source": "same_first", "attempt": 1}, arrays=slice_history(raw, ids))
            own = arm == "A6"
            a = m.run_attempt(
                t, idx, 2, retry_seed, [first] if own else [], arm, None, [raw] if own else [], bank
            )
            require(
                a["policy_seed"] == retry_seed
                and a["scene"] == first["scene"]
                and a["np_rng_before_reset"] == first["np_rng_before_reset"]
                and a["eef_path"][0] == first["eef_path"][0]
                and a["l2"]["theta_deg"] == first["l2"]["theta_deg"],
                "branch drift",
            )
            require(a["context"]["context_steps"] == (len(ids) or None), "context not loaded")
            require(probe.first5 is not None, "missing first commands")
            a["first5_cmd_xy"] = probe.first5
            a["window"] = window_spec(arm, ids)
            row["arms"][arm] = a
    finally:
        t.policy = policy
        np.random.set_state(after)
        m.policy_rng_set(policy, policy_after)
    return row


def run(job, out):
    from analyze import verify

    name, theta, phase = job
    ll = ll_root()
    suite, tid = TASKS[name]
    ck = ll / "outputs/checkpoints/e51_h/run/9999"
    f = path(out, job)
    code = source_hashes(ll)
    import hashlib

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
    if phase == "val":
        model._resample_pos = position_lookup(model._resample_pos)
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
            r = trial(m, t, name, theta, phase, i)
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
    p.add_argument("theta", type=int, choices=(*ANGLES, 45))
    p.add_argument("phase", choices=("test", "val", "replica"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run((args.task, args.theta, args.phase), args.out)
