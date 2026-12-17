"""Pure-video closed-loop evaluator for A's single candidate.

The evaluator passes only RGB support (or None for blank), current RGB cameras
and physical state to the candidate. Task names and success labels stay in the
evaluator process and are never arguments to the policy. Without a candidate,
dry-run validates every support and writes a pending manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plan

TASK_TO_CANDIDATE = {
    "spatial03": ("libero_spatial", 3),
    "spatial08": ("libero_spatial", 8),
    "object07": ("libero_object", 7),
    "object05": ("libero_object", 5),
}
TASK_BY_SUITE_ID = {v: k for k, v in TASK_TO_CANDIDATE.items()}
WRONG = plan.WRONG


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def load_candidate(module_path, bundle):
    spec = importlib.util.spec_from_file_location("j22_candidate", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load candidate module " + str(module_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    policy = mod.load(bundle)
    for name in ("set_demo", "act", "end_attempt"):
        if not callable(getattr(policy, name, None)):
            raise TypeError("candidate missing " + name)
    return policy


def smoke_support(dataset, source):
    checked = []
    for task, (suite, tid) in TASK_TO_CANDIDATE.items():
        for rank in (0, 1):
            correct = dataset.support(suite, tid, rank, source)
            wrong_tid = TASK_TO_CANDIDATE[WRONG[task]][1]
            wrong = dataset.support(suite, wrong_tid, rank, source)
            assert correct.shape == wrong.shape == (16, 224, 224, 3)
            checked.append({
                "task": task, "rank": rank, "source": source,
                "correct_sha": hashlib.sha256(correct.tobytes()).hexdigest(),
                "wrong_sha": hashlib.sha256(wrong.tobytes()).hexdigest(),
            })
    return checked


def run_attempt(policy, dataset, suite, tid, init, source, condition, seed, max_steps=None):
    """Run one LIBERO attempt; policy receives no task, prompt, suite or ID."""
    from libero_icl import common
    from libero.libero import benchmark

    bench = benchmark.get_benchmark_dict()[suite]()
    task = bench.get_task(tid)
    states = bench.get_task_init_states(tid)
    env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=7)
    task_name = TASK_BY_SUITE_ID[(suite, tid)]
    try:
        rank = init % 2
        if condition == "blank":
            policy.set_demo(None)
            support_sha = hashlib.sha256(b"BLANK_MASKED").hexdigest()
        else:
            support_tid = tid if condition == "correct" else TASK_TO_CANDIDATE[WRONG[task_name]][1]
            rgb = dataset.support(suite, support_tid, rank, source)
            support_sha = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
            policy.set_demo(rgb)
        np.random.seed(seed["reset"])
        obs = env.reset()
        obs = env.set_init_state(states[init])
        for _ in range(common.NUM_STEPS_WAIT):
            obs, _, done, _ = env.step(common.DUMMY_ACTION)
            if done:
                raise RuntimeError("environment ended during settling")
        actions_sent, states_seen, statuses = [], [], []
        done = False
        success = False
        limit = max_steps or common.MAX_STEPS[suite]
        step = 0
        while step < limit and not done:
            image, wrist = common.obs_to_images(obs)
            state = common.obs_to_state(obs)
            states_seen.append(np.asarray(state, dtype=np.float32).tolist())
            actions, info = policy.act(image, wrist, state, request=None)
            actions = np.asarray(actions, dtype=np.float32)
            if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) < 1:
                raise ValueError("candidate act must return [N,7]")
            status = info.get("status") if isinstance(info, dict) else None
            statuses.append(status)
            if status in ("DONE", "INVALID", "NOT_READY"):
                if status == "DONE":
                    break
                raise RuntimeError("candidate refused AUTO action: " + str(status))
            for action in actions[:5]:
                obs, _, done, _ = env.step(action.tolist())
                actions_sent.append(np.asarray(action, dtype=np.float32).tolist())
                step += 1
                if done:
                    success = True
                    break
                if step >= limit:
                    break
        policy.end_attempt(not success)
        scene = hashlib.sha256(np.ascontiguousarray(
            np.asarray(states_seen, dtype=np.float32)).tobytes()).hexdigest()
        first_sha = digest({"scene": scene, "actions": actions_sent,
                            "success": bool(success), "steps": step})
        return {
            "task": task_name, "init": init, "source": source,
            "condition": condition, "support_sha": support_sha,
            "first_sha": first_sha, "success": bool(success), "steps": step,
            "statuses": statuses, "states": states_seen, "actions": actions_sent,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--module", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--source", choices=("human", "robot"))
    parser.add_argument("--limit", type=int, default=None,
                        help="development limit per task/condition; omitted means all 120 per source")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.manifest.parent / "code"))
    from adapter import open_dataset
    dataset = open_dataset(os.environ.get("ZW_ROOT", "."), args.manifest)
    sources = (args.source,) if args.source else ("human", "robot")
    support = {source: smoke_support(dataset, source) for source in sources}
    if args.dry_run:
        pending = {
            "status": "pending_candidate", "role": "B",
            "protocol": plan.fingerprint(), "sources": support,
            "conditions": ["correct", "wrong", "blank"],
            "target_attempts_per_source": 120,
            "candidate_module": str(args.module) if args.module else None,
            "source_map_train_excludes_held_out": True,
        }
        (args.out / "pending.json").write_text(
            json.dumps(pending, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(pending, ensure_ascii=False, indent=2))
        return
    if not args.module or not args.bundle:
        parser.error("--module and --bundle are required without --dry-run")
    policy = load_candidate(args.module, args.bundle)
    records = []
    for source in sources:
        for task, (suite, tid) in TASK_TO_CANDIDATE.items():
            inits = list(range(20, 50))
            if args.limit is not None:
                inits = inits[:args.limit]
            for init in inits:
                for condition in ("correct", "wrong", "blank"):
                    seed = {"reset": plan.seed(task, init, 4)}
                    records.append(run_attempt(policy, dataset, suite, tid, init,
                                               source, condition, seed))
                    if len(records) % 8 == 0:
                        print(str(len(records)) + " attempts", flush=True)
    (args.out / "primary.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False,
                           separators=(",", ":")) + "\n" for r in records))
    print(json.dumps({"status": "complete", "rows": len(records),
                      "sources": sources}, ensure_ascii=False))


if __name__ == "__main__":
    main()
