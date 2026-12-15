"""R8: the replay test on eight more unseen tasks (LIBERO-90 46-54 without 51, "pick up the X and put it in the basket").

The tasks are in the two living-room scenes of three LIBERO-10 training tasks (LIVING_ROOM_SCENE1: 104, alphabet soup +
cream cheese; LIVING_ROOM_SCENE2: 105, alphabet soup + tomato sauce, and 107, cream cheese + butter), so the scenes and
objects were seen in training, the single-object tasks were not. Scene 1 (46-49) has four objects and the basket, scene 2
(50-54) seven objects and the basket; the milk (52) is never a target of a training task. Task 51 (butter) is left out:
none of its 50 HDF5 demonstrations succeeds when replayed (as in the earlier LIBERO-90 experiments).

Demonstration: the lowest-index LIBERO HDF5 demonstration of the task that succeeds when replayed with the training-data
protocol (relayout.gen.run: env seed 0, set_init_state, 10 settle steps, the raw actions without no-ops, texture colour
fix), recorded as an episode in the training-data format (top_image / wrist_image 224x224, state, actions, meta.json) at
data/l90_demos/task_90_XX/ep_demo; the models get it like the A8 demonstrations (contextflow.data.demo_arrays).

Perturbations: layout_test's layout_eval (tag layout_m1, not modified) with its SPECS extended by these tasks (keys
L46..L54, no L51): shift5 / shift10 move the target alone; swap exchanges it with the nearest other movable object (mean xy over
the task's 50 init states; never the basket) whose swap meets layout_eval's spacing rule and settle check in at least 15 of
the first 20 init states (L47, L48: the nearest one, cream cheese <-> ketchup, fails the settle check everywhere, so the
partner is the alphabet soup). Everything else (spacing rule, settle check, records) is layout_eval's.

  python -m relayout.l90 demos --out_dir $RL_ROOT/data/l90_demos          # demonstrations and specs.json
  python -m relayout.l90 eval --perturb shift10 --policy contextflow --config cf_a2 --checkpoint ... \
      --suite libero_90 --task_ids 46 --num_trials 20 ... (the remaining arguments go to libero_icl.eval_libero)
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

TASKS = [46, 47, 48, 49, 50, 52, 53, 54]  # 51: no replayable demonstration
DEMO_ROOT = pathlib.Path(os.environ.get("RL_ROOT", "/high_perf_store3/users/fuhu/zero-wam/relayout")) / "data" / "l90_demos"
SUITE = "libero_90"


def key_of(tid: int) -> str:
    return f"L{tid}"


def demo_dir(tid: int, root: pathlib.Path = DEMO_ROOT) -> pathlib.Path:
    return root / f"task_90_{tid:02d}" / "ep_demo"


def load_specs(root: pathlib.Path = DEMO_ROOT) -> dict:
    return json.loads((root / "specs.json").read_text())


# ----------------------------------------------------------------------------------------------------------------------
# demonstrations and specs

def make_task(tid: int, out_root: pathlib.Path) -> dict:
    import shutil

    from libero.libero import benchmark

    import layout_eval as le
    from relayout import gen

    task, env = gen.make_env({"suite": SUITE, "suite_task_id": tid})
    goal = env.env.parsed_problem["goal_state"]
    assert len(goal) == 1 and goal[0][0] == "in" and goal[0][2] == "basket_1_contain_region", goal
    target = goal[0][1]
    # swap partner: the movable object nearest to the target, mean xy over the 50 init states
    inits = benchmark.get_benchmark_dict()[SUITE]().get_task_init_states(tid)
    pos = []
    for s in inits:
        env.reset()
        env.set_init_state(s)
        sc = le.scene(env)
        pos.append({n: sc["pos"][n][:2] for n in sc["names"]})
    names = list(pos[0])
    mean = {n: np.mean([p[n] for p in pos], 0) for n in names}
    others = sorted((n for n in names if n not in (target, "basket_1")),
                    key=lambda n: float(np.linalg.norm(mean[n] - mean[target])))
    from libero_icl import common

    feas = {}
    for n in others:
        spec = {"suite": SUITE, "task_id": tid, "target": target, "group": [target], "reference": None, "swap": n}
        met = 0
        for i in range(20):
            env.reset()
            env.set_init_state(inits[i])
            sc = le.scene(env)
            met += bool(le.plan(spec, "swap", i, sc, lambda mv: le.settle(env, mv, common.NUM_STEPS_WAIT))["condition_met"])
        feas[n] = met
        if met >= 15:
            break
    partner = next((n for n in others if feas.get(n, 0) >= 15), max(feas, key=feas.get))
    # demonstration: first source that succeeds when replayed
    chosen = None
    tried = []
    for src in gen.load_sources(task):
        r = gen.run(env, src, record=True)
        tried.append({"key": src["key"], "success": r["success"], "length": len(r["actions"])})
        if r["success"]:
            chosen = (src, r)
            break
    env.close()
    assert chosen is not None, f"no replayable demonstration for {tid}"
    src, r = chosen
    d = demo_dir(tid, out_root)
    tmp = d.parent / ".tmp_ep_demo"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    np.save(tmp / "top_image.npy", r["top_image"])
    np.save(tmp / "wrist_image.npy", r["wrist_image"])
    np.save(tmp / "state.npy", r["state"])
    np.save(tmp / "actions.npy", r["actions"].astype(np.float32))
    meta = {"suite": SUITE, "suite_task_id": tid, "task_name": task.name, "prompt": task.language,
            "length": int(len(r["actions"])), "hdf5_demo": src["key"], "settled_xy": {n: [round(float(x), 5) for x in v]
                                                                                     for n, v in r["settled_xy"].items()},
            "tried": tried}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    if d.exists():
        shutil.rmtree(d)
    tmp.rename(d)
    spec = {"suite": SUITE, "task_id": tid, "target": target, "group": [target], "reference": None, "swap": partner,
            "prompt": task.language, "objects": names,
            "mean_xy": {n: [round(float(x), 4) for x in v] for n, v in mean.items()},
            "partner_dist_m": round(float(np.linalg.norm(mean[partner] - mean[target])), 4),
            "swap_condition_met_first20": feas,
            "demo": {"hdf5_demo": src["key"], "length": int(len(r["actions"]))}}
    return spec


def _demo_worker(job):
    tid, out_root, gpu = job
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from relayout import gen

    gen._patch_render()
    return tid, make_task(tid, pathlib.Path(out_root))


def make_demos(out_root: pathlib.Path, gpus: list[int]) -> dict:
    import concurrent.futures as cf
    import multiprocessing as mp

    out_root.mkdir(parents=True, exist_ok=True)
    specs = {}
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=len(TASKS), mp_context=ctx, max_tasks_per_child=1) as ex:
        futs = [ex.submit(_demo_worker, (tid, str(out_root), gpus[i % len(gpus)])) for i, tid in enumerate(TASKS)]
        for f in cf.as_completed(futs):
            tid, spec = f.result()
            specs[key_of(tid)] = spec
            print(f"{key_of(tid)}: target {spec['target']}, swap {spec['swap']} ({100 * spec['partner_dist_m']:.1f} cm), "
                  f"demo {spec['demo']}", flush=True)
    specs = dict(sorted(specs.items()))
    (out_root / "specs.json").write_text(json.dumps(specs, indent=1))
    return specs


# ----------------------------------------------------------------------------------------------------------------------
# policies with the LIBERO-90 demonstration

def demo_episode(tid: int):
    from libero_icl.episodes import Episode

    d = demo_dir(tid)
    meta = json.loads((d / "meta.json").read_text())
    return Episode(index=0, task_id=900 + tid, ep=0, path=d, prompt=meta["prompt"], length=int(meta["length"]))


def l90_contextflow_policy_cls():
    import jax
    import jax.numpy as jnp

    from contextflow import data as _data
    from contextflow.model import CFObservation
    from contextflow.policy import ContextFlowPolicy

    class L90ContextFlowPolicy(ContextFlowPolicy):
        """ContextFlowPolicy whose demonstration for a LIBERO-90 task is data/l90_demos (modes task and none)."""

        def set_task(self, suite: str, suite_task_id: int) -> None:
            if suite != SUITE:
                return super().set_task(suite, suite_task_id)
            if not self.mc.use_demo:
                return
            assert self.demo_mode in ("task", "none"), self.demo_mode
            if self.demo_mode == "none":
                d = _data.empty_demo(self.mc.demo_frames, self.mc.demo_steps)
            else:
                d = _data.demo_arrays(demo_episode(suite_task_id), self.norm_stats, frames=self.mc.demo_frames,
                                      steps=self.mc.demo_steps)
            self.demo_info = {"mode": self.demo_mode, "l90_demo": str(demo_dir(suite_task_id)),
                              "frames": self.mc.demo_frames}
            obs = CFObservation.from_dict({"image": None, "image_mask": None, "tokens": None, "token_mask": None,
                                           **jax.tree.map(lambda x: jnp.asarray(x)[None], d)})
            self.cache = self._demo_cache(obs)

    return L90ContextFlowPolicy


def l90_replay_policy_cls():
    from relayout.replay_policy import ReplayPolicy

    class L90ReplayPolicy(ReplayPolicy):
        def set_task(self, suite: str, suite_task_id: int) -> None:
            if suite != SUITE:
                return super().set_task(suite, suite_task_id)
            ep = demo_episode(suite_task_id)
            self.actions = np.asarray(ep.load("actions"), dtype=np.float64)[:, :7]
            self.states = np.asarray(ep.load("state"), dtype=np.float64)
            self.demo_info = {"mode": "task", "l90_demo": str(ep.path), "replay": self.mode, "length": len(self.actions)}

    return L90ReplayPolicy


def install_specs() -> dict:
    import layout_eval as le

    specs = load_specs()
    for k, s in specs.items():
        le.SPECS[k] = {kk: s[kk] for kk in ("suite", "task_id", "target", "group", "reference", "swap")}
        le.TASK_KEY[(s["suite"], s["task_id"])] = k
    return specs


def install_policies() -> None:
    from libero_icl import eval_libero

    orig = eval_libero.build_policy

    def build_policy(args, task_id):
        if args.suite == SUITE and args.policy == "contextflow":
            return l90_contextflow_policy_cls()(args.config, args.checkpoint, demo=args.demo,
                                                no_prompt=bool(args.no_prompt), seed=args.seed)
        if args.suite == SUITE and args.policy == "replay":
            return l90_replay_policy_cls()(args.replay_mode, replan_steps=args.replan_steps)
        if args.suite == SUITE:
            raise ValueError(f"policy {args.policy} has no LIBERO-90 demonstration support")
        return orig(args, task_id)

    eval_libero.build_policy = build_policy


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        import layout_eval as le

        install_specs()
        install_policies()
        le.main(sys.argv[2:])
        return
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["demos"])
    p.add_argument("--out_dir", default=str(DEMO_ROOT))
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = p.parse_args()
    make_demos(pathlib.Path(args.out_dir), [int(g) for g in args.gpus.split(",")])


if __name__ == "__main__":
    main()
