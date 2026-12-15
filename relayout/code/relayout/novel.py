"""R9: held-out tasks with objects no model has seen (object substitution in the held-out Object scenes).

Each task takes the scene of a held-out LIBERO-Object task and replaces its target by a HOPE object that appears in no
scene of the 36 training tasks (popcorn and macaroni and cheese are in no LIBERO task at all; the new salad dressing only
in LIBERO-90 scenes, which no model was trained on):
  N1  scene of O1 (milk at spot A), the milk replaced by the new salad dressing; swap partner: tomato sauce (as O1)
  N2  scene of O2 (tomato sauce at spot B), the tomato sauce replaced by the macaroni and cheese; swap partner: milk (as O2)
  N3  scene of O2, the tomato sauce replaced by the popcorn; swap partner: milk
Distractor substitutions (task ids 4, 5; the target stays O1's milk; results in outputs/eval_dsub, not in the R9 report):
  D1  scene of O1, the cream cheese (on spot B, its own task's target spot) replaced by the popcorn
  D2  scene of O1, the cream cheese replaced by the bbq sauce (a training target whose own target spot is also B)
Everything else is the original task's: the bddl file with the object (and the instruction's noun) substituted, the 50
LIBERO init states of O1 / O2 (same state layout: the new object's free joint takes the old one's pose and drops 1-2 cm
onto the floor during the settle steps), and the perturbation specs of layout_eval for O1 / O2 with the target renamed.
Other substitutions were tried and dropped because replaying the scene's demonstrations with them rarely succeeds
(probe, 12 demonstrations each: popcorn and macaroni in O1's scene 0/12, cookies in O1's scene 2/12, new salad dressing
in O2's scene 3/12; kept: new salad dressing in O1's scene 12/12, macaroni 9/12 and popcorn 6/12 in O2's scene).

Demonstration: the HDF5 demonstration that O1's / O2's own test demonstration was regenerated from (O1 demo_32, O2
demo_11; relayout R7, outputs/retarget/demo_sources.json), replayed in the substituted scene with the training-data
protocol (relayout.gen.run) and kept if the new object ends in the basket; so the test demonstration makes the same
motion as O1's / O2's, and only the object it picks up looks different. Saved under data/novel/task_novel_XX/ep_demo.

  python -m relayout.novel demos
  python -m relayout.novel eval --perturb shift10 --policy contextflow --config cf_a2 --checkpoint ... \
      --suite libero_novel --task_ids 1 ... (the remaining arguments go to libero_icl.eval_libero)
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import re
import sys

import numpy as np

RL_ROOT = pathlib.Path(os.environ.get("RL_ROOT", "/high_perf_store3/users/fuhu/zero-wam/relayout"))
ROOT = RL_ROOT / "data" / "novel"
SUITE = "libero_novel"
# task id: (key, scene suite task id, old target, new object, swap partner, source demonstration of the scene task)
NOVEL = {
    1: ("N1", 7, "milk", "new_salad_dressing", "tomato_sauce_1", "demo_32"),
    2: ("N2", 5, "tomato_sauce", "macaroni_and_cheese", "milk_1", "demo_11"),
    3: ("N3", 5, "tomato_sauce", "popcorn", "milk_1", "demo_11"),
}
# Distractor substitutions (2026-12-03, PROGRESS.md 12:26, hypothesis H5): the target stays the scene task's own, one
# distractor is replaced. In O1's scene the cream cheese stands on spot B, the target spot of its own training task, and
# the decoupled policies grasp it instead of the milk on spot A. D1 puts the popcorn (in no LIBERO task) in its place,
# D2 the bbq sauce (a training target whose own target spot is also B). Same initial states, perturbation specs (target
# milk, swap partner tomato sauce) and demonstrated motion as O1; results go to their own output root (outputs/eval_dsub)
# so that the R9 report over outputs/eval_novel is unchanged.
# task id: (key, scene suite task id, replaced distractor, new object, swap partner, source demonstration, target)
DISTRACTOR = {
    4: ("D1", 7, "cream_cheese", "popcorn", "tomato_sauce_1", "demo_32", "milk"),
    5: ("D2", 7, "cream_cheese", "bbq_sauce", "tomato_sauce_1", "demo_32", "milk"),
}
ALL = {**NOVEL, **{k: v[:6] for k, v in DISTRACTOR.items()}}
MAX_STEPS = 280  # libero_object's


@dataclasses.dataclass(frozen=True)
class NovelTask:
    name: str
    language: str
    problem: str
    problem_folder: str  # absolute: pathlib joins get_libero_path("bddl_files") / this / bddl_file
    bddl_file: str
    init_states_file: str


def bddl_text(tid: int) -> tuple[str, str]:
    from libero_icl import common

    key, scene, old, new, _, _ = ALL[tid]
    from libero.libero import get_libero_path

    task = common.get_suite("libero_object").get_task(scene)
    src = (pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file).read_text()
    assert f"{old}_1 - {old}" in src, (tid, old)
    assert f"{new}_1" not in src, (tid, new)  # the new object must not be in the scene already
    txt = src.replace(f"{old}_1 - {old}", f"{new}_1 - {new}").replace(f"{old}_1", f"{new}_1")
    if tid in DISTRACTOR:  # a distractor is replaced: instruction and goal stay the scene task's
        words = DISTRACTOR[tid][6].replace("_", " ")
        return txt, f"pick up the {words} and place it in the basket"
    words = new.replace("_", " ")
    txt, n = re.subn(r"\(:language [^)]*\)", f"(:language Pick the {words} and place it in the basket)", txt)
    assert n == 1
    return txt, f"pick up the {words} and place it in the basket"


def task_of(tid: int) -> NovelTask:
    key, scene, old, new, _, _ = ALL[tid]
    d = ROOT / "bddl"
    goal = DISTRACTOR[tid][6] if tid in DISTRACTOR else new
    return NovelTask(name=f"NOVEL_{key}_pick_up_the_{goal}_and_place_it_in_the_basket", language=bddl_text(tid)[1],
                     problem="LIBERO_Floor_Manipulation", problem_folder=str(d), bddl_file=f"novel_{key}.bddl",
                     init_states_file="")


class NovelBenchmark:
    """The LIBERO benchmark interface for the substituted tasks (task ids 1..3 = N1..N3, 4..5 = D1..D2; id 0 unused)."""

    name = SUITE

    def __init__(self, task_order_index: int = 0):
        self.n_tasks = max(ALL) + 1

    def get_num_tasks(self):
        return self.n_tasks

    def get_task(self, i):
        return task_of(i)

    def get_task_init_states(self, i):
        from libero.libero import benchmark

        return benchmark.get_benchmark_dict()["libero_object"]().get_task_init_states(ALL[i][1])


def install_suite() -> None:
    from libero.libero import benchmark

    from libero_icl import common

    benchmark.BENCHMARK_MAPPING[SUITE] = NovelBenchmark
    common.MAX_STEPS[SUITE] = MAX_STEPS


def demo_dir(tid: int) -> pathlib.Path:
    return ROOT / f"task_novel_{tid:02d}" / "ep_demo"


# ----------------------------------------------------------------------------------------------------------------------
# bddl files and demonstrations

def make_task(tid: int) -> dict:
    import shutil

    from libero_icl import common
    from relayout import gen

    install_suite()
    key, scene, old, new, partner, src_key = ALL[tid]
    goal = DISTRACTOR[tid][6] if tid in DISTRACTOR else new  # the object to put into the basket
    (ROOT / "bddl").mkdir(parents=True, exist_ok=True)
    txt, prompt = bddl_text(tid)
    (ROOT / "bddl" / f"novel_{key}.bddl").write_text(txt)
    task = task_of(tid)
    env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=0)
    scene_task = common.get_suite("libero_object").get_task(scene)
    sources = {s["key"]: s for s in gen.load_sources(scene_task)}
    r = gen.run(env, sources[src_key], record=True)
    in_basket = bool(env.env._eval_predicate(["in", f"{goal}_1", "basket_1_contain_region"]))
    env.close()
    assert r["success"] and in_basket, (key, r["success"], in_basket)
    d = demo_dir(tid)
    tmp = d.parent / ".tmp_ep_demo"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    np.save(tmp / "top_image.npy", r["top_image"])
    np.save(tmp / "wrist_image.npy", r["wrist_image"])
    np.save(tmp / "state.npy", r["state"])
    np.save(tmp / "actions.npy", r["actions"].astype(np.float32))
    meta = {"suite": SUITE, "suite_task_id": tid, "key": key, "task_name": task.name, "prompt": prompt,
            "length": int(len(r["actions"])), "scene": ["libero_object", scene], "replaced": old, "object": new, "goal": goal,
            "hdf5_demo": src_key, "settled_xy": {n: [round(float(x), 5) for x in v] for n, v in r["settled_xy"].items()}}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    if d.exists():
        shutil.rmtree(d)
    tmp.rename(d)
    out = {"suite": SUITE, "task_id": tid, "target": f"{goal}_1", "group": [f"{goal}_1"], "reference": None,
           "swap": partner, "prompt": prompt, "scene": ["libero_object", scene], "replaced": f"{old}_1",
           "demo": {"hdf5_demo": src_key, "length": int(len(r["actions"]))}}
    if tid in DISTRACTOR:
        out["substitute"] = f"{new}_1"
    return out


def _demo_worker(job):
    tid, gpu = job
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from relayout import gen

    gen._patch_render()
    return tid, make_task(tid)


def make_demos(gpus: list[int], tids: list[int] | None = None) -> dict:
    """Demonstrations and specs of the given task ids (default: N1-N3); specs of other tasks in specs.json are kept."""
    import concurrent.futures as cf
    import multiprocessing as mp

    tids = list(NOVEL) if tids is None else tids
    ROOT.mkdir(parents=True, exist_ok=True)
    f_specs = ROOT / "specs.json"
    specs = json.loads(f_specs.read_text()) if f_specs.exists() else {}
    with cf.ProcessPoolExecutor(max_workers=len(tids), mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        futs = [ex.submit(_demo_worker, (tid, gpus[i % len(gpus)])) for i, tid in enumerate(tids)]
        for f in cf.as_completed(futs):
            tid, spec = f.result()
            specs[ALL[tid][0]] = spec
            print(f"{ALL[tid][0]}: {spec['target']} in the scene of libero_object {spec['scene'][1]}, swap {spec['swap']}, "
                  f"demo {spec['demo']}", flush=True)
    specs = dict(sorted(specs.items(), key=lambda kv: kv[1]["task_id"]))
    f_specs.write_text(json.dumps(specs, indent=1))
    return specs


# ----------------------------------------------------------------------------------------------------------------------
# evaluation

def demo_episode(tid: int):
    from libero_icl.episodes import Episode

    d = demo_dir(tid)
    meta = json.loads((d / "meta.json").read_text())
    return Episode(index=0, task_id=800 + tid, ep=0, path=d, prompt=meta["prompt"], length=int(meta["length"]))


def install_specs() -> dict:
    import layout_eval as le

    specs = json.loads((ROOT / "specs.json").read_text())
    for k, s in specs.items():
        le.SPECS[k] = {kk: s[kk] for kk in ("suite", "task_id", "target", "group", "reference", "swap")}
        le.TASK_KEY[(s["suite"], s["task_id"])] = k
    return specs


def install_policies() -> None:
    from libero_icl import eval_libero

    from relayout import l90

    orig = eval_libero.build_policy
    cf_cls, rp_cls = l90.l90_contextflow_policy_cls(), l90.l90_replay_policy_cls()

    def build_policy(args, task_id):
        if args.suite != SUITE:
            return orig(args, task_id)
        if args.policy == "contextflow":
            return _policy_with_demo(cf_cls, args)
        if args.policy == "replay":
            p = rp_cls(args.replay_mode, replan_steps=args.replan_steps)
            _patch_replay(p)
            return p
        raise ValueError(f"policy {args.policy} has no support for {SUITE}")

    eval_libero.build_policy = build_policy


def _policy_with_demo(cf_cls, args):
    """The L90 ContextFlow policy with set_task reading this module's demonstrations for SUITE."""
    import jax
    import jax.numpy as jnp

    from contextflow import data as _data
    from contextflow.model import CFObservation

    pol = cf_cls(args.config, args.checkpoint, demo=args.demo, no_prompt=bool(args.no_prompt), seed=args.seed)

    def set_task(suite, suite_task_id):
        if not pol.mc.use_demo:
            return
        assert pol.demo_mode in ("task", "none"), pol.demo_mode
        if pol.demo_mode == "none":
            d = _data.empty_demo(pol.mc.demo_frames, pol.mc.demo_steps)
        else:
            d = _data.demo_arrays(demo_episode(suite_task_id), pol.norm_stats, frames=pol.mc.demo_frames,
                                  steps=pol.mc.demo_steps)
        pol.demo_info = {"mode": pol.demo_mode, "novel_demo": str(demo_dir(suite_task_id)), "frames": pol.mc.demo_frames}
        obs = CFObservation.from_dict({"image": None, "image_mask": None, "tokens": None, "token_mask": None,
                                       **jax.tree.map(lambda x: jnp.asarray(x)[None], d)})
        pol.cache = pol._demo_cache(obs)

    pol.set_task = set_task
    return pol


def _patch_replay(p) -> None:
    def set_task(suite, suite_task_id):
        ep = demo_episode(suite_task_id)
        p.actions = np.asarray(ep.load("actions"), dtype=np.float64)[:, :7]
        p.states = np.asarray(ep.load("state"), dtype=np.float64)
        p.demo_info = {"mode": "task", "novel_demo": str(ep.path), "replay": p.mode, "length": len(p.actions)}

    p.set_task = set_task


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        import layout_eval as le

        install_suite()
        install_specs()
        install_policies()
        le.main(sys.argv[2:])
        return
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["demos"])
    p.add_argument("--gpus", default="0,1,2")
    p.add_argument("--tasks", default=None, help="comma-separated task ids (default: 1,2,3 = N1-N3; 4,5 = D1-D2)")
    args = p.parse_args()
    make_demos([int(g) for g in args.gpus.split(",")], None if args.tasks is None else [int(t) for t in args.tasks.split(",")])


if __name__ == "__main__":
    main()
