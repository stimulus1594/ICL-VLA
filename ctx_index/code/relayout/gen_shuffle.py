"""Shuffled-scene groups: the distractors of an Object task's scene are replaced by other objects, natural look.

Every LIBERO-Object task has its own fixed set of six objects, so the scene alone says which task it is (the scene of
the held-out milk task shares five of its six objects with the cream cheese task's, the tomato sauce task's five with the
butter task's), and a policy trained on decoupled pairs can read the task from the scene instead of the demonstration;
on the held-out Object tasks the decoupled policies do the task of the most similar training scene (PROGRESS.md
2026-12-03 04:20). Here a group of task T keeps T's target (native mesh and texture, where T's source demonstration
grasps it) and gives each of the other movable objects (all but the basket) the category of another LIBERO-Object
target, drawn without replacement from the training targets other than T's (the held-out targets, milk and tomato
sauce, are not drawn: they stay distractors exactly as often as in the native data); every replaced object keeps its
xy and takes the resting height and orientation of its new category (read from the native training scenes). The source
demonstration is executed in the native layout and two re-arranged layout modes, as in gen_app; the output layout is
gen_app's, so relayout.data reads the groups (shuffle_dir) with the instruction kept.

  python -m relayout.gen_shuffle --tasks 120-124,126,127,129 --groups 32 --out_dir $RL/data/relayout_shuffle_v1
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import socket
import time

import numpy as np

from relayout import gen

OBJECT_TASKS = [120, 121, 122, 123, 124, 126, 127, 129]  # the 8 LIBERO-Object training tasks of the split
HELD_TARGETS = {"milk", "tomato_sauce"}


def _cat(name: str) -> str:
    return re.sub(r"_\d+$", "", name)


def category_poses(plan_dir: pathlib.Path, cache: pathlib.Path) -> dict:
    """{category: [z, qw, qx, qy, qz]}: the free-joint height and orientation of every LIBERO-Object category after
    set_init_state of the first source of a training task whose scene contains it (no settle steps)."""
    if cache.exists():
        return json.loads(cache.read_text())
    from libero_icl import common

    out = {}
    for tid in OBJECT_TASKS:
        plan = json.loads((plan_dir / f"task_{tid}" / "plan.json").read_text())
        task = common.get_suite(plan["spec"]["suite"]).get_task(plan["spec"]["suite_task_id"])
        src = gen.load_sources(task)[0]
        env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=0)
        env.reset()
        env.set_init_state(src["init_state"])
        e = env.env
        for name, obj in e.objects_dict.items():
            c = _cat(name)
            if c == "basket" or c in out:
                continue
            q = np.array(e.sim.data.get_joint_qpos(obj.joints[-1]), dtype=float)
            out[c] = [round(float(x), 6) for x in q[2:7]]
        env.close()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def draw_distractors(rng, target_cat: str, others: list[str], pool: list[str]) -> dict:
    """{object name: new category} for the non-target movable objects: distinct categories from pool minus the target's."""
    cand = [c for c in pool if c != target_cat]
    pick = rng.choice(len(cand), size=len(others), replace=False)
    return {o: cand[int(i)] for o, i in zip(others, pick)}


def group_bddl(task, cats: dict, tag: str, out: pathlib.Path) -> pathlib.Path:
    from libero.libero import get_libero_path

    txt = (pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file).read_text()
    for name, cat in cats.items():
        txt, n = re.subn(rf"\b{name} - {_cat(name)}\b", f"{name} - {cat}", txt)
        assert n == 1, (name, cat, n)
    p = out / f"{tag}.bddl"
    p.write_text(txt)
    return p


def place_replaced(env, cats: dict, poses: dict) -> None:
    """Every replaced object keeps its xy and takes its new category's resting height and orientation."""
    e = env.env
    for name, cat in cats.items():
        j = e.objects_dict[name].joints[-1]
        q = np.array(e.sim.data.get_joint_qpos(j), dtype=float)
        q[2:7] = poses[cat]
        e.sim.data.set_joint_qpos(j, q)
        e.sim.data.set_joint_qvel(j, np.zeros(6))
    e.sim.forward()


def run_placed(env, src, cats, poses, **kw):
    orig_set = env.set_init_state

    def set_init_state(s):
        orig_set(s)
        place_replaced(env, cats, poses)
        return gen.regen_obs(env)

    env.set_init_state = set_init_state
    try:
        return gen.run(env, src, **kw)
    finally:
        env.set_init_state = orig_set


def generate_task(tid: int, out_dir: pathlib.Path, plan_dir: pathlib.Path, groups: int, seed: int,
                  mode_kinds: tuple[str, ...] | None = None, group_offset: int = 0) -> dict:
    """mode_kinds: restrict the re-arranged layouts to these kinds of the task's plan (e.g. ("swap",): every group is its
    native layout and the task's two swaps, so that in every pair of the group the demonstrated spot holds another
    object; PROGRESS.md 2026-12-03 13:30); group_offset: first group id (to merge with other groups of the task)."""
    import layout_eval as le
    from libero.libero.envs import OffScreenRenderEnv

    from libero_icl import common

    tdir = out_dir / f"task_{tid}"
    summ = tdir / "summary.json"
    if summ.exists():
        return json.loads(summ.read_text())
    (tdir / "bddl").mkdir(parents=True, exist_ok=True)
    poses = json.loads((out_dir / "poses.json").read_text())
    plan = json.loads((plan_dir / f"task_{tid}" / "plan.json").read_text())
    spec = plan["spec"]
    assert spec["suite"] == "libero_object"
    native = np.load(plan_dir / f"task_{tid}" / "native.npz")
    task = common.get_suite(spec["suite"]).get_task(spec["suite_task_id"])
    sources = {s["index"]: s for s in gen.load_sources(task)}
    smeta = {s["index"]: s for s in plan["sources"]}
    target = spec["target"]
    others = [o for o in plan["objects"] if o not in (spec["place"], target)]
    pool = sorted(c for c in poses if c not in HELD_TARGETS)
    rng = np.random.default_rng([seed, tid, 6])
    modes = [m for m in plan["modes"] if len(m["sources"]) >= 1]
    if mode_kinds is not None:
        modes = [m for m in modes if m["kind"] in mode_kinds]
    rows, t0 = [], time.time()
    for g in range(group_offset, group_offset + groups):
        cats = draw_distractors(rng, _cat(target), others, pool)
        pick = rng.choice(len(modes), size=min(2, len(modes)), replace=False)
        chosen = [modes[int(i)] for i in pick]
        common_src = sorted(set.intersection(*[set(m["sources"]) for m in chosen]) & {i for i, s in smeta.items()
                                                                                        if s["native_success"] and s["phases"]})
        if not common_src:
            rows.append({"group": g, "status": "no_common_source"})
            continue
        i = int(rng.choice(common_src))
        src, sm = sources[i], smeta[i]
        bddl = group_bddl(task, cats, f"t{tid}_g{g:03d}", tdir / "bddl")
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=common.LIBERO_ENV_RESOLUTION,
                                 camera_widths=common.LIBERO_ENV_RESOLUTION)
        env.seed(0)
        gdir = tdir / f"g{g:03d}"
        gdir.mkdir(exist_ok=True)
        for mode in [None] + chosen:
            mid = 0 if mode is None else mode["mode"]
            moves = None
            if mode is not None:
                env.reset()
                env.set_init_state(src["init_state"])
                place_replaced(env, cats, poses)
                sc = le.scene(env)
                moves = gen.mode_moves(mode, sc)
                ok, _ = gen.check_moves(env, sc, moves)
                if not ok:
                    rows.append({"group": g, "mode": mid, "source": i, "status": "check_failed"})
                    continue
            kw = {"record": True} if moves is None else {"moves": moves, "P_src": native[f"P_{i}"], "ph": sm["phases"],
                                                         "spec": spec, "record": True}
            r = run_placed(env, src, cats, poses, **kw)
            rows.append({"group": g, "mode": mid, "source": i, "status": "success" if r["success"] else "failure"})
            if r["success"]:
                ep, tmp = gdir / f"m{mid:02d}_s{i:02d}", gdir / f".tmp_m{mid:02d}_s{i:02d}"
                if tmp.exists():
                    shutil.rmtree(tmp)
                tmp.mkdir()
                np.save(tmp / "top_image.npy", r["top_image"])
                np.save(tmp / "wrist_image.npy", r["wrist_image"])
                np.save(tmp / "state.npy", r["state"])
                np.save(tmp / "actions.npy", r["actions"].astype(np.float32))
                meta = {"suite": spec["suite"], "task_id": tid, "task_name": plan["task_name"], "prompt": plan["prompt"],
                        "length": len(r["actions"]), "group": g, "layout": mid, "source": i, "shuffle": True,
                        "distractors": cats, "bddl": str(bddl),
                        "moves": None if moves is None else {n: [round(float(x), 5) for x in v] for n, v in moves.items()}}
                (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
                if ep.exists():
                    shutil.rmtree(ep)
                tmp.rename(ep)
        env.close()
    s = {"task_id": tid, "groups": groups, "num_success": sum(r.get("status") == "success" for r in rows),
         "num_tried": sum(r.get("status") in ("success", "failure") for r in rows), "rows": rows, "pool": pool,
         "seconds": round(time.time() - t0, 1), "host": socket.gethostname(),
         **({} if mode_kinds is None else {"mode_kinds": list(mode_kinds)}), **({"group_offset": group_offset} if group_offset else {})}
    summ.write_text(json.dumps(s, indent=1))
    return s


def _worker(job):
    tid, out_dir, plan_dir, groups, seed, gpu, kinds, offset = job
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    gen._patch_render()
    s = generate_task(tid, pathlib.Path(out_dir), pathlib.Path(plan_dir), groups, seed, kinds, offset)
    return f"task {tid}: {s['num_success']}/{s['num_tried']} ({s['seconds']}s)"


def main():
    import concurrent.futures as cf
    import multiprocessing as mp

    from libero_icl.regenerate import parse_ids

    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--groups", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plan_dir", default=os.path.join(os.environ.get("RL_ROOT", "."), "data", "relayout_v1"))
    p.add_argument("--out_dir", required=True)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--mode_kinds", default=None, help="comma-separated layout kinds to draw from (default: all; e.g. swap)")
    p.add_argument("--group_offset", type=int, default=0)
    a = p.parse_args()
    kinds = None if a.mode_kinds is None else tuple(a.mode_kinds.split(","))
    out, plan_dir = pathlib.Path(a.out_dir), pathlib.Path(a.plan_dir)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", a.gpus.split(",")[0])
    gen._patch_render()
    poses = category_poses(plan_dir, out / "poses.json")
    print("category poses:", {c: v[0] for c, v in poses.items()}, flush=True)
    gpus = [int(g) for g in a.gpus.split(",")]
    jobs = [(tid, a.out_dir, a.plan_dir, a.groups, a.seed, gpus[i % len(gpus)], kinds, a.group_offset)
            for i, tid in enumerate(parse_ids(a.tasks))]
    with cf.ProcessPoolExecutor(max_workers=len(jobs), mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        for f in cf.as_completed([ex.submit(_worker, j) for j in jobs]):
            try:
                print(f.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                import traceback

                print(f"ERROR {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
