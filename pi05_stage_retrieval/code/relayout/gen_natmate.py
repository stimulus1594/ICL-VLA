"""Natural-look identity groups (v9, PROGRESS.md 2026-12-04 13:25): the target is a natural object whose category varies
with the group rather than with the task, among the objects whose task has its target on the same spot.

The offline pair fit (relayout.pairfit) shows that the policies with identity groups find the target in swapped group
pairs, also in procedural textures they never saw (outputs/report/pairfit_proc), but go to the demonstrated place after a
swap on the held-out tasks, whose objects have their natural look. In every natural-look training pair the target is the
task's own target, so the task (from the demonstration or the scene) names a memorised look and matching is never needed
there; texture-randomised groups, where matching is needed, look different from natural scenes. Here a group of task T
(target spot s, A or B of the LIBERO-Object table) is T's scene with
  - the executed demonstration: a source demonstration of a donor task d drawn among the training tasks of spot s other
    than T (gen_mate's donors and donor placement);
  - the target: d's target category c in its natural mesh and texture (so the donor's grasp fits it), or with
    probability HELD_P the held-out target of s (milk on A, tomato sauce on B; then the motion is another object's),
    at the position where the donor demonstration grasps and at c's resting height and orientation; the task does not
    say which object c is (c varies over the spot's other training targets);
  - the other movable objects: distinct categories of the other training targets (gen_shuffle's pool, without c and
    without the held-out targets), each at its xy with its category's resting pose.
The native layout and two of T's layout modes are executed; the instruction is replaced by an empty one in training
(appearance_dir semantics of relayout.data), so only the demonstration says which object to take. gen_app's layout.

  python -m relayout.gen_natmate --tasks 120-124,126,127,129 --groups 40 --group_offset 300 \
      --out_dir $RL/data/relayout_natmate_v1 --link_spatial $RL/data/relayout_app_v1
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import socket
import time

import numpy as np

from relayout import gen
from relayout.gen_mate import HELD_MESH, PLAN_DIR, SPOT_TASKS, donor_pose, spot_of
from relayout.gen_shuffle import HELD_TARGETS, _cat, category_poses, group_bddl

HELD_P = 0.2


def place_natural(env, target: str, cats: dict, poses: dict, xy: np.ndarray) -> None:
    """The target at the donor's grasp position; every object (target included) at its category's resting pose."""
    e = env.env
    for name, cat in cats.items():
        j = e.objects_dict[name].joints[-1]
        q = np.array(e.sim.data.get_joint_qpos(j), dtype=float)
        if name == target:
            q[:2] = xy
        q[2:7] = poses[cat]
        e.sim.data.set_joint_qpos(j, q)
        e.sim.data.set_joint_qvel(j, np.zeros(6))
    e.sim.forward()


def run_natural(env, src, target, cats, poses, xy, **kw):
    orig_set = env.set_init_state

    def set_init_state(s):
        orig_set(s)
        place_natural(env, target, cats, poses, xy)
        return gen.regen_obs(env)

    env.set_init_state = set_init_state
    try:
        return gen.run(env, src, **kw)
    finally:
        env.set_init_state = orig_set


def generate_task(tid: int, out_dir: pathlib.Path, groups: int, seed: int, group_offset: int = 0) -> dict:
    import layout_eval as le
    from libero.libero.envs import OffScreenRenderEnv

    from libero_icl import common

    tdir = out_dir / f"task_{tid}"
    summ = tdir / "summary.json"
    if summ.exists():
        return json.loads(summ.read_text())
    (tdir / "bddl").mkdir(parents=True, exist_ok=True)
    poses = json.loads((out_dir / "poses.json").read_text())
    plan = json.loads((PLAN_DIR / f"task_{tid}" / "plan.json").read_text())
    spec = plan["spec"]
    assert spec["suite"] == "libero_object"
    task = common.get_suite(spec["suite"]).get_task(spec["suite_task_id"])
    sources = {s["index"]: s for s in gen.load_sources(task)}
    smeta = {s["index"]: s for s in plan["sources"]}
    target = spec["target"]
    others = [o for o in plan["objects"] if o not in (spec["place"], target)]
    spot = spot_of(tid)
    donors = [d for d in SPOT_TASKS[spot] if d != tid]
    dplan = {d: json.loads((PLAN_DIR / f"task_{d}" / "plan.json").read_text()) for d in donors}
    dsrc = {d: {s["index"]: s for s in gen.load_sources(common.get_suite("libero_object").get_task(
        dplan[d]["spec"]["suite_task_id"]))} for d in donors}
    dnative = {d: np.load(PLAN_DIR / f"task_{d}" / "native.npz") for d in donors}
    dsmeta = {d: {s["index"]: s for s in dplan[d]["sources"]} for d in donors}
    # target categories of the spot: its training targets (T's own included) and, with HELD_P, its held-out target
    spot_cats = [_cat(json.loads((PLAN_DIR / f"task_{d}" / "plan.json").read_text())["spec"]["target"])
                 for d in SPOT_TASKS[spot]]
    pool = sorted(c for c in poses if c not in HELD_TARGETS)
    rng = np.random.default_rng([seed, tid, 9])
    modes = [m for m in plan["modes"] if len(m["sources"]) >= 1]
    pose_cache: dict[tuple[int, int], tuple] = {}
    rows, t0 = [], time.time()
    for g in range(group_offset, group_offset + groups):
        held = rng.random() < HELD_P
        d = int(rng.choice(donors))
        d_target = dplan[d]["spec"]["target"]
        c = HELD_MESH[spot] if held else _cat(d_target)
        d_ok = [i for i, s in dsmeta[d].items() if s["native_success"] and s["phases"]]
        i_d = int(rng.choice(d_ok))
        cand = [x for x in pool if x != c]
        pick = rng.choice(len(cand), size=len(others), replace=False)
        cats = {target: c, **{o: cand[int(i)] for o, i in zip(others, pick)}}
        chosen = [modes[int(i)] for i in rng.choice(len(modes), size=min(2, len(modes)), replace=False)]
        common_src = sorted(set.intersection(*[set(m["sources"]) for m in chosen]) & {i for i, s in smeta.items()
                                                                                        if s["native_success"]})
        if not common_src:
            rows.append({"group": g, "status": "no_common_source"})
            continue
        i_t = int(rng.choice(common_src))
        if (d, i_d) not in pose_cache:
            pose_cache[(d, i_d)] = donor_pose(d, dsrc[d][i_d], d_target)
        xy, _ = pose_cache[(d, i_d)]
        src = {**dsrc[d][i_d], "init_state": sources[i_t]["init_state"]}  # T's objects, the donor's actions
        bddl = group_bddl(task, {n: k for n, k in cats.items() if k != _cat(n)}, f"t{tid}_g{g:03d}", tdir / "bddl")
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
                place_natural(env, target, cats, poses, xy)
                sc = le.scene(env)
                moves = gen.mode_moves(mode, sc)
                ok, _ = gen.check_moves(env, sc, moves)
                if not ok:
                    rows.append({"group": g, "mode": mid, "donor": d, "status": "check_failed"})
                    continue
            kw = {"record": True} if moves is None else {"moves": moves, "P_src": dnative[d][f"P_{i_d}"],
                                                         "ph": dsmeta[d][i_d]["phases"], "spec": spec, "record": True}
            r = run_natural(env, src, target, cats, poses, xy, **kw)
            rows.append({"group": g, "mode": mid, "donor": d, "donor_source": i_d, "scene_source": i_t, "target_cat": c,
                         "status": "success" if r["success"] else "failure"})
            if r["success"]:
                ep, tmp = gdir / f"m{mid:02d}_s{i_t:02d}", gdir / f".tmp_m{mid:02d}_s{i_t:02d}"
                if tmp.exists():
                    shutil.rmtree(tmp)
                tmp.mkdir()
                np.save(tmp / "top_image.npy", r["top_image"])
                np.save(tmp / "wrist_image.npy", r["wrist_image"])
                np.save(tmp / "state.npy", r["state"])
                np.save(tmp / "actions.npy", r["actions"].astype(np.float32))
                meta = {"suite": spec["suite"], "task_id": tid, "task_name": plan["task_name"], "prompt": plan["prompt"],
                        "length": len(r["actions"]), "group": g, "layout": mid, "source": i_t, "natural": True,
                        "target_cat": c, "donor_task": d, "donor_target": d_target, "donor_source": i_d,
                        "categories": cats, "bddl": str(bddl),
                        "moves": None if moves is None else {n: [round(float(x), 5) for x in v] for n, v in moves.items()}}
                (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
                if ep.exists():
                    shutil.rmtree(ep)
                tmp.rename(ep)
        env.close()
    s = {"task_id": tid, "groups": groups, "num_success": sum(r.get("status") == "success" for r in rows),
         "num_tried": sum(r.get("status") in ("success", "failure") for r in rows), "rows": rows, "donors": donors,
         "spot_categories": spot_cats, "held_p": HELD_P, "pool": pool, "seconds": round(time.time() - t0, 1),
         "host": socket.gethostname(), **({"group_offset": group_offset} if group_offset else {})}
    summ.write_text(json.dumps(s, indent=1))
    return s


def _worker(job):
    tid, out_dir, groups, seed, gpu, offset = job
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    gen._patch_render()
    s = generate_task(tid, pathlib.Path(out_dir), groups, seed, offset)
    return f"task {tid}: {s['num_success']}/{s['num_tried']} ({s['seconds']}s)"


def main():
    import concurrent.futures as cf
    import multiprocessing as mp

    from libero_icl.regenerate import parse_ids

    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--groups", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--link_spatial", default=None)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--group_offset", type=int, default=0)
    a = p.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.link_spatial:
        for d in sorted(pathlib.Path(a.link_spatial).glob("task_*")):
            plan = json.loads((PLAN_DIR / d.name / "plan.json").read_text())
            if plan["spec"]["suite"] != "libero_object" and not (out / d.name).exists():
                (out / d.name).symlink_to(d.resolve())
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", a.gpus.split(",")[0])
    gen._patch_render()
    poses = category_poses(PLAN_DIR, out / "poses.json")
    print("category poses:", sorted(poses), flush=True)
    gpus = [int(g) for g in a.gpus.split(",")]
    jobs = [(tid, a.out_dir, a.groups, a.seed, gpus[i % len(gpus)], a.group_offset)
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
