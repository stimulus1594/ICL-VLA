"""Spot-mate same-shape groups (relayout v5): every movable object of a group takes the mesh of ANOTHER training task's
target, so the target's shape is no longer a function of the task.

relayout.gen_same gives every movable object of a group the task's own target mesh. Then the shape still says which
object a task's target is in every training pair (in a group all objects share it; elsewhere only the target has it),
so a policy can keep a memorised shape detector and use the look only to break ties inside groups; in the
two-dimensional model this variant transfers in some seeds and not in others (toy/runs/shapetgt_*), while groups whose
shared shape is random transfer in all (toy/runs/shapesame_*, shapepool_*). Here the shared mesh of a group of task T is
the target mesh of a donor task T' whose target stands on the same spot of the LIBERO-Object table (spot A for ketchup,
alphabet soup, butter, chocolate pudding; spot B for orange juice, cream cheese, bbq sauce, salad dressing; the held-out
milk and tomato sauce are never donors), and the executed demonstration is a source demonstration of T' (it grasps an
object of that mesh on that spot). The scene is T's (T's bddl with every movable object an instance of the donor mesh,
scaled per axis in [0.85, 1.15], random texture of the bank, random tint; the target never wears a held-out target's
texture): the objects start where T's source init state puts them, except that the target takes the position, height
and orientation of T''s target in the donor demonstration, and the other instances take its height and orientation.
The native layout and two of T's layout modes are executed per group, as in gen_same; the episodes are saved in gen_app's
layout, with the donor in meta.json, so relayout.data reads them with appearance_dir pointing here.

  python -m relayout.gen_mate --tasks 120-124,126,127,129 --groups 32 --out_dir $RL/data/relayout_mate_v1 \
      --link_spatial $RL/data/relayout_app_v1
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
from relayout.gen_app import TINT_RANGE
from relayout.gen_same import SCALE_LO, SCALE_HI, draw_textures, instance_xml

SPOT_TASKS = {"A": [121, 124, 127, 129], "B": [120, 122, 123, 126]}  # Object training tasks by their target's spot
# --held_cues (lenient variant, not the default): a group may also take the mesh of the held-out target of its spot
# (milk on A, tomato sauce on B; executed with a training donor's demonstration) and its target may wear the held-out
# targets' textures, so that these cues are not exclusively those of distractors in training
HELD_MESH = {"A": "milk", "B": "tomato_sauce"}
HELD_MESH_P = 0.2


def spot_of(tid: int) -> str:
    return next(k for k, v in SPOT_TASKS.items() if tid in v)


def group_bddl(task, base: str, movable: list[str], scales: dict, textures: dict, tag: str, out: pathlib.Path):
    """T's bddl with every movable object an instance of `base` (scaled, re-textured)."""
    from libero.libero import get_libero_path

    txt = (pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file).read_text()
    for name in movable:
        orig = re.sub(r"_\d+$", "", name)
        cat = instance_xml(base, textures[name], scales[name], f"{tag}_{name}")
        txt, n = re.subn(rf"\b{name} - {orig}\b", f"{name} - {cat}", txt)
        assert n == 1, (name, orig, n)
    p = out / f"{tag}.bddl"
    p.write_text(txt)
    return p


def donor_pose(d_tid: int, d_src: dict, d_target: str) -> tuple[np.ndarray, np.ndarray]:
    """(xy, z + quat) of the donor task's target after its init state is set (free-joint qpos, before settling)."""
    from libero_icl import common

    plan = json.loads((PLAN_DIR / f"task_{d_tid}" / "plan.json").read_text())
    task = common.get_suite(plan["spec"]["suite"]).get_task(plan["spec"]["suite_task_id"])
    env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=0)
    env.reset()
    env.set_init_state(d_src["init_state"])
    e = env.env
    q = np.array(e.sim.data.get_joint_qpos(e.objects_dict[d_target].joints[-1]), dtype=float)
    env.close()
    return q[:2].copy(), q[2:7].copy()


def place_like_donor(env, target: str, movable: list[str], xy: np.ndarray, zq: np.ndarray) -> None:
    """The target takes the donor target's pose; every other instance its height and orientation (same mesh)."""
    e = env.env
    for n in movable:
        j = e.objects_dict[n].joints[-1]
        q = np.array(e.sim.data.get_joint_qpos(j), dtype=float)
        if n == target:
            q[:2] = xy
        q[2:7] = zq
        e.sim.data.set_joint_qpos(j, q)
        e.sim.data.set_joint_qvel(j, np.zeros(6))
    e.sim.forward()


def draw_textures_any(rng, movable: list[str]) -> dict:
    """{object: texture source}, all different, any texture of the bank for any object (--held_cues)."""
    from relayout.gen_same import BANK

    pick = rng.choice(len(BANK), size=len(movable), replace=False)
    return {o: BANK[int(i)] for o, i in zip(movable, pick)}


def run_placed(env, src, app, target, movable, xy, zq, **kw):
    """gen.run with the tints applied after reset and the donor placement after set_init_state."""
    from relayout.gen_app import apply_appearance

    orig_reset, orig_set = env.reset, env.set_init_state

    def reset(*a, **k):
        r = orig_reset(*a, **k)
        apply_appearance(env, app)
        return r

    def set_init_state(s):
        orig_set(s)
        place_like_donor(env, target, movable, xy, zq)
        return gen.regen_obs(env)

    env.reset, env.set_init_state = reset, set_init_state
    try:
        return gen.run(env, src, **kw)
    finally:
        env.reset, env.set_init_state = orig_reset, orig_set


PLAN_DIR = pathlib.Path(os.environ.get("RL_ROOT", ".")) / "data" / "relayout_v1"


def generate_task(tid: int, out_dir: pathlib.Path, groups: int, seed: int, held_cues: bool = False,
                  mode_kinds: tuple[str, ...] | None = None, group_offset: int = 0, proc_share: float = 0.0) -> dict:
    """mode_kinds / group_offset as in gen_shuffle (e.g. ("swap",): native layout plus T's two swaps per group).
    proc_share > 0 (v8): each movable object's texture is replaced, with that probability, by a procedural map drawn
    for it alone (relayout.proctex, 'proc:<seed>' in meta.json); 0 leaves the draws unchanged."""
    import layout_eval as le
    from libero.libero.envs import OffScreenRenderEnv

    from libero_icl import common
    from relayout.gen_app import apply_appearance

    tdir = out_dir / f"task_{tid}"
    summ = tdir / "summary.json"
    if summ.exists():
        return json.loads(summ.read_text())
    (tdir / "bddl").mkdir(parents=True, exist_ok=True)
    plan = json.loads((PLAN_DIR / f"task_{tid}" / "plan.json").read_text())
    spec = plan["spec"]
    assert spec["suite"] == "libero_object"
    task = common.get_suite(spec["suite"]).get_task(spec["suite_task_id"])
    sources = {s["index"]: s for s in gen.load_sources(task)}
    smeta = {s["index"]: s for s in plan["sources"]}
    target = spec["target"]
    movable = [o for o in plan["objects"] if o != spec["place"]]
    donors = [d for d in SPOT_TASKS[spot_of(tid)] if d != tid]
    dplan = {d: json.loads((PLAN_DIR / f"task_{d}" / "plan.json").read_text()) for d in donors}
    dsrc = {d: {s["index"]: s for s in gen.load_sources(common.get_suite("libero_object").get_task(
        dplan[d]["spec"]["suite_task_id"]))} for d in donors}
    dnative = {d: np.load(PLAN_DIR / f"task_{d}" / "native.npz") for d in donors}
    dsmeta = {d: {s["index"]: s for s in dplan[d]["sources"]} for d in donors}
    rng = np.random.default_rng([seed, tid, 5])
    modes = [m for m in plan["modes"] if len(m["sources"]) >= 1]
    if mode_kinds is not None:
        modes = [m for m in modes if m["kind"] in mode_kinds]
    pose_cache: dict[tuple[int, int], tuple] = {}
    rows, t0 = [], time.time()
    for g in range(group_offset, group_offset + groups):
        d = int(rng.choice(donors))
        d_target = dplan[d]["spec"]["target"]
        base = re.sub(r"_\d+$", "", d_target)
        d_ok = [i for i, s in dsmeta[d].items() if s["native_success"] and s["phases"]]
        i_d = int(rng.choice(d_ok))
        if held_cues and rng.random() < HELD_MESH_P:
            base = HELD_MESH[spot_of(tid)]
        textures = draw_textures(rng, target, movable) if not held_cues else draw_textures_any(rng, movable)
        if proc_share > 0:
            textures = {o: (f"proc:{int(rng.integers(2**31))}" if rng.random() < proc_share else tx)
                        for o, tx in textures.items()}
        scales = {o: tuple(round(float(x), 3) for x in rng.uniform(SCALE_LO, SCALE_HI, size=3)) for o in movable}
        tints = rng.uniform(*TINT_RANGE, size=(len(movable), 3))
        app = {"texture_from": {o: o for o in movable}, "tint": {o: [round(float(x), 4) for x in tints[i]]
                                                                  for i, o in enumerate(movable)}}
        pick = rng.choice(len(modes), size=min(2, len(modes)), replace=False)
        chosen = [modes[int(i)] for i in pick]
        common_src = sorted(set.intersection(*[set(m["sources"]) for m in chosen]) & {i for i, s in smeta.items()
                                                                                        if s["native_success"]})
        if not common_src:
            rows.append({"group": g, "status": "no_common_source"})
            continue
        i_t = int(rng.choice(common_src))
        if (d, i_d) not in pose_cache:
            pose_cache[(d, i_d)] = donor_pose(d, dsrc[d][i_d], d_target)
        xy, zq = pose_cache[(d, i_d)]
        # the executed source: T's init state (where T's objects are), the donor's actions
        src = {**dsrc[d][i_d], "init_state": sources[i_t]["init_state"]}
        bddl = group_bddl(task, base, movable, scales, textures, f"t{tid}_g{g:03d}", tdir / "bddl")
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
                apply_appearance(env, app)
                env.set_init_state(src["init_state"])
                place_like_donor(env, target, movable, xy, zq)
                sc = le.scene(env)
                moves = gen.mode_moves(mode, sc)
                ok, _ = gen.check_moves(env, sc, moves)
                if not ok:
                    rows.append({"group": g, "mode": mid, "donor": d, "status": "check_failed"})
                    continue
            kw = {"record": True} if moves is None else {"moves": moves, "P_src": dnative[d][f"P_{i_d}"],
                                                         "ph": dsmeta[d][i_d]["phases"], "spec": spec, "record": True}
            r = run_placed(env, src, app, target, movable, xy, zq, **kw)
            row = {"group": g, "mode": mid, "donor": d, "donor_source": i_d, "scene_source": i_t,
                   "status": "success" if r["success"] else "failure"}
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
                        "length": len(r["actions"]), "group": g, "layout": mid, "source": i_t, "same_shape": base,
                        "donor_task": d, "donor_target": d_target, "donor_source": i_d, "held_cues": held_cues,
                        "textures": textures,
                        "scales": scales, "tint": app["tint"], "bddl": str(bddl),
                        "moves": None if moves is None else {n: [round(float(x), 5) for x in v] for n, v in moves.items()}}
                (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
                if ep.exists():
                    shutil.rmtree(ep)
                tmp.rename(ep)
            rows.append(row)
        env.close()
    s = {"task_id": tid, "groups": groups, "num_success": sum(r.get("status") == "success" for r in rows),
         "num_tried": sum(r.get("status") in ("success", "failure") for r in rows), "rows": rows, "donors": donors,
         "held_cues": held_cues, **({"proc_share": proc_share} if proc_share else {}),
         "scale_range": [SCALE_LO, SCALE_HI], "seconds": round(time.time() - t0, 1), "host": socket.gethostname(),
         **({} if mode_kinds is None else {"mode_kinds": list(mode_kinds)}), **({"group_offset": group_offset} if group_offset else {})}
    summ.write_text(json.dumps(s, indent=1))
    return s


def _worker(job):
    tid, out_dir, groups, seed, gpu, held, kinds, offset, proc = job
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    gen._patch_render()
    s = generate_task(tid, pathlib.Path(out_dir), groups, seed, held, kinds, offset, proc)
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
    p.add_argument("--held_cues", action="store_true", help="lenient variant (see HELD_MESH)")
    p.add_argument("--mode_kinds", default=None, help="comma-separated layout kinds to draw from (default: all; e.g. swap)")
    p.add_argument("--group_offset", type=int, default=0)
    p.add_argument("--proc_share", type=float, default=0.0, help="share of procedural textures (v8; see generate_task)")
    a = p.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.link_spatial:
        for d in sorted(pathlib.Path(a.link_spatial).glob("task_*")):
            plan = json.loads((PLAN_DIR / d.name / "plan.json").read_text())
            if plan["spec"]["suite"] != "libero_object" and not (out / d.name).exists():
                (out / d.name).symlink_to(d.resolve())
    gpus = [int(g) for g in a.gpus.split(",")]
    kinds = None if a.mode_kinds is None else tuple(a.mode_kinds.split(","))
    jobs = [(tid, a.out_dir, a.groups, a.seed, gpus[i % len(gpus)], a.held_cues, kinds, a.group_offset, a.proc_share)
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
