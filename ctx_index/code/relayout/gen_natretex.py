"""Re-textured natural-mesh groups (v10, PROGRESS.md 2026-12-05 13:10): matching on an open set of looks in scenes with
natural geometry.

v9 (relayout.gen_natmate) fixed the swap of a held-out object whose natural look had been a target in training (O2:
20/50 after the swap, every earlier model at most 3), but not that of objects no model saw (N1-N3: 4/150; first grasp at
the object now on the demonstrated spot in 143/150). In v9's natural-look groups the target is one of the spot's 4-5
categories in its natural look, a closed set that a policy can recognise once the demonstration has named it; v9's
other identity groups (lenient spot-mate groups, relayout.gen_mate) need matching but show six instances of one mesh,
which no natural scene does. Here a group of task T keeps gen_natmate's layout and donors (target category c: the donor's
target or, with HELD_P, the spot's held-out target; the other five objects: distinct natural categories of the other
training targets, each at its xy with its category's resting pose; the donor's demonstration executed) and changes the
looks so that neither the texture nor the mesh names the target:
  - every movable object wears, independently, with probability PROC_P a procedural texture map drawn for it alone
    (relayout.proctex, 'proc:<seed>'), otherwise a texture of the bank (gen_same.BANK: the HOPE textures without the
    three novel-object ones, so the milk's and tomato sauce's textures are allowed), the bank textures of a group all
    different;
  - with probability SAME_P one of the five other objects takes the target's mesh c (with its own texture), so that in
    those groups only the texture tells the target from that object.
The meshes are natural and the texture maps are applied with each mesh's own UV map (instances '<category>__<tag>' of
relayout.shapes, scale 1). The native layout and two of T's layout modes are executed; in training the instruction is
empty (appearance_dir semantics of relayout.data), so only the demonstration says which object to take. The three
novel-object test objects (popcorn, macaroni and cheese, new salad dressing) appear neither as a mesh nor as a texture.

  python -m relayout.gen_natretex --tasks 120-124,126,127,129 --groups 40 --group_offset 400 \
      --out_dir $RL/data/relayout_natretex_v1 --link_spatial $RL/data/relayout_app_v1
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
from relayout.gen_mate import HELD_MESH, PLAN_DIR, SPOT_TASKS, donor_pose, spot_of
from relayout.gen_natmate import HELD_P, run_natural
from relayout.gen_shuffle import HELD_TARGETS, _cat, category_poses

PROC_P = 0.5
SAME_P = 0.5


def draw_looks(rng, names: list[str]) -> dict:
    """{object: texture source}: 'proc:<seed>' with PROC_P, else a bank texture; the bank draws of a group distinct."""
    from relayout.gen_same import BANK

    bank = list(rng.permutation(BANK))
    out = {}
    for n in names:
        if rng.random() < PROC_P or not bank:
            out[n] = f"proc:{int(rng.integers(2**31))}"
        else:
            out[n] = str(bank.pop())
    return out


def group_bddl(task, cats: dict, looks: dict, tag: str, out: pathlib.Path) -> tuple[pathlib.Path, dict]:
    """T's bddl with every object of `cats` an instance of its category's mesh (scale 1) wearing looks[name].
    -> (path, {name: instance category})."""
    from libero.libero import get_libero_path

    from relayout.gen_same import instance_xml

    txt = (pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file).read_text()
    inst = {}
    for name, cat in cats.items():
        inst[name] = instance_xml(cat, looks[name], (1.0, 1.0, 1.0), f"{tag}_{name}")
        txt, n = re.subn(rf"\b{name} - {_cat(name)}\b", f"{name} - {inst[name]}", txt)
        assert n == 1, (name, cat, n)
    p = out / f"{tag}.bddl"
    p.write_text(txt)
    return p, inst


def generate_task(tid: int, out_dir: pathlib.Path, groups: int, seed: int, group_offset: int = 0) -> dict:
    import layout_eval as le
    from libero.libero.envs import OffScreenRenderEnv

    from libero_icl import common
    from relayout.gen_natmate import place_natural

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
    pool = sorted(c for c in poses if c not in HELD_TARGETS)
    rng = np.random.default_rng([seed, tid, 10])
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
        same = None
        if rng.random() < SAME_P:
            same = others[int(rng.integers(len(others)))]
            cats[same] = c
        looks = draw_looks(rng, [target] + others)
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
        bddl, inst = group_bddl(task, cats, looks, f"t{tid}_g{g:03d}", tdir / "bddl")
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
                         "same_mesh": same, "status": "success" if r["success"] else "failure"})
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
                        "length": len(r["actions"]), "group": g, "layout": mid, "source": i_t, "retextured": True,
                        "target_cat": c, "donor_task": d, "donor_target": d_target, "donor_source": i_d,
                        "categories": cats, "textures": looks, "instances": inst, "same_mesh": same, "bddl": str(bddl),
                        "moves": None if moves is None else {n: [round(float(x), 5) for x in v] for n, v in moves.items()}}
                (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
                if ep.exists():
                    shutil.rmtree(ep)
                tmp.rename(ep)
        env.close()
    s = {"task_id": tid, "groups": groups, "num_success": sum(r.get("status") == "success" for r in rows),
         "num_tried": sum(r.get("status") in ("success", "failure") for r in rows), "rows": rows, "donors": donors,
         "held_p": HELD_P, "proc_p": PROC_P, "same_p": SAME_P, "pool": pool, "seconds": round(time.time() - t0, 1),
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
    p.add_argument("--groups", type=int, default=40)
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
