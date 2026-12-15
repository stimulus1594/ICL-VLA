"""Same-shape groups (relayout v4 candidate): within a group every movable object has the target's shape.

relayout.gen_app re-colours the objects of a group and relayout.gen_shape also scales their geometry by up to 25% per
axis; both leave the objects' shapes different from each other, so the shape still says which object is the task's
target. Here every movable object of an Object task (all but the basket) is replaced by an instance of the task
target's mesh, each instance scaled by a random factor in [SCALE_LO, SCALE_HI] per axis and wrapped in a random texture
of the bank (the HOPE objects' texture maps, without the three objects of the R9 evaluation; the target never takes
the texture of a held-out target, milk or tomato sauce) with a random tint, so that within a pair only the look (shared
by the demonstration and the scene) tells the target from the other objects.
After set_init_state every instance takes the target's orientation and height (they are the same mesh), keeping its own
xy, before the settle steps. One source demonstration is executed in the native layout and two re-arranged layout modes,
as in gen_app; the output layout is gen_app's, so relayout.data reads it with appearance_dir pointing here.

  python -m relayout.gen_same --tasks 120-124,126,127,129 --groups 32 --out_dir $RL/data/relayout_same_v1 \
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

SCALE_LO, SCALE_HI = 0.85, 1.15
HOPE = pathlib.Path("/high_perf_store3/users/fuhu/shared/libero/LIBERO/libero/libero/assets/stable_hope_objects")
NOVEL = {"popcorn", "macaroni_and_cheese", "new_salad_dressing"}  # R9 test objects: never in training data
BANK = sorted(d.name for d in HOPE.iterdir() if (d / "texture_map.png").exists() and d.name not in NOVEL)
# targets of the held-out Object tasks (O1 milk, O2 tomato sauce): their textures may dress a distractor (as in the
# native training scenes) but never the target of a group, so no training target ever looks like them
HELD_TARGETS = {"milk", "tomato_sauce"}
TARGET_BANK = [b for b in BANK if b not in HELD_TARGETS]


def draw_textures(rng, target: str, movable: list[str]) -> dict:
    """{object: texture source}: the target's from TARGET_BANK, the others' from the rest of BANK, all different."""
    t = TARGET_BANK[int(rng.integers(len(TARGET_BANK)))]
    rest = [b for b in BANK if b != t]
    others = [o for o in movable if o != target]
    pick = rng.choice(len(rest), size=len(others), replace=False)
    return {target: t, **{o: rest[int(i)] for o, i in zip(others, pick)}}


def instance_xml(base: str, texture_from: str, scale, tag: str) -> str:
    """Register category '<base>__<tag>': base's mesh scaled by `scale`, with texture_from's texture map
    (texture_from 'proc:<seed>': a procedural map, relayout.proctex, written into the instance's directory)."""
    from relayout import shapes

    cat = shapes.register_scaled(base, scale, tag)
    d = shapes.OUT / f"{base}__{tag}"
    tex = d / "texture_map.png"
    if tex.is_symlink() or tex.exists():
        tex.unlink()
    if texture_from.startswith("proc:"):
        from relayout import proctex

        proctex.write(int(texture_from[5:]), tex)
    else:
        tex.symlink_to(HOPE / texture_from / "texture_map.png")
    return cat


def group_bddl(task, target: str, movable: list[str], scales: dict, textures: dict, tag: str, out: pathlib.Path):
    from libero.libero import get_libero_path

    base = re.sub(r"_\d+$", "", target)
    txt = (pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file).read_text()
    for name in movable:
        orig = re.sub(r"_\d+$", "", name)
        cat = instance_xml(base, textures[name], scales[name], f"{tag}_{name}")
        txt, n = re.subn(rf"\b{name} - {orig}\b", f"{name} - {cat}", txt)
        assert n == 1, (name, orig, n)
    p = out / f"{tag}.bddl"
    p.write_text(txt)
    return p


def align_poses(env, target: str, movable: list[str]) -> None:
    """Every instance takes the target's orientation and height (same mesh), keeping its xy; then sim.forward()."""
    e = env.env
    jt = e.objects_dict[target].joints[-1]
    qt = np.array(e.sim.data.get_joint_qpos(jt), dtype=float)
    for n in movable:
        if n == target:
            continue
        j = e.objects_dict[n].joints[-1]
        q = np.array(e.sim.data.get_joint_qpos(j), dtype=float)
        q[2], q[3:7] = qt[2], qt[3:7]
        e.sim.data.set_joint_qpos(j, q)
        e.sim.data.set_joint_qvel(j, np.zeros(6))
    e.sim.forward()


def run_aligned(env, src, app, target, movable, **kw):
    """gen.run with the tints applied after reset and the poses aligned after set_init_state."""
    from relayout.gen_app import apply_appearance

    orig_reset, orig_set = env.reset, env.set_init_state

    def reset(*a, **k):
        r = orig_reset(*a, **k)
        apply_appearance(env, app)
        return r

    def set_init_state(s):
        orig_set(s)
        align_poses(env, target, movable)
        return gen.regen_obs(env)

    env.reset, env.set_init_state = reset, set_init_state
    try:
        return gen.run(env, src, **kw)
    finally:
        env.reset, env.set_init_state = orig_reset, orig_set


def generate_task(tid: int, out_dir: pathlib.Path, plan_dir: pathlib.Path, groups: int, seed: int) -> dict:
    import layout_eval as le
    from libero.libero.envs import OffScreenRenderEnv

    from libero_icl import common
    from relayout.gen_app import apply_appearance

    tdir = out_dir / f"task_{tid}"
    summ = tdir / "summary.json"
    if summ.exists():
        return json.loads(summ.read_text())
    (tdir / "bddl").mkdir(parents=True, exist_ok=True)
    plan = json.loads((plan_dir / f"task_{tid}" / "plan.json").read_text())
    spec = plan["spec"]
    assert spec["suite"] == "libero_object"
    native = np.load(plan_dir / f"task_{tid}" / "native.npz")
    task = common.get_suite(spec["suite"]).get_task(spec["suite_task_id"])
    sources = {s["index"]: s for s in gen.load_sources(task)}
    smeta = {s["index"]: s for s in plan["sources"]}
    target = spec["target"]
    movable = [o for o in plan["objects"] if o != spec["place"]]
    rng = np.random.default_rng([seed, tid, 4])
    modes = [m for m in plan["modes"] if len(m["sources"]) >= 1]
    rows, t0 = [], time.time()
    for g in range(groups):
        textures = draw_textures(rng, target, movable)
        scales = {o: tuple(round(float(x), 3) for x in rng.uniform(SCALE_LO, SCALE_HI, size=3)) for o in movable}
        tints = rng.uniform(*TINT_RANGE, size=(len(movable), 3))
        app = {"texture_from": {o: o for o in movable}, "tint": {o: [round(float(x), 4) for x in tints[i]]
                                                                  for i, o in enumerate(movable)}}
        pick = rng.choice(len(modes), size=min(2, len(modes)), replace=False)
        chosen = [modes[int(i)] for i in pick]
        common_src = sorted(set.intersection(*[set(m["sources"]) for m in chosen]) & {i for i, s in smeta.items()
                                                                                        if s["native_success"] and s["phases"]})
        if not common_src:
            rows.append({"group": g, "status": "no_common_source"})
            continue
        i = int(rng.choice(common_src))
        src, sm = sources[i], smeta[i]
        bddl = group_bddl(task, target, movable, scales, textures, f"t{tid}_g{g:03d}", tdir / "bddl")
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
                align_poses(env, target, movable)
                sc = le.scene(env)
                moves = gen.mode_moves(mode, sc)
                ok, _ = gen.check_moves(env, sc, moves)
                if not ok:
                    rows.append({"group": g, "mode": mid, "source": i, "status": "check_failed"})
                    continue
            kw = {"record": True} if moves is None else {"moves": moves, "P_src": native[f"P_{i}"], "ph": sm["phases"],
                                                         "spec": spec, "record": True}
            r = run_aligned(env, src, app, target, movable, **kw)
            row = {"group": g, "mode": mid, "source": i, "status": "success" if r["success"] else "failure"}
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
                        "length": len(r["actions"]), "group": g, "layout": mid, "source": i, "same_shape": target,
                        "textures": textures, "scales": scales, "tint": app["tint"], "bddl": str(bddl),
                        "moves": None if moves is None else {n: [round(float(x), 5) for x in v] for n, v in moves.items()}}
                (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
                if ep.exists():
                    shutil.rmtree(ep)
                tmp.rename(ep)
            rows.append(row)
        env.close()
    s = {"task_id": tid, "groups": groups, "num_success": sum(r.get("status") == "success" for r in rows),
         "num_tried": sum(r.get("status") in ("success", "failure") for r in rows), "rows": rows, "bank": BANK,
         "target_bank": TARGET_BANK, "scale_range": [SCALE_LO, SCALE_HI], "seconds": round(time.time() - t0, 1),
         "host": socket.gethostname()}
    summ.write_text(json.dumps(s, indent=1))
    return s


def _worker(job):
    tid, out_dir, plan_dir, groups, seed, gpu = job
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    gen._patch_render()
    s = generate_task(tid, pathlib.Path(out_dir), pathlib.Path(plan_dir), groups, seed)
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
    p.add_argument("--link_spatial", default=None)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    a = p.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.link_spatial:
        for d in sorted(pathlib.Path(a.link_spatial).glob("task_*")):
            plan = json.loads((pathlib.Path(a.plan_dir) / d.name / "plan.json").read_text())
            if plan["spec"]["suite"] != "libero_object" and not (out / d.name).exists():
                (out / d.name).symlink_to(d.resolve())
    gpus = [int(g) for g in a.gpus.split(",")]
    jobs = [(tid, a.out_dir, a.plan_dir, a.groups, a.seed, gpus[i % len(gpus)]) for i, tid in enumerate(parse_ids(a.tasks))]
    with cf.ProcessPoolExecutor(max_workers=len(jobs), mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        for f in cf.as_completed([ex.submit(_worker, j) for j in jobs]):
            try:
                print(f.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                import traceback

                print(f"ERROR {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
