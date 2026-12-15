"""Re-arranged demonstrations in random shape-and-appearance groups (relayout v3: no identity cue can be memorised).

relayout.gen_app permutes and tints the textures of a task's movable objects per group, but every object keeps its
shape, and the two-dimensional model shows that one memorisable identity cue is enough to block transfer to new objects
(toy/runs/shape_*.json: 4-5% on unseen tasks with a kept shape feature, 100% when every cue is re-drawn). Here every
group also scales the geometry of each movable object (all but the basket) by a random factor per axis
(relayout.shapes; uniform in [SCALE_LO, SCALE_HI]), on top of gen_app's texture permutation and tint, and executes one
source demonstration in the native layout and in two re-arranged layout modes, all with this shape and appearance.
Only the 8 LIBERO-Object training tasks (HOPE objects) get shape groups; the output layout is gen_app's, so
relayout.data reads it as appearance groups (with appearance_dir pointing here). The Spatial tasks' groups of gen_app can
be linked in (--link_spatial).

  python -m relayout.gen_shape --tasks 120-124,126,127,129 --groups 32 --out_dir $RL/data/relayout_shape_v1 \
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
from relayout.gen_app import apply_appearance, run_with_appearance, sample_appearance

SCALE_LO, SCALE_HI = 0.75, 1.25


def group_bddl(task, scales: dict[str, tuple], tag: str, out: pathlib.Path) -> pathlib.Path:
    """The task's bddl with each scaled object's category replaced by its registered scaled category."""
    from libero.libero import get_libero_path

    from relayout.shapes import register_scaled

    txt = (pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file).read_text()
    for name, sc in scales.items():
        base = re.sub(r"_\d+$", "", name)
        cat = register_scaled(base, sc, tag + "_" + base)
        txt, n = re.subn(rf"\b{name} - {base}\b", f"{name} - {cat}", txt)
        assert n == 1, (name, base, n)
    p = out / f"{tag}.bddl"
    p.write_text(txt)
    return p


def generate_task(tid: int, out_dir: pathlib.Path, plan_dir: pathlib.Path, groups: int, seed: int) -> dict:
    import layout_eval as le
    from libero.libero.envs import OffScreenRenderEnv

    from libero_icl import common

    tdir = out_dir / f"task_{tid}"
    summ = tdir / "summary.json"
    if summ.exists():
        return json.loads(summ.read_text())
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "bddl").mkdir(exist_ok=True)
    plan = json.loads((plan_dir / f"task_{tid}" / "plan.json").read_text())
    spec = plan["spec"]
    assert spec["suite"] == "libero_object", "shape groups are made for the Object tasks (HOPE objects) only"
    native = np.load(plan_dir / f"task_{tid}" / "native.npz")
    task = common.get_suite(spec["suite"]).get_task(spec["suite_task_id"])
    sources = {s["index"]: s for s in gen.load_sources(task)}
    smeta = {s["index"]: s for s in plan["sources"]}
    movable = [o for o in plan["objects"] if o != spec["place"]]
    rng = np.random.default_rng([seed, tid, 3])
    modes = [m for m in plan["modes"] if len(m["sources"]) >= 1]
    rows = []
    t0 = time.time()
    for g in range(groups):
        app = sample_appearance(rng, movable)
        scales = {o: tuple(round(float(x), 3) for x in rng.uniform(SCALE_LO, SCALE_HI, size=3)) for o in movable}
        pick = rng.choice(len(modes), size=min(2, len(modes)), replace=False)
        chosen = [modes[int(i)] for i in pick]
        common_src = sorted(set.intersection(*[set(m["sources"]) for m in chosen]) & {i for i, s in smeta.items()
                                                                                        if s["native_success"] and s["phases"]})
        if not common_src:
            rows.append({"group": g, "status": "no_common_source"})
            continue
        i = int(rng.choice(common_src))
        src, sm = sources[i], smeta[i]
        bddl = group_bddl(task, scales, f"t{tid}_g{g:03d}", tdir / "bddl")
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
                sc = le.scene(env)
                moves = gen.mode_moves(mode, sc)
                ok, _ = gen.check_moves(env, sc, moves)
                if not ok:
                    rows.append({"group": g, "mode": mid, "source": i, "status": "check_failed"})
                    continue
            if moves is None:
                r = run_with_appearance(env, src, app, record=True)
            else:
                r = run_with_appearance(env, src, app, moves=moves, P_src=native[f"P_{i}"], ph=sm["phases"], spec=spec,
                                        record=True)
            row = {"group": g, "mode": mid, "source": i, "status": "success" if r["success"] else "failure"}
            if r["success"]:
                ep = gdir / f"m{mid:02d}_s{i:02d}"
                tmp = gdir / f".tmp_m{mid:02d}_s{i:02d}"
                if tmp.exists():
                    shutil.rmtree(tmp)
                tmp.mkdir()
                np.save(tmp / "top_image.npy", r["top_image"])
                np.save(tmp / "wrist_image.npy", r["wrist_image"])
                np.save(tmp / "state.npy", r["state"])
                np.save(tmp / "actions.npy", r["actions"].astype(np.float32))
                meta = {"suite": spec["suite"], "task_id": tid, "task_name": plan["task_name"], "prompt": plan["prompt"],
                        "length": len(r["actions"]), "group": g, "layout": mid, "source": i, "appearance": app,
                        "scales": scales, "bddl": str(bddl),
                        "moves": None if moves is None else {n: [round(float(x), 5) for x in v] for n, v in moves.items()}}
                (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
                if ep.exists():
                    shutil.rmtree(ep)
                tmp.rename(ep)
            rows.append(row)
        env.close()
    s = {"task_id": tid, "groups": groups, "num_success": sum(r.get("status") == "success" for r in rows),
         "num_tried": sum(r.get("status") in ("success", "failure") for r in rows), "rows": rows,
         "scale_range": [SCALE_LO, SCALE_HI], "seconds": round(time.time() - t0, 1), "host": socket.gethostname()}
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
    p.add_argument("--link_spatial", default=None, help="gen_app output whose non-Object task directories are linked in")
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
    tids = parse_ids(a.tasks)
    jobs = [(tid, a.out_dir, a.plan_dir, a.groups, a.seed, gpus[i % len(gpus)]) for i, tid in enumerate(tids)]
    with cf.ProcessPoolExecutor(max_workers=len(jobs), mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        for f in cf.as_completed([ex.submit(_worker, j) for j in jobs]):
            try:
                print(f.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                import traceback

                print(f"ERROR {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
