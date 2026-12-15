"""Re-arranged demonstrations in random appearance groups (relayout v2: identity must be matched, not memorised).

The toy model shows that decoupled pairs teach a policy to ground the demonstrated task, but that the grounding only
transfers to new objects when object identities cannot be memorised (colour features drawn per episode), and the
mid-training check of rl_dec shows the same failure in LIBERO: on the held-out Object tasks it grasps a training target
(butter, cream cheese) instead of the new one. Here every *appearance group* gives the task's movable objects (all but
the place object) a random appearance: their textures are permuted among them and tinted with a random colour; every
episode of a group (the same source demonstration in the native layout and in two re-arranged layout modes) is rendered
with that appearance, so a training pair taken within a group shows the same objects in demonstration and scene, while
across groups an object's look carries no identity.

Episodes: <out>/task_<id>/g<group>/m<mode>_s<source>/ (mode 0 = native layout), same files as relayout.gen plus the
appearance in meta.json. Only successful executions are kept.

  python -m relayout.gen_app --tasks 120-124,126,127,129-134,137-139 --groups 24 --out_dir $RL/data/relayout_app_v1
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

TINT_RANGE = (0.45, 1.15)


def object_materials(env, names):
    """{object: material id of its visual geom}."""
    e = env.env
    m = e.sim.model._model
    out = {}
    for n in names:
        root = m.body(e.objects_dict[n].root_body).id
        owner = set([root])
        for b in range(m.nbody):  # descendants of the root body
            if m.body_parentid[b] in owner and b != 0:
                owner.add(b)
        mats = [int(m.geom_matid[g]) for g in range(m.ngeom) if m.geom_bodyid[g] in owner and m.geom_matid[g] >= 0]
        if mats:
            out[n] = mats[0]
    return out


def sample_appearance(rng, objects: list[str]) -> dict:
    perm = list(rng.permutation(len(objects)))
    tints = rng.uniform(*TINT_RANGE, size=(len(objects), 3))
    return {"texture_from": {o: objects[perm[i]] for i, o in enumerate(objects)},
            "tint": {o: [round(float(x), 4) for x in tints[i]] for i, o in enumerate(objects)}}


def apply_appearance(env, app: dict) -> None:
    """Set the textures / tints of the group (model parameters; call after every env.reset)."""
    import mujoco

    e = env.env
    m = e.sim.model._model
    mats = object_materials(env, list(app["texture_from"]))
    role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    orig_tex = {o: int(m.mat_texid[k][role]) for o, k in mats.items()}
    for o, k in mats.items():
        src = app["texture_from"][o]
        if src in orig_tex:
            m.mat_texid[k][role] = orig_tex[src]
        m.mat_rgba[k][:3] = app["tint"][o]


def run_with_appearance(env, src, app, **kw):
    """gen.run with the appearance applied after reset (set_init_state then renders the first observation with it)."""
    orig_reset = env.reset

    def reset(*a, **k):
        r = orig_reset(*a, **k)
        apply_appearance(env, app)
        return r

    env.reset = reset
    try:
        return gen.run(env, src, **kw)
    finally:
        env.reset = orig_reset


def generate_task(tid: int, out_dir: pathlib.Path, plan_dir: pathlib.Path, groups: int, seed: int) -> dict:
    import layout_eval as le

    tdir = out_dir / f"task_{tid}"
    summ = tdir / "summary.json"
    if summ.exists():
        return json.loads(summ.read_text())
    tdir.mkdir(parents=True, exist_ok=True)
    plan = json.loads((plan_dir / f"task_{tid}" / "plan.json").read_text())
    spec = plan["spec"]
    native = np.load(plan_dir / f"task_{tid}" / "native.npz")
    task, env = gen.make_env(spec)
    sources = {s["index"]: s for s in gen.load_sources(task)}
    smeta = {s["index"]: s for s in plan["sources"]}
    movable = [o for o in plan["objects"] if o != spec["place"]]
    rng = np.random.default_rng([seed, tid])
    modes = [m for m in plan["modes"] if len(m["sources"]) >= 1]
    rows = []
    t0 = time.time()
    for g in range(groups):
        app = sample_appearance(rng, movable)
        # one source that every chosen mode admits, and two layout modes (or one if the task has only one)
        pick = rng.choice(len(modes), size=min(2, len(modes)), replace=False)
        chosen = [modes[int(i)] for i in pick]
        common_src = sorted(set.intersection(*[set(m["sources"]) for m in chosen]) & {i for i, s in smeta.items()
                                                                                        if s["native_success"] and s["phases"]})
        if not common_src:
            rows.append({"group": g, "status": "no_common_source"})
            continue
        i = int(rng.choice(common_src))
        src, sm = sources[i], smeta[i]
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
                        "moves": None if moves is None else {n: [round(float(x), 5) for x in v] for n, v in moves.items()}}
                (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
                if ep.exists():
                    shutil.rmtree(ep)
                tmp.rename(ep)
            rows.append(row)
    env.close()
    s = {"task_id": tid, "groups": groups, "num_success": sum(r.get("status") == "success" for r in rows),
         "num_tried": sum(r.get("status") in ("success", "failure") for r in rows), "rows": rows,
         "seconds": round(time.time() - t0, 1), "host": socket.gethostname()}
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
    p.add_argument("--groups", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plan_dir", default=os.path.join(os.environ.get("RL_ROOT", "."), "data", "relayout_v1"))
    p.add_argument("--out_dir", required=True)
    p.add_argument("--split", type=int, default=3, help="processes per task (groups are split between them)")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    a = p.parse_args()
    gpus = [int(g) for g in a.gpus.split(",")]
    tids = parse_ids(a.tasks)
    jobs = [(tid, a.out_dir, a.plan_dir, a.groups, a.seed, gpus[i % len(gpus)]) for i, tid in enumerate(tids)]
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=len(jobs), mp_context=ctx, max_tasks_per_child=1) as ex:
        for f in cf.as_completed([ex.submit(_worker, j) for j in jobs]):
            try:
                print(f.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                import traceback

                print(f"ERROR {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
