"""Re-run the subtask labeler on a few demos and keep every per-step signal for the figures.

The labeler is embodied_icl/eicl/libero_subtasks.py, imported unchanged. For every demo below this script
repeats what `_label_task` does (reset from the demo's own model XML, set each recorded state, call StepLabeler),
records the inputs of the grasp rule and the joint positions behind Open/TurnOn predicates, recomputes the events
and subtasks with the labeler's own functions, and checks them against the stored label file.

Reads:  raw LIBERO HDF5 ($LIBERO_RAW_HDF5), embodied_icl/outputs/subtasks/libero_raw/<suite>/<task>.json
Writes: cache/signals/<suite>__<task>__<demo>.npz and cache/rerun_check.json (this report directory only)

  cd /high_perf_store3/users/fuhu/zero-wam && source embodied_icl/env.sh
  MUJOCO_GL=osmesa PYTHONDONTWRITEBYTECODE=1 $PY reports/libero_subtask_labels_20261203/src/rerun_signals.py
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import common as C  # noqa: E402

DEMOS = [
    # main timeline figure: implicit "open drawer", grasp, In goal
    ("libero_goal", "open_the_top_drawer_and_put_the_bowl_inside", "demo_0"),
    # TurnOn goal predicate, grasp, On goal
    ("libero_10", "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it", "demo_0"),
    # two objects, four subtasks
    ("libero_10", "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
     "demo_0"),
    # edge cases
    ("libero_90", "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it", "demo_6"),  # order flips
    ("libero_10", "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
     "demo_2"),  # order flips
    ("libero_goal", "open_the_top_drawer_and_put_the_bowl_inside", "demo_32"),  # implicit step missing
    ("libero_90", "KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate", "demo_42"),  # goal reached, then lost
    ("libero_90", "KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf", "demo_0"),  # grasp not detected
    ("libero_90", "KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf", "demo_3"),  # grasp detected late
]


def joints_of(env, name):
    """Joints and the object that owns the Open/TurnOn thresholds, as in LIBERO's ObjectState/SiteObjectState."""
    if name in env.object_sites_dict:
        st = env.object_states_dict[name]
        return list(env.object_sites_dict[name].joints), env.get_object(st.parent_name)
    obj = env.get_object(name)
    return list(obj.joints), obj


def thresholds(obj) -> dict:
    art = obj.object_properties.get("articulation", {})
    return {k: list(map(float, v)) for k, v in art.items() if isinstance(v, (list, tuple)) and v}


def run_demo(spec):
    suite, task, key, sig_dir = spec if len(spec) == 4 else (*spec, "signals")
    import h5py

    from eicl import libero_subtasks as L

    lab = C.label(suite, task)
    stored = lab["demos"][key]
    f = h5py.File(C.h5_path(suite, task), "r")
    data = f["data"]
    bddl = L._bddl_path(data.attrs, suite, task)
    env = L._make_env(bddl)
    labeler = L.StepLabeler(env.env)
    e = env.env
    if lab["xml_reset"]:
        e.reset_from_xml_string(L.remap_model_xml(data[key].attrs["model_file"]))
    sim = e.sim
    sim.reset()
    states = data[key]["states"][()]
    T = len(states)
    art_preds = [p for p in labeler.goal + labeler.aux if p[0].lower() in L.COVERS]
    art_joints = {}
    for p in art_preds:
        try:
            js, owner = joints_of(e, p[1])
            if js:
                art_joints[p[1]] = (js, thresholds(owner))
        except Exception:  # regions without joints (e.g. a stove's cook region) have no continuous value
            pass
    rec = {k: [] for k in ("preds", "grasps", "aux", "pad", "contact", "lifted", "dist", "closed", "dz", "width", "eef")}
    rec["qpos"] = {n: [] for n in art_joints}
    for t, st in enumerate(states):
        sim.set_state_from_flattened(st)
        sim.forward()
        if t == 0:
            labeler.reset()
        p, g, a = labeler()
        rec["preds"].append(p)
        rec["grasps"].append(g)
        rec["aux"].append(a)
        # inputs of the grasp rule, computed exactly as in StepLabeler.__call__
        eef = sim.data.site_xpos[labeler.robot.eef_site_id].copy()
        q = sim.data.qpos[labeler.robot._ref_gripper_joint_pos_indexes]
        width = float(np.abs(q).sum())
        rec["width"].append(width)
        rec["eef"].append(eef)
        pad, con, lif, dis, dz = [], [], [], [], []
        for o in labeler.moved:
            obj = e.objects_dict[o]
            pos = labeler._obj_pos(o)
            pad.append(bool(e._check_grasp(labeler.gripper, obj)))
            con.append(bool(e.check_contact(labeler.gripper, obj)))
            dz.append(float(pos[2] - labeler.z0[o]))
            lif.append(bool(pos[2] - labeler.z0[o] > L.LIFT_M))
            dis.append(float(np.linalg.norm(pos - eef)))
        rec["pad"].append(pad)
        rec["contact"].append(con)
        rec["lifted"].append(lif)
        rec["dist"].append(dis)
        rec["dz"].append(dz)
        rec["closed"].append(width < L.GRIPPER_OPEN_M)
        for n, (js, _) in art_joints.items():
            rec["qpos"][n].append([float(sim.data.qpos[sim.model.get_joint_qpos_addr(j)]) for j in js])
    nm = len(labeler.moved)
    preds = np.array(rec["preds"], bool).reshape(T, len(labeler.goal))
    grasps = np.array(rec["grasps"], bool).reshape(T, nm)
    auxv = np.array(rec["aux"], bool).reshape(T, len(labeler.aux))
    ev = L.demo_events(labeler.goal, labeler.moved, labeler.aux, preds, grasps, auxv)
    ev["subtasks"] = L.assemble_subtasks(ev["events"], set(lab["canonical_implicit"]))
    same = {k: ev[k] == stored[k] for k in ("T", "success", "success_any", "pred_first_true", "pred_done", "events", "subtasks")}
    same["grasps"] = {o: [list(r) for r in v] for o, v in ev["grasps"].items()} == stored["grasps"]
    # rule inputs recomputed here must give the labeler's grasp flag
    pad, con, lif = (np.array(rec[k], bool).reshape(T, nm) for k in ("pad", "contact", "lifted"))
    dist = np.array(rec["dist"], float).reshape(T, nm)
    closed = np.array(rec["closed"], bool)[:, None]
    mine = pad | (lif & ((dist < L.NEAR_EEF_M) | (closed & (dist < L.HELD_EEF_M)) | con))
    same["grasp_flag_reimplemented"] = bool((mine == grasps).all())
    out = C.CACHE / sig_dir / f"{suite}__{task}__{key}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"suite": suite, "task": task, "demo": key, "goal": labeler.goal, "moved": labeler.moved, "aux": labeler.aux,
            "canonical_implicit": lab["canonical_implicit"], "xml_reset": lab["xml_reset"], "events": ev["events"],
            "subtasks": ev["subtasks"], "pred_first_true": ev["pred_first_true"], "pred_done": ev["pred_done"],
            "grasp_runs": ev["grasps"], "art_joints": {n: v[1] for n, v in art_joints.items()},
            "constants": {k: getattr(L, k) for k in ("MIN_GRASP_STEPS", "MERGE_GAP", "LIFT_M", "NEAR_EEF_M", "HELD_EEF_M",
                                                     "GRIPPER_OPEN_M")}}
    np.savez_compressed(out, preds=preds, grasps=grasps, aux=auxv, pad=pad, contact=con, lifted=lif, dist=dist,
                        dz=np.array(rec["dz"], float).reshape(T, nm), width=np.array(rec["width"]),
                        eef=np.array(rec["eef"]), actions=data[key]["actions"][()],
                        gripper_states=data[key]["obs/gripper_states"][()],
                        **{f"qpos__{n}": np.array(v) for n, v in rec["qpos"].items()},
                        meta=np.array(json.dumps(meta)))
    env.close()
    return {"suite": suite, "task": task, "demo": key, "T": T, "same_as_stored": same, "file": str(out.relative_to(C.HERE))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[], help="more demos as suite/task/demo_N")
    ap.add_argument("--only_extra", action="store_true", help="skip the built-in figure demos")
    ap.add_argument("--extra_file", default=None, help="file with one suite/task/demo_N per line")
    ap.add_argument("--tag", default="", help="write cache/signals_<tag>/ and cache/rerun_check_<tag>.json instead")
    args = ap.parse_args()
    extra = list(args.extra)
    if args.extra_file:
        extra += [ln.strip() for ln in open(args.extra_file) if ln.strip()]
    sig_dir = f"signals_{args.tag}" if args.tag else "signals"
    specs = ([] if args.only_extra else DEMOS) + [tuple(s.split("/")) for s in extra]
    specs = [(*s, sig_dir) for s in specs]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(len(specs), 32)) as pool:
        res = pool.map(run_demo, specs)
    path = C.CACHE / (f"rerun_check_{args.tag}.json" if args.tag else "rerun_check.json")
    old = json.loads(path.read_text()) if path.exists() else {}
    for r in res:
        old[f"{r['suite']}/{r['task']}/{r['demo']}"] = r
        ok = all(v for v in r["same_as_stored"].values())
        if not ok or not args.tag:
            print(("OK  " if ok else "DIFF"), r["suite"], r["task"][:60], r["demo"], r["T"],
                  "" if ok else r["same_as_stored"], flush=True)
    path.write_text(json.dumps(old, indent=1))
    print(f"{len(res)} demos in {time.time() - t0:.0f}s; all same as stored: "
          f"{all(all(v for v in r['same_as_stored'].values()) for r in res)}")


if __name__ == "__main__":
    main()
