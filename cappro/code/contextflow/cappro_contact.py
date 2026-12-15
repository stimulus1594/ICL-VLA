"""First gripper contact in the raw LIBERO demos of the single-subtask training tasks (cappro GOAL.md 5.2).

The subtask labels give these three LIBERO-Goal tasks one subtask each. CapPro needs at least two phases, so they
are split at the first contact of the robot's gripper with the object of the goal predicate:
  open the middle drawer of the cabinet   wooden_cabinet_1 (the drawer handle is part of it)
  push the plate to the front of the stove plate_1
  turn on the stove                         flat_stove_1 (the knob is part of it)
Like embodied_icl's labeler (eicl.libero_subtasks, imported read-only), the simulator is set to every recorded state
of the raw demo (no action replay) and robosuite's check_contact(gripper, object) is evaluated. The phase "approach"
is [0, first contact), "complete" is [first contact, end]; boundaries are normalised by the raw length T
(cappro_phases). Output: $CP/data/phases/first_contact.json.

  source $CP/env.sh; cd $CP/code
  LIBERO_ROOT=$SHARED_ROOT/libero/LIBERO python -m contextflow.cappro_contact
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import pathlib
import time

CP_ROOT = os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro")
SHARED_ROOT = os.environ.get("SHARED_ROOT", "/high_perf_store3/users/fuhu/shared")
RAW = pathlib.Path(SHARED_ROOT) / "datasets" / "libero_original_hdf5"
OUT = pathlib.Path(CP_ROOT) / "data" / "phases" / "first_contact.json"
CONTACT_OBJECT = {
    "open_the_middle_drawer_of_the_cabinet": "wooden_cabinet_1",
    "push_the_plate_to_the_front_of_the_stove": "plate_1",
    "turn_on_the_stove": "flat_stove_1",
}
SUITE = "libero_goal"


def first_contacts(task: str) -> dict:
    import h5py

    from eicl import libero_subtasks as ls

    t0 = time.time()
    h5 = RAW / SUITE / f"{task}_demo.hdf5"
    f = h5py.File(h5, "r")
    data = f["data"]
    bddl = ls._bddl_path(data.attrs, SUITE, task)
    env = ls._make_env(bddl)
    keys = sorted(data.keys(), key=lambda k: int(k.split("_")[1]))
    out = {}
    for key in keys:
        env.env.reset_from_xml_string(ls.remap_model_xml(data[key].attrs["model_file"]))
        inner = env.env
        sim = inner.sim
        sim.reset()
        gripper, obj = inner.robots[0].gripper, inner.get_object(CONTACT_OBJECT[task])
        states = data[key]["states"][()]
        first = None
        for t, st in enumerate(states):
            sim.set_state_from_flattened(st)
            sim.forward()
            if inner.check_contact(gripper, obj):
                first = t
                break
        out[key] = {"T": int(len(states)), "first_contact": first}
    env.close()
    return {"task": task, "object": CONTACT_OBJECT[task], "demos": out, "seconds": round(time.time() - t0, 1)}


def main() -> None:
    os.environ.setdefault("LIBERO_ROOT", f"{SHARED_ROOT}/libero/LIBERO")
    with mp.get_context("spawn").Pool(len(CONTACT_OBJECT)) as pool:
        res = pool.map(first_contacts, list(CONTACT_OBJECT))
    out = {"suite": SUITE, "raw_hdf5": str(RAW / SUITE), "rule": "first step t whose recorded state has "
           "check_contact(robot gripper, object) (robosuite), states set with set_state_from_flattened (no replay)",
           "tasks": {r["task"]: r for r in res}, "time_utc": time.strftime("%F %T", time.gmtime())}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    for r in res:
        fc = [d["first_contact"] for d in r["demos"].values()]
        rel = [d["first_contact"] / d["T"] for d in r["demos"].values() if d["first_contact"] is not None]
        print(f"{r['task']}: {len(fc)} demos, {sum(x is None for x in fc)} without contact, first contact at "
              f"{min(rel):.2f}-{max(rel):.2f} of T (median {sorted(rel)[len(rel) // 2]:.2f}), {r['seconds']}s")


if __name__ == "__main__":
    main()
