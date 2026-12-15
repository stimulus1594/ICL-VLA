"""Check the grasp rule of the subtask labeler on all 6,500 LIBERO demos.

The rule (embodied_icl/eicl/libero_subtasks.py, StepLabeler.__call__), per step and moved object:
    grasp = pad or (lifted and (near or (closed and within_25cm) or touching))
      pad          both Panda finger pads touch the object (robosuite _check_grasp)
      lifted       object origin more than 2 cm above its height at step 0
      near         object origin within 12 cm of the end-effector site
      closed       finger joint positions sum to less than 7 cm (fully open is about 8 cm)
      within_25cm  object origin within 25 cm of the end-effector site
      touching     any gripper geom touches the object (robosuite check_contact)
Grasp runs are true stretches merged across gaps of at most 10 steps; runs shorter than 3 steps are dropped.
"grasp X" ends at the start of the last run that starts before the On/In predicate on X is done.

record:  re-run the labeler on every demo exactly as _label_task does (one env per task, the demo's own model XML),
         keep every input of the rule plus object and end-effector positions, and check the re-run against the
         stored labels.  -> cache/grasp_full/<suite>__<task>.npz
analyze: (1) which branch of the rule decides each labelled boundary; (2) which objects never report pad contact;
         (3) an independent check that does not use contacts: after the boundary, does the object move rigidly with
         the hand while the gripper command stays closed; (4) the gaps between grasp runs, held vs released;
         (5) the same metrics for variants of the rule.  -> cache/grasp_rule_check.json

  cd /high_perf_store3/users/fuhu/zero-wam && source embodied_icl/env.sh
  MUJOCO_GL=osmesa PYTHONDONTWRITEBYTECODE=1 $PY reports/libero_subtask_labels_20261203/src/grasp_rule_check.py record
  PYTHONDONTWRITEBYTECODE=1 $PY reports/libero_subtask_labels_20261203/src/grasp_rule_check.py analyze
"""

from __future__ import annotations

import collections
import json
import multiprocessing as mp
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUT = C.CACHE / "grasp_full"


# ------------------------------------------------------------------------------------------------ record
def record_task(st: tuple[str, str]) -> dict:
    suite, task = st
    try:
        return _record_task(suite, task)
    except Exception as e:  # keep the pool running
        import traceback

        return {"suite": suite, "task": task, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}


def _record_task(suite: str, task: str) -> dict:
    import h5py

    from eicl import libero_subtasks as L

    lab = C.label(suite, task)
    f = h5py.File(C.h5_path(suite, task), "r")
    data = f["data"]
    bddl = L._bddl_path(data.attrs, suite, task)
    env = L._make_env(bddl)
    labeler = L.StepLabeler(env.env)
    keys = C.demo_keys(lab["demos"])
    arrays, same = {}, {}
    xml_reset = True
    for key in keys:  # same sequence of resets as _label_task
        if xml_reset:
            try:
                env.env.reset_from_xml_string(L.remap_model_xml(data[key].attrs["model_file"]))
            except Exception:
                xml_reset = False
                env.close()
                env = L._make_env(bddl)
                labeler = L.StepLabeler(env.env)
        e = env.env
        sim = e.sim
        sim.reset()
        states = data[key]["states"][()]
        T, M = len(states), len(labeler.moved)
        preds = np.zeros((T, len(labeler.goal)), bool)
        grasps = np.zeros((T, M), bool)
        auxv = np.zeros((T, len(labeler.aux)), bool)
        pad = np.zeros((T, M), bool)
        touch = np.zeros((T, M), bool)
        dz = np.zeros((T, M), np.float32)
        dist = np.zeros((T, M), np.float32)
        obj = np.zeros((T, M, 3), np.float32)
        eef = np.zeros((T, 3), np.float32)
        width = np.zeros(T, np.float32)
        for t, s in enumerate(states):
            sim.set_state_from_flattened(s)
            sim.forward()
            if t == 0:
                labeler.reset()
            p, g, a = labeler()
            preds[t], grasps[t], auxv[t] = p, g, a
            ee = sim.data.site_xpos[labeler.robot.eef_site_id]
            eef[t] = ee
            width[t] = float(np.abs(sim.data.qpos[labeler.robot._ref_gripper_joint_pos_indexes]).sum())
            for j, o in enumerate(labeler.moved):
                ob = e.objects_dict[o]
                pos = labeler._obj_pos(o)
                obj[t, j] = pos
                pad[t, j] = e._check_grasp(labeler.gripper, ob)
                touch[t, j] = e.check_contact(labeler.gripper, ob)
                dz[t, j] = pos[2] - labeler.z0[o]
                dist[t, j] = np.linalg.norm(pos - ee)
        ev = L.demo_events(labeler.goal, labeler.moved, labeler.aux, preds, grasps, auxv)
        ev["subtasks"] = L.assemble_subtasks(ev["events"], set(lab["canonical_implicit"]))
        stored = lab["demos"][key]
        same[key] = all(ev[k] == stored[k] for k in ("T", "success", "success_any", "pred_first_true", "pred_done",
                                                     "events", "subtasks")) and \
            {o: [list(r) for r in v] for o, v in ev["grasps"].items()} == stored["grasps"]
        # the grasp flag rebuilt from the recorded inputs must equal the labeler's flag
        closed = width < L.GRIPPER_OPEN_M
        mine = pad | ((dz > L.LIFT_M) & ((dist < L.NEAR_EEF_M) | (closed[:, None] & (dist < L.HELD_EEF_M)) | touch))
        same[key] = same[key] and bool((mine == grasps).all())
        cmd = np.asarray(data[key]["actions"][:, 6]) > 0
        for name, arr in (("preds", preds), ("grasps", grasps), ("aux", auxv), ("pad", pad), ("touch", touch),
                          ("dz", dz), ("dist", dist), ("obj", obj), ("eef", eef), ("width", width), ("cmd", cmd)):
            arrays[f"{key}__{name}"] = arr
    contact_geoms = {o: list(env.env.objects_dict[o].contact_geoms) for o in labeler.moved}
    meta = {"suite": suite, "task": task, "goal": labeler.goal, "moved": labeler.moved, "aux": labeler.aux,
            "canonical_implicit": lab["canonical_implicit"], "xml_reset": xml_reset, "demos": keys, "same": same,
            "contact_geoms": contact_geoms,
            "pad_geoms": [labeler.gripper.important_geoms["left_fingerpad"], labeler.gripper.important_geoms["right_fingerpad"]]}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{suite}__{task}.npz", meta=np.array(json.dumps(meta)), **arrays)
    env.close()
    return {"suite": suite, "task": task, "demos": len(keys), "same": sum(same.values()), "xml_reset": xml_reset}


def record():
    t0 = time.time()
    todo = [st for st in C.tasks() if not (OUT / f"{st[0]}__{st[1]}.npz").exists()]
    print(f"{len(todo)} tasks to record", flush=True)
    with mp.get_context("spawn").Pool(48) as pool:
        for r in pool.imap_unordered(record_task, todo):
            print(json.dumps(r), flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ analyze
LIFT, NEAR, HELD, OPEN_W = 0.02, 0.12, 0.25, 0.07
CARRY_MOVE, CARRY_DRIFT, CARRY_START = 0.03, 0.025, 5  # m, m, steps


def load_task(suite: str, task: str) -> tuple[dict, dict]:
    z = np.load(OUT / f"{suite}__{task}.npz")
    meta = json.loads(str(z["meta"]))
    demos = {}
    for k in meta["demos"]:
        demos[k] = {n: z[f"{k}__{n}"] for n in ("preds", "grasps", "aux", "pad", "touch", "dz", "dist", "obj", "eef",
                                                "width", "cmd")}
    return meta, demos


def runs_of(flags: np.ndarray) -> list[tuple[int, int]]:
    out, s = [], None
    for t, v in enumerate(flags):
        if v and s is None:
            s = t
        elif not v and s is not None:
            out.append((s, t))
            s = None
    if s is not None:
        out.append((s, len(flags)))
    return out


def rule(d: dict, variant: str) -> np.ndarray:
    pad, touch, dz, dist = d["pad"], d["touch"], d["dz"], d["dist"]
    closed = (d["width"] < OPEN_W)[:, None]
    if variant == "pad_only":
        return pad.copy()
    if variant == "current":
        return pad | ((dz > LIFT) & ((dist < NEAR) | (closed & (dist < HELD)) | touch))
    if variant == "closed_fallback":  # the fallback needs closed fingers
        return pad | ((dz > LIFT) & closed & ((dist < HELD) | touch))
    if variant == "closed_fallback_lift1cm":
        return pad | ((dz > 0.01) & closed & ((dist < HELD) | touch))
    # the fallback needs the gripper command closed and the fingers stopped on something (not closed on nothing)
    on_obj = (d["cmd"] & (d["width"] > 0.01) & (d["width"] < OPEN_W))[:, None]
    if variant == "holding_fallback":
        return pad | ((dz > LIFT) & on_obj & ((dist < HELD) | touch))
    if variant == "holding_fallback_lift1cm":
        return pad | ((dz > 0.01) & on_obj & ((dist < HELD) | touch))
    raise ValueError(variant)


def merge_held(subtasks: list[dict], grasps: dict, cmd: np.ndarray) -> list[dict]:
    """CapPro's correction (cappro/code/contextflow/cappro_phases.py merge_held_grasp_runs)."""
    subs = [dict(s) for s in subtasks]
    for k, s in enumerate(subs[:-1]):
        if s["source"] != "grasp":
            continue
        rr = [r for r in grasps.get(s["name"].split()[1], []) if r[0] <= s["end"]]
        j = next((i for i, r in enumerate(rr) if r[0] == s["end"]), None)
        if j is None:
            continue
        while j > 0 and rr[j - 1][0] >= s["start"] and cmd[rr[j - 1][1]: rr[j][0] + 1].all():
            j -= 1
        if rr[j][0] != s["end"]:
            s["end"] = subs[k + 1]["start"] = int(rr[j][0])
    return subs


def carried(d: dict, j: int, e: int, end: int) -> tuple[bool, str]:
    """Contact-free check of a grasp boundary: the gripper command closes within CARRY_START steps, and before it opens
    again (or the placement is done) there is a stretch in which the object moves at least CARRY_MOVE while its offset
    from the end effector changes by at most CARRY_DRIFT (re-anchored when the object shifts in the fingers)."""
    cmd, obj, eef = d["cmd"], d["obj"][:, j], d["eef"]
    t0 = next((t for t in range(e, min(e + CARRY_START + 1, len(cmd))) if cmd[t]), None)
    if t0 is None:
        return False, "gripper command open at the boundary"
    t1 = next((t for t in range(t0, end + 1) if not cmd[t]), end + 1)
    if t1 - t0 < 2:
        return False, "gripper command reopens right away"
    rel = obj[t0:t1] - eef[t0:t1]
    pos = obj[t0:t1]
    a = 0
    for t in range(1, len(rel)):
        if np.linalg.norm(rel[t] - rel[a]) > CARRY_DRIFT:
            a = t
        elif np.linalg.norm(pos[t] - pos[a]) >= CARRY_MOVE:
            return True, "carried"
    if np.linalg.norm(pos - pos[0], axis=1).max() < CARRY_MOVE:
        return False, "object does not move while the gripper is closed"
    return False, "object moves but not with the hand"


def fingers_stop(width: np.ndarray, cmd: np.ndarray, start: int) -> int | None:
    c = next((t for t in range(max(start, 0), len(cmd)) if cmd[t] and (t == 0 or not cmd[t - 1])), None)
    if c is None:
        return None
    dw = np.abs(np.diff(width[c:]))
    return next((c + i for i in range(2, len(dw)) if dw[i] < 1e-3), None)


def obj_type(name: str) -> str:
    return re.sub(r"_\d+$", "", name)


def analyze():
    from eicl import libero_subtasks as L

    variants = ["pad_only", "current", "closed_fallback", "closed_fallback_lift1cm", "holding_fallback",
                "holding_fallback_lift1cm"]
    issues = json.loads((C.HERE / "numbers.json").read_text())["issues"]["lists"]
    known = {k: {tuple(x) for x in v} for k, v in issues.items()}
    reproduced, demos_total = 0, 0
    branch = collections.Counter()
    branch_by_type = collections.defaultdict(collections.Counter)
    pad_by_type = collections.defaultdict(lambda: [0, 0])  # [grasp subtasks, with pad contact during the hold]
    carry = collections.Counter()
    carry_known = collections.defaultdict(collections.Counter)
    carry_examples = collections.defaultdict(list)
    gaps = {"held": [], "released": []}
    contact_geoms = {}
    names_v = variants + [v + "+merge" for v in variants]
    per_variant = {v: collections.Counter() for v in names_v}
    seqs = {v: collections.defaultdict(collections.Counter) for v in names_v}
    for suite, task in C.tasks():
        meta, demos = load_task(suite, task)
        lab = C.label(suite, task)
        for o, g in meta["contact_geoms"].items():
            contact_geoms.setdefault(obj_type(o), len(g))
        for k, d in demos.items():
            demos_total += 1
            reproduced += meta["same"][k]
            T = len(d["cmd"])
            stored = lab["demos"][k]
            # gaps between raw flag runs of the current rule, split by whether the command stayed closed
            for j in range(len(meta["moved"])):
                rr = runs_of(d["grasps"][:, j])
                for a, b in zip(rr, rr[1:]):
                    g0, g1 = a[1], b[0]
                    gaps["held" if d["cmd"][g0:g1 + 1].all() else "released"].append(g1 - g0)
            # labelled boundaries (current rule): branch, pad availability, contact-free check
            subs = stored["subtasks"]
            for i, s in enumerate(subs):
                if s["source"] != "grasp":
                    continue
                o = s["name"].split()[1]
                j = meta["moved"].index(o)
                e = s["end"]
                place = next((x for x in subs[i + 1:] if x["source"] == "goal" and x["name"].split()[1] == o), None)
                end = (place["end"] if place else T - 1)
                end = min(end, T - 1)
                closed_e = d["width"][e] < OPEN_W
                if d["pad"][e, j]:
                    b = "pad"
                elif d["dz"][e, j] > LIFT and d["dist"][e, j] < NEAR:
                    b = "lifted+near_12cm" + ("" if closed_e else " (fingers open)")
                elif d["dz"][e, j] > LIFT and closed_e and d["dist"][e, j] < HELD:
                    b = "lifted+closed+25cm"
                else:
                    b = "lifted+touching"
                branch[b] += 1
                branch_by_type[obj_type(o)][b.split(" (")[0]] += 1
                pt = pad_by_type[obj_type(o)]
                pt[0] += 1
                pt[1] += bool(d["pad"][e:end + 1, j].any())
                ok, why = carried(d, j, e, end)
                carry[why] += 1
                if not ok:
                    key = (task, k)
                    tag = next((n for n in ("false_grasp", "split", "order", "missed_grasp", "implicit") if key in known[n]),
                               "none")
                    carry_known[why][tag] += 1
                    if len(carry_examples[why]) < 60:
                        carry_examples[why].append({"suite": suite, "task": task, "demo": k, "subtask": s["name"],
                                                    "end": e, "branch": b, "known_issue": tag})
            # variants
            for v in variants:
                g = rule(d, v)
                ev = L.demo_events(meta["goal"], meta["moved"], meta["aux"], d["preds"], g, d["aux"])
                sub_v = L.assemble_subtasks(ev["events"], set(meta["canonical_implicit"]))
                outs = [(v, sub_v), (v + "+merge", merge_held(sub_v, ev["grasps"], d["cmd"]))]
                for vv, sv in outs:
                    pv = per_variant[vv]
                    seqs[vv][task][tuple(x["name"] for x in sv)] += 1
                    names = {x["name"] for x in sv}
                    for o in meta["moved"]:
                        if task != "push_the_plate_to_the_front_of_the_stove" and f"grasp {o}" not in names:
                            pv["missed_grasp"] += 1
                    for i, s in enumerate(sv):
                        if s["source"] != "grasp":
                            continue
                        o = s["name"].split()[1]
                        j = meta["moved"].index(o)
                        e = s["end"]
                        place = next((x for x in sv[i + 1:] if x["source"] == "goal" and x["name"].split()[1] == o), None)
                        end = min(place["end"] if place else T - 1, T - 1)
                        pv["grasp_subtasks"] += 1
                        ok, why = carried(d, j, e, end)
                        pv["carried"] += ok
                        pv["not_carried: " + why] += not ok
                        stop = fingers_stop(d["width"], d["cmd"], s["start"])
                        if stop is not None:
                            pv["stop_comparable"] += 1
                            pv["within_5pct_of_fingers_stop"] += abs(e - stop) / T < 0.05
                        rr = [r for r in ev["grasps"].get(o, []) if r[0] <= e]
                        jj = next((q for q, r in enumerate(rr) if r[0] == e), None)
                        if jj and rr[jj - 1][0] >= s["start"] and d["cmd"][rr[jj - 1][1]: rr[jj][0] + 1].all():
                            pv["split_hold"] += 1
    for v, by_task in seqs.items():
        per_variant[v]["demos_off_most_common_sequence"] = sum(sum(c.values()) - c.most_common(1)[0][1]
                                                              for c in by_task.values())
        per_variant[v]["tasks_all_50_same"] = sum(len(c) == 1 for c in by_task.values())

    def q(a):
        a = np.asarray(a)
        return {"n": int(len(a)), "p50": float(np.median(a)), "p90": float(np.percentile(a, 90)),
                "max": int(a.max()), "hist_1_10": int(((a >= 1) & (a <= 10)).sum()),
                "hist_11_20": int(((a > 10) & (a <= 20)).sum()), "hist_21_50": int(((a > 20) & (a <= 50)).sum()),
                "hist_gt50": int((a > 50).sum())}

    out = {
        "rule": __doc__.split("record:")[0].strip(),
        "carry_check": {"move_m": CARRY_MOVE, "drift_m": CARRY_DRIFT, "start_steps": CARRY_START},
        "demos": demos_total, "reproduced_exactly": reproduced,
        "boundary_branch": dict(branch),
        "boundary_branch_by_object_type": {t: dict(c) for t, c in branch_by_type.items()},
        "pad_contact_by_object_type": {t: {"grasp_subtasks": n, "with_pad_contact": p} for t, (n, p) in
                                       sorted(pad_by_type.items(), key=lambda x: x[1][1] / x[1][0])},
        "object_types_never_pad": sorted(t for t, (n, p) in pad_by_type.items() if p == 0),
        "contact_geoms_count_by_type": contact_geoms,
        "carry_current": dict(carry), "carry_failures_vs_known_issues": {k: dict(v) for k, v in carry_known.items()},
        "carry_examples": carry_examples,
        "gaps_between_runs_steps": {k: q(v) for k, v in gaps.items() if v},
        "variants": {v: dict(c) for v, c in per_variant.items()},
    }
    (C.CACHE / "grasp_rule_check.json").write_text(json.dumps(out, indent=1))
    show = {k: v for k, v in out.items() if k not in ("rule", "carry_examples", "pad_contact_by_object_type",
                                                      "boundary_branch_by_object_type", "contact_geoms_count_by_type")}
    print(json.dumps(show, indent=1))
    print("pad contact by object type (lowest first):")
    for t, v in list(out["pad_contact_by_object_type"].items())[:15]:
        print(f"  {t:40s} {v['with_pad_contact']}/{v['grasp_subtasks']}  contact_geoms={contact_geoms.get(t)}")


if __name__ == "__main__":
    {"record": record, "analyze": analyze}[sys.argv[1]]()
