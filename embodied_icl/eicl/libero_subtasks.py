"""Subtask boundaries for LIBERO demos, computed from the recorded simulator states.

For every demo in a raw LIBERO HDF5 file, the simulator is set to each recorded state (no action replay, so
the known MuJoCo replay divergence does not matter). At every step we evaluate each BDDL goal predicate
and check whether the gripper finger pads grasp each object that an On/In goal predicate moves.

Subtasks, in order of completion:
  * On/In(X, Y): "grasp X" ends when the grasp that leads to the placement starts,
                 "place X <rel> Y" ends when the predicate becomes true and stays true.
  * any other goal predicate (Open, Close, TurnOn, TurnOff, ...): one subtask that ends when it becomes
    true and stays true.
  * implicit steps: goals do not always list every step (e.g. "open the top drawer and put the bowl inside"
    only has In(bowl, top_region)). Every articulated region and switch in the scene is tracked with
    LIBERO's own Open/TurnOn predicates. A change between the first and the last step that is not covered by
    a goal predicate becomes a subtask ending when the new value settles, if it settles before the goal is
    reached and appears in at least 60% of the task's successful demos.

A grasp is both finger pads touching the object, or the object lifted more than 2 cm and either touching any
gripper geom, within 12 cm of the end effector, or within 25 cm with the gripper closed (some grasps touch the
object with one pad only, a handle grasp keeps the object's origin far from the gripper, and some objects never
report finger contacts). Grasp runs closer than 10 steps are merged.

`StepLabeler` only reads the simulator, so the same code can label regenerated or policy rollouts.

Usage:
  source embodied_icl/env.sh
  $PY -m eicl.libero_subtasks --suites libero_goal libero_10 --max_tasks 2 --max_demos 3 \
      --out $EICL_ROOT/outputs/subtasks/libero_raw --sheets 2
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np

PLACE_PREDICATES = ("on", "in")
AUX_PREDICATES = ("open", "turnon")  # tracked for every region/switch to catch implicit steps
COVERS = {"open": "open", "close": "open", "turnon": "turnon", "turnoff": "turnon"}
MIN_GRASP_STEPS = 3
MERGE_GAP = 10
LIFT_M = 0.02
NEAR_EEF_M = 0.12
HELD_EEF_M = 0.25
GRIPPER_OPEN_M = 0.07  # sum of the two Panda finger joint positions; fully open is about 0.08


class StepLabeler:
    """Reads goal predicates, grasp flags and implicit articulation states from a LIBERO problem env."""

    def __init__(self, inner_env):
        self.env = inner_env
        self.goal = [list(s) for s in inner_env.parsed_problem["goal_state"]]
        self.moved = sorted({s[1] for s in self.goal if s[0].lower() in PLACE_PREDICATES and s[1] in inner_env.objects_dict})
        self.robot = inner_env.robots[0]
        self.gripper = self.robot.gripper
        covered = [(COVERS.get(s[0].lower()), s[1]) for s in self.goal]

        def is_covered(pred, name):
            # Same predicate family on the same fixture or one of its regions, e.g. a goal on
            # "microwave_1" covers "microwave_1_heating_region" and vice versa.
            return any(p == pred and (n == name or name.startswith(n + "_") or n.startswith(name + "_"))
                       for p, n in covered)

        names = list(inner_env.object_states_dict)
        # A fixture with region entries (e.g. a cabinet with top/middle/bottom drawers) is tracked per region.
        names = [n for n in names if not any(m != n and m.startswith(n + "_") for m in names)]
        self.aux = []
        for name in names:
            for pred in AUX_PREDICATES:
                if is_covered(pred, name):
                    continue
                try:
                    inner_env._eval_predicate([pred, name])
                except Exception:
                    continue
                self.aux.append([pred, name])
        self.z0 = None

    def reset(self):
        """Call after the simulator is set to the first state of an episode."""
        self.z0 = {o: float(self._obj_pos(o)[2]) for o in self.moved}

    def _obj_pos(self, name):
        return self.env.sim.data.body_xpos[self.env.obj_body_id[name]]

    def __call__(self) -> tuple[list[bool], list[bool], list[bool]]:
        env = self.env
        preds = [bool(env._eval_predicate(s)) for s in self.goal]
        eef = env.sim.data.site_xpos[self.robot.eef_site_id]
        grasps = []
        for o in self.moved:
            obj = env.objects_dict[o]
            if env._check_grasp(self.gripper, obj):
                grasps.append(True)
                continue
            pos = self._obj_pos(o)
            lifted = pos[2] - self.z0[o] > LIFT_M
            # Handle grasps (e.g. a frying pan) can touch the object with one pad only and keep the
            # object's body origin far from the gripper, and some objects (e.g. the LIBERO-90 butter) never
            # report finger contacts. So a lifted object also counts as grasped if it touches any gripper geom,
            # or if the gripper is closed and the object is within 25 cm of the end effector.
            q = env.sim.data.qpos[self.robot._ref_gripper_joint_pos_indexes]
            closed = float(np.abs(q).sum()) < GRIPPER_OPEN_M
            dist = float(np.linalg.norm(pos - eef))
            grasps.append(bool(lifted and (dist < NEAR_EEF_M or (closed and dist < HELD_EEF_M)
                                           or env.check_contact(self.gripper, obj))))
        aux = []
        for s in self.aux:
            try:
                aux.append(bool(env._eval_predicate(s)))
            except Exception:
                aux.append(False)
        return preds, grasps, aux


def _settled_time(flags: np.ndarray) -> int | None:
    """First step from which the flag stays true until the end, or None if it is false at the end."""
    if not flags[-1]:
        return None
    false_idx = np.flatnonzero(~flags)
    return 0 if false_idx.size == 0 else int(false_idx[-1] + 1)


def _intervals(flags: np.ndarray, min_len: int, merge_gap: int = MERGE_GAP) -> list[list[int]]:
    """Runs of True as [start, end) pairs. Runs separated by at most merge_gap steps are merged,
    then runs shorter than min_len are dropped."""
    runs, start = [], None
    for t, f in enumerate(flags):
        if f and start is None:
            start = t
        elif not f and start is not None:
            runs.append([start, t])
            start = None
    if start is not None:
        runs.append([start, len(flags)])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [r for r in merged if r[1] - r[0] >= min_len]


def demo_events(goal: list[list[str]], moved: list[str], aux: list[list[str]],
                preds: np.ndarray, grasps: np.ndarray, auxv: np.ndarray) -> dict:
    """preds [T, P], grasps [T, len(moved)], auxv [T, len(aux)] (bool) -> per-demo events.

    `success` means every goal predicate holds at the last recorded state. Some demos reach the goal and then
    lose it (e.g. a bowl that slides off the cabinet top after release); for those `success_any` is true and
    a predicate that is false at the end is taken as done when the run of steps that contains the first
    all-goals-true step began. Predicates already true at the first step make no subtask.

    Implicit events are kept only if they settle before the last goal predicate does; changes after the goal
    is reached (e.g. closing a drawer that did not need closing) are not needed for success."""
    T = preds.shape[0]
    all_true = np.flatnonzero(preds.all(axis=1))
    t_all = int(all_true[0]) if all_true.size else None
    done = []
    for i in range(len(goal)):
        d = _settled_time(preds[:, i])
        if d is None and t_all is not None:
            d = t_all
            while d > 0 and preds[d - 1, i]:
                d -= 1
        done.append(d)
    first = [int(np.argmax(preds[:, i])) if preds[:, i].any() else None for i in range(len(goal))]
    grasp_runs = {o: _intervals(grasps[:, j], MIN_GRASP_STEPS) for j, o in enumerate(moved)}

    events = []  # [end_step, name, source]
    for i, s in enumerate(goal):
        if done[i] is None or done[i] == 0:
            continue
        if s[0].lower() in PLACE_PREDICATES and s[1] in grasp_runs:
            runs = [r for r in grasp_runs[s[1]] if r[0] < done[i]]
            if runs:
                events.append([runs[-1][0], f"grasp {s[1]}", "grasp"])
        events.append([done[i], " ".join(s), "goal"])
    last_goal = max((d for d in done if d is not None), default=T)
    for j, (pred, name) in enumerate(aux):
        v = auxv[:, j]
        if v[0] == v[-1]:
            continue
        t = _settled_time(v if v[-1] else ~v)
        if t >= last_goal:
            continue
        label = {"open": ("open", "close"), "turnon": ("turnon", "turnoff")}[pred][0 if v[-1] else 1]
        events.append([t, f"{label} {name}", "implicit"])
    events.sort(key=lambda e: e[0])
    return {
        "T": T,
        "success": bool(preds[-1].all()),
        "success_any": t_all is not None,
        "pred_first_true": first,
        "pred_done": done,
        "grasps": grasp_runs,
        "events": events,
    }


def assemble_subtasks(events: list[list], keep_implicit: set[str]) -> list[dict]:
    """Consecutive subtasks from events; implicit events not in keep_implicit are dropped."""
    subtasks, start = [], 0
    for end, name, source in events:
        if source == "implicit" and name not in keep_implicit:
            continue
        end = max(end, start)
        subtasks.append({"name": name, "start": start, "end": end, "source": source})
        start = end
    return subtasks


def canonical_implicit(demos: dict, min_frac: float = 0.6) -> list[str]:
    """Implicit events present in at least min_frac of the successful demos of a task. This drops incidental
    changes, e.g. a drawer bumped half-closed while grasping the bowl inside it."""
    ok = [d for d in demos.values() if d["success_any"]]
    counts = {}
    for d in ok:
        for name in {e[1] for e in d["events"] if e[2] == "implicit"}:
            counts[name] = counts.get(name, 0) + 1
    return sorted(n for n, c in counts.items() if ok and c >= min_frac * len(ok))


def progress_from_subtasks(T: int, subtasks: list[dict]) -> np.ndarray:
    """Global progress in [0, 1]; phase inside a subtask is time-normalized (valid for successful demos only)."""
    p = np.zeros(T, dtype=np.float32)
    M = len(subtasks)
    if M == 0:
        return p
    for k, st in enumerate(subtasks):
        s, e = st["start"], st["end"]
        if e > s:
            p[s:e] = (k + (np.arange(s, e) - s) / (e - s)) / M
    p[subtasks[-1]["end"]:] = 1.0
    return p


def _bddl_path(h5_attrs, suite: str, task_name: str) -> pathlib.Path:
    root = pathlib.Path(os.environ["LIBERO_ROOT"])
    rel = h5_attrs.get("bddl_file_name")
    if rel:
        p = root / (rel.decode() if isinstance(rel, bytes) else rel)
        if p.exists():
            return p
    return root / "libero/libero/bddl_files" / suite / f"{task_name}.bddl"


def remap_model_xml(xml: str) -> str:
    """Point the asset paths of a recorded demo XML (collected on another machine) at the local robosuite and
    LIBERO checkouts. LIBERO assets were recorded under a directory named `chiliocosm`."""
    import re

    from libero.libero.utils.utils import postprocess_model_xml

    xml = postprocess_model_xml(xml, {})  # robosuite assets
    root = str(pathlib.Path(os.environ["LIBERO_ROOT"]) / "libero/libero")

    def fix(m):
        path = m.group(1)
        if "/chiliocosm/" in path:
            path = root + "/" + path.split("/chiliocosm/", 1)[1]
        elif "/libero/libero/" in path:
            path = root + "/" + path.rsplit("/libero/libero/", 1)[1]
        return f'file="{path}"'

    return re.sub(r'file="([^"]+)"', fix, xml)


def label_task(args: tuple) -> dict:
    try:
        return _label_task(*args)
    except Exception as e:  # report and keep the pool running
        import traceback

        return {"task": pathlib.Path(args[0]).name, "error": f"{type(e).__name__}: {str(e)[:300]}",
                "trace": traceback.format_exc()[-1500:]}


def _make_env(bddl):
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_offscreen_renderer=False)
    env.seed(0)
    env.reset()
    return env


def _label_task(h5_path, suite, out_dir, max_demos, sheets) -> dict:
    import h5py

    task_name = pathlib.Path(h5_path).name.removesuffix("_demo.hdf5")
    out_path = pathlib.Path(out_dir) / suite / f"{task_name}.json"
    if out_path.exists():
        return {"task": task_name, "skipped": True}
    t0 = time.time()
    f = h5py.File(h5_path, "r")
    data = f["data"]
    bddl = _bddl_path(data.attrs, suite, task_name)
    env = _make_env(bddl)
    labeler = StepLabeler(env.env)

    keys = sorted(data.keys(), key=lambda k: int(k.split("_")[1]))[: max_demos or None]
    demos = {}
    # Static fixtures (racks, shelves, cabinets) have no joints, so their poses are not in the flattened state;
    # they come from the model. Reset from each demo's own model XML, or fixture-dependent predicates are
    # evaluated against whatever placement env.reset() sampled. Some recorded XMLs use object names that the
    # current BDDL renamed (e.g. salad_dressing_1 -> new_salad_dressing_1); for those tasks we fall back to the
    # BDDL model with a fixed seed and record xml_reset = False.
    xml_reset = True
    for key in keys:
        if xml_reset:
            try:
                env.env.reset_from_xml_string(remap_model_xml(data[key].attrs["model_file"]))
            except Exception:
                xml_reset = False
                env.close()
                env = _make_env(bddl)
                labeler = StepLabeler(env.env)
        sim = env.env.sim
        sim.reset()
        states = data[key]["states"][()]
        preds, grasps, auxv = [], [], []
        for t, st in enumerate(states):
            sim.set_state_from_flattened(st)
            sim.forward()
            if t == 0:
                labeler.reset()
            p, g, a = labeler()
            preds.append(p)
            grasps.append(g)
            auxv.append(a)
        T = len(states)
        demos[key] = demo_events(labeler.goal, labeler.moved, labeler.aux, np.array(preds, bool),
                                 np.array(grasps, bool).reshape(T, len(labeler.moved)),
                                 np.array(auxv, bool).reshape(T, len(labeler.aux)))
    implicit = canonical_implicit(demos)
    for d in demos.values():
        d["subtasks"] = assemble_subtasks(d["events"], set(implicit))
    result = {
        "task": task_name,
        "suite": suite,
        "bddl": str(bddl),
        "language": data.attrs.get("problem_info") and json.loads(data.attrs["problem_info"]).get("language_instruction"),
        "goal_predicates": labeler.goal,
        "moved_objects": labeler.moved,
        "tracked_implicit": labeler.aux,
        "canonical_implicit": implicit,
        "xml_reset": xml_reset,
        "demos": demos,
        "seconds": round(time.time() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result))
    if sheets:
        write_sheets(data, demos, keys[:sheets], pathlib.Path(out_dir) / "sheets" / suite / task_name)
    env.close()
    return {"task": task_name, "xml_reset": xml_reset, "demos": len(demos),
            "success": sum(d["success"] for d in demos.values()),
            "success_any": sum(d["success_any"] for d in demos.values()),
            "subtasks": sorted({len(d["subtasks"]) for d in demos.values()}), "seconds": result["seconds"]}


def write_sheets(data, demos: dict, keys: list[str], out_prefix: pathlib.Path):
    """One PNG per demo: the agentview frame at the start and at the end of every subtask."""
    from PIL import Image, ImageDraw

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for key in keys:
        frames = data[key]["obs"]["agentview_rgb"]
        lab = demos[key]
        marks = [(0, "start")] + [(min(st["end"], lab["T"] - 1), st["name"]) for st in lab["subtasks"]]
        tiles = []
        for t, name in marks:
            img = Image.fromarray(np.ascontiguousarray(frames[t][::-1, ::-1])).resize((256, 256))
            canvas = Image.new("RGB", (256, 290), "white")
            canvas.paste(img, (0, 0))
            ImageDraw.Draw(canvas).text((4, 258), f"t={t} {name}"[:40], fill="black")
            tiles.append(canvas)
        sheet = Image.new("RGB", (256 * len(tiles), 290), "white")
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (256 * i, 0))
        sheet.save(f"{out_prefix}_{key}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"])
    ap.add_argument("--raw_dir", default=os.environ.get("LIBERO_RAW_HDF5"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_tasks", type=int, default=0)
    ap.add_argument("--max_demos", type=int, default=0)
    ap.add_argument("--sheets", type=int, default=0, help="contact sheets for the first N demos of each task")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    jobs = []
    for suite in args.suites:
        files = sorted(pathlib.Path(args.raw_dir, suite).glob("*_demo.hdf5"))[: args.max_tasks or None]
        jobs += [(str(p), suite, args.out, args.max_demos, args.sheets) for p in files]
    print(f"{len(jobs)} task files, {args.workers} workers", flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        for r in pool.imap_unordered(label_task, jobs):
            print(json.dumps(r), flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
