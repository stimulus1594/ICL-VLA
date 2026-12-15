"""Closed-loop LIBERO evaluation with every frame recorded (vlm_critic/GOAL.md 3.2).

  python -m vcrec.record_eval --rec_model b32 --rec_step 29999 --perturb none <the arguments of libero_icl.eval_libero>

Runs exactly what `python -m layout_eval --perturb none ...` runs (layout_test at tag layout_m1: the texture colour fix
and the per-trial .layout.json records) on the unchanged eval script of the model code on PYTHONPATH (pi0_check/B/code at
tag pc_b_m1, cloned to vlm_critic/A/clones/pb_code). Nothing of either is modified. On top of layout_eval's wrapper,
libero_icl.common.make_env is replaced once more by a function that wraps the env it returns (instance attributes, the
same way layout_eval does):
  - set_init_state(state): the original (layout_eval's), then a new trial record;
  - step(action): the original; after it, the frame is recorded from the observation the step returned and from the
    simulation (read only);
  - reset() / close(): finish the trial record (one file per trial); close() then calls layout_eval's close.
Every recorded value is read; the simulation, the policy and numpy's global random generator are not touched.

Frames (GOAL.md 3.2): frame 0 is the observation after the 10 settle steps, i.e. the first one the policy sees; frame i
is the observation after the i-th policy action; the last frame is the observation of the step that ended the trial.
So a successful trial has steps + 2 frames and its success frame is steps + 1 (steps as in task_XX.json), a failed one
has steps + 1 frames; a .layout.json first_step s is frame s + 1. Per frame:
  top, wrist   256 x 256, upright (the images before common.obs_to_images resizes them), stored as the JPEG bytes of
               vc.frames.unify_bytes(image, "rollout") (quality 95), one buffer per camera and trial
  state8       common.obs_to_state(obs) (eef position, axis-angle, gripper qpos)
  sim_state    env.sim.get_state().flatten() (MuJoCo time, qpos, qvel)
  preds, grasps, aux   eicl.libero_subtasks.StepLabeler() on the same simulation state (goal predicates, grasp flags of
               the objects the On/In goals move, implicit articulation states); a new StepLabeler per trial, reset() at
               frame 0 (it stores the initial heights of the lift check)
  env_done     the `done` the step returned
Per trial: the 7-d policy actions (frames 1..F-1 follow actions 0..F-2), env.sim.model.get_xml() (fixture placements are
not in the flattened state), success, success frame, model, checkpoint, instruction condition and prompts, init state,
code versions. Files: <rec_dir>/task_XX/init_YY.npz; after the task, <out_dir>/task_XX.rec.json checks every trial
against task_XX.json (init state, success, number of frames and success frame from `steps`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import socket
import subprocess
import sys
import time
import zlib

import numpy as np

from vc import frames as VF

CODE_DIR = pathlib.Path(__file__).resolve().parent.parent
FORMAT = "vc_rollout_v1"


def git_describe(path) -> str:
    try:
        r = subprocess.run(["git", "--no-optional-locks", "-C", str(path), "describe", "--tags", "--always", "--dirty"],
                           capture_output=True, text=True, timeout=60)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def sha256_16(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]


class TrialRecorder:
    """Wraps one LIBERO env (already wrapped by layout_eval's LayoutRecorder) and records every trial."""

    def __init__(self, env, common, rec_dir: pathlib.Path, task_id: int, init_states, meta: dict):
        from eicl.libero_subtasks import StepLabeler

        self.StepLabeler = StepLabeler
        self.env, self.common = env, common
        self.rec_dir = pathlib.Path(rec_dir)
        self.task_id = task_id
        self.init_states = np.asarray(init_states)
        self.meta = meta
        self.wait = int(common.NUM_STEPS_WAIT)
        self.cur: dict | None = None
        self.trials: list[dict] = []
        self._orig = {k: getattr(env, k) for k in ("set_init_state", "step", "reset", "close")}
        env.set_init_state, env.step, env.reset, env.close = self.set_init_state, self.step, self.reset, self.close
        env.vc_recorder = self

    # -- wrapped methods
    def set_init_state(self, init_state):
        self.finish_trial()
        obs = self._orig["set_init_state"](init_state)
        idx = [i for i, s in enumerate(self.init_states) if np.array_equal(s, np.asarray(init_state))]
        if len(idx) != 1:
            raise RuntimeError(f"init state not found once among the task's {len(self.init_states)} init states")
        self.cur = {"init_state": idx[0], "trial": len(self.trials), "calls": 0, "labeler": None, "xml": None,
                    "top": [], "wrist": [], "state8": [], "sim": [], "preds": [], "grasps": [], "aux": [],
                    "env_done": [], "actions": [], "t0": time.time()}
        return obs

    def step(self, action):
        ret = self._orig["step"](action)
        c = self.cur
        if c is not None:
            c["calls"] += 1
            if c["calls"] == self.wait:  # the observation the policy sees first
                inner = self.env.env
                c["labeler"] = self.StepLabeler(inner)
                c["labeler"].reset()
                c["xml"] = inner.sim.model.get_xml()
                self._record(ret)
            elif c["calls"] > self.wait:
                c["actions"].append(np.asarray(action, dtype=np.float64).copy())
                self._record(ret)
        return ret

    def reset(self, *a, **k):
        self.finish_trial()
        return self._orig["reset"](*a, **k)

    def close(self, *a, **k):
        self.finish_trial()
        return self._orig["close"](*a, **k)

    # -- records
    def _record(self, ret) -> None:
        obs, _, done, _ = ret
        c = self.cur
        inner = self.env.env
        top = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        c["top"].append(VF.unify_bytes(top, "rollout"))
        c["wrist"].append(VF.unify_bytes(wrist, "rollout"))
        c["state8"].append(self.common.obs_to_state(obs))
        c["sim"].append(np.asarray(inner.sim.get_state().flatten(), dtype=np.float64))
        p, g, a = c["labeler"]()
        c["preds"].append(p)
        c["grasps"].append(g)
        c["aux"].append(a)
        c["env_done"].append(bool(done))

    def finish_trial(self) -> None:
        c = self.cur
        self.cur = None
        if c is None or not c["top"]:
            return
        lab = c["labeler"]
        F = len(c["top"])
        success = bool(c["env_done"][-1])
        top_buf, top_off = VF.pack(c["top"])
        wr_buf, wr_off = VF.pack(c["wrist"])
        meta = {**self.meta, "format": FORMAT, "task_id": self.task_id, "init_state": int(c["init_state"]),
                "trial": int(c["trial"]), "num_frames": F, "policy_steps": F - 1, "success": success,
                "success_frame": F - 1 if success else None,
                "goal_predicates": lab.goal, "moved_objects": lab.moved, "tracked_implicit": lab.aux,
                "image_size": VF.SIZE, "jpeg_quality": VF.JPEG_QUALITY, "jpeg_subsampling": VF.JPEG_SUBSAMPLING,
                "seconds": round(time.time() - c["t0"], 1), "time_utc": time.strftime("%F %T", time.gmtime())}
        G = len(lab.moved)
        arrays = {
            "top_jpeg": top_buf, "top_off": top_off, "wrist_jpeg": wr_buf, "wrist_off": wr_off,
            "actions": np.asarray(c["actions"], np.float64).reshape(F - 1, -1),
            "state8": np.asarray(c["state8"], np.float32),
            "sim_state": np.asarray(c["sim"], np.float64),
            "preds": np.asarray(c["preds"], bool).reshape(F, len(lab.goal)),
            "grasps": np.asarray(c["grasps"], bool).reshape(F, G),
            "aux": np.asarray(c["aux"], bool).reshape(F, len(lab.aux)),
            "env_done": np.asarray(c["env_done"], bool),
            "xml_zlib": np.frombuffer(zlib.compress(c["xml"].encode(), 6), np.uint8),
            "meta_json": np.frombuffer(json.dumps(meta).encode(), np.uint8),
        }
        d = self.rec_dir / f"task_{self.task_id:02d}"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"init_{c['init_state']:02d}.npz"
        tmp = d / f".init_{c['init_state']:02d}.npz.tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, path)
        all_true = np.flatnonzero(arrays["preds"].all(axis=1))
        self.trials.append({"trial": int(c["trial"]), "init_state": int(c["init_state"]), "num_frames": F,
                            "success": success, "success_frame": meta["success_frame"], "file": str(path),
                            "bytes": path.stat().st_size,
                            "first_all_goals_frame": int(all_true[0]) if all_true.size else None,
                            "env_done_frames": [int(i) for i in np.flatnonzero(arrays["env_done"])]})


def check_trials(result: dict, trials: list[dict]) -> dict:
    """Every trial of task_XX.json against its record: init state, success, frames = steps + 2 (success, with the success
    frame steps + 1) or steps + 1 (failure); the recorded goal predicates are all true first at the success frame and
    never in a failed trial; the env reported done only at the success frame."""
    rows, ok = [], len(result["trials"]) == len(trials)
    for r, t in zip(result["trials"], trials):
        exp_frames = r["steps"] + 2 if r["success"] else r["steps"] + 1
        sf = r["steps"] + 1 if r["success"] else None
        row = {"trial": r["trial"], "init_state": r["init_state"], "success": r["success"], "steps": r["steps"],
               "num_frames": t["num_frames"], "success_frame": t["success_frame"],
               "init_ok": r["init_state"] == t["init_state"], "success_ok": r["success"] == t["success"],
               "frames_ok": t["num_frames"] == exp_frames, "success_frame_ok": t["success_frame"] == sf,
               "preds_ok": t["first_all_goals_frame"] == sf,
               "env_done_ok": t["env_done_frames"] == ([] if sf is None else [sf])}
        row["ok"] = all(row[k] for k in ("init_ok", "success_ok", "frames_ok", "success_frame_ok", "preds_ok",
                                         "env_done_ok"))
        ok &= row["ok"]
        rows.append(row)
    return {"ok": bool(ok), "num_trials": len(trials), "trials": rows}


def install(common, eval_libero, rec_root: pathlib.Path, meta: dict) -> None:
    """Patch libero_icl.common.make_env and libero_icl.eval_libero.run_task once more (after layout_eval.install)."""
    lay_make_env, lay_run_task = common.make_env, eval_libero.run_task
    ctx: dict = {}

    def run_task(policy, args, task_id, out_path):
        suite = common.get_suite(args.suite)
        task = suite.get_task(task_id)
        ctx.update(task_id=task_id, init_states=suite.get_task_init_states(task_id), recorders=[],
                   cell_meta={**meta, "suite": args.suite, "task_name": task.name, "task_prompt": task.language,
                              "instruction": args.instruction,
                              "policy_prompt": eval_libero.instruction_for(args.instruction, task.language),
                              "config": args.config, "checkpoint": args.checkpoint, "seed": args.seed,
                              "replan_steps": args.replan_steps, "max_steps": common.MAX_STEPS[args.suite],
                              "num_steps_wait": common.NUM_STEPS_WAIT})
        result = lay_run_task(policy, args, task_id, out_path)
        trials = [t for rec in ctx["recorders"] for t in rec.trials]
        chk = check_trials(result, trials)
        rec = {"suite": args.suite, "task_id": task_id, "rec_dir": str(rec_root / f"task_{task_id:02d}"),
               "meta": ctx["cell_meta"], "check": chk, "bytes": int(sum(t["bytes"] for t in trials)),
               "time_utc": time.strftime("%F %T", time.gmtime())}
        p = pathlib.Path(out_path).with_suffix(".rec.json")
        tmp = p.with_suffix(".rec.tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, p)
        if not chk["ok"]:
            raise RuntimeError(f"recorded trials do not match {out_path}: see {p}")
        return result

    def make_env(task, *a, **k):
        env = lay_make_env(task, *a, **k)
        r = TrialRecorder(env, common, rec_root, ctx["task_id"], ctx["init_states"], ctx["cell_meta"])
        ctx["recorders"].append(r)
        return env

    common.make_env, eval_libero.run_task = make_env, run_task


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="vcrec.record_eval", add_help=False)
    p.add_argument("--rec_model", required=True, help="b32 / b36 / b0")
    p.add_argument("--rec_step", type=int, required=True)
    p.add_argument("--rec_dir", default=None, help="default: <out_dir>")
    known, rest = p.parse_known_args(argv)
    import layout_eval

    p2 = argparse.ArgumentParser(prog="layout_eval", add_help=False)
    p2.add_argument("--perturb", choices=list(layout_eval.PERTURBS), required=True)
    p2.add_argument("--out_dir", required=True)
    k2, rest2 = p2.parse_known_args(rest)
    if k2.perturb != "none":
        raise SystemExit("vlm_critic records unperturbed trials only (--perturb none)")
    rest2 += ["--out_dir", k2.out_dir]
    # what layout_eval.main() does
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.18")
    from eicl.cf_colorspace_eval import patch_texture_colorspace

    patch_texture_colorspace()
    from libero_icl import common, eval_libero

    layout_eval.install(k2.perturb, common, eval_libero, ["layout_eval"] + rest)
    import eicl.libero_subtasks as ls

    meta = {"model": known.rec_model, "step": known.rec_step, "argv": ["vcrec.record_eval"] + argv,
            "host": socket.gethostname(), "vc_code_version": git_describe(CODE_DIR),
            "model_code_version": git_describe(pathlib.Path(eval_libero.__file__).resolve().parent),
            "layout_eval_version": layout_eval.VERSION, "eicl_libero_subtasks_sha256_16": sha256_16(ls.__file__),
            "gpu": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID")}}
    install(common, eval_libero, pathlib.Path(known.rec_dir or k2.out_dir), meta)
    sys.argv = ["layout_eval"] + rest2
    eval_libero.main()


if __name__ == "__main__":
    main()
