"""E5.1 index and counts (latent_e51/GOAL.md sections 1.4 and 1.6).

  python -m e51_index    -> outputs/report/e51_index.json (one entry per scene) and outputs/report/e51_counts.json

Splits by init state, L1 and L2 alike (split_of): train 0-29, val 30-34 (offline probes later), test 35-49. Only the
e51_l1 and e51_l2 cells (init states 0-34) are indexed. A scene with an init state >= 35 is never put in the index (it
is only listed in "excluded_test_scenes"; with the real cells there is none). The e51_curve and e51_repro cells (K = 1)
are not indexed: they decide the angles and check the reproduction; at a training angle their attempt 1 would be the
e51_l2 cell's attempt 1 again (same scene, same random stream), and their init states 35-49 are test scenes.

L1 scene (group, init state i): the attempts of the group's expert cells (one cell per candidate, the candidate's
instruction, judge instructed, K = 2). Role of an attempt under hidden goal g (l1_role), from its goal records
(l1.goal_first_step: first policy step at which each candidate's goal held, None if never):
  target    an attempt of g's expert that succeeded, and no other candidate's goal held during it;
  failure   g's goal never held during the attempt:
              wrong_goal  another candidate's goal held ("completed, but the wrong one"): mostly an expert attempt of
                          c != g that succeeded; `completed` = the first candidate whose goal held (ties: candidate
                          order, as the hidden judge does);
              none        no candidate's goal held;
            every failure has end_step: the policy step at which the hidden judge (first goal that holds ends the
            attempt) would have ended it, i.e. goal_first_step of `completed`, None for none (the attempt ran to the
            maximum); an instructed attempt that went on after another candidate's goal held can be cut there;
  other     neither (g's goal held during another expert's attempt, or g's expert succeeded after another candidate's
            goal had held): not used under g.
L2 scene (task, init state i, theta with its sign: + for even, - for odd init states): target = a successful attempt
of the compensated expert (l2_t<theta>c, K = 2), failure = a failed attempt of B0 without compensation (l2_t<theta>,
K = 3), other = B0's successes and the expert's failures.
Every attempt: cell, attempt number, success, steps (eval_libero's: index of the last step of a success),
policy_steps (actions in the npz), npz path (relative to the repository) and array prefix a<k> (a<k>_states: the
flattened simulation state before every policy step and after the last, a<k>_actions_policy, a<k>_actions_executed);
L1: selected, outcome, goal_first_step, first goal; L2: signed theta_deg and compensate.
Actions: aK_actions_policy is the policy's output (before compensation), aK_actions_executed what LIBERO got (after
the rotation). Compensated expert: compensated action before the rotation = R_z(-theta) applied to the policy's
translation (rotation and gripper unchanged), executed = R_z(theta) compensated = policy (to 1e-16). B0 without
compensation: executed = R_z(theta) policy translation. theta_deg in the index is the signed angle of the scene.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time

import cells as C

LL = C.LL
REP = LL / "outputs/report"
SPLITS = (("train", 0, 29), ("val", 30, 34), ("test", 35, 49))
INDEXED_SPLITS = ("train", "val")
ROLES = ("target", "failure", "other")


def split_of(init_state: int) -> str:
    for name, lo, hi in SPLITS:
        if lo <= int(init_state) <= hi:
            return name
    raise ValueError(f"init state {init_state} is outside 0-49")


def scene_theta(theta_abs: int, init_state: int) -> float:
    return float(theta_abs) if int(init_state) % 2 == 0 else -float(theta_abs)


def npz_rel(cell: str, states_file: str) -> str:
    exp, cond, suite, tid = C.parse(cell)
    return f"outputs/eval/{exp}/{cond}/{suite}/{states_file}"


def policy_steps(a: dict) -> int:
    return a["steps"] + 1 if a["success"] else a["steps"]


def first_goal(gfs: dict, keys: list[str]) -> str | None:
    held = [(gfs[k], j, k) for j, k in enumerate(keys) if gfs.get(k) is not None]
    return min(held)[2] if held else None


def l1_role(rec: dict, instructed: str, hidden: str, keys: list[str]) -> tuple[str, str | None, str | None]:
    """(role, failure kind, completed candidate) of one L1 attempt under hidden goal `hidden` (module docstring)."""
    gfs = rec["l1"]["goal_first_step"]
    fg = first_goal(gfs, keys)
    if gfs.get(hidden) is None:
        return ("failure", "wrong_goal", fg) if fg is not None else ("failure", "none", None)
    if instructed == hidden and rec["success"] and all(gfs.get(k) is None for k in keys if k != hidden):
        return "target", None, hidden
    return "other", None, fg


def l2_role(rec: dict, compensate: bool) -> str:
    if compensate:
        return "target" if rec["success"] else "other"
    return "other" if rec["success"] else "failure"


def l1_entries(results: dict[str, dict]) -> tuple[list[dict], list[str]]:
    """results: e51_l1 cell -> result dict. One entry per (group, init state) of init states 0-34."""
    scenes: dict[tuple[str, int], dict] = {}
    excluded = set()
    for cell in sorted(results, key=lambda c: C.parse(c)[1]):
        d = results[cell]
        exp, cond, suite, tid = C.parse(cell)
        g, key = cond[3:].split("_")
        keys = [c["key"] for c in d["latent_l1"]["candidates"]]
        for tr in d["trials"]:
            i = tr["init_state"]
            if split_of(i) not in INDEXED_SPLITS:
                excluded.add(f"l1/{g}/i{i:02d}")
                continue
            e = scenes.setdefault((g, i), {
                "scene_id": f"l1/{g}/i{i:02d}", "kind": "l1", "group": g, "suite": suite, "task_id": tid,
                "init_state": i, "split": split_of(i), "candidates": keys, "scene": tr["attempts"][0]["scene"],
                "attempts": []})
            if e["candidates"] != keys or (e["suite"], e["task_id"]) != (suite, tid):
                raise ValueError(f"{cell}: candidates / scene task differ from the group's other cells")
            if e["scene"] != tr["attempts"][0]["scene"]:
                raise ValueError(f"{cell} init {i}: scene hash differs from the group's other cells")
            for a in tr["attempts"]:
                r = a["l1"]
                e["attempts"].append({
                    "cell": cell, "instruction": key, "attempt": a["attempt"], "success": a["success"],
                    "selected": r["selected"], "outcome": r["outcome"], "goal_first_step": r["goal_first_step"],
                    "first_goal": first_goal(r["goal_first_step"], keys), "steps": a["steps"],
                    "policy_steps": policy_steps(a), "npz": npz_rel(cell, tr["states_file"]),
                    "prefix": f"a{a['attempt']}"})
    out = []
    for (g, i), e in sorted(scenes.items()):
        e["attempts"].sort(key=lambda a: (e["candidates"].index(a["instruction"]), a["attempt"]))
        e["hidden"] = {}
        for h in e["candidates"]:
            roles = {"targets": [], "failures": [], "other": []}
            for j, a in enumerate(e["attempts"]):
                role, kind, done = l1_role({"success": a["success"], "l1": {"goal_first_step": a["goal_first_step"]}},
                                           a["instruction"], h, e["candidates"])
                if role == "target":
                    roles["targets"].append(j)
                elif role == "failure":  # end_step: where the hidden judge would have ended it (None: max steps)
                    roles["failures"].append({"attempt": j, "kind": kind, "completed": done,
                                              "end_step": a["goal_first_step"][done] if done else None})
                else:
                    roles["other"].append(j)
            e["hidden"][h] = roles
        out.append(e)
    return out, sorted(excluded)


def l2_entries(results: dict[str, dict], thetas: list[int]) -> tuple[list[dict], list[str]]:
    """results: e51_l2 cell -> result dict. One entry per (task, init state, theta) of init states 0-34."""
    names = {(s, i): n for s, i, n in C.L2_TASKS}
    scenes: dict[tuple, dict] = {}
    excluded = set()
    for cell in sorted(results):
        d = results[cell]
        exp, cond, suite, tid = C.parse(cell)
        comp = cond.endswith("c")
        th = int(cond[4:].rstrip("c"))
        if th not in thetas:
            raise ValueError(f"{cell}: {th} is not a training angle {thetas}")
        for tr in d["trials"]:
            i = tr["init_state"]
            sid = f"l2/{suite}_{tid:02d}/t{th:02d}/i{i:02d}"
            if split_of(i) not in INDEXED_SPLITS:
                excluded.add(sid)
                continue
            e = scenes.setdefault((suite, tid, th, i), {
                "scene_id": sid, "kind": "l2", "task": names[(suite, tid)], "suite": suite, "task_id": tid,
                "init_state": i, "split": split_of(i), "theta_abs": th, "theta_deg": scene_theta(th, i),
                "scene": tr["attempts"][0]["scene"], "attempts": []})
            if e["scene"] != tr["attempts"][0]["scene"]:
                raise ValueError(f"{cell} init {i}: scene hash differs from the other cell of this scene")
            for a in tr["attempts"]:
                if a["l2"]["theta_deg"] != e["theta_deg"] or a["l2"]["compensate"] != comp:
                    raise ValueError(f"{cell} init {i}: L2 record {a['l2']}")
                e["attempts"].append({
                    "cell": cell, "compensate": comp, "attempt": a["attempt"], "success": a["success"],
                    "steps": a["steps"], "policy_steps": policy_steps(a), "theta_deg": a["l2"]["theta_deg"],
                    "npz": npz_rel(cell, tr["states_file"]), "prefix": f"a{a['attempt']}"})
    out = []
    for key, e in sorted(scenes.items()):
        e["attempts"].sort(key=lambda a: (a["compensate"], a["attempt"]))  # B0 1..3, then the expert 1..2
        e["targets"] = [j for j, a in enumerate(e["attempts"]) if l2_role(a, a["compensate"]) == "target"]
        e["failures"] = [j for j, a in enumerate(e["attempts"]) if l2_role(a, a["compensate"]) == "failure"]
        e["other"] = [j for j, a in enumerate(e["attempts"]) if l2_role(a, a["compensate"]) == "other"]
        out.append(e)
    return out, sorted(excluded)


def build(results: dict[str, dict], thetas: list[int]) -> dict:
    l1 = {c: d for c, d in results.items() if C.parse(c)[0] == "e51_l1"}
    l2 = {c: d for c, d in results.items() if C.parse(c)[0] == "e51_l2"}
    e1, x1 = l1_entries(l1)
    e2, x2 = l2_entries(l2, thetas)
    scenes = e1 + e2
    bad = [e["scene_id"] for e in scenes if e["split"] not in INDEXED_SPLITS or e["init_state"] >= 35]
    if bad:
        raise AssertionError(f"test scenes in the index: {bad[:5]}")
    return {"splits": {n: [lo, hi] for n, lo, hi in SPLITS}, "indexed_splits": list(INDEXED_SPLITS),
            "train_thetas": list(thetas), "cells": sorted(results), "n_scenes": len(scenes),
            "n_scenes_by_kind": {"l1": len(e1), "l2": len(e2)}, "excluded_test_scenes": x1 + x2, "scenes": scenes}


# ----------------------------------------------------------------------------------------------------------------------
# counts

def _z() -> dict:
    return {"scenes": 0, "with_target": 0, "with_failure": 0, "with_both": 0, "target_attempts": 0,
            "failure_attempts": 0, "other_attempts": 0, "target_policy_steps": 0, "failure_policy_steps": 0,
            "target_steps": 0, "failure_steps": 0, "targets_per_scene": {}, "failures_per_scene": {}}


def _add(z: dict, attempts: list[dict], targets: list[int], failures: list[int], other: list[int]) -> None:
    z["scenes"] += 1
    z["with_target"] += bool(targets)
    z["with_failure"] += bool(failures)
    z["with_both"] += bool(targets) and bool(failures)
    z["target_attempts"] += len(targets)
    z["failure_attempts"] += len(failures)
    z["other_attempts"] += len(other)
    z["target_policy_steps"] += sum(attempts[j]["policy_steps"] for j in targets)
    z["failure_policy_steps"] += sum(attempts[j]["policy_steps"] for j in failures)
    z["target_steps"] += sum(attempts[j]["steps"] for j in targets)
    z["failure_steps"] += sum(attempts[j]["steps"] for j in failures)
    for key, n in (("targets_per_scene", len(targets)), ("failures_per_scene", len(failures))):
        z[key][str(n)] = z[key].get(str(n), 0) + 1
        z[key] = dict(sorted(z[key].items(), key=lambda kv: int(kv[0])))


def counts(index: dict, sizes: dict | None = None) -> dict:
    """Per split: L1 per group and hidden goal, L2 per training angle (6 tasks pooled and per task): scenes with at
    least one target / failure / both, how many scenes have 0, 1, 2, ... targets and failures (targets_per_scene,
    failures_per_scene), attempts and steps of targets and failures; unique attempts; sizes of the state files
    (sizes: from npz_sizes())."""
    out = {"splits": index["splits"], "l1": {}, "l2": {}, "attempts": {}}
    for sp in INDEXED_SPLITS:
        l1, l2 = {}, {}
        uniq = {"l1": 0, "l2": 0, "l1_policy_steps": 0, "l2_policy_steps": 0}
        for e in index["scenes"]:
            if e["split"] != sp:
                continue
            uniq[e["kind"]] += len(e["attempts"])
            uniq[e["kind"] + "_policy_steps"] += sum(a["policy_steps"] for a in e["attempts"])
            if e["kind"] == "l1":
                gz = l1.setdefault(e["group"], {})
                for h, r in e["hidden"].items():
                    z = gz.setdefault(h, _z() | {"failure_wrong_goal": 0, "failure_none": 0, "with_2_wrong_goals": 0})
                    fails = [f["attempt"] for f in r["failures"]]
                    _add(z, e["attempts"], r["targets"], fails, r["other"])
                    z["failure_wrong_goal"] += sum(f["kind"] == "wrong_goal" for f in r["failures"])
                    z["failure_none"] += sum(f["kind"] == "none" for f in r["failures"])
                    z["with_2_wrong_goals"] += len({f["completed"] for f in r["failures"]
                                                    if f["kind"] == "wrong_goal"}) >= 2
            else:
                tz = l2.setdefault(str(e["theta_abs"]), {"pooled": _z(), "tasks": {}})
                _add(tz["pooled"], e["attempts"], e["targets"], e["failures"], e["other"])
                _add(tz["tasks"].setdefault(e["task"], _z()), e["attempts"], e["targets"], e["failures"], e["other"])
        order = [n for _, _, n in C.L2_TASKS]
        for tz in l2.values():
            tz["tasks"] = {n: tz["tasks"][n] for n in order if n in tz["tasks"]}
        l2 = {t: l2[t] for t in sorted(l2, key=int)}
        out["l1"][sp], out["l2"][sp], out["attempts"][sp] = l1, l2, uniq
    if sizes is not None:
        out["states_bytes"] = sizes
    return out


def npz_sizes(cells_by_group: dict[str, list[str]]) -> dict:
    """Bytes of the state files: per group, and for the indexed cells (e51_l1, e51_l2) per split."""
    out = {"by_group": {}, "indexed_by_split": {sp: 0 for sp, _, _ in SPLITS}, "files": 0}
    for g, cl in cells_by_group.items():
        tot = 0
        for cell in cl:
            d = json.loads(C.result_path(cell).read_text())
            for tr in d["trials"]:
                n = (C.result_path(cell).parent / tr["states_file"]).stat().st_size
                tot += n
                out["files"] += 1
                if g in ("e51_l1", "e51_l2"):
                    out["indexed_by_split"][split_of(tr["init_state"])] += n
        out["by_group"][g] = tot
    out["total"] = sum(out["by_group"].values())
    out["indexed_total"] = out["by_group"].get("e51_l1", 0) + out["by_group"].get("e51_l2", 0)
    return out


def load_results(cells: list[str]) -> dict[str, dict]:
    missing = [c for c in cells if not C.result_path(c).exists()]
    if missing:
        raise FileNotFoundError(f"cells without a result: {missing[:5]} ({len(missing)})")
    return {c: json.loads(C.result_path(c).read_text()) for c in cells}


def main(argv: list[str]) -> None:
    import multi_attempt as M

    with contextlib.redirect_stdout(sys.stderr):
        thetas = C.e51_train_thetas()
        results = load_results(C.cells("e51_l1") + C.cells("e51_l2"))
        idx = build(results, thetas)
        sizes = npz_sizes({g: C.cells(g) for g in C.E51_GROUPS})
        cnt = counts(idx, sizes)
        meta = {"time_utc": time.strftime("%F %T", time.gmtime()), "code": M.VERSION, "doc": __doc__}
        REP.mkdir(parents=True, exist_ok=True)
        (REP / "e51_index.json").write_text(json.dumps(meta | idx, indent=1))
        (REP / "e51_counts.json").write_text(json.dumps(meta | cnt, indent=1))
    print(json.dumps({"n_scenes": idx["n_scenes"], "by_kind": idx["n_scenes_by_kind"],
                      "excluded_test_scenes": len(idx["excluded_test_scenes"]), "attempts": cnt["attempts"],
                      "states_bytes": cnt["states_bytes"]["total"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
