"""Numbers of the libero_latent report (GOAL.md sections 5 and 6, M4), computed from the result files under
outputs/eval/ (and, for the RoboTwin comparison, from $ZW/outputs/dpt_probe/run1 through retry_stats).

  python -m latent_numbers        -> outputs/report/numbers.json

Sections: e50_l1_expert, e50_l1_empty, e50_l2, e04_screen, e04 (per task, pooled LIBERO-90 / held-out / all),
robotwin (the same statistics of the RoboTwin probe, and the reproduction of its summary.json).
"""

from __future__ import annotations

import contextlib
import json
import math
import sys

import numpy as np

import cells as C
import retry_stats as R

LL = C.LL
REP = LL / "outputs/report"
DPT = C.ZW / "outputs/dpt_probe/run1"


def load(p) -> dict:
    return json.loads(p.read_text())


def rel(p) -> str:
    return str(p.relative_to(LL))


def rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": k / n if n else None, "wilson95": R.wilson(k, n)}


def first_attempts(cell: str) -> tuple[dict, list[dict]]:
    d = load(C.result_path(cell))
    return d, [tr["attempts"][0] | {"init_state": tr["init_state"]} for tr in d["trials"]]


# ----------------------------------------------------------------------------------------------------------------------
# E5.0

def e50_l1() -> tuple[dict, dict]:
    import latent

    expert, empty = {}, {}
    for g in latent.GROUPS:
        grp = latent.resolve_group(g)
        keys = [c["key"] for c in grp["candidates"]]
        scene = grp["scene_task_id"]
        ex = {}
        for c in grp["candidates"]:
            cell = f"e50/l1_{g}_{c['key']}/libero_goal/{scene}"
            if not C.result_path(cell).exists():
                continue
            d, att = first_attempts(cell)
            k = sum(a["success"] for a in att)
            other = {o: sum(a["l1"]["goal_first_step"][o] is not None for a in att) for o in keys if o != c["key"]}
            ex[c["key"]] = {"cell": cell, "result": rel(C.result_path(cell)), "task_id": c["task_id"],
                            "language": c["language"], "goal": c["goal"], **rate(k, len(att)),
                            "meets_85": k / len(att) >= 0.85,
                            "other_goals_reached": other,
                            "mean_steps_success": float(np.mean([a["steps"] for a in att if a["success"]])) if k else None}
        expert[g] = {"scene_task_id": scene, "scene_task_name": grp["scene_task_name"], "role": grp["role"],
                     "n_candidates": grp["n"], "candidates": ex,
                     "all_meet_85": all(v["meets_85"] for v in ex.values()) if len(ex) == grp["n"] else None}
        cell = f"e50/l1_{g}_empty/libero_goal/{scene}"
        if not C.result_path(cell).exists():
            continue
        d, att = first_attempts(cell)
        n = len(att)
        sel = [a["l1"]["selected"] for a in att]
        counts = {k: sel.count(k) for k in keys} | {"none": sel.count(None)}
        hidden_default = [keys[latent.hidden_index("mod", a["init_state"], grp["n"], keys)] for a in att]
        q_any = sum(s is not None for s in sel)
        exp_rates = [ex[k]["rate"] for k in keys if k in ex]
        empty[g] = {
            "cell": cell, "result": rel(C.result_path(cell)), "n": n, "N": grp["n"],
            "selected_counts": counts, "selected_fraction": {k: v / n for k, v in counts.items()},
            "any_goal": rate(q_any, n),
            "success_if_hidden": {k: rate(sel.count(k), n) for k in keys},
            "success_default_hidden": rate(sum(s == h for s, h in zip(sel, hidden_default)), n),
            "default_hidden_rule": "hidden candidate of init state i: candidates[i % N]",
            "hidden_default_counts": {k: hidden_default.count(k) for k in keys},
            "reference_1_over_N": 1 / grp["n"],
            "reference_mean_expert_over_N": (sum(exp_rates) / len(exp_rates)) / grp["n"] if exp_rates else None,
            "selection_entropy_bits": max(0.0, -sum((v / q_any) * math.log2(v / q_any) for k, v in counts.items()
                                                    if k != "none" and v)) if q_any else None,
            "mean_steps_selected": float(np.mean([a["steps"] for a in att if a["success"]])) if q_any else None,
        }
    return expert, empty


def interp_cross(xs, ys, level):
    """First |theta| (linear interpolation between measured angles) where the curve drops to `level`."""
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 >= level >= y1 and y0 != y1:
            return x0 + (y0 - level) * (x1 - x0) / (y0 - y1)
    return None


def e50_l2() -> dict:
    tasks = {}
    pooled = {t: [0, 0] for t in C.L2_THETAS}
    pooled_sign = {t: {"+": [0, 0], "-": [0, 0]} for t in C.L2_THETAS}
    pooled_comp = {t: [0, 0] for t in C.L2_COMP}
    for suite, tid, name in C.L2_TASKS:
        cur, comp = {}, {}
        for th in C.L2_THETAS:
            cell = f"e50/l2_t{th:02d}/{suite}/{tid}"
            if not C.result_path(cell).exists():
                continue
            d, att = first_attempts(cell)
            k = sum(a["success"] for a in att)
            plus = [a for a in att if a["init_state"] % 2 == 0]
            minus = [a for a in att if a["init_state"] % 2 == 1]
            steps = sum(a["steps"] + (1 if a["success"] else 0) for a in att)
            cur[str(th)] = {"cell": cell, "result": rel(C.result_path(cell)), **rate(k, len(att)),
                            "plus_theta": rate(sum(a["success"] for a in plus), len(plus)),
                            "minus_theta": rate(sum(a["success"] for a in minus), len(minus)),
                            "clipped_step_fraction": sum(a["l2"]["clipped_steps"] for a in att) / steps}
            pooled[th][0] += k
            pooled[th][1] += len(att)
            for sgn, lst in (("+", plus), ("-", minus)):
                pooled_sign[th][sgn][0] += sum(a["success"] for a in lst)
                pooled_sign[th][sgn][1] += len(lst)
        for th in C.L2_COMP:
            cell = f"e50/l2_t{th:02d}c/{suite}/{tid}"
            if not C.result_path(cell).exists():
                continue
            d, att = first_attempts(cell)
            k = sum(a["success"] for a in att)
            comp[str(th)] = {"cell": cell, "result": rel(C.result_path(cell)), **rate(k, len(att)),
                             "meets_85": k / len(att) >= 0.85,
                             "max_compensation_error": max(a["l2"]["max_compensation_error"] for a in att)}
            pooled_comp[th][0] += k
            pooled_comp[th][1] += len(att)
        xs = [t for t in C.L2_THETAS if str(t) in cur]
        ys = [cur[str(t)]["rate"] for t in xs]
        tasks[name] = {"suite": suite, "task_id": tid, "curve": cur, "compensated": comp,
                       "theta_30_50": [t for t in xs if 0.30 <= cur[str(t)]["rate"] <= 0.50],
                       "cross_50": interp_cross(xs, ys, 0.50), "cross_30": interp_cross(xs, ys, 0.30)}
    pc = {str(t): rate(*v) for t, v in pooled.items() if v[1]}
    xs = [t for t in C.L2_THETAS if str(t) in pc]
    ys = [pc[str(t)]["rate"] for t in xs]
    return {"tasks": tasks, "pooled": pc,
            "pooled_by_sign": {str(t): {s: rate(*v) for s, v in d.items() if v[1]} for t, d in pooled_sign.items()},
            "pooled_compensated": {str(t): rate(*v) | {"meets_85": v[0] / v[1] >= 0.85} for t, v in pooled_comp.items()
                                   if v[1]},
            "pooled_theta_30_50": [t for t in xs if 0.30 <= pc[str(t)]["rate"] <= 0.50],
            "pooled_cross_50": interp_cross(xs, ys, 0.50), "pooled_cross_30": interp_cross(xs, ys, 0.30)}


# ----------------------------------------------------------------------------------------------------------------------
# E0.4

def headroom(s: dict) -> dict:
    """What history could rescue at most with B0's own competence (GOAL.md 5.2, plan 7.2 E0.4: the mixed scenes):
    of the scenes whose attempt 1 failed, the mixed ones succeeded in a later independent attempt. If history turned
    all of them into successes at attempt 2, cumulative success at 2 would be per_attempt[0] + that number, which is
    the observed cumulative success within K of independent retries (every mixed scene succeeds within K)."""
    n, K = s["scenes"], s["attempts"]
    failed1 = n - s["per_attempt"][0]
    always_fail = s["scene_classes"]["always_fail"]
    mixed_failed1 = failed1 - always_fail
    return {"first_attempt_failed": failed1, "of_which_mixed": mixed_failed1, "of_which_always_fail": always_fail,
            "mixed_share_of_first_failures": mixed_failed1 / failed1 if failed1 else None,
            "cumulative2_independent": s["cumulative_counts"][1] if K >= 2 else None,
            "cumulative2_if_all_mixed_rescued": s["per_attempt"][0] + mixed_failed1,
            "cumulative_K_independent": s["cumulative_counts"][-1], "never_solved_in_K": always_fail}


def e04() -> dict:
    sel = json.loads(C.SELECTION.read_text()) if C.SELECTION.exists() else None
    out = {"selection": sel, "tasks": {}, "pooled": {}}
    groups = {"libero_90": [], "held_out": []}
    for cell in C.cells("e04_held") + (C.cells("e04_l90") if sel else []):
        p = C.result_path(cell)
        if not p.exists():
            continue
        r = R.load_result(p)
        h = r["header"]
        name = next((n for s, t, n in C.HELD if (s, t) == (h["suite"], h["task_id"])), f"L90-{h['task_id']}")
        s = R.summarize(r["rows"], r["failures"], arms=1)
        s.update(cell=cell, result=rel(p), suite=h["suite"], task_id=h["task_id"], task_name=h["task_name"],
                 language=h["task_language"])
        out["tasks"][name] = s
        groups["held_out" if h["suite"] != "libero_90" else "libero_90"].append(r["rows"])
    for g, rows_list in groups.items():
        rows = [r for rows in rows_list for r in rows]
        if rows:
            out["pooled"][g] = R.summarize(rows) | {"tasks": len(rows_list)}
    allrows = [r for rows_list in groups.values() for rows in rows_list for r in rows]
    if allrows:
        out["pooled"]["all"] = R.summarize(allrows) | {"tasks": sum(len(v) for v in groups.values())}
    for s in list(out["tasks"].values()) + list(out["pooled"].values()):
        s["history_headroom"] = headroom(s)
    ratios = {k: v["failure_paths"]["failure_consistency_ratio"] for k, v in out["tasks"].items()}
    vals = sorted(v for v in ratios.values() if v is not None)
    out["failure_ratio_by_task"] = ratios
    out["failure_ratio_summary"] = ratio_summary(vals)
    out["failure_other_scene_m_summary"] = dist_summary(
        [v["failure_paths"]["failure_path_dist_other_scene_m"] for v in out["tasks"].values()])
    out["failure_same_scene_m_summary"] = dist_summary(
        [v["failure_paths"]["failure_path_dist_same_scene_m"] for v in out["tasks"].values()])
    out["failure_ratio_summary_by_group"] = {
        g: ratio_summary(sorted(v for k, v in ratios.items() if v is not None and k.startswith("L90-") == (g == "libero_90")))
        for g in ("libero_90", "held_out")}
    l90 = {k: v for k, v in out["tasks"].items() if k.startswith("L90-")}
    screen = {r["task_id"]: r for r in sel["tasks"]} if sel else {}
    out["e7_candidates"] = sorted(({"task": k, "task_id": v["task_id"], "language": v["language"],
                                    "mixed_scenes": v["scene_classes"]["mixed"], "scenes": v["scenes"],
                                    "scene_classes": v["scene_classes"],
                                    "first_attempt_rate": v["per_attempt_rate"][0],
                                    "mean_rate": sum(v["per_attempt"]) / (v["scenes"] * v["attempts"]),
                                    "cumulative_4": v["cumulative"][-1],
                                    "screen_successes": screen.get(v["task_id"], {}).get("successes"),
                                    "screen_n": screen.get(v["task_id"], {}).get("n")} for k, v in l90.items()),
                                  key=lambda x: (-x["mixed_scenes"], x["task_id"]))
    return out


def dist_summary(vals) -> dict:
    v = sorted(x for x in vals if x is not None)
    return {"tasks": len(v), "min": v[0] if v else None, "median": float(np.median(v)) if v else None,
            "max": v[-1] if v else None}


def ratio_summary(vals: list[float]) -> dict:
    """"in_0.35_0.70" counts the ratios that are 0.35-0.70 at two decimals (0.345 <= r < 0.705), the convention of the
    RoboTwin numbers in GOAL.md section 1 (0.345 counts)."""
    return {"tasks": len(vals), "min": vals[0] if vals else None, "median": float(np.median(vals)) if vals else None,
            "max": vals[-1] if vals else None, "in_0.35_0.70": sum(0.345 <= v < 0.705 for v in vals),
            "below_1": sum(v < 1 for v in vals)}


# ----------------------------------------------------------------------------------------------------------------------
# RoboTwin

def robotwin() -> dict:
    rt = R.load_robotwin(DPT)
    rows = [r for t in sorted(rt) for r in rt[t]["rows"]]
    tasks = {}
    for t, d in rt.items():
        fc = R.failure_consistency(d["failures"], arms=2)
        s = R.summarize(d["rows"])
        sm = d["summary"]
        tasks[t] = {"scene_classes": s["scene_classes"], "cumulative": s["cumulative"],
                    "failure_paths": fc,
                    "matches_summary_json": all(fc[k] == sm[k] for k in (
                        "failure_path_dist_same_scene_m", "failure_path_dist_other_scene_m",
                        "failure_consistency_ratio", "failed_attempts"))
                    and [round(v, 4) for v in s["cumulative"]] == sm["resample_at_k"]
                    and s["scene_classes"] == sm["scene_outcomes"]}
    ratios = sorted(v["failure_paths"]["failure_consistency_ratio"] for v in tasks.values())
    pooled = R.summarize(rows)
    pooled["history_headroom"] = headroom(pooled)
    return {"source": str(DPT), "pooled": pooled, "tasks": tasks,
            "failure_other_scene_m_summary": dist_summary(
                [v["failure_paths"]["failure_path_dist_other_scene_m"] for v in tasks.values()]),
            "failure_same_scene_m_summary": dist_summary(
                [v["failure_paths"]["failure_path_dist_same_scene_m"] for v in tasks.values()]),
            "failure_ratio_summary": {"tasks": len(ratios), "min": ratios[0], "median": float(np.median(ratios)),
                                      "max": ratios[-1], "in_0.35_0.70": sum(0.345 <= v <= 0.704 for v in ratios)},
            "all_match_summary_json": all(v["matches_summary_json"] for v in tasks.values())}


def main() -> None:
    with contextlib.redirect_stdout(sys.stderr):
        ex, em = e50_l1()
        out = {"e50_l1_expert": ex, "e50_l1_empty": em, "e50_l2": e50_l2(), "e04": e04(), "robotwin": robotwin()}
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "numbers.json").write_text(json.dumps(out, indent=1, default=str))
    # L2 curve data: success rate against |theta| per task and pooled, and the compensated experts
    lines = ["task,suite,task_id,theta_abs_deg,compensated,successes,n,rate,wilson95_lo,wilson95_hi,result"]
    for name, v in out["e50_l2"]["tasks"].items():
        for kind, dd in (("0", v["curve"]), ("1", v["compensated"])):
            for t, c in dd.items():
                lo, hi = c["wilson95"]
                lines.append(f"\"{name}\",{v['suite']},{v['task_id']},{t},{kind},{c['k']},{c['n']},{c['rate']:.4f},"
                             f"{lo:.4f},{hi:.4f},{c['result']}")
    for kind, dd in (("0", out["e50_l2"]["pooled"]), ("1", out["e50_l2"]["pooled_compensated"])):
        for t, c in dd.items():
            lo, hi = c["wilson95"]
            lines.append(f"\"pooled (6 tasks)\",,,{t},{kind},{c['k']},{c['n']},{c['rate']:.4f},{lo:.4f},{hi:.4f},")
    (REP / "l2_curve.csv").write_text("\n".join(lines) + "\n")
    print(f"wrote {REP / 'numbers.json'} and {REP / 'l2_curve.csv'}")


if __name__ == "__main__":
    main()
