"""Dataset-level statistics of the subtask labels, recomputed from the 130 per-task label files.

The summary file (libero_raw_summary.json) is checked against the recomputation, not used as the source.
"""

from __future__ import annotations

import collections
import json
import re

import numpy as np

import common as C

PLACE = ("on", "in")
SHORT = 5  # steps (0.25 s); a subtask this short is a labelling artefact, not a real step


def first_true_sequence(lab: dict, d: dict) -> tuple[str, ...]:
    """Subtask names when every goal predicate is timed at its first true step instead of its settled step
    (grasp events recomputed the labeler's way; kept implicit events as labelled)."""
    G = lab["goal_predicates"]
    ev = []
    done = [d["pred_first_true"][i] if d["pred_done"][i] not in (None, 0) else d["pred_done"][i] for i in range(len(G))]
    for i, s in enumerate(G):
        if d["pred_done"][i] in (None, 0):
            continue
        if s[0].lower() in PLACE and s[1] in d["grasps"]:
            runs = [r for r in d["grasps"][s[1]] if r[0] < done[i]]
            if runs:
                ev.append((runs[-1][0], f"grasp {s[1]}"))
        ev.append((done[i], " ".join(s)))
    ev += [(e[0], e[1]) for e in d["events"] if e[2] == "implicit" and e[1] in lab["canonical_implicit"]]
    return tuple(n for _, n in sorted(ev, key=lambda e: e[0]))


def variant_cause(lab: dict, d: dict, top: tuple) -> str:
    s = C.seq(d)
    if s == top:
        return "top"
    if first_true_sequence(lab, d) == top:
        return "order_temporary_loss"
    if len(s) < len(top):
        names = set(top) - set(s)
        return "implicit_missing" if any(n.split()[0] in ("open", "close", "turnon", "turnoff") for n in names) else "grasp_missing"
    if len(s) > len(top):
        return "grasp_extra"  # the tied frying-pan task: these demos do have the grasp
    return "order_first_true"


def compute() -> dict:
    rows = {(r["suite"], r["task"]): r for r in C.summary()}
    per_task, mism = [], []
    fam_count = collections.Counter()
    fam_by_suite = {s: collections.Counter() for s in C.SUITES}
    dur = collections.defaultdict(list)  # family -> durations in steps
    tail, T_all, last_end_frac, grasp_frac = [], [], [], []
    pred_types = collections.Counter()
    zero_done = collections.Counter()
    causes = collections.Counter()
    cause_by_task = {}
    late = 0
    late_gap, late_demos = [], set()
    short = []
    variant_demos, missed_grasp = [], []
    for suite, task in C.tasks():
        lab = C.label(suite, task)
        demos = lab["demos"]
        keys = C.demo_keys(demos)
        seqs = collections.Counter(C.seq(demos[k]) for k in keys)
        top, c = seqs.most_common(1)[0]
        n = len(keys)
        ok = sum(demos[k]["success_any"] for k in keys)
        fin = sum(demos[k]["success"] for k in keys)
        r = rows[(suite, task)]
        if (list(top), round(c / n, 6), len(top), ok, fin, n) != (r["top"], round(r["share"], 6), r["m"], r["ok"], r["fin"], r["n"]):
            mism.append(task)
        for g in lab["goal_predicates"]:
            pred_types[g[0].lower()] += 1
        tc = collections.Counter()
        for k in keys:
            d = demos[k]
            T = d["T"]
            T_all.append(T)
            cause = variant_cause(lab, d, top)
            tc[cause] += 1
            for i, dd in enumerate(d["pred_done"]):
                if dd == 0:
                    zero_done[task] += 1
                if d["pred_first_true"][i] is not None and dd not in (None, 0) and d["pred_first_true"][i] < dd:
                    late += 1
                    late_gap.append(dd - d["pred_first_true"][i])
                    late_demos.add((task, k))
            subs = d["subtasks"]
            for s in subs:
                fam = "implicit" if s["source"] == "implicit" else C.kind(s["name"])
                fam_count[fam] += 1
                fam_by_suite[suite][fam] += 1
                dur[fam].append(s["end"] - s["start"])
                if s["end"] - s["start"] < SHORT:
                    short.append({"suite": suite, "task": task, "demo": k, "name": s["name"], "start": s["start"],
                                  "end": s["end"], "cause": cause})
            if subs:
                tail.append(T - subs[-1]["end"])
                last_end_frac.append(subs[-1]["end"] / T)
            if len(top) == 2 and C.kind(top[0]) == "grasp" and C.seq(d) == top:
                grasp_frac.append(subs[0]["end"] / T)
        causes.update(tc)
        if tc["top"] < n:
            cause_by_task[task] = dict(tc)
            for k in keys:
                c_ = variant_cause(lab, demos[k], top)
                if c_ != "top" or len(seqs) > 1:
                    variant_demos.append({"suite": suite, "task": task, "demo": k, "cause": c_,
                                          "sequence": list(C.seq(demos[k]))})
        # a moved object that is grasped in some demos of the task but not in others: the others missed the grasp
        for obj in lab["moved_objects"]:
            has = {k: f"grasp {obj}" in C.seq(demos[k]) for k in keys}
            if any(has.values()) and not all(has.values()):
                missed_grasp += [{"suite": suite, "task": task, "demo": k, "obj": obj} for k, v in has.items() if not v]
        per_task.append({"suite": suite, "task": task, "language": lab["language"], "n": n, "success_any": ok,
                         "success_last": fin, "m": len(top), "share": c / n, "top": list(top),
                         "n_sequences": len(seqs), "xml_reset": lab["xml_reset"],
                         "implicit": lab["canonical_implicit"], "goal": [" ".join(g) for g in lab["goal_predicates"]],
                         "T_median": float(np.median([demos[k]["T"] for k in keys]))})
    T_all = np.array(T_all)
    q = lambda a: {"n": int(len(a)), "median": float(np.median(a)), "p5": float(np.percentile(a, 5)),  # noqa: E731
                   "p95": float(np.percentile(a, 95)), "min": float(np.min(a)), "max": float(np.max(a)),
                   "mean": float(np.mean(a))}
    suites = {}
    for s in C.SUITES:
        sel = [t for t in per_task if t["suite"] == s]
        suites[s] = {"tasks": len(sel), "demos": sum(t["n"] for t in sel),
                     "success_any": sum(t["success_any"] for t in sel), "success_last": sum(t["success_last"] for t in sel),
                     "m": dict(sorted(collections.Counter(t["m"] for t in sel).items())),
                     "share_1": sum(t["share"] == 1 for t in sel), "xml_reset_false": sum(not t["xml_reset"] for t in sel),
                     "families": dict(fam_by_suite[s])}
    log_tail = C.LABEL_LOG.read_text().strip().splitlines()
    run = {"workers": int(re.search(r"(\d+) workers", log_tail[0]).group(1)),
           "seconds": int(re.search(r"done in (\d+)s", log_tail[-1]).group(1))}
    return {
        "summary_matches_recomputation": not mism, "summary_mismatches": mism,
        "tasks": len(per_task), "demos": int(len(T_all)), "states": int(T_all.sum()),
        "success_any": sum(t["success_any"] for t in per_task), "success_last": sum(t["success_last"] for t in per_task),
        "m_tasks": dict(sorted(collections.Counter(t["m"] for t in per_task).items())),
        "m_demos": dict(sorted(collections.Counter(len(C.label(t["suite"], t["task"])["demos"][k]["subtasks"])
                                                   for t in per_task
                                                   for k in C.label(t["suite"], t["task"])["demos"]).items())),
        "share_1_tasks": sum(t["share"] == 1 for t in per_task),
        "xml_reset_false": [t["task"] for t in per_task if not t["xml_reset"]],
        "implicit_tasks": {t["task"]: t["implicit"] for t in per_task if t["implicit"]},
        "pred_types": dict(pred_types), "pred_total": sum(pred_types.values()),
        "pred_true_at_start": dict(zero_done),
        "goal_preds_settling_after_first_true": late,
        "late_settle": {"predicates": late, "demos": len(late_demos), "gap_steps": q(late_gap)},
        "families": dict(fam_count), "subtasks_total": sum(fam_count.values()),
        "duration_steps": {f: q(v) for f, v in dur.items()},
        "tail_steps": q(tail), "last_end_frac": q(last_end_frac), "grasp_end_frac_2step": q(grasp_frac),
        "T": q(T_all), "variant_causes": dict(causes), "variant_by_task": cause_by_task,
        "variant_demos": variant_demos, "missed_grasp_demos": missed_grasp,
        "short_subtasks": {"threshold_steps": SHORT, "count": len(short),
                           "demos": len({(s["task"], s["demo"]) for s in short}),
                           "by_cause": dict(collections.Counter(s["cause"] for s in short)),
                           "by_family": dict(collections.Counter(C.kind(s["name"]) for s in short)), "list": short},
        "suites": suites, "per_task": per_task, "labeler_run": run,
    }


if __name__ == "__main__":
    s = compute()
    show = {k: v for k, v in s.items() if k not in ("per_task",)}
    print(json.dumps(show, indent=1, ensure_ascii=False)[:6000])
