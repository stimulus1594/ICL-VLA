"""ctx_index report (GOAL.md sections 6 and 7): every number from the result files.

  source $CI/env.sh && python $CI/scripts/make_report.py   # -> outputs/report/{REPORT.md, REPORT_inline.md, numbers.json, figures/*.png}
  python $CI/scripts/check_report_numbers.py               # every number of REPORT.md found in numbers.json (section 7)

Models (GOAL.md 4.1, 5.2): U = cf_a2 (seed 42, layout_test's results) and ci_u_s43 (seed 43); K, L, GL = ci_k, ci_l,
ci_gl (seed 42); best = scripts/select_best.py's choice (outputs/report/best.json) with its seed 43 run
ci_<best>_s43 and v9 with the best index ci_v9_<best>; replay_phase; R = ci_l_*/ci_gl_* with time / state / vis; D =
cf_a2_dact / cf_a2_dimg and ci_<best>_dact / _dimg. Existing models (section 1.3) from layout_test / relayout.
Decision rules (section 6): scripts/ci_stats.py (exact McNemar, Newcombe's paired interval, the four classes).
Seed notes (section 6): a comparison of a single seed whose |difference| <= S_U (U's two seeds, same metric) is marked
"within the seed difference"; v9 (question 4) uses max(v9's seed difference, S_U).
"""

from __future__ import annotations

import base64
import json
import pathlib
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ci_stats as S  # noqa: E402
import report_data as D  # noqa: E402

CI = D.CI
OUT = CI / "outputs" / "report"
FIG = OUT / "figures"
HELD, TRAIN = D.HELD, D.TRAIN
# metrics: (group, perturbation); primary first
PRIMARY = [("held", "none"), ("held", "shift10")]
SECONDARY = [("held", "shift5"), ("held", "swap"), ("train", "none"), ("train", "shift5"), ("train", "shift10"),
             ("train", "swap")]
METRICS = PRIMARY + SECONDARY
TABLE_ORDER = [("held", "none"), ("held", "shift5"), ("held", "shift10"), ("held", "swap"), ("train", "none"),
               ("train", "shift5"), ("train", "shift10"), ("train", "swap")]
GROUPS = {"held": HELD, "train": TRAIN}
MNAME = {("held", "none"): "留出 不动", ("held", "shift5"): "留出 挪 5 cm", ("held", "shift10"): "留出 挪 10 cm",
         ("held", "swap"): "留出 交换（O1+O2）", ("train", "none"): "训练 不动", ("train", "shift5"): "训练 挪 5 cm",
         ("train", "shift10"): "训练 挪 10 cm", ("train", "swap"): "训练 交换"}
LABEL = {"cf_a2": "U（CF\\*，种子 42）", "ci_u_s43": "U 种子 43", "ci_k": "K", "ci_l": "L", "ci_gl": "GL",
         "replay_phase": "按阶段对齐重放（不用模型）", "cf_a2_demo_siglip": "CF\\*+DS", "replay_open": "开环重放",
         "replay_state": "按状态对齐重放", "b1": "B1", "track_oracle": "track_oracle（上限）",
         "rl_cpl": "rl_cpl 种子 42", "rl_cpl_s43": "rl_cpl 种子 43", "rl_mate_nat_shf": "v9 种子 42",
         "rl_mate_nat_shf_s43": "v9 种子 43", "g2_cf_a2": "U（G2：每次推理重算示范缓存）"}
EXISTING = ["cf_a2_demo_siglip", "replay_open", "replay_state", "b1", "track_oracle", "rl_cpl", "rl_cpl_s43",
            "rl_mate_nat_shf", "rl_mate_nat_shf_s43"]
V9_SEED_DIFF_GOAL = {("held", "none"): 18, ("held", "shift10"): 0, ("held", "swap"): 12}  # section 6, counts
PATHS = {"$CI": D.ZW / "ctx_index", "$LT": D.ZW / "layout_test", "$RL": D.ZW / "relayout",
         "$CF": D.ZW / "contextflow_pi05", "$DS": D.ZW / "demo_swap", "$ZW": D.ZW}


def rel(p) -> str:
    p = str(p)
    for k, v in PATHS.items():
        v = str(v)
        if p == v or p.startswith(v + "/"):
            return k + p[len(v):]
    return p


def src(models, perturbs) -> list[str]:
    """Result directories behind a comparison: '<root>/<model>/{p1,p2}/' (each holds the task_XX.json and
    task_XX.layout.json of the cells)."""
    ps = ",".join(perturbs)
    ps = f"{{{ps}}}" if len(perturbs) > 1 else ps
    return [f"{rel(D.root_of(m) / m)}/{ps}/" for m in models]


def best_index() -> str | None:
    f = OUT / "best.json"
    return json.loads(f.read_text())["best"]["index"].lower() if f.exists() else None


def table(model: str) -> dict:
    out = {}
    for g, p in METRICS:
        a = D.aggregate(model, p, GROUPS[g])
        if a is not None:
            lo, hi = S.wilson(a["success"], a["n"])
            out[f"{g}|{p}"] = {**{k: v for k, v in a.items() if k != "files"}, "wilson": [lo, hi],
                               "files": [rel(f) for f in a["files"]]}
    return out


def compare(a: str, b: str, metric) -> dict | None:
    g, p = metric
    sa, sb = D.successes(a, p, GROUPS[g]), D.successes(b, p, GROUPS[g])
    if sa is None or sb is None:
        return None
    r = S.paired(sa, sb)
    r["class"] = S.classify(r["diff_pp"], r["p"])
    r["a"], r["b"], r["metric"] = a, b, f"{g}|{p}"
    return r


def mark_seed(r: dict | None, limit: float | None) -> dict | None:
    """Section 6: a single-seed comparison with |difference| <= the seed limit gets "within the seed difference"."""
    if r is not None:
        r["seed_limit_pp"] = limit
        r["within_seed_difference"] = limit is not None and round(abs(r["diff_pp"]), 9) <= round(limit, 9)
    return r


def pooled(pairs: list[tuple[str, str]], metric) -> dict | None:
    """Two (a, b) comparisons pooled over their 2 x 200 (or 2 x 100) pairs (section 6, question 1)."""
    g, p = metric
    sa, sb = {}, {}
    for i, (a, b) in enumerate(pairs):
        xa, xb = D.successes(a, p, GROUPS[g]), D.successes(b, p, GROUPS[g])
        if xa is None or xb is None:
            return None
        sa.update({(i, *k): v for k, v in xa.items()})
        sb.update({(i, *k): v for k, v in xb.items()})
    r = S.paired(sa, sb)
    r["class"] = S.classify(r["diff_pp"], r["p"])
    return r


def indicator(model: str, kind: str, perturb: str = "shift10", group=None) -> dict | None:
    """Per (task, init state) of the held-out tasks: kind 'old' = the first close is nearer the old place (trials with
    a close only); 'lost_old' = succeeds unperturbed and fails perturbed with the first close nearer the old place."""
    out = {}
    for k in D.keys_for(perturb, group or HELD):
        c, b = D.cell(model, perturb, k), D.cell(model, "none", k)
        if c is None or b is None:
            return None
        for i in range(50):
            if kind == "old":
                if c["where"][i] in ("old", "new"):
                    out[(k, i)] = c["where"][i] == "old"
            else:
                out[(k, i)] = b["succ"][i] and not c["succ"][i] and c["where"][i] == "old"
    return out


def compare_indicator(a: str, b: str, kind: str) -> dict | None:
    xa, xb = indicator(a, kind), indicator(b, kind)
    if xa is None or xb is None:
        return None
    keys = set(xa) & set(xb)
    r = S.paired({k: xa[k] for k in keys}, {k: xb[k] for k in keys})
    r["class"] = S.classify(r["diff_pp"], r["p"])
    r["a"], r["b"], r["kind"] = a, b, kind
    return r


def dfmt(x: float) -> str:
    """A difference in pp with its sign: one decimal, two when the second is not 0 (pooled differences over 400 pairs
    are multiples of 0.25 pp, so -1.25 is not shown as -1.2)."""
    s = f"{x:+.2f}"
    return s[:-1] if s.endswith("0") else s


def fmt_cmp(r: dict | None, note: str = "") -> str:
    if r is None:
        return "—"
    ci = r["ci_pp"]
    seed = "，在种子差别以内" if r.get("within_seed_difference") else ""
    return (f"{dfmt(r['diff_pp'])} pp [{ci[0]:+.1f}, {ci[1]:+.1f}], p = {r['p']:.2g}, {r['class']}{seed}"
            + (f"，{note}" if note else ""))


def wl(t: dict | None) -> str:
    if t is None:
        return "—"
    lo, hi = t["wilson"]
    return f"{t['success']}/{t['n']} [{100 * lo:.0f}–{100 * hi:.0f}%]"


# ---------------------------------------------------------------------------------------------------------------------
# alignment errors (section 3.3 diagnostics)


def demo_state_of(lerobot_episode: int):
    from contextflow import data as _data

    ep = _data.find_episode(f"{D.ZW}/contextflow_pi05/data/libero4", lerobot_episode)
    return np.asarray(ep.load("state"))


def alignment_errors(model: str, perturbs=("none", "shift10")) -> dict | None:
    from contextflow import ctx_diag

    errs, per = [], {}
    for p in perturbs:
        for k in HELD:
            c = D.cell(model, p, k)
            if c is None:
                return None
            ds = demo_state_of(c["demo"]["lerobot_episode"])
            e = []
            for i, rec in c["retrieval"].items():
                te = ctx_diag.trial_errors(rec, ds, c["succ"][i])
                if te is not None:
                    e += te["abs_err"]
            per[f"{p}|{k}"] = {"median": float(np.median(e)), "p90": float(np.percentile(e, 90)), "n": len(e)}
            errs += e
    return {"median": float(np.median(errs)), "p90": float(np.percentile(errs, 90)), "n": len(errs), "per_cell": per,
            "files": [rel(D.cell(model, p, k)["file"]) for p in perturbs for k in HELD]}


def _latency_of(trials) -> dict | None:
    vals, cache = [], []
    for t in trials:
        for x in (t or [])[1:]:  # each trial's first inference is left out (the first of a process compiles)
            if "infer_ms" in x:
                vals.append(x["infer_ms"])
            if x.get("cache_ms") is not None:
                cache.append(x["cache_ms"])
    if not vals:
        return None
    return {"infer_ms_median": float(np.median(vals)), "infer_ms_p90": float(np.percentile(vals, 90)),
            "cache_ms_median": float(np.median(cache)) if cache else None, "n": len(vals)}


def latency(model: str, perturb="none") -> dict | None:
    recs, files = [], []
    for k in HELD:
        c = D.cell(model, perturb, k)
        if c is None:
            return None
        recs += list(c["retrieval"].values())
        files.append(rel(c["file"]))
    r = _latency_of(recs)
    if r is not None:
        r["files"] = files
    return r


def smoke_latency() -> dict:
    """M1's closed-loop smoke (outputs/smoke/eval: 300-step checkpoints, TO1 unperturbed, 3 trials, one process per
    GPU): per-inference time of the static (U, K) and dynamic (L, GL) indices."""
    out = {}
    for d in sorted((CI / "outputs" / "smoke" / "eval").glob("smoke_*")):
        f = d / "none" / "libero_object" / "task_09.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        x = _latency_of([t.get("retrieval") for t in r["trials"]])
        if x is not None:
            out[d.name.replace("smoke_", "")] = {**x, "trials": r["num_trials"], "index": (r.get("demo") or {}).get("index"),
                                                 "dynamic": (r.get("demo") or {}).get("dynamic"), "file": rel(f)}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# training logs, gates, pipeline time, demo_swap's reference


def train_log(name: str, path=None) -> dict | None:
    import step_time

    f = pathlib.Path(path) if path is not None else CI / "logs" / f"train_{name}.log"
    if not f.exists():
        return None
    prog, steps = step_time.parse(str(f))
    w = step_time.window(prog, 1000, 19999)
    return {"log": rel(f), "s_per_step_1000_19999": None if w is None else round(w[0], 3),
            "last_step": prog[-1][0] if prog else None, "loss_step0": steps[0][2] if steps else None,
            "loss_nan": sum(1 for _, g, l in steps if not (np.isfinite(l) and np.isfinite(g))),
            "loss_mean_19000_19999": (float(np.mean([l for s, _, l in steps if s >= 19000]))
                                      if any(s >= 19000 for s, _, _ in steps) else None),
            "losses": [[s, l] for s, _, l in steps]}


def gate(model: str, ref: str = "cf_a2") -> dict | None:
    """G1 / G2 (section 5.2): per trial (success, steps) of the four held-out tasks unperturbed against layout_test's
    cf_a2 results, recomputed from the files where they are now."""
    n, diff, files = 0, [], []
    sa = sb = 0
    for k in HELD:
        a, b = D.cell(model, "none", k), D.cell(ref, "none", k)
        if a is None or b is None:
            return None
        for i in range(50):
            n += 1
            sa += a["succ"][i]
            sb += b["succ"][i]
            if (a["succ"][i], a["steps"][i]) != (b["succ"][i], b["steps"][i]):
                diff.append([k, i])
        files += [rel(a["file"]), rel(b["file"])]
    return {"trials": n, "different": diff, "identical": not diff, "success": sa, "success_ref": sb, "files": files}


def pipeline_stages() -> dict:
    out = {}
    for f in sorted((CI / "outputs" / "pipeline").glob("*.done")):
        txt = f.read_text().strip()
        m = re.search(r"([0-9.]+) h since M0 start", txt)
        out[f.stem] = {"hours": float(m.group(1)) if m else None, "text": txt, "file": rel(f)}
    return out


def ds_reference() -> dict | None:
    """demo_swap's CF* part-swap cells (S1, S2 rendered without the layout_test protocol; section 1.3), read only."""
    f = D.ZW / "demo_swap" / "outputs" / "report" / "numbers.json"
    if not f.exists():
        return None
    cl = json.loads(f.read_text())["closed_loop"]["cf_a2"]
    return {"file": rel(f), "task": cl["all_task"]["total"]["success"], "dimg": cl["img_mm"]["total"]["success"],
            "dact": cl["act_mm"]["total"]["success"], "n": cl["all_task"]["total"]["n"]}


# ---------------------------------------------------------------------------------------------------------------------


def compute() -> dict:
    best = best_index()
    if best:
        LABEL[f"ci_{best}_s43"] = f"{best.upper()} 种子 43"
        LABEL[f"ci_v9_{best}"] = f"v9 + {best.upper()}"
        LABEL[f"ci_{best}"] = best.upper()
    N = {"time_utc": time.strftime("%F %T", time.gmtime()), "best": best,
         "paths": {k: str(v) for k, v in PATHS.items()},
         "best_selection": json.loads((OUT / "best.json").read_text()) if (OUT / "best.json").exists() else None}
    ours = ["cf_a2", "ci_u_s43", "ci_k", "ci_l", "ci_gl", "replay_phase"]
    if best:
        ours += [f"ci_{best}_s43", f"ci_v9_{best}"]
    N["tables"] = {m: table(m) for m in ours + EXISTING}
    # seed difference of U (section 6)
    N["S_U"] = {}
    for m in METRICS:
        r = compare("ci_u_s43", "cf_a2", m)
        N["S_U"][f"{m[0]}|{m[1]}"] = None if r is None else abs(r["diff_pp"])
    SU = N["S_U"]
    # v9's seed difference per metric from its two result sets (the three of section 6 must come out as 18, 0, 12)
    N["v9_seed_diff"] = {}
    for m in METRICS:
        a, b = N["tables"]["rl_mate_nat_shf"].get(f"{m[0]}|{m[1]}"), N["tables"]["rl_mate_nat_shf_s43"].get(f"{m[0]}|{m[1]}")
        if a and b:
            N["v9_seed_diff"][f"{m[0]}|{m[1]}"] = {"count": abs(a["success"] - b["success"]), "n": a["n"],
                                                   "pp": 100 * abs(a["success"] - b["success"]) / a["n"]}
    for m, v in V9_SEED_DIFF_GOAL.items():
        assert N["v9_seed_diff"][f"{m[0]}|{m[1]}"]["count"] == v, (m, N["v9_seed_diff"])

    def v9_limit(key):
        return max(N["v9_seed_diff"].get(key, {}).get("pp", 0.0), SU.get(key) or 0.0)

    # question 1
    q1 = {"single_seed": {}, "best": None}
    for x in ("ci_k", "ci_l", "ci_gl"):
        q1["single_seed"][x] = {}
        for m in METRICS:
            key = f"{m[0]}|{m[1]}"
            q1["single_seed"][x][key] = mark_seed(compare(x, "cf_a2", m), SU.get(key))
    if best:
        q1["best"] = {}
        for m in METRICS:
            s42 = compare(f"ci_{best}", "cf_a2", m)
            s43 = compare(f"ci_{best}_s43", "ci_u_s43", m)
            pool = pooled([(f"ci_{best}", "cf_a2"), (f"ci_{best}_s43", "ci_u_s43")], m)
            verdict = None
            if pool is not None and s42 is not None and s43 is not None:
                if pool["diff_pp"] >= 10 and pool["p"] < 0.01 and s42["diff_pp"] > 0 and s43["diff_pp"] > 0:
                    verdict = "best 比 U 好"
                elif pool["diff_pp"] <= -10 and pool["p"] < 0.01 and s42["diff_pp"] < 0 and s43["diff_pp"] < 0:
                    verdict = "best 比 U 差"
                else:
                    verdict = "没有判定为好或差"
            q1["best"][f"{m[0]}|{m[1]}"] = {"seed42": s42, "seed43": mark_seed(s43, SU.get(f"{m[0]}|{m[1]}")),
                                            "pooled": pool, "verdict": verdict}
    N["q1"] = q1
    # question 2
    q2 = {"shift10": {}, "d": {}, "vs_replay_phase": {}, "vs_ref_paired": {}, "S_U_indicator": {}, "v9_seed_indicator": {}}
    for m in ours + EXISTING:
        t = N["tables"].get(m, {}).get("held|shift10")
        if t is not None:
            q2["shift10"][m] = {"nearer_old_frac": t.get("nearer_old_frac"), "lost_old": t.get("lost_old"),
                                "first_close": t["first_close"], "none_success": t.get("none_success")}
    for kind in ("old", "lost_old"):
        r = compare_indicator("ci_u_s43", "cf_a2", kind)
        q2["S_U_indicator"][kind] = None if r is None else abs(r["diff_pp"])
        r = compare_indicator("rl_mate_nat_shf_s43", "rl_mate_nat_shf", kind)
        q2["v9_seed_indicator"][kind] = None if r is None else abs(r["diff_pp"])
    refs = {"ci_k": "cf_a2", "ci_l": "cf_a2", "ci_gl": "cf_a2"}
    if best:
        refs[f"ci_{best}_s43"] = "ci_u_s43"
        refs[f"ci_v9_{best}"] = "rl_mate_nat_shf"
    for m, ref in refs.items():
        q2["vs_ref_paired"][m] = {"ref": ref}
        for kind in ("old", "lost_old"):
            lim = q2["S_U_indicator"][kind]
            if ref == "rl_mate_nat_shf":
                lim = max(lim or 0.0, q2["v9_seed_indicator"][kind] or 0.0)
            q2["vs_ref_paired"][m][kind] = mark_seed(compare_indicator(m, ref, kind), lim)
    d_models = ["cf_a2"] + ([f"ci_{best}"] if best else [])
    for m in d_models:
        q2["d"][m] = {"task": N["tables"][m].get("held|none")}
        for kind in ("dact", "dimg"):
            q2["d"][m][kind] = table(f"{m}_{kind}").get("held|none")
            q2["d"][m][f"vs_own_{kind}"] = mark_seed(compare(f"{m}_{kind}", m, ("held", "none")), SU.get("held|none"))
        if m != "cf_a2":
            q2["d"][m]["vs_U"] = {kind: mark_seed(compare(f"{m}_{kind}", f"cf_a2_{kind}", ("held", "none")), SU.get("held|none"))
                                  for kind in ("dact", "dimg")}
    q2["ds_reference"] = ds_reference()
    for x in ("ci_l", "ci_gl"):
        r = mark_seed(compare(x, "replay_phase", ("held", "none")), SU.get("held|none"))
        if r is not None:
            # "p >= 0.05 and difference < 5 pp", read as |difference| < 5 pp (as the class "no clear difference")
            r["indistinguishable"] = r["p"] >= 0.05 and abs(r["diff_pp"]) < 5
            r["indistinguishable_signed_reading"] = r["p"] >= 0.05 and r["diff_pp"] < 5
        q2["vs_replay_phase"][x] = r
    N["q2"] = q2
    # question 3
    q3 = {"vs_phase": {}, "alignment_error": {}}
    for x in ("ci_l", "ci_gl"):
        q3["vs_phase"][x] = {}
        for a in ("time", "state", "vis"):
            q3["vs_phase"][x][a] = {f"{g}|{p}": mark_seed(compare(f"{x}_{a}", x, (g, p)), SU.get(f"{g}|{p}"))
                                    for g, p in PRIMARY}
        for a, m in (("phase", x), ("time", f"{x}_time"), ("state", f"{x}_state"), ("vis", f"{x}_vis")):
            q3["alignment_error"][f"{x}|{a}"] = alignment_errors(m)
    N["q3"] = q3
    # question 4
    q4 = {}
    if best:
        for m in METRICS:
            key = f"{m[0]}|{m[1]}"
            q4[key] = mark_seed(compare(f"ci_v9_{best}", "rl_mate_nat_shf", m), v9_limit(key))
    N["q4"] = q4
    # question 5
    q5 = None
    if best and q1["best"]:
        prim = {f"{g}|{p}": q1["best"][f"{g}|{p}"] for (g, p) in PRIMARY}
        higher = [k for k, v in prim.items() if v["pooled"] is not None and v["pooled"]["class"] == "更高"
                  and v["verdict"] == "best 比 U 好"]
        uppers = {k: v["pooled"]["ci_pp"][1] for k, v in prim.items() if v["pooled"] is not None}
        q5 = {"switch_index": bool(higher), "higher_metrics": higher, "pooled_ci_upper_pp": uppers,
              "not_bottleneck": {k: u < 10 for k, u in uppers.items()}}
    N["q5"] = q5
    # all paired comparisons of section 4 of the report (single-seed rows marked with S_U; v9 with question 4's limit)
    rows = [("ci_k", "cf_a2"), ("ci_l", "cf_a2"), ("ci_gl", "cf_a2"), ("ci_u_s43", "cf_a2")]
    if best:
        rows += [(f"ci_{best}_s43", "ci_u_s43"), (f"ci_v9_{best}", "rl_mate_nat_shf")]
    N["pairwise"] = []
    for a, b in rows:
        row = {"a": a, "b": b, "metrics": {}}
        for m in TABLE_ORDER:
            key = f"{m[0]}|{m[1]}"
            r = compare(a, b, m)
            if a == "ci_u_s43":
                pass  # this row is S_U itself
            elif b == "rl_mate_nat_shf":
                r = mark_seed(r, v9_limit(key))
            else:
                r = mark_seed(r, SU.get(key))
            row["metrics"][key] = r
        N["pairwise"].append(row)
    # sources of the answers (result directories; each cell = task_XX.json + task_XX.layout.json)
    pp = ["none", "shift10"]
    N["sources"] = {
        "q1": src(["ci_k", "ci_l", "ci_gl", "cf_a2"], pp) + (src([f"ci_{best}_s43", "ci_u_s43"], pp) if best else [])
        + ["$CI/outputs/report/best.json"],
        "q2": src(["ci_k", "ci_l", "ci_gl", "cf_a2", "replay_phase"] + ([f"ci_{best}_s43", "ci_u_s43", f"ci_v9_{best}",
                                                                         "rl_mate_nat_shf"] if best else []), pp)
        + src([f"{m}_{k}" for m in d_models for k in ("dact", "dimg")], ["none"]),
        "q3": src(["ci_l", "ci_gl"] + [f"{x}_{a}" for x in ("ci_l", "ci_gl") for a in ("time", "state", "vis")], pp),
        "q4": (src([f"ci_{best}_s43", "ci_u_s43", f"ci_v9_{best}", "rl_mate_nat_shf", "rl_mate_nat_shf_s43"], D.PERTURBS)
               if best else []),
        "q5": src([f"ci_{best}", "cf_a2", f"ci_{best}_s43", "ci_u_s43"], pp) if best else [],
    }
    # latency, training, gates, time
    N["latency"] = {m: latency(m) for m in ["g2_cf_a2", "ci_k", "ci_l", "ci_gl", "ci_u_s43"] +
                    ([f"ci_{best}_s43", f"ci_v9_{best}"] if best else [])}
    N["latency_smoke"] = smoke_latency()
    N["training"] = {n: train_log(n) for n in ["ci_l", "ci_gl", "ci_k", "ci_u_s43"] +
                     ([f"ci_{best}_s43", f"ci_v9_{best}"] if best else [])}
    tl, tg = N["training"].get("ci_l"), N["training"].get("ci_gl")
    if tl and tg and tl["s_per_step_1000_19999"] and tg["s_per_step_1000_19999"]:
        N["gl_vs_l_step_time_pct"] = 100 * (tg["s_per_step_1000_19999"] / tl["s_per_step_1000_19999"] - 1)
    # references (read only): CF* = cf_a2 and v9 = rl_mate_nat_shf
    N["training_reference"] = {"cf_a2": train_log("cf_a2", D.ZW / "contextflow_pi05" / "logs" / "train_cf_a2.log"),
                               "rl_mate_nat_shf": train_log("rl_mate_nat_shf",
                                                            D.ZW / "relayout" / "logs" / "train_rl_mate_nat_shf.log")}
    N["gates"] = {"G1": gate("g1_cf_a2"), "G2": gate("g2_cf_a2")}
    N["pipeline"] = pipeline_stages()
    return N


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    N = compute()
    import report_md

    md = report_md.render(N)  # also makes the figures and adds their numbers to N (index figure)
    slim = json.loads(json.dumps(N, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))
    (OUT / "numbers.json").write_text(json.dumps(slim, indent=1, ensure_ascii=False))
    (OUT / "REPORT.md").write_text(md)
    inline = re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.png)\)",
                    lambda m: f"![{m.group(1)}](data:image/png;base64,{base64.b64encode((OUT / m.group(2)).read_bytes()).decode()})",
                    md)
    (OUT / "REPORT_inline.md").write_text(inline)
    print(f"wrote {OUT}/REPORT.md, REPORT_inline.md, numbers.json")


if __name__ == "__main__":
    # run as the module make_report (report_md and report_fig import it), so the labels set in compute() are theirs too
    import make_report

    make_report.main()
