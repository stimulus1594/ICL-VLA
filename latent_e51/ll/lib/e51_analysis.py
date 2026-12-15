"""E5.1 analysis (latent_e51/GOAL_train.md section 1.8).

  python -m e51_analysis    -> outputs/report/e51_stats.json (reads the e51t_* results, outputs/bank/, e51_goals.json)

Scenes: L1 (group, hidden goal, init state), L2 (task, theta, init state). Blocks (BLOCKS): l1_trained (bowl and
switch, 75 scenes; the "L1" of G2), l1_bowl (45), l1_switch (30), l1_wine (100), l1_all (trained + wine, 175), l2_train
(the training angles, 270), l2_t15 (90), l2_t45 (90).
Branches (4 attempts per scene): H = e51t_h [attempt 1] + branches.history, R = e51t_h [attempt 1] +
branches.no_history (same model, empty context, same seeds), NH = e51t_nh, R0 = e51t_b0; the oracle's q = e51t_or
attempt 1; controls A = e51t_ca attempt 2, B = e51t_cb attempt 2 (L1 only).
Per block and branch: retry_stats.summarize (per attempt; cumulative within k = 1..4 with the scene bootstrap 95%
interval, 2000 resamples; conditional with Wilson intervals; scene classes). Cumulative and conditional rates use only
the attempts up to the first success (E7.1's rule; H's later attempts still run, with the most recent failure as
context). Paired exact McNemar tests over scenes on "success within K", K = 2 and 4: H-R, H-NH, H-R0, R-NH.
Controls: attempt 1 is the same in H, R, A and B (e51t_checks), so only attempt 2 is compared, on the scenes whose
attempt 1 failed: the share of attempt-2 successes of A / B against H's and R's attempt 2, paired McNemar. B drops the
scenes whose oracle attempt did not succeed (empty context; counted). A in L1 is also split by whether the context's
attempt completed this scene's hidden goal.
L1: the candidate attempt 1 selected (incl. none) for R (= H's attempt 1), NH and R0, counted once per (group, init
state) (attempt 1 does not depend on the hidden goal); reselection at attempts k >= 2 up to the first success: the
attempt completes the candidate the most recent attempt completed wrongly ("recent"), or one that an earlier attempt
(not the most recent) completed wrongly ("earlier"); shares of all such attempts and of those where it was possible.
Offline labels: e51_goals.json (what the "none" attempts did). Bayes references (e51_bayes): per group with the
oracle's measured q and the group's N, pooled weighted by scenes; rows with N = 5; the gaps between the three
references at K = 2 and 4.
G2 (section 1.8, read as fixed before the evaluation): plan 7.7 "L1: H's 4-attempt cumulative >= R's + 15 points and
within 10 points of the Bayes reference; the controls not significantly different from R"; plan 10 "L1: H >= R + 15
points within 4, the controls give no gain". L1 = l1_trained; Bayes reference = posterior sampling (q, N per group,
pooled by scenes), the gap to "last failure only" reported too; no significant difference = paired McNemar of the
control's attempt 2 against R's attempt 2, p >= 0.05 (A and B); no gain = the control's attempt-2 share <= R's. The same
comparisons at K = 2 are reported as well.
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys
import time

import cells as C
import e51_bayes as BY
import latent
import multi_attempt as M
import retry_stats as R

LL = C.LL
REP = LL / "outputs/report"
BRANCHES = {"H": ("h", "history"), "R": ("h", "no_history"), "NH": ("nh", None), "R0": ("b0", None)}
PAIRS = [("H", "R"), ("H", "NH"), ("H", "R0"), ("R", "NH")]
G2_MIN_GAIN, G2_BAYES_GAP, G2_ALPHA = 15.0, 10.0, 0.05
# latent_e51/GOAL_train.md section 1.8, verbatim
G2_READING = [
    "计划第 7.7 节：\"L1 上 H 比 R 的 4 次累计高 ≥ 15 个点，并且和 Bayes 参考差距在 10 个点以内；对照组和 R 没有显著差别。\"",
    "计划第 10 节：\"E5.1：L1 上 H 比 R 的 4 次累计高 ≥ 15 个点，对照组没有提升\"。",
    "事先定的读法：\"L1\"是训练过的两组（75 个场景），wine 和合在一起的结果另外报告；\"Bayes 参考\"是记住全部失败的后验采样，"
    "按组的 q、N 算，按场景数合并，另外报告和\"只排除最近一次\"的差距；\"没有显著差别\"是对照的第 2 次和 R 的第 2 次配对 "
    "McNemar p ≥ 0.05；\"没有提升\"是对照的第 2 次不高于 R。",
    "同样的比较在 K = 2 上也报告。",
]


def load(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def write_json(name: str, obj) -> pathlib.Path:
    REP.mkdir(parents=True, exist_ok=True)
    p = REP / name
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def scene_key(cond: str, suite: str, tid: int, init_state: int) -> tuple:
    if cond.startswith("l1h_"):
        _, g, h = cond.split("_")
        return ("l1", g, h, init_state)
    return ("l2", f"{suite}/{tid}", int(cond[4:]), init_state)


def blocks_of(key: tuple, train_thetas: list[int], test_thetas: list[int]) -> list[str]:
    if key[0] == "l1":
        g = key[1]
        if g in C.E51T_TRAINED:
            return ["l1_trained", f"l1_{g}", "l1_all"]
        return [f"l1_{g}", "l1_all"]
    th = key[2]
    if th in train_thetas:
        return ["l2_train"]
    if th in test_thetas:
        return [f"l2_t{th:02d}"]
    raise ValueError(f"angle {th} is neither a training nor a test angle")


def load_scenes() -> dict[tuple, dict]:
    """scene key -> {"H", "R", "NH", "R0": attempt records (4), "oracle": record, "A", "B": records (2) or None,
    "bank_a", "bank_b": the bank entries}."""
    out: dict[tuple, dict] = {}
    for cond, suite, tid in C.e51t_scene_conds("h"):
        res = {}
        for c in C.E51T_CONDS:
            cell = f"e51t_{c}/{cond}/{suite}/{tid}"
            if c == "cb" and not cond.startswith("l1h_"):
                continue
            res[c] = load(C.result_path(cell))
            if c in ("ca", "cb"):
                res[c + "_bank"] = load(C.bank_path(cell))["entries"]
        trials = {c: {tr["init_state"]: tr for tr in res[c]["trials"]} for c in C.E51T_CONDS if c in res}
        for i in sorted(trials["h"]):
            key = scene_key(cond, suite, tid, i)
            sc = {br: R.chain_attempts(trials[c][i], b) for br, (c, b) in BRANCHES.items()}
            sc["oracle"] = trials["or"][i]["attempts"][0]
            sc["A"] = trials["ca"][i]["attempts"]
            sc["bank_a"] = res["ca_bank"][str(i)]
            sc["B"] = trials["cb"][i]["attempts"] if "cb" in trials else None
            sc["bank_b"] = res["cb_bank"][str(i)] if "cb" in trials else None
            out[key] = sc
    return out


def rows(scs: list[dict], br: str) -> list[list[bool]]:
    return [[bool(a["success"]) for a in s[br]] for s in scs]


def pct(x: float) -> float:
    return 100.0 * x


def controls(scs: list[dict], keys: list[tuple]) -> dict:
    """Attempt 2 of the controls against H's and R's attempt 2 on the scenes whose attempt 1 failed."""
    out = {}
    fail1 = [j for j, s in enumerate(scs) if not s["H"][0]["success"]]
    for ctl in ("A", "B"):
        if any(s[ctl] is None for s in scs):
            continue
        use = [j for j in fail1 if not (ctl == "B" and scs[j]["bank_b"]["npz"] is None)]
        dropped = [j for j in fail1 if ctl == "B" and scs[j]["bank_b"]["npz"] is None]
        z = {"scenes_attempt1_failed": len(fail1), "used": len(use), "dropped_empty_context": len(dropped)}
        if use:
            c2 = [[bool(scs[j][ctl][1]["success"])] for j in use]
            for ref in ("H", "R"):
                r2 = [[bool(scs[j][ref][1]["success"])] for j in use]
                z[f"vs_{ref}"] = R.mcnemar(c2, r2, K=1)
            z["control_successes"] = sum(x[0] for x in c2)
            z["control_rate"] = z["control_successes"] / len(use)
            z["control_wilson95"] = R.wilson(z["control_successes"], len(use))
            for ref in ("H", "R"):
                k = sum(bool(scs[j][ref][1]["success"]) for j in use)
                z[f"{ref}_successes"], z[f"{ref}_rate"], z[f"{ref}_wilson95"] = k, k / len(use), R.wilson(k, len(use))
            if ctl == "A" and keys[0][0] == "l1":  # split by the completed candidate of the context's attempt
                split = {}
                for flag in (True, False):
                    sel = [j for j in use if (scs[j]["bank_a"].get("completed") == keys[j][2]) == flag]
                    split["context_completed_hidden_goal" if flag else "context_did_not_complete_hidden_goal"] = {
                        "scenes": len(sel), "control_successes": sum(bool(scs[j]["A"][1]["success"]) for j in sel),
                        "R_successes": sum(bool(scs[j]["R"][1]["success"]) for j in sel),
                        "H_successes": sum(bool(scs[j]["H"][1]["success"]) for j in sel)}
                z["by_context"] = split
        out[ctl] = z
    return out


def l1_choices(scs: list[dict], keys: list[tuple]) -> dict:
    """First-attempt candidate (once per (group, init state)) and the reselection shares (module docstring)."""
    out = {"first_attempt": {}, "reselection": {}}
    seen = {}
    for s, k in zip(scs, keys):
        seen.setdefault((k[1], k[3]), s)
    for br in ("R", "NH", "R0"):
        cnt = collections.Counter(str(s[br][0]["l1"]["selected"] or "none") for s in seen.values())
        out["first_attempt"][br] = {"init_states": len(seen), "counts": dict(sorted(cnt.items()))}
    for br in ("H", "R", "NH", "R0"):
        z = {"attempts": 0, "prev_wrong": 0, "recent": 0, "earlier_possible": 0, "earlier": 0, "none": 0,
             "completed_some": 0}
        for s in scs:
            att = s[br]
            for k in range(1, len(att)):
                if any(a["success"] for a in att[:k]):
                    break
                sel = [a["l1"]["selected"] for a in att]
                missed = {x for x in sel[:k] if x is not None}  # wrong completions so far (no success before k)
                prev = sel[k - 1]
                z["attempts"] += 1
                z["none"] += sel[k] is None
                z["completed_some"] += sel[k] is not None
                if prev is not None:
                    z["prev_wrong"] += 1
                    z["recent"] += sel[k] == prev
                earlier = missed - {prev}
                if earlier:
                    z["earlier_possible"] += 1
                    z["earlier"] += sel[k] in earlier
        for a, b in (("recent", "attempts"), ("recent", "prev_wrong"), ("earlier", "attempts"),
                     ("earlier", "earlier_possible")):
            z[f"{a}_per_{b}"] = z[a] / z[b] if z[b] else None
        out["reselection"][br] = z
    return out


def bayes(scs_by_group: dict[str, list[dict]]) -> dict:
    groups = []
    for g, scs in scs_by_group.items():
        k = sum(bool(s["oracle"]["success"]) for s in scs)
        groups.append({"name": g, "N": len(latent.GROUPS[g]["candidates"]), "q": k / len(scs), "q_successes": k,
                       "scenes": len(scs)})
    ref = BY.pooled(groups)
    ref["gaps"] = BY.gaps(ref["pooled"])
    ref["n5"] = BY.pooled([dict(g, N=5) for g in groups])
    ref["n5"]["gaps"] = BY.gaps(ref["n5"]["pooled"])
    return ref


def block_stats(name: str, scs: list[dict], keys: list[tuple]) -> dict:
    out = {"scenes": len(scs), "branches": {}, "mcnemar": {}}
    for br in BRANCHES:
        out["branches"][br] = R.summarize(rows(scs, br))
    for a, b in PAIRS:
        out["mcnemar"][f"{a}-{b}"] = {f"within_{k}": R.mcnemar(rows(scs, a), rows(scs, b), K=k) for k in (2, 4)}
    k = sum(bool(s["oracle"]["success"]) for s in scs)
    out["oracle"] = {"successes": k, "n": len(scs), "q": k / len(scs), "wilson95": R.wilson(k, len(scs))}
    out["controls"] = controls(scs, keys)
    if keys[0][0] == "l1":
        out["l1_choices"] = l1_choices(scs, keys)
        by_group = collections.OrderedDict()
        for s, kk in zip(scs, keys):
            by_group.setdefault(kk[1], []).append(s)
        out["bayes"] = bayes(by_group)
    return out


def g2(block: dict) -> dict:
    """The pre-registered reading of G2 on l1_trained (module docstring)."""
    br = block["branches"]
    out = {}
    for K in (4, 2):
        h, r = br["H"]["cumulative"][K - 1], br["R"]["cumulative"][K - 1]
        post = block["bayes"]["pooled"]["posterior"][K - 1]
        last = block["bayes"]["pooled"]["last_only"][K - 1]
        z = {"H": h, "R": r, "H_minus_R_points": pct(h - r), "bayes_posterior": post, "bayes_last_only": last,
             "H_minus_bayes_points": pct(h - post), "H_minus_last_only_points": pct(h - last),
             "mcnemar_H_R": block["mcnemar"]["H-R"][f"within_{K}"]}
        z["gain_ok"] = z["H_minus_R_points"] >= G2_MIN_GAIN
        z["bayes_ok"] = abs(z["H_minus_bayes_points"]) <= G2_BAYES_GAP
        ctl = {}
        for c, v in block["controls"].items():
            if "vs_R" not in v:
                continue
            ctl[c] = {"p_vs_R": v["vs_R"]["p_exact"], "control_rate": v["control_rate"], "R_rate": v["R_rate"],
                      "not_significant": v["vs_R"]["p_exact"] >= G2_ALPHA, "no_gain": v["control_rate"] <= v["R_rate"],
                      "used": v["used"]}
        z["controls"] = ctl
        z["controls_not_significant"] = bool(ctl) and all(x["not_significant"] for x in ctl.values())
        z["controls_no_gain"] = bool(ctl) and all(x["no_gain"] for x in ctl.values())
        z["plan_7_7"] = z["gain_ok"] and z["bayes_ok"] and z["controls_not_significant"]
        z["plan_10"] = z["gain_ok"] and z["controls_no_gain"]
        z["met"] = z["plan_7_7"] and z["plan_10"]
        out[f"K{K}"] = z
    out["met"] = out["K4"]["met"]
    out["reading"] = G2_READING
    out["implemented_as"] = ("gain_ok: H - R >= 15 points; bayes_ok: |H - posterior sampling| <= 10 points; "
                             "controls_not_significant: every control's attempt-2 McNemar against R p >= 0.05; "
                             "controls_no_gain: every control's attempt-2 share <= R's; plan_7_7 = gain_ok and bayes_ok and "
                             "controls_not_significant; plan_10 = gain_ok and controls_no_gain; met = both (K = 4)")
    return out


def stats() -> dict:
    th = C.e51t_thetas()
    scenes = load_scenes()
    blocks: dict[str, list] = collections.OrderedDict(
        (b, []) for b in ("l1_trained", "l1_bowl", "l1_switch", "l1_wine", "l1_all", "l2_train", "l2_t15", "l2_t45"))
    for key in scenes:
        for b in blocks_of(key, th["train"], th["test"]):
            blocks.setdefault(b, []).append(key)
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "code": M.VERSION, "thetas": th, "blocks": {}}
    for b, keys in blocks.items():
        if not keys:
            continue
        out["blocks"][b] = block_stats(b, [scenes[k] for k in keys], keys)
        out["blocks"][b]["scene_keys"] = [list(k) for k in keys]
    out["g2"] = g2(out["blocks"]["l1_trained"])
    goals = REP / "e51_goals.json"
    if goals.exists():
        g = load(goals)
        out["offline_labels"] = {"candidates_agree": g["candidates_agree"], "n": g["n"], "none_attempts": g["none_attempts"],
                                 "disagreements": g.get("disagreements")}
    # H's attempts after a success and the contexts used
    h = [s["H"] for s in scenes.values()]
    out["h_attempts_after_a_success"] = sum(1 for att in h for k, a in enumerate(att) if any(x["success"] for x in att[:k]))
    out["h_context_used"] = dict(collections.Counter(str((a.get("context") or {}).get("context_attempt"))
                                                     for att in h for a in att[1:]))
    write_json("e51_stats.json", out)
    return out


def main(argv: list[str]) -> None:
    r = stats()
    for b, v in r["blocks"].items():
        print(b, v["scenes"], {br: [round(x, 3) for x in s["cumulative"]] for br, s in v["branches"].items()},
              "q", round(v["oracle"]["q"], 3))
    print(json.dumps(r["g2"]["K4"], indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
