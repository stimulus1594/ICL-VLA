"""ici_rr M1 gate (ici_rr/GOAL.md 4): b0 and r1 on init states 40-44 against r5hcz's val, trial by trial, paired by
(suite, task_id, init_state). Writes outputs/m1/gate.json; exit 1 if G1, G2 or G3 fails (or a 3.3 check fails).

  G1 (b0 vs R3 val): the 3 demo ids of each trial's query 0 equal rank by rank and every similarity differs by
     < 1e-3; 40/40. Exception (passes, recorded): two adjacent ranks swapped while r5hcz's similarities of the two
     differ by < 1e-3 (similarities then compared id by id).
  G2 (b0 vs R3 val): query 0's n_tokens equal in >= 36/40, median |confidence difference| of query 0 < 0.005, total
     successes differ by <= 3. Recorded: trials with the same outcome, trials whose query records (retrieved ids,
     T_sub, n_tokens) are all identical, the first diverging query of the other trials.
  G3 (r1 vs R1 val): as G2 for query 0 (n_tokens, confidence), successes differ by <= 5; recorded: same outcomes.
Before the comparison, all 16 files of each group pass the checks of GOAL.md 3.3 (rr_common.check_group).

  python3 scripts/rr_gate.py [--out outputs/m1/gate.json]
  python3 scripts/rr_gate.py --selftest     # the comparison code on r5hcz files only (no 3.3 checks)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import rr_common as C

SIM_TOL = 1e-3
N_TOK_MIN = 36
CONF_MED_MAX = 0.005
SUCC_MAX = {"b0": 3, "r1": 5}


def rec_of(r: dict) -> tuple:
    return (tuple(x["id"] for x in r.get("retrieved") or []), r.get("t_sub"), r.get("n_tokens"))


def g1(ours: dict, theirs: dict) -> dict:
    rows, n_pass, swaps = [], 0, []
    for k in sorted(theirs):
        a, b = ours[k]["trial"]["retrieval"][0], theirs[k]["trial"]["retrieval"][0]
        assert a["query"] == b["query"] == 0 and a["retrieve_reason"] == b["retrieve_reason"] == ["first"], k
        ia, ib = [x["id"] for x in a["retrieved"]], [x["id"] for x in b["retrieved"]]
        sa, sb = a["similarities"], b["similarities"]
        row = {"key": list(k), "gpu": ours[k]["gpu"], "ids": ia, "ids_r5hcz": ib, "sims": sa, "sims_r5hcz": sb}
        if ia == ib:
            d = max(abs(x - y) for x, y in zip(sa, sb))
            row.update(kind="same order", max_sim_diff=d, ok=d < SIM_TOL)
        else:
            row.update(kind="different", ok=False)
            for j in range(len(ia) - 1):
                sw = ia[:j] + [ia[j + 1], ia[j]] + ia[j + 2:]
                if sw == ib and abs(sb[j] - sb[j + 1]) < SIM_TOL:
                    by_id = {i: s for i, s in zip(ib, sb)}
                    d = max(abs(s - by_id[i]) for i, s in zip(ia, sa))
                    row.update(kind=f"adjacent swap of ranks {j + 1}/{j + 2}", max_sim_diff=d, ok=d < SIM_TOL,
                               r5hcz_sim_gap=abs(sb[j] - sb[j + 1]))
                    swaps.append(row)
                    break
        n_pass += row["ok"]
        rows.append(row)
    diffs = [r["max_sim_diff"] for r in rows if "max_sim_diff" in r]
    return {"n": len(rows), "n_pass": n_pass, "pass": n_pass == len(rows) == 40, "swaps": len(swaps),
            "max_sim_diff": max(diffs) if diffs else None, "trials": rows}


def g23(ours: dict, theirs: dict, succ_max: int, icl: bool) -> dict:
    rows = []
    for k in sorted(theirs):
        ta, tb = ours[k]["trial"], theirs[k]["trial"]
        a, b = ta["retrieval"][0], tb["retrieval"][0]
        row = {"key": list(k), "gpu": ours[k]["gpu"], "n_tokens": a["n_tokens"], "n_tokens_r5hcz": b["n_tokens"],
               "conf": a["confidence"], "conf_r5hcz": b["confidence"], "conf_diff": a["confidence"] - b["confidence"],
               "success": ta["success"], "success_r5hcz": tb["success"], "steps": ta["steps"],
               "steps_r5hcz": tb["steps"], "n_queries": len(ta["retrieval"]), "n_queries_r5hcz": len(tb["retrieval"])}
        ra = [rec_of(r) for r in ta["retrieval"]]
        rb = [rec_of(r) for r in tb["retrieval"]]
        row["records_identical"] = ra == rb
        if ra != rb:
            j = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x != y), min(len(ra), len(rb)))
            row["first_divergence_query"] = j
            if j < min(len(ra), len(rb)):
                row["first_divergence_fields"] = [n for n, x, y in zip(("ids", "t_sub", "n_tokens"), ra[j], rb[j])
                                                  if x != y]
                row["first_divergence_step"] = ta["retrieval"][j]["step"]
            else:
                row["first_divergence_fields"] = ["number of queries"]
        rows.append(row)
    n_tok = sum(r["n_tokens"] == r["n_tokens_r5hcz"] for r in rows)
    abs_d = [abs(r["conf_diff"]) for r in rows]
    s_a = sum(r["success"] for r in rows)
    s_b = sum(r["success_r5hcz"] for r in rows)
    crit = {"n_tokens_equal >= 36": n_tok >= N_TOK_MIN, "median |conf diff| < 0.005": statistics.median(abs_d) <
            CONF_MED_MAX, f"|success diff| <= {succ_max}": abs(s_a - s_b) <= succ_max}
    by_gpu = {}
    for r in rows:
        g = by_gpu.setdefault(str(r["gpu"]), {"n": 0, "n_tokens_equal": 0, "records_identical": 0})
        g["n"] += 1
        g["n_tokens_equal"] += r["n_tokens"] == r["n_tokens_r5hcz"]
        g["records_identical"] += r["records_identical"]
    div = [r for r in rows if not r["records_identical"]]
    return {"n": len(rows), "n_tokens_equal": n_tok, "median_abs_conf_diff": statistics.median(abs_d),
            "median_signed_conf_diff": statistics.median(r["conf_diff"] for r in rows),
            "max_abs_conf_diff": max(abs_d), "success": s_a, "success_r5hcz": s_b, "success_diff": s_a - s_b,
            "same_outcome": sum(r["success"] == r["success_r5hcz"] for r in rows),
            "records_identical": sum(r["records_identical"] for r in rows),
            "first_divergence_query": {str(q): sum(1 for r in div if r["first_divergence_query"] == q)
                                       for q in sorted({r["first_divergence_query"] for r in div})},
            "first_divergence_fields": {f: sum(1 for r in div if f in r["first_divergence_fields"])
                                        for f in ("ids", "t_sub", "n_tokens", "number of queries")},
            "by_gpu": by_gpu, "criteria": crit, "pass": all(crit.values()), "icl": icl, "trials": rows}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=f"{C.RC}/outputs/m1/gate.json")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    r3v, r1v = C.r5_trials("r3_val"), C.r5_trials("r1_val")
    if a.selftest:
        gt = C.r5_trials("r3_gt")
        res = {"R3 val vs itself": {"G1": {k: v for k, v in g1(r3v, r3v).items() if k != "trials"},
                                    "G2": {k: v for k, v in g23(r3v, r3v, 3, True).items() if k != "trials"}},
               "R1 val vs itself (G3)": {k: v for k, v in g23(r1v, r1v, 5, False).items() if k != "trials"},
               "R3 GT diag as 'ours' vs R3 val (G1)": {k: v for k, v in g1(gt, r3v).items() if k != "trials"},
               "R3 GT diag as 'ours' vs R3 val (G2)": {k: v for k, v in g23(gt, r3v, 3, True).items()
                                                      if k != "trials"}}
        print(json.dumps(res, indent=1))
        return
    checks = {g: C.check_group(g) for g in ("b0", "r1")}
    b0 = C.group_trials("b0", offsets=(40,))
    r1 = C.group_trials("r1", offsets=(40,))
    assert set(b0) == set(r3v) and set(r1) == set(r1v) and len(r3v) == 40
    out = {"thresholds": {"sim_tol": SIM_TOL, "n_tokens_min": N_TOK_MIN, "conf_median_max": CONF_MED_MAX,
                          "success_diff_max": SUCC_MAX},
           "sources": {"b0": f"{C.RC}/outputs/rr/b0/i40/*/task_XX.json", "r1": f"{C.RC}/outputs/rr/r1/i40/*/task_XX.json",
                       "R3 val": f"{C.R5['r3_val']}/*/task_XX.json", "R1 val": f"{C.R5['r1_val']}/*/task_XX.json"},
           "checks_3_3": checks, "G1": g1(b0, r3v), "G2": g23(b0, r3v, SUCC_MAX["b0"], True),
           "G3": g23(r1, r1v, SUCC_MAX["r1"], False)}
    out["pass"] = out["G1"]["pass"] and out["G2"]["pass"] and out["G3"]["pass"]
    json.dump(out, open(a.out, "w"), indent=1)
    for g in ("G1", "G2", "G3"):
        print(g, json.dumps({k: v for k, v in out[g].items() if k != "trials"}))
    print("gate pass:", out["pass"])
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
