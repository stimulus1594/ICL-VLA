"""ici_rr M2 summary (ici_rr/GOAL.md 5.1, 5.2): the per-group quantities, from task_XX.json, task_XX.layout.json,
data/microdemos.json and logs/<tag>/queue_status.json. Writes outputs/m2/summary.json (all six groups; each group's
16 files pass the checks of GOAL.md 3.3 first).

Definitions (5.1): lag = query step - the demo's start frame in its own episode (microdemos.json "start"); aligned =
|lag| < 25; far behind = lag >= 50; both counted over (query, demo) pairs, 3 per query. First close =
layout trials[].first_close.step (None: never closed). First T_sub switch = step of the first query record whose
retrieve_reason contains "t_sub". Switch before the gripper closed = first_close None or first_close.step >= the first
switch step. Lifted = trials[].lifted not empty. Repaired = the query record's "repaired".

  python3 scripts/rr_summary.py [--groups r1,b0,a0,a,b,c] [--tag a=rr_a_2 ...] [--out outputs/m2/summary.json]
  python3 scripts/rr_summary.py --validate   # r5hcz's R3 val / GT diag against the retrieval report's numbers.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import Counter

import rr_common as C

REPORT_NUMBERS = f"{C.ZW}/reports/ici_retrieval_20261209/numbers.json"


def demo_start() -> list[int]:
    d = json.load(open(f"{C.RC}/data/microdemos.json"))
    assert all(m["id"] == i for i, m in enumerate(d))
    return [m["start"] for m in d]


def lag_stats(x: list[float]) -> dict:
    if not x:
        return {"n": 0, "median": None, "aligned": None, "far_behind": None}
    return {"n": len(x), "median": float(statistics.median(x)), "aligned": sum(abs(v) < 25 for v in x) / len(x),
            "far_behind": sum(v >= 50 for v in x) / len(x)}


def summarize(trials: dict, start: list[int]) -> dict:
    """trials: {(suite, tid, init): record} (rr_common.trials_of)."""
    keys = sorted(trials, key=lambda k: ([t[1:] for t in C.TASKS].index(k[:2]), k[2]))
    out = {"n_trials": len(keys)}
    # success
    succ = {k: bool(trials[k]["trial"]["success"]) for k in keys}
    out["success"] = sum(succ.values())
    out["success_by_task"] = {f"{s} {t}": sum(v for k, v in succ.items() if k[:2] == (s, t)) for _, s, t in C.TASKS}
    out["success_by_offset"] = {str(off): sum(v for k, v in succ.items() if off <= k[2] < off + 5) for off in C.OFFSETS}
    out["success_by_task_offset"] = {f"{s} {t} i{off}": sum(v for k, v in succ.items()
                                                             if k[:2] == (s, t) and off <= k[2] < off + 5)
                                     for _, s, t in C.TASKS for off in C.OFFSETS}
    out["outcomes"] = {f"{k[0]} {k[1]} {k[2]}": succ[k] for k in keys}
    # queries
    qs = [(k, r) for k in keys for r in trials[k]["trial"]["retrieval"]]
    out["n_queries"] = len(qs)
    conf = [r["confidence"] for _, r in qs]
    out["confidence"] = {"min": min(conf), "median": float(statistics.median(conf)), "max": max(conf)}
    out["repaired"] = sum(bool(r.get("repaired")) for _, r in qs)
    out["repaired_frac"] = out["repaired"] / len(qs)
    out["n_tokens"] = {"min": min(r["n_tokens"] for _, r in qs), "max": max(r["n_tokens"] for _, r in qs),
                       "finish_not_stop": sum(r.get("finish_reason") != "stop" for _, r in qs)}
    icl = "retrieved" in qs[0][1]
    out["icl"] = icl
    if icl:
        now = [r for _, r in qs if r["retrieved_now"]]
        out["n_retrievals"] = len(now)
        out["retrieval_frac"] = len(now) / len(qs)
        out["reused_frac"] = 1 - out["retrieval_frac"]
        out["reasons_contain"] = {w: sum(w in r["retrieve_reason"] for r in now) for w in ("first", "t_sub",
                                                                                             "confidence")}
        out["reasons_exact"] = dict(Counter("+".join(r["retrieve_reason"]) for r in now))
        lag_all = [r["step"] - start[x["id"]] for _, r in qs for x in r["retrieved"]]
        lag_now = [r["step"] - start[x["id"]] for r in now for x in r["retrieved"]]
        lag_reused = [r["step"] - start[x["id"]] for _, r in qs if not r["retrieved_now"] for x in r["retrieved"]]
        out["lag"] = {"all": lag_stats(lag_all), "now": lag_stats(lag_now), "reused": lag_stats(lag_reused)}
    # per trial: first close, lifted, first T_sub switch
    fc, lifted, sw = {}, 0, {}
    for k in keys:
        ly, tr = trials[k]["layout"], trials[k]["trial"]
        c = ly.get("first_close")
        fc[k] = c["step"] if c else None
        lifted += bool(ly.get("lifted"))
        s = [r["step"] for r in tr["retrieval"] if "t_sub" in (r.get("retrieve_reason") or [])]
        sw[k] = s[0] if s else None
    closes = [v for v in fc.values() if v is not None]
    out["first_close"] = {"n_trials_closed": len(closes), "median": float(statistics.median(closes)) if closes else None}
    out["trials_lifted"] = lifted
    if icl:
        with_sw = [k for k in keys if sw[k] is not None]
        out["switch"] = {
            "n_trials_switched": len(with_sw),
            "first_switch_steps": dict(sorted(Counter(sw[k] for k in with_sw).items())),
            "before_close": sum(fc[k] is None or fc[k] >= sw[k] for k in with_sw),
            "close_at_switch": sum(fc[k] is not None and fc[k] == sw[k] for k in with_sw),
            "close_before_switch": sum(fc[k] is not None and fc[k] < sw[k] for k in with_sw),
            "close_minus_switch": [fc[k] - sw[k] for k in with_sw if fc[k] is not None],
            "switched_never_closed": sum(fc[k] is None for k in with_sw),
        }
    out["per_trial"] = {f"{k[0]} {k[1]} {k[2]}": {"success": succ[k], "first_close": fc[k], "first_switch": sw[k],
                                                  "gpu": trials[k]["gpu"], "n_queries": len(trials[k]["trial"]["retrieval"])}
                        for k in keys}
    return out


def cell_times(tag: str) -> dict:
    p = f"{C.RC}/logs/{tag}/queue_status.json"
    st = json.load(open(p))
    cells = [{"cell": int(i), "suite": v["cell"]["suite"], "task_id": v["cell"]["task_id"],
              "init_offset": v["cell"]["init_offset"], "state": v["state"], "gpu": v.get("gpu"),
              "attempts": v["attempts"], "seconds": v.get("seconds")} for i, v in sorted(st.items(), key=lambda x: int(x[0]))]
    secs = [c["seconds"] for c in cells if c["seconds"] is not None]
    return {"source": p, "cells": cells, "n_done": sum(c["state"] == "done" for c in cells),
            "seconds_min": min(secs), "seconds_median": float(statistics.median(secs)), "seconds_max": max(secs),
            "max_attempts": max(c["attempts"] for c in cells)}


def validate() -> None:
    num = {k: v["value"] for k, v in json.load(open(REPORT_NUMBERS)).items()}
    start = demo_start()
    res = {}
    for run, key in (("r3_val", "r3_vlm"), ("r3_gt", "r3_gt")):
        s = summarize(C.r5_trials(run), start)
        pairs = {
            "queries": (s["n_queries"], num[f"{key}.queries"]),
            "retrievals": (s["n_retrievals"], num[f"{key}.retrievals"]),
            "retrievals.first": (s["reasons_contain"]["first"], num[f"{key}.retrievals.first"]),
            "retrievals.t_sub": (s["reasons_contain"]["t_sub"], num[f"{key}.retrievals.t_sub"]),
            "retrievals.confidence": (s["reasons_contain"]["confidence"], num[f"{key}.retrievals.confidence"]),
            "retrieval_frac": (s["retrieval_frac"], num[f"{key}.retrieval_frac"]),
            "lag.all.median": (s["lag"]["all"]["median"], num[f"{key}.lag.all.median"]),
            "lag.all.overlap": (s["lag"]["all"]["aligned"], num[f"{key}.lag.all.overlap"]),
            "lag.all.behind50": (s["lag"]["all"]["far_behind"], num[f"{key}.lag.all.behind50"]),
            "lag.now.median": (s["lag"]["now"]["median"], num[f"{key}.lag.now.median"]),
            "lag.now.overlap": (s["lag"]["now"]["aligned"], num[f"{key}.lag.now.overlap"]),
            "lag.now.behind50": (s["lag"]["now"]["far_behind"], num[f"{key}.lag.now.behind50"]),
            "trials_lifted": (s["trials_lifted"], num[f"{key}.trials_lifted"]),
            "first_close.median": (s["first_close"]["median"], num[f"{key}.first_close.median"]),
            "trials_with_close": (s["first_close"]["n_trials_closed"], num[f"{key}.trials_with_close"]),
            "trials_with_switch": (s["switch"]["n_trials_switched"], num[f"{key}.trials_with_switch"]),
            "switch_before_any_close": (s["switch"]["before_close"], num[f"{key}.switch_before_any_close"]),
            "close_at_switch": (s["switch"]["close_at_switch"], num[f"{key}.close_at_switch"]),
            "close_before_switch": (s["switch"]["close_before_switch"], num[f"{key}.close_before_switch"]),
            "confidence.min": (s["confidence"]["min"], num[f"{key}.confidence.min"]),
            "confidence.median": (s["confidence"]["median"], num[f"{key}.confidence.median"]),
        }
        res[run] = {k: {"ours": a, "report": b, "ok": abs(a - b) < 1e-12} for k, (a, b) in pairs.items()}
    s1 = summarize(C.r5_trials("r1_val"), start)
    res["r1_val"] = {"trials_lifted": {"ours": s1["trials_lifted"], "report": num["r1.trials_lifted"],
                                       "ok": s1["trials_lifted"] == num["r1.trials_lifted"]},
                     "first_close.median": {"ours": s1["first_close"]["median"], "report": num["r1.first_close.median"],
                                            "ok": s1["first_close"]["median"] == num["r1.first_close.median"]}}
    bad = {r: [k for k, v in d.items() if not v["ok"]] for r, d in res.items()}
    print(json.dumps(res, indent=1))
    print("validation:", "all equal" if not any(bad.values()) else bad)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--groups", default=",".join(C.GROUP_ORDER))
    p.add_argument("--tag", action="append", default=[], help="group=tag (default rr_<group>)")
    p.add_argument("--out", default=f"{C.RC}/outputs/m2/summary.json")
    p.add_argument("--validate", action="store_true")
    a = p.parse_args()
    if a.validate:
        validate()
        return
    tags = {g: f"rr_{g}" for g in C.GROUP_ORDER}
    tags.update(dict(t.split("=", 1) for t in a.tag))
    start = demo_start()
    out = {"definitions": __doc__.split("\n\n")[1], "groups": {}}
    for g in a.groups.split(","):
        chk = C.check_group(g)
        s = summarize(C.group_trials(g), start)
        s["checks_3_3"] = chk
        s["tag"] = tags[g]
        s["cells"] = cell_times(tags[g])
        s["sources"] = {"results": f"{C.RC}/outputs/rr/{g}/i*/*/task_XX.json",
                        "layout": f"{C.RC}/outputs/rr/{g}/i*/*/task_XX.layout.json",
                        "demo starts": f"{C.RC}/data/microdemos.json", "cell times": s["cells"]["source"]}
        assert s["cells"]["n_done"] == 16, (g, s["cells"]["n_done"])
        assert s["repaired_frac"] <= 0.02, (g, s["repaired_frac"])
        out["groups"][g] = s
        print(g, json.dumps({k: s[k] for k in ("success", "success_by_offset", "n_queries", "repaired")}),
              json.dumps({k: s.get(k) for k in ("n_retrievals", "retrieval_frac")}))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
