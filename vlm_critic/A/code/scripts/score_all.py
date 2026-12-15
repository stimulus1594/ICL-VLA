"""Metrics of every method with vc.score (GOAL.md 3.6): outputs/metrics/<method>.json.

  python scripts/score_all.py [--methods ...] [--n_boot 1000]
zs_sole and zs_robometer@progress give a progress per done query: their rho uses the done time points
(progress_from_done). zs_gvl: rho on the demo_gx test_unseen demos (16 frames each) and the AUC of the final progress on
rollout test_unseen (gvl queries), nothing else (GOAL.md 4.4).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess

import numpy as np

from vc import episodes as E
from vc import paths as P
from vc import queries as Q
from vc import score as SC

PROGRESS_FROM_DONE = {"zs_sole", "zs_robometer@progress"}
DEFAULT = ["critic", "critic@head", "critic_s2k", "value_dgac", "value_dgac@head", "progress_reg", "siglip_cos", "time",
           "zs_qwen3vl8b", "zs_qwen3vl8b_cot", "zs_roboreward", "zs_sole", "zs_robometer", "zs_robometer@progress",
           "zs_qwen35_9b", "zs_gvl"]


def gvl_metrics(n_boot: int) -> dict:
    eps_all = E.by_id()
    res = {"method": "zs_gvl", "sets": {}}
    for s in ("demo_gx", "rollout"):
        p = f"{P.PREDICTIONS}/zs_gvl/{s}_test_unseen_gvl.jsonl"
        if not os.path.exists(p):
            continue
        preds = {r["qid"]: r for r in (json.loads(line) for line in open(p))}
        qs = [q for q in Q.load(s, "test_unseen", "gvl") if q["qid"] in preds]
        eps = [eps_all[q["episode"]] for q in qs]
        cl = SC.Clusters(s, eps)
        boots = [cl.expand(b) for b in cl.resamples(n_boot)]
        rho, end = {}, {}
        for q in qs:
            r = preds[q["qid"]]
            e = eps_all[q["episode"]]
            prog = np.array([np.nan if v is None else v for v in r["progress"]], float)
            end[e["id"]] = {"end": r["score"] if r["score"] == r["score"] else np.nan, "label_end": int(bool(e["success"]))}
            if e["success"] and e["sub_ends"]:
                rho[e["id"]] = SC.spearman(prog, SC.label_progress_at(e, q["frames_time_order"]))
        ids = [e["id"] for e in eps]
        out = {"n_queries": len(qs), "missing_last_frame": int(sum(1 for v in end.values() if v["end"] != v["end"]))}
        if s == "demo_gx":
            out["rho"] = {"value": SC.m_mean(ids, rho), "ci95": SC.ci([SC.m_mean(b, rho) for b in boots]),
                          "n_episodes": sum(1 for v in rho.values() if v == v)}
        else:
            ok = {k: v for k, v in end.items() if v["end"] == v["end"]}
            out["auc_final_progress"] = {"value": SC.m_auc(ids, ok), "ci95": SC.ci([SC.m_auc(b, ok) for b in boots])}
            out["rho"] = {"value": SC.m_mean(ids, rho), "n_episodes": sum(1 for v in rho.values() if v == v)}
        res["sets"][s] = {"roles": {"test_unseen": out}}
    return res


def git_describe() -> str:
    return subprocess.run(["git", "-C", f"{P.VA}/code", "describe", "--tags", "--always", "--dirty"],
                          capture_output=True, text=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=DEFAULT)
    ap.add_argument("--n_boot", type=int, default=SC.N_BOOT)
    args = ap.parse_args()
    ver = git_describe()
    for m in args.methods:
        if not os.path.isdir(f"{P.PREDICTIONS}/{m}"):
            print(f"skip {m}: no predictions", flush=True)
            continue
        if m == "zs_gvl":
            res = gvl_metrics(args.n_boot)
        else:
            res = SC.score_method(m, n_boot=args.n_boot, progress_from_done=m in PROGRESS_FROM_DONE)
        res["vc_version"] = ver
        path = SC.write_metrics(res)
        print(f"{m}: {path}", flush=True)


if __name__ == "__main__":
    main()
