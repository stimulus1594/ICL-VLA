"""critic v1 and its baselines on demo_gx (vlm_critic/GOAL.md 4.3): convert the per-episode outputs the critic saved
(critic/outputs/eval/curves/<method>.json, keyed by the row of critic/outputs/features/bank/episodes.json; p = per-frame
progress of its readout, det = detected boundaries, value = success head at the last frame) into vc predictions:

  predictions/<method>/demo_gx_<role>_done.jsonl       score of a done query at frame t = p[t] (the final-progress
                                                       readout; at the last frame this is critic's AUC_final_progress)
  predictions/<method>/demo_gx_<role>_episodes.jsonl   det (critic's own readout, calibrated by critic on demos 40-44)
                                                       and progress at the sub time points (p[t])
  predictions/<method>@head/demo_gx_<role>_done.jsonl  critic / value_dgac: success head at the last frame only

  python scripts/critic_demo_gx.py [--check]
--check recomputes critic's unseen numbers from the curves on its own test set (200 demos + 152 failures, its labels)
and compares with critic/outputs/eval/metrics.json (no files written).
"""

from __future__ import annotations

import argparse
import functools
import json
import os

import numpy as np

from vc import episodes as E
from vc import paths as P
from vc import queries as Q
from vc import score as SC
from vc import sources as S

METHODS = ("critic", "critic_s2k", "value_dgac", "progress_reg", "siglip_cos", "time")
HEAD = ("critic", "value_dgac")
CR_EVAL = f"{P.CR}/outputs/eval"
CR_BANK = f"{P.CR}/outputs/features/bank/episodes.json"


@functools.lru_cache(maxsize=1)
def bank() -> list[dict]:
    with open(CR_BANK) as f:
        eps = json.load(f)
    for i, e in enumerate(eps):
        e["row"] = i
        if e["source"] == "hdf5":
            e["vc_id"] = S.hdf5_id(e["suite"], e["task"], e["demo"])
        elif e["source"] == "gxllll":
            e["vc_id"] = S.gx_id(e["suite"], e["episode_index"])
        else:
            e["vc_id"] = None
    return eps


@functools.lru_cache(maxsize=None)
def curves(method: str) -> dict[str, dict]:
    with open(f"{CR_EVAL}/curves/{method}.json") as f:
        return json.load(f)


def by_vc_id(method: str) -> dict[str, dict]:
    c = curves(method)
    out = {}
    for e in bank():
        r = c.get(str(e["row"]))
        if r is not None and e["vc_id"] is not None:
            out[e["vc_id"]] = {**r, "bank": e}
    return out


def check() -> dict:
    """critic's own unseen numbers from its curves: AUC of the final progress (200 demos vs 152 failures) and pooled
    boundary F1@10 against its labels (sub_end steps used as frames, as critic did)."""
    with open(f"{CR_EVAL}/metrics.json") as f:
        m = json.load(f)
    out = {}
    for method in METHODS:
        c = curves(method)
        un_demo = [e for e in bank() if e["source"] == "hdf5" and e["split"] == "test_unseen"]
        un_fail = [e for e in bank() if e["source"] == "gxllll" and e["split"] == "test_unseen"]
        pos = [c[str(e["row"])]["p"][-1] for e in un_demo]
        neg = [c[str(e["row"])]["p"][-1] for e in un_fail]
        a = SC.auc(pos, neg)
        counts = np.array([[SC.match_boundaries(c[str(e["row"])]["det"], e["sub_end"], 10),
                            len(c[str(e["row"])]["det"]), len(e["sub_end"])] for e in un_demo])
        tp, npred, ngt = counts.sum(0)
        f1 = 2 * tp / max(1, npred + ngt)
        ref = m["methods"][method]["unseen"]
        out[method] = {"auc": a, "auc_ref": ref["auc_final_progress"]["value"], "f1@10": f1,
                       "f1@10_ref": ref["boundary_f1@10"]["value"], "n": [len(pos), len(neg)]}
        if method in HEAD:
            out[method]["auc_head"] = SC.auc([c[str(e["row"])]["value"] for e in un_demo],
                                             [c[str(e["row"])]["value"] for e in un_fail])
            out[method]["auc_head_ref"] = ref["auc_success_head"]["value"]
    return out


def write() -> dict:
    info = {}
    for method in METHODS:
        cv = by_vc_id(method)
        for role in Q.ROLES:
            done_q = Q.load("demo_gx", role, "done")
            sub_q = Q.load("demo_gx", role, "sub")
            d = f"{P.PREDICTIONS}/{method}"
            os.makedirs(d, exist_ok=True)
            n_miss = 0
            with open(f"{d}/demo_gx_{role}_done.jsonl", "w") as f:
                for q in done_q:
                    r = cv.get(q["episode"])
                    if r is None:
                        n_miss += 1
                        continue
                    f.write(json.dumps({"qid": q["qid"], "score": float(r["p"][q["t"]])}) + "\n")
            times = {}
            for q in sub_q:
                times.setdefault(q["episode"], set()).add(q["t"])
            with open(f"{d}/demo_gx_{role}_episodes.jsonl", "w") as f:
                for eid, ts in sorted(times.items()):
                    r = cv.get(eid)
                    if r is None:
                        n_miss += 1
                        continue
                    f.write(json.dumps({"episode": eid, "det": [int(x) for x in r["det"]],
                                        "progress": {str(t): float(r["p"][t]) for t in sorted(ts)}}) + "\n")
            info[f"{method}/{role}"] = {"done": len(done_q), "episodes": len(times), "missing": n_miss}
            if method in HEAD:
                dh = f"{P.PREDICTIONS}/{method}@head"
                os.makedirs(dh, exist_ok=True)
                with open(f"{dh}/demo_gx_{role}_done.jsonl", "w") as f:
                    for q in done_q:
                        r = cv.get(q["episode"])
                        if r is not None and q["is_last"]:
                            f.write(json.dumps({"qid": q["qid"], "score": float(r["value"])}) + "\n")
    return info


def write_head_all() -> dict:
    """critic / value_dgac success head at every done time point of demo_gx (critic's own code and feature bank, on the
    GPU): V(o_t, no action, g_final) with g_final = the reference's last subgoal frame (crit.evaluate.Scorer)."""
    import torch

    from crit.bank import Bank
    from crit.evaluate import Evaluator, Scorer
    from crit.train import load_model

    bk = Bank(device="cuda")
    ev = Evaluator(bk)
    row_of = {e["vc_id"]: e["row"] for e in bank() if e["vc_id"] is not None}
    info = {}
    for method in HEAD:
        model, cfg = load_model(method if method != "critic" else "critic")
        sc = Scorer("critic" if method == "critic" else "value", bk, model, cfg)
        for role in Q.ROLES:
            done_q = Q.load("demo_gx", role, "done")
            by_ep = {}
            for q in done_q:
                by_ep.setdefault(q["episode"], []).append(q)
            dh = f"{P.PREDICTIONS}/{method}@head"
            os.makedirs(dh, exist_ok=True)
            with open(f"{dh}/demo_gx_{role}_done.jsonl", "w") as f, torch.no_grad():
                for eid, qs in by_ep.items():
                    i = row_of[eid]
                    e = bk.eps[i]
                    ref = ev.ref_of(e["suite"], e["task"], e.get("demo") if e["source"] == "hdf5" else None)
                    g = ev.goals(ref)[-2]
                    img, st, hs, ch, na = sc._obs(i)
                    h, _ = model.phi(img, st, hs, ch, na)
                    hg, _ = model.psi(bk.feat[g].float().reshape(1, -1))
                    v = model.value(h, hg.expand(len(h), -1)).cpu().numpy()
                    for q in qs:
                        f.write(json.dumps({"qid": q["qid"], "score": float(v[q["t"]])}) + "\n")
            info[f"{method}@head/{role}"] = len(done_q)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--head", action="store_true", help="success head at every done time point (GPU)")
    args = ap.parse_args()
    if args.check:
        print(json.dumps(check(), indent=1))
        return
    if args.head:
        print(json.dumps(write_head_all(), indent=1))
        return
    print(json.dumps(write(), indent=1))


if __name__ == "__main__":
    main()
