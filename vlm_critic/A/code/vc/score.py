"""Metrics and readouts (vlm_critic/GOAL.md 3.6). Input: per-query scores (predictions/<method>/<query file>.jsonl, rows
{qid, score}); output: metrics/<method>.json. B scores its models with this module.

Metrics per set (demo_gx / rollout / branch) and role (val / test_seen / test_unseen); every number on test roles also per
held-out task (S1 S2 O1 O2) for test_unseen.
  auc_end        last-frame done scores, successes vs failures (branch: success_final; auc_end_any: success_any)
  auc_first      frame-0 done scores; source cue (demo_gx test_unseen): |AUC_first - 0.5| >= 0.1 and the 95% interval
                 excludes 0.5. rollout: also init_prior_auc (score = success rate of the same task and init state in the
                 other conditions)
  f1@10, f1@5    boundaries read from sub scores: for the k-th subtask of the reference, in order, after the previous
                 boundary: the first time point whose score >= theta_sub and whose next time point's score >= theta_sub
                 (at the episode's last time point the one point suffices: nothing follows it) is the k-th boundary; an
                 undetected subtask gives no boundary and the next search starts after the last boundary. theta_sub
                 maximises the set's val F1@10 (pooled). Matching: pooled over episodes, one-to-one within +-10 / +-5
                 frames (critic's crit.metrics.match_boundaries). Methods with their own boundary readout give boundaries
                 per episode instead (episode files).
  rho            per successful episode, Spearman of progress and label progress (eicl progress_from_subtasks) over the
                 sub time points; progress = (boundaries reached + sub score of the next subtask) / M; mean over episodes.
                 done-only methods with a progress output (zs_sole, zs_robometer) use their done scores over the done
                 time points; zs_gvl its 16 frames.
  fork_rank      branch: within a branch point, fraction of (success, failure) continuation pairs where the success has
                 the higher auc_end score, ties 0.5, pooled over branch points
  wrong_object   rollout test_unseen: theta_done = the rollout val threshold with the best balanced accuracy of the
                 last-frame scores (score >= theta means success); fpr_wrong = share of failures with another object in
                 the target region at the end whose score >= theta_done, fpr_other = the same for the other failures
  false_alarm    share of failures with any done time point >= theta_done (theta_done of the same set's val)
  early          share of successes whose first done time point >= theta_done is more than 10 frames before the success
                 frame
Intervals: 1000 bootstrap resamples of clusters inside strata (rollout: cluster = task and init state, stratum = task;
demo_gx: cluster = episode, stratum = task; branch: cluster = branch point, stratum = task); paired differences use the
same resamples (compare()).
"""

from __future__ import annotations

import collections
import functools
import json
import math
import os

import numpy as np
from scipy import stats

from vc import episodes as E
from vc import labels as L
from vc import paths as P
from vc import queries as Q

N_BOOT = 1000
TOLS = (10, 5)
EARLY_FRAMES = 10


# ---------------------------------------------------------------------------------------------------------------------
# primitives

def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def match_boundaries(pred, gt, tol: int) -> int:
    """One-to-one matches |p - g| <= tol, greedy by distance (critic's crit.metrics.match_boundaries)."""
    pairs = sorted((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt) if abs(p - g) <= tol)
    used_p, used_g, n = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            n += 1
    return n


def f1_from_counts(c: np.ndarray) -> float:
    tp, fp, fn = np.asarray(c).sum(0)
    return float(2 * tp / max(1, 2 * tp + fp + fn))


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(stats.spearmanr(a, b).correlation)


def detect(times: list[int], S: np.ndarray, theta: float) -> list[int]:
    """Sequential boundary readout of GOAL.md 3.6 on sub scores S[time point, k]."""
    n, M = S.shape
    above = S >= theta
    det, start = [], 0
    for k in range(M):
        for i in range(start, n):
            if above[i, k] and (i == n - 1 or above[i + 1, k]):
                det.append(times[i])
                start = i + 1
                break
    return det


def sub_progress(times: list[int], S: np.ndarray, theta: float) -> np.ndarray:
    """progress(t) = (boundaries reached at or before t + sub score of the next subtask at t) / M."""
    n, M = S.shape
    above = S >= theta
    reached_at = []  # time-point index of each detected boundary, in order
    start = 0
    for k in range(M):
        hit = None
        for i in range(start, n):
            if above[i, k] and (i == n - 1 or above[i + 1, k]):
                hit = i
                break
        if hit is None:
            break
        reached_at.append(hit)
        start = hit + 1
    p = np.zeros(n)
    for i in range(n):
        m = sum(1 for r in reached_at if r <= i)
        p[i] = 1.0 if m >= M else (m + S[i, m]) / M
    return p


# ---------------------------------------------------------------------------------------------------------------------
# data of one (set, role)

@functools.lru_cache(maxsize=None)
def _queries(set_name: str, role: str, qtype: str) -> tuple:
    p = Q.query_path(set_name, role, qtype)
    if not os.path.exists(p):
        return ()
    return tuple(Q.load(set_name, role, qtype))


def load_predictions(method: str, set_name: str, role: str, qtype: str, root: str = P.PREDICTIONS) -> dict[str, float]:
    p = f"{root}/{method}/{set_name}_{role}_{qtype}.jsonl"
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            out[r["qid"]] = float(r["score"]) if r.get("score") is not None else float("nan")
    return out


def load_episode_outputs(method: str, set_name: str, role: str, root: str = P.PREDICTIONS) -> dict[str, dict]:
    """Per-episode boundaries / progress of methods with their own readout: rows {episode, det, progress: {t: p}}."""
    p = f"{root}/{method}/{set_name}_{role}_episodes.jsonl"
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return {r["episode"]: r for r in (json.loads(line) for line in f)}


class Clusters:
    """Cluster / stratum structure of a set's episodes and fixed bootstrap resamples."""

    def __init__(self, set_name: str, eps: list[dict]):
        key = {"rollout": lambda e: (e["suite"], e["task"], e["init_state"]),
               "demo_gx": lambda e: (e["id"],),
               "branch": lambda e: (e["suite"], e["task"], e["demo"], e["branch_index"])}[set_name]
        cl = collections.defaultdict(list)
        for e in eps:
            cl[key(e)].append(e["id"])
        self.keys = sorted(cl)
        self.members = [cl[k] for k in self.keys]
        task_of = {}
        for k, m in zip(self.keys, self.members):
            e = m[0]
            task_of[k] = e
        strata = collections.defaultdict(list)
        self.ep_by_id = {e["id"]: e for e in eps}
        for i, m in enumerate(self.members):
            e = self.ep_by_id[m[0]]
            strata[(e["suite"], e["task"])].append(i)
        self.strata = [np.asarray(v) for _, v in sorted(strata.items())]

    def resamples(self, n_boot: int = N_BOOT, seed: int = 0) -> list[np.ndarray]:
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n_boot):
            idx = np.concatenate([s[rng.integers(0, len(s), len(s))] for s in self.strata])
            out.append(idx)
        return out

    def expand(self, idx: np.ndarray) -> list[str]:
        return [eid for i in idx for eid in self.members[i]]


def ci(vals) -> list[float]:
    v = np.asarray([x for x in vals if x == x], float)
    if len(v) == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ---------------------------------------------------------------------------------------------------------------------
# per-episode statistics from scores

def episode_done(set_name: str, role: str, preds: dict[str, float]) -> dict[str, dict]:
    """episode -> {end, first, curve: [(t, score)], label_end, label_any}."""
    out: dict[str, dict] = {}
    for q in _queries(set_name, role, "done"):
        if q["qid"] not in preds:
            continue
        d = out.setdefault(q["episode"], {"curve": []})
        s = preds[q["qid"]]
        d["curve"].append((q["t"], s))
        if q["is_last"]:
            d["end"], d["label_end"] = s, q["label"]
            if "label_any" in q:
                d["label_any"] = q["label_any"]
        if q["is_first"]:
            d["first"] = s
    for d in out.values():
        d["curve"].sort()
    return out


def episode_sub(set_name: str, role: str, preds: dict[str, float]) -> dict[str, dict]:
    """episode -> {times, S [time points, M], names}; only episodes whose sub queries are all scored."""
    rows: dict[str, dict] = {}
    for q in _queries(set_name, role, "sub"):
        r = rows.setdefault(q["episode"], {"M": q["M"], "pts": {}, "complete": True})
        if q["qid"] not in preds:
            r["complete"] = False
            continue
        r["pts"].setdefault(q["t"], {})[q["k"]] = preds[q["qid"]]
    out = {}
    for eid, r in rows.items():
        if not r["complete"]:
            continue
        times = sorted(r["pts"])
        S = np.array([[r["pts"][t].get(k, np.nan) for k in range(r["M"])] for t in times], float)
        if np.isnan(S).any():
            continue
        out[eid] = {"times": times, "S": S}
    return out


def gt_ends(ep: dict) -> list[int]:
    return list(ep["sub_ends"] or [])


def label_progress_at(ep: dict, times) -> np.ndarray:
    p = L.progress_from_ends(ep["n_frames"], gt_ends(ep))
    return p[np.asarray(times, int)]


def f1_counts(det_by_ep: dict[str, list[int]], eps: dict[str, dict], tol: int) -> dict[str, tuple[int, int, int]]:
    out = {}
    for eid, det in det_by_ep.items():
        gt = gt_ends(eps[eid])
        tp = match_boundaries(det, gt, tol)
        out[eid] = (tp, len(det) - tp, len(gt) - tp)
    return out


def choose_theta_sub(val_sub: dict[str, dict], eps: dict[str, dict]) -> tuple[float, float]:
    """theta maximising pooled val F1@10 over candidate thresholds (quantiles of the val scores)."""
    allv = np.concatenate([d["S"].ravel() for d in val_sub.values()]) if val_sub else np.array([0.5])
    cands = np.unique(np.concatenate([np.quantile(allv, np.linspace(0, 1, 201)), [0.5]]))
    best = (-1.0, 0.5)
    for th in cands:
        det = {e: detect(d["times"], d["S"], th) for e, d in val_sub.items()}
        c = np.array(list(f1_counts(det, eps, 10).values()))
        f = f1_from_counts(c) if len(c) else float("nan")
        if f > best[0] + 1e-12:
            best = (f, float(th))
    return best[1], best[0]


def choose_theta_done(val_done: dict[str, dict]) -> tuple[float, float]:
    """theta with the best balanced accuracy of the val last-frame scores (score >= theta: success)."""
    pairs = [(d["end"], d["label_end"]) for d in val_done.values() if "end" in d and d["end"] == d["end"]]
    if not pairs:
        return float("nan"), float("nan")
    s = np.array([p[0] for p in pairs])
    y = np.array([p[1] for p in pairs], bool)
    if y.all() or (~y).all():
        return float("nan"), float("nan")
    best = (-1.0, float("nan"))
    for th in np.unique(s):
        pred = s >= th
        ba = 0.5 * (pred[y].mean() + (~pred[~y]).mean())
        if ba > best[0] + 1e-12:
            best = (float(ba), float(th))
    return best[1], best[0]


# ---------------------------------------------------------------------------------------------------------------------
# metric functions on a list of episode ids (with repeats for bootstrap)

def m_auc(ids, done, key="end", label="label_end"):
    pos = [done[e][key] for e in ids if e in done and key in done[e] and done[e].get(label) == 1]
    neg = [done[e][key] for e in ids if e in done and key in done[e] and done[e].get(label) == 0]
    return auc(pos, neg)


def m_auc_first(ids, done):
    pos = [done[e]["first"] for e in ids if e in done and "first" in done[e] and done[e].get("label_end") == 1]
    neg = [done[e]["first"] for e in ids if e in done and "first" in done[e] and done[e].get("label_end") == 0]
    return auc(pos, neg)


def m_f1(ids, counts):
    c = np.array([counts[e] for e in ids if e in counts])
    return f1_from_counts(c) if len(c) else float("nan")


def m_mean(ids, vals):
    v = [vals[e] for e in ids if e in vals and vals[e] == vals[e]]
    return float(np.mean(v)) if v else float("nan")


def m_fork(ids_points, fork_counts):
    c = [fork_counts[k] for k in ids_points if k in fork_counts]
    n = sum(x[1] for x in c)
    return float(sum(x[0] for x in c) / n) if n else float("nan")


def m_rate(ids, flags):
    v = [flags[e] for e in ids if e in flags]
    return float(np.mean(v)) if v else float("nan")


# ---------------------------------------------------------------------------------------------------------------------

class SetScorer:
    """All metrics of one method on one set (val, test_seen, test_unseen)."""

    def __init__(self, set_name: str, eps_all: dict[str, dict]):
        self.set = set_name
        self.eps_all = eps_all

    def episodes(self, role: str) -> list[dict]:
        ids = set()
        for qt in ("done", "sub", "gvl"):
            ids |= {q["episode"] for q in _queries(self.set, role, qt)}
        return [self.eps_all[i] for i in sorted(ids)]

    def stats(self, method: str, role: str, theta_sub: float | None, theta_done: float | None,
              root: str = P.PREDICTIONS, progress_from_done: bool = False) -> dict:
        """Per-episode quantities for the metrics of one role."""
        done = episode_done(self.set, role, load_predictions(method, self.set, role, "done", root))
        sub = episode_sub(self.set, role, load_predictions(method, self.set, role, "sub", root))
        epo = load_episode_outputs(method, self.set, role, root)
        st: dict = {"done": done}
        det = {}
        prog = {}
        if sub and theta_sub is not None:
            for e, d in sub.items():
                det[e] = detect(d["times"], d["S"], theta_sub)
                prog[e] = (d["times"], sub_progress(d["times"], d["S"], theta_sub))
        if epo:
            for e, r in epo.items():
                if r.get("det") is not None:
                    det[e] = list(r["det"])
                if r.get("progress"):
                    ts = sorted(int(t) for t in r["progress"])
                    prog[e] = (ts, np.array([r["progress"][str(t)] if str(t) in r["progress"] else r["progress"][t]
                                             for t in ts], float))
        if progress_from_done and not prog:
            for e, d in done.items():
                ts = [t for t, _ in d["curve"]]
                prog[e] = (ts, np.array([s for _, s in d["curve"]], float))
        st["det"] = det
        st["counts"] = {tol: f1_counts(det, self.eps_all, tol) for tol in TOLS} if det else {}
        rho = {}
        for e, (ts, p) in prog.items():
            ep = self.eps_all[e]
            if ep["source"] in ("hdf5", "rollout") and ep["success"] and ep["sub_ends"]:
                rho[e] = spearman(p, label_progress_at(ep, ts))
        st["rho"] = rho
        if theta_done is not None and theta_done == theta_done:
            fa, early = {}, {}
            for e, d in done.items():
                ep = self.eps_all[e]
                if "label_end" not in d:
                    continue
                if d["label_end"] == 0:
                    fa[e] = any(s >= theta_done for _, s in d["curve"])
                elif ep.get("success_frame") is not None:
                    first = next((t for t, s in d["curve"] if s >= theta_done), None)
                    early[e] = first is not None and first < ep["success_frame"] - EARLY_FRAMES
            st["false_alarm"], st["early"] = fa, early
        return st

    def metrics(self, st: dict, role: str, ids: list[str], boots: list[list[str]] | None, theta_done=None) -> dict:
        out = {}
        done = st["done"]

        def with_ci(fn):
            v = fn(ids)
            return {"value": v, "ci95": ci([fn(b) for b in boots]) if boots else None}

        if done:
            out["auc_end"] = with_ci(lambda x: m_auc(x, done))
            npos = sum(1 for e in set(ids) if e in done and done[e].get("label_end") == 1)
            nneg = sum(1 for e in set(ids) if e in done and done[e].get("label_end") == 0)
            out["auc_end"].update(n_success=npos, n_failure=nneg)
            out["auc_first"] = with_ci(lambda x: m_auc_first(x, done))
            if self.set == "branch":
                out["auc_end_any"] = with_ci(lambda x: m_auc(x, done, label="label_any"))
        if st["counts"]:
            for tol in TOLS:
                c = st["counts"][tol]
                out[f"f1@{tol}"] = with_ci(lambda x, c=c: m_f1(x, c))
                tot = np.array([c[e] for e in ids if e in c]).sum(0) if any(e in c for e in ids) else [0, 0, 0]
                out[f"f1@{tol}"]["tp_fp_fn"] = [int(v) for v in tot]
        if st["rho"]:
            out["rho"] = with_ci(lambda x: m_mean(x, st["rho"]))
            out["rho"]["n_episodes"] = sum(1 for e in set(ids) if e in st["rho"] and st["rho"][e] == st["rho"][e])
        if "false_alarm" in st:
            out["false_alarm"] = with_ci(lambda x: m_rate(x, st["false_alarm"]))
            out["early"] = with_ci(lambda x: m_rate(x, st["early"]))
        return out


def fork_counts(done: dict, eps_all: dict) -> dict[tuple, tuple[float, int]]:
    groups = collections.defaultdict(list)
    for e, d in done.items():
        ep = eps_all[e]
        if ep["source"] == "minhao" and "end" in d:
            groups[(ep["suite"], ep["task"], ep["demo"], ep["branch_index"])].append((d["end"], ep["success"]))
    out = {}
    for k, g in groups.items():
        s = np.array([x[0] for x in g], float)
        y = np.array([x[1] for x in g], bool)
        if y.all() or (~y).all():
            continue
        d = s[y][:, None] - s[~y][None, :]
        out[k] = (float((d > 0).sum() + 0.5 * (d == 0).sum()), int(d.size))
    return out


def init_prior_scores(eps: list[dict]) -> dict[str, float]:
    """rollout: score of an episode = success rate of the same (task, init state) in the other conditions."""
    by = collections.defaultdict(list)
    for e in eps:
        by[(e["suite"], e["task"], e["init_state"])].append(e)
    out = {}
    for g in by.values():
        for e in g:
            others = [o["success"] for o in g if o["id"] != e["id"]]
            out[e["id"]] = float(np.mean(others)) if others else 0.5
    return out


def score_method(method: str, sets=Q.SETS, root: str = P.PREDICTIONS, n_boot: int = N_BOOT,
                 progress_from_done: bool = False, theta_sub_override: dict | None = None) -> dict:
    eps_all = E.by_id()
    res = {"method": method, "sets": {}}
    for s in sets:
        sc = SetScorer(s, eps_all)
        if not any(_queries(s, r, t) for r in Q.ROLES for t in ("done", "sub")):
            continue
        # thresholds from val
        vd = episode_done(s, "val", load_predictions(method, s, "val", "done", root))
        vs = episode_sub(s, "val", load_predictions(method, s, "val", "sub", root))
        theta_sub, val_f1 = (None, None)
        if vs:
            theta_sub, val_f1 = choose_theta_sub(vs, eps_all)
        if theta_sub_override and s in theta_sub_override:
            theta_sub = theta_sub_override[s]
        theta_done, val_ba = choose_theta_done(vd) if vd else (None, None)
        sres = {"theta_sub": theta_sub, "val_f1@10_at_theta": val_f1, "theta_done": theta_done,
                "val_balanced_acc_at_theta": val_ba, "roles": {}}
        for role in Q.ROLES:
            eps = sc.episodes(role)
            if not eps:
                continue
            st = sc.stats(method, role, theta_sub, theta_done, root, progress_from_done)
            if not st["done"] and not st["det"] and not st["rho"]:
                continue
            cl = Clusters(s, eps)
            boots_idx = cl.resamples(n_boot) if role != "val" else None
            ids = [e["id"] for e in eps]
            boots = [cl.expand(b) for b in boots_idx] if boots_idx is not None else None
            r = sc.metrics(st, role, ids, boots)
            if s == "branch" and st["done"]:
                fc = fork_counts(st["done"], eps_all)
                bp_of = {e["id"]: (e["suite"], e["task"], e["demo"], e["branch_index"]) for e in eps}
                pts = sorted({bp_of[i] for i in ids})
                r["fork_rank"] = {"value": m_fork(pts, fc),
                                  "ci95": ci([m_fork(sorted({bp_of[i] for i in b}), fc) for b in boots]) if boots else None,
                                  "n_branch_points": sum(1 for p in pts if p in fc)}
            if s == "rollout" and st["done"]:
                pr = init_prior_scores(eps)
                pdone = {e: {"end": pr[e], "label_end": st["done"][e]["label_end"]} for e in st["done"]
                         if "label_end" in st["done"][e]}
                r["init_prior_auc"] = {"value": m_auc(ids, pdone),
                                       "ci95": ci([m_auc(b, pdone) for b in boots]) if boots else None}
            if s == "rollout" and role == "test_unseen" and theta_done is not None and theta_done == theta_done:
                r["wrong_object"] = wrong_object(st["done"], eps_all, ids, boots, theta_done)
            if role == "test_unseen":
                per = {}
                for name in ("S1", "S2", "O1", "O2"):
                    sub_ids = [i for i in ids if eps_all[i]["held"] == name]
                    if not sub_ids:
                        continue
                    sub_boots = [[i for i in b if eps_all[i]["held"] == name] for b in boots] if boots else None
                    q = sc.metrics(st, role, sub_ids, sub_boots)
                    if s == "rollout" and theta_done is not None and theta_done == theta_done:
                        q["wrong_object"] = wrong_object(st["done"], eps_all, sub_ids, sub_boots, theta_done)
                    per[name] = q
                r["per_task"] = per
            sres["roles"][role] = r
        res["sets"][s] = sres
    return res


def wrong_object(done, eps_all, ids, boots, theta) -> dict:
    def rates(x):
        w = [done[e]["end"] >= theta for e in x if e in done and done[e].get("label_end") == 0
             and eps_all[e].get("wrong_object") is True and "end" in done[e]]
        o = [done[e]["end"] >= theta for e in x if e in done and done[e].get("label_end") == 0
             and eps_all[e].get("wrong_object") is False and "end" in done[e]]
        a = float(np.mean(w)) if w else float("nan")
        b = float(np.mean(o)) if o else float("nan")
        return a, b, a - b

    a, b, d = rates(ids)
    out = {"fpr_wrong": a, "fpr_other": b, "diff": d, "theta_done": theta,
           "n_wrong": sum(1 for e in set(ids) if eps_all[e].get("wrong_object") is True and not eps_all[e]["success"]),
           "n_other": sum(1 for e in set(ids) if eps_all[e].get("wrong_object") is False and not eps_all[e]["success"])}
    if boots:
        rs = [rates(bb) for bb in boots]
        out["ci95"] = {"fpr_wrong": ci([r[0] for r in rs]), "fpr_other": ci([r[1] for r in rs]),
                       "diff": ci([r[2] for r in rs])}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# paired comparison (GOAL.md 6)

METRIC_FNS = ("auc_end", "auc_first", "f1@10", "f1@5", "rho")


def paired(method_a: str, method_b: str, set_name: str, role: str, metric: str, held: str | None = None,
           root_a: str = P.PREDICTIONS, root_b: str = P.PREDICTIONS, n_boot: int = N_BOOT,
           theta_a: dict | None = None, theta_b: dict | None = None) -> dict:
    """Difference a - b of one metric on the episodes both methods cover, with the same cluster resamples, and the
    GOAL.md 6 verdict (higher / lower: |diff| >= 0.05 and the interval excludes 0; no clear difference: |diff| < 0.02
    and the interval includes 0; otherwise uncertain). theta_*: {theta_sub, theta_done} from score_method (val)."""
    eps_all = E.by_id()
    sc = SetScorer(set_name, eps_all)
    eps = [e for e in sc.episodes(role) if held is None or e["held"] == held]
    sts = []
    for m, root, th in ((method_a, root_a, theta_a), (method_b, root_b, theta_b)):
        th = th or {}
        sts.append(sc.stats(m, role, th.get("theta_sub"), th.get("theta_done"), root))

    def fn(st):
        if metric in ("auc_end", "auc_first"):
            d = st["done"]
            if not d:
                return None
            return (lambda x: m_auc(x, d)) if metric == "auc_end" else (lambda x: m_auc_first(x, d))
        if metric.startswith("f1@"):
            c = st["counts"].get(int(metric[3:])) if st["counts"] else None
            return None if not c else (lambda x: m_f1(x, c))
        if metric == "rho":
            return None if not st["rho"] else (lambda x: m_mean(x, st["rho"]))
        raise ValueError(metric)

    fa, fb = fn(sts[0]), fn(sts[1])
    if fa is None or fb is None:
        return {"metric": metric, "a": method_a, "b": method_b, "verdict": "无", "reason": "metric missing"}
    keys = {"auc_end": "done", "auc_first": "done", "rho": "rho"}.get(metric, "counts")

    def covered(st):
        if keys == "done":
            return set(st["done"])
        if keys == "rho":
            return {e for e, v in st["rho"].items() if v == v}
        return set(st["counts"][int(metric[3:])])

    both = covered(sts[0]) & covered(sts[1])
    eps = [e for e in eps if e["id"] in both]
    cl = Clusters(set_name, eps)
    ids = [e["id"] for e in eps]
    diffs = []
    for b in cl.resamples(n_boot):
        x = cl.expand(b)
        diffs.append(fa(x) - fb(x))
    d = fa(ids) - fb(ids)
    lo, hi = ci(diffs)
    if abs(d) >= 0.05 and (lo > 0 or hi < 0):
        verdict = "高于" if d > 0 else "低于"
    elif abs(d) < 0.02 and lo <= 0 <= hi:
        verdict = "没有明显差别"
    else:
        verdict = "不确定"
    return {"metric": metric, "set": set_name, "role": role, "held": held, "a": method_a, "b": method_b,
            "value_a": fa(ids), "value_b": fb(ids), "diff": d, "ci95": [lo, hi], "verdict": verdict,
            "n_episodes": len(ids)}


def write_metrics(res: dict, path: str | None = None) -> str:
    path = path or f"{P.METRICS}/{res['method']}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def clean(x):
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return clean(x.item())
        return x

    with open(path, "w") as f:
        json.dump(clean(res), f, indent=1)
    return path
