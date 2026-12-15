"""M3: evaluation of the critic, its ablations and the baselines (GOAL.md 4.4).

Test sets
  seen    hdf5 demos 45-49 of the 126 training tasks (boundary F1, progress correlation); for AUC the tasks that have
          gxllll failures: their demos 45-49 vs their held-out gxllll failures (rank % 5 == 0); fork ranking on the
          minhao branch points of demos 45-49 of the 8 training spatial tasks.
  unseen  S1, S2, O1, O2: all 50 hdf5 demos, all their gxllll failures; fork ranking on all S1, S2 branch points.
Goal frames: the subtask end frames of the task's lowest-numbered other demo (demo 0, or demo 1 for demo 0).
Thresholds are calibrated on 'val' (demos 40-44 of the training tasks), never on test data.
"""

from __future__ import annotations

import collections
import json

import numpy as np
import torch
import torch.nn.functional as F

from crit import data as D
from crit import metrics as Mx
from crit import readout as R
from crit.bank import Bank

ALPHAS = [round(a, 2) for a in np.arange(0.1, 1.31, 0.05)]


class Scorer:
    """kind: critic (f to each goal), cosine (SigLIP cosine to each goal), value (V to the final goal, repeated),
    progress (regressed progress, repeated), time (t / T)."""

    def __init__(self, kind, bank: Bank, model=None, cfg=None, with_action=False):
        self.kind, self.b, self.m, self.cfg, self.with_action = kind, bank, model, cfg, with_action
        self.H = cfg.H if cfg is not None else 16

    @torch.no_grad()
    def _obs(self, ep: int):
        T = int(self.b.ep_len[ep])
        e = torch.full((T,), ep, device=self.b.device, dtype=torch.long)
        t = torch.arange(T, device=self.b.device)
        img, st, hs, ch = self.b.obs(e, t, self.H)
        na = torch.zeros(T, device=self.b.device) if self.with_action else torch.ones(T, device=self.b.device)
        return img.reshape(T, -1), st, hs, ch, na

    @torch.no_grad()
    def scores(self, ep: int, goal_frames: list[int]) -> np.ndarray:
        """[T, M] per-frame scores against the goal frames (global frame indices); the last goal is the final one."""
        b = self.b
        M = len(goal_frames)
        if self.kind == "time":
            return np.zeros((int(b.ep_len[ep]), M))
        gidx = torch.tensor(goal_frames, device=b.device)
        if self.kind == "cosine":
            o = b.feat[b.ep_start[ep]:b.ep_start[ep] + b.ep_len[ep]].float()
            g = b.feat[gidx].float()
            o, g = F.normalize(o, dim=-1), F.normalize(g, dim=-1)
            return (0.5 * torch.einsum("tcd,kcd->tk", o, g)).cpu().numpy()
        img, st, hs, ch, na = self._obs(ep)
        gf = b.feat[gidx].float().reshape(M, -1)
        if self.kind == "critic":
            _, zphi = self.m.phi(img, st, hs, ch, na)
            _, zpsi = self.m.psi(gf)
            return self.m.f(zphi, zpsi).cpu().numpy()
        if self.kind == "value":
            h, _ = self.m.phi(img, st, hs, ch, na)
            hg, _ = self.m.psi(gf[-2:-1])
            v = self.m.value(h, hg.expand(len(h), -1))
            return v[:, None].repeat(1, M).cpu().numpy()
        if self.kind == "progress":
            p = self.m(img, st, hs, ch, na, gf[-2:-1].expand(len(img), -1))
            return p[:, None].repeat(1, M).cpu().numpy()
        raise ValueError(self.kind)

    @torch.no_grad()
    def success_value(self, ep: int, final_goal: int, t: int = -1) -> float:
        """Success head at the last frame, or at frame t (action-free unless with_action)."""
        if self.kind not in ("critic", "value") or self.m.value_head is None:
            return float("nan")
        b = self.b
        img, st, hs, ch, na = self._obs(ep)
        sl = slice(t, None if t == -1 else t + 1)
        h, _ = self.m.phi(img[sl], st[sl], hs[sl], ch[sl], na[sl])
        hg, _ = self.m.psi(b.feat[final_goal].float().reshape(1, -1))
        return float(self.m.value(h, hg))

    @torch.no_grad()
    def fork(self, group: list[int], final_goal: int) -> dict:
        """Scores of the 6 continuations of one branch point (same o_t, different action chunks)."""
        b = self.b
        out = {}
        if self.kind in ("cosine", "time"):
            return {"f": np.zeros(len(group))}
        e = torch.tensor(group, device=b.device)
        t = torch.zeros_like(e)
        img, st, hs, ch = b.obs(e, t, self.H)
        img = img.reshape(len(e), -1)
        na = torch.zeros(len(e), device=b.device)
        g = b.feat[final_goal].float().reshape(1, -1)
        if self.kind == "progress":
            out["f"] = self.m(img, st, hs, ch, na, g.expand(len(e), -1)).cpu().numpy()
            return out
        h, zphi = self.m.phi(img, st, hs, ch, na)
        hg, zpsi = self.m.psi(g)
        if self.kind == "critic":
            out["f"] = self.m.f(zphi, zpsi)[:, 0].cpu().numpy()
        if self.m.value_head is not None:
            out["value"] = self.m.value(h, hg.expand(len(e), -1)).cpu().numpy()
            if self.kind == "value":
                out["f"] = out["value"]
        return out


class Evaluator:
    def __init__(self, bank: Bank, gates=("none", "abs", "rel")):
        self.b = bank
        self.gates = gates
        self.eps = bank.eps
        self.by_task_demo = {(e["suite"], e["task"], e["demo"]): e["id"] for e in self.eps if e["source"] == "hdf5"}

    def ref_of(self, suite, task, demo: int | None) -> int:
        return self.by_task_demo[(suite, task, 1 if demo == 0 else 0)]

    def goals(self, ref: int) -> list[int]:
        """Subtask end frames of the reference demo followed by its last frame (end goal for the handover readout)."""
        e = self.eps[ref]
        return [e["start"] + x for x in e["sub_end"]] + [e["start"] + e["length"] - 1]

    # ------------------------------------------------------------------------------------------------------------------
    def sets(self):
        b, eps = self.b, self.eps
        heldout = D.heldout_tasks()
        S = {}
        S["cal_demos"] = [e["id"] for e in eps if e["source"] == "hdf5" and e["role"] == "val"]
        S["seen_demos"] = [e["id"] for e in eps if e["source"] == "hdf5" and e["role"] == "test_seen"]
        S["unseen_demos"] = [e["id"] for e in eps if e["source"] == "hdf5" and e["role"] == "test_unseen"]
        gx_tasks = {(e["suite"], e["task"]) for e in eps if e["source"] == "gxllll" and e["role"] == "test_seen"}
        S["seen_auc_pos"] = [i for i in S["seen_demos"] if (eps[i]["suite"], eps[i]["task"]) in gx_tasks]
        S["seen_auc_neg"] = [e["id"] for e in eps if e["source"] == "gxllll" and e["role"] == "test_seen"]
        S["unseen_auc_pos"] = S["unseen_demos"]
        S["unseen_auc_neg"] = [e["id"] for e in eps if e["source"] == "gxllll" and e["role"] == "test_unseen"]
        S["cal_auc_neg"] = [e["id"] for e in eps if e["source"] == "gxllll" and e["role"] == "val"]
        groups = collections.defaultdict(list)
        for k, g in b.groups.items():
            groups[eps[g[0]]["role"]].append((k, g))
        S["seen_groups"] = groups["test_seen"]
        S["unseen_groups"] = groups["test_unseen"]
        S["cal_groups"] = groups["val"]
        S["heldout_names"] = heldout
        if b.pu:
            S["pu_demos"] = [e["id"] for e in eps if e["source"] == "hdf5" and e["role"] == "pu"]
            S["pu_auc_neg"] = [e["id"] for e in eps if e["source"] == "gxllll" and e["role"] == "pu"]
            S["pu_groups"] = groups["pu"]
        return S

    def episode_scores(self, sc: Scorer, ids: list[int]) -> dict:
        out = {}
        for i in ids:
            e = self.eps[i]
            ref = self.ref_of(e["suite"], e["task"], e.get("demo") if e["source"] == "hdf5" else None)
            out[i] = (ref, sc.scores(i, self.goals(ref)))
        return out

    def ref_scores(self, sc: Scorer, refs: set[int]) -> dict:
        return {r: sc.scores(r, self.goals(r)) for r in refs}

    def gate_value(self, gate, S_ref, ref):
        """Threshold on the final subgoal's score for the handover readout: None, ('abs', v) or ('rel', alpha)."""
        if gate is None:
            return None
        if gate[0] == "abs":
            return float(gate[1])
        e_ref = self.eps[ref]
        M = len(e_ref["sub_end"])
        lo, hi = R.ref_levels(S_ref[:, :M], e_ref["sub_end"])
        return float(lo[-1] + gate[1] * (hi[-1] - lo[-1]))

    def readout(self, kind, S_ep, S_ref, ref, mode, param, T, with_progress=True, final_only=False):
        """S_ep: [T, M + 1] scores against the reference's subgoals and its end frame. Returns (boundaries, progress)
        where progress is the curve, its last value (final_only) or None (with_progress=False)."""
        e_ref = self.eps[ref]
        if kind == "time":
            det = R.time_boundaries(e_ref["sub_end"], e_ref["length"], T)
            return det, (1.0 if final_only else np.arange(T) / max(1, T - 1))
        M = len(e_ref["sub_end"])
        if mode == "handover":
            theta, gate = param
            det = R.detect_handover(S_ep, theta, self.gate_value(gate, S_ref, ref))
            p = None
            if with_progress or final_only:
                p = R.progress_handover(S_ep, theta, det, final_only=final_only)
            return [d for d in det if d is not None], p
        S_sub = S_ep[:, :M]
        if mode == "frac":
            thr = (np.arange(M) + param) / M
        else:
            thr = R.thresholds(mode, param, None if S_ref is None else S_ref[:, :M], e_ref["sub_end"], M)
        det = R.detect(S_sub, thr)
        if not (with_progress or final_only):
            p = None
        elif kind == "progress":
            p = np.maximum.accumulate(np.clip(S_sub[:, 0], 0, 1))
        else:
            p = R.progress(S_sub, thr, det)
        if final_only and p is not None:
            p = float(p[-1])
        return [d for d in det if d is not None], p

    def candidates(self, kind, cal_scores: dict, ref_scores: dict, modes: tuple) -> list:
        cands = []
        if kind in ("critic", "cosine"):
            if "abs" in modes:
                allv = np.concatenate([s[:, :-1].ravel() for _, s in cal_scores.values()])
                cands += [("abs", float(np.percentile(allv, q))) for q in np.linspace(50, 99.9, 30)]
            if "rel" in modes:
                cands += [("rel", a) for a in ALPHAS[::2]]
            if "handover" in modes:
                d = np.concatenate([np.concatenate([R._margin(s, k) for k in range(s.shape[1] - 1)])
                                    for _, s in cal_scores.values()])
                last = np.concatenate([s[:, -2] for _, s in cal_scores.values()])
                gates = ([None] if "none" in self.gates else []) \
                    + ([("abs", float(np.percentile(last, q))) for q in (50, 60, 70, 80, 85, 90, 95)] if "abs" in self.gates else []) \
                    + ([("rel", a) for a in (0.2, 0.35, 0.5, 0.65, 0.8, 0.95)] if "rel" in self.gates else [])
                for q in np.linspace(50, 99, 15):
                    th = float(np.percentile(d, q))
                    cands += [("handover", (th, g)) for g in gates]
        elif kind == "value":
            cands += [("rel", a) for a in ALPHAS]
        elif kind == "progress":
            cands += [("frac", a) for a in ALPHAS if a <= 1.0]
        return cands

    def calibrate(self, kind, cal_scores: dict, ref_scores: dict, neg_scores: dict, pos_ids: list,
                  modes=("abs", "rel", "handover")) -> dict:
        """Readout mode and parameters with the best val boundary F1 (+-10) + val AUC of the final progress
        (training tasks only: demos 40-44 vs gxllll failures with rank % 5 == 1)."""
        if kind == "time":
            return {"mode": "time", "param": None}
        best, table = None, {}
        for mode, param in self.candidates(kind, cal_scores, ref_scores, modes):
            counts, fin = [], {}
            for i, (ref, s) in cal_scores.items():
                det, f = self.readout(kind, s, ref_scores.get(ref), ref, mode, param, len(s), with_progress=False,
                                      final_only=i in pos_ids)
                counts.append(Mx.f1_counts([det], [self.eps[i]["sub_end"]], 10)[0])
                fin[i] = f
            for i, (ref, s) in neg_scores.items():
                _, fin[i] = self.readout(kind, s, ref_scores.get(ref), ref, mode, param, len(s), final_only=True)
            f1 = Mx.f1_from_counts(np.asarray(counts))
            a = Mx.auc([fin[i] for i in pos_ids], [fin[i] for i in neg_scores])
            obj = f1 + (a if a == a else 0.0)
            rec = {"mode": mode, "param": param, "cal_f1@10": f1, "cal_auc_final_progress": a, "objective": obj}
            if mode not in table or obj > table[mode]["objective"]:
                table[mode] = rec
            if best is None or obj > best["objective"]:
                best = dict(rec)
        best["best_per_mode"] = table
        return best

    def evaluate_method(self, sc: Scorer, n_boot=1000, modes=("abs", "rel", "handover")) -> dict:
        S = self.sets()
        kind = sc.kind
        cal = self.episode_scores(sc, S["cal_demos"])
        refs = {r for r, _ in cal.values()}
        test_ids = S["seen_demos"] + S["unseen_demos"] + S["seen_auc_neg"] + S["unseen_auc_neg"] + S["cal_auc_neg"]
        if self.b.pu:
            test_ids += S["pu_demos"] + S["pu_auc_neg"]
        tst = self.episode_scores(sc, test_ids)
        refs |= {r for r, _ in tst.values()}
        refsc = self.ref_scores(sc, refs) if kind != "time" else {}
        cal_tasks = {(self.eps[i]["suite"], self.eps[i]["task"]) for i in S["cal_auc_neg"]}
        vpos = [i for i in S["cal_demos"] if (self.eps[i]["suite"], self.eps[i]["task"]) in cal_tasks]
        calib = self.calibrate(kind, cal, refsc, {i: tst[i] for i in S["cal_auc_neg"]}, set(vpos), modes)
        # reference scores for the minhao references (demo 0 / demo 1 of the spatial tasks)
        refsc_all = dict(refsc)
        if kind != "time":
            for (task, demo, t), g in S["seen_groups"] + S["unseen_groups"] + S.get("pu_groups", []):
                ref = self.ref_of("libero_spatial", task, demo)
                if ref not in refsc_all:
                    refsc_all[ref] = sc.scores(ref, self.goals(ref))
        res = {"calibration": calib}
        curves = {}
        out_ep = {}
        for i, (ref, s) in list(tst.items()) + list(cal.items()):
            T = len(s)
            det, p = self.readout(kind, s, refsc.get(ref), ref, calib["mode"], calib["param"], T)
            e = self.eps[i]
            gfinal = self.goals(ref)[-2]
            out_ep[i] = {"det": det, "final": float(p[-1]), "p": p,
                         "value": sc.success_value(i, gfinal) if kind in ("critic", "value") else float("nan"),
                         "value0": sc.success_value(i, gfinal, t=0) if kind in ("critic", "value") else float("nan")}
        sections = [("seen", S["seen_demos"], S["seen_auc_pos"], S["seen_auc_neg"], S["seen_groups"]),
                    ("unseen", S["unseen_demos"], S["unseen_auc_pos"], S["unseen_auc_neg"], S["unseen_groups"])]
        if self.b.pu:
            sections.append(("pu", S["pu_demos"], S["pu_demos"], S["pu_auc_neg"], S["pu_groups"]))
        for name, demos, pos, neg, groups in sections:
            r = {}
            for tol in (10, 5):
                counts = Mx.f1_counts([out_ep[i]["det"] for i in demos], [self.eps[i]["sub_end"] for i in demos], tol)
                r[f"boundary_f1@{tol}"] = Mx.f1_with_ci(counts, n_boot)
            r["auc_final_progress"] = Mx.auc_with_ci([out_ep[i]["final"] for i in pos], [out_ep[i]["final"] for i in neg], n_boot)
            if kind in ("critic", "value") and sc.m.value_head is not None:
                r["auc_success_head"] = Mx.auc_with_ci([out_ep[i]["value"] for i in pos], [out_ep[i]["value"] for i in neg], n_boot)
                # source check: the success head at the first frame, where nothing has happened yet
                r["first_frame_success_head_auc"] = Mx.auc([out_ep[i]["value0"] for i in pos], [out_ep[i]["value0"] for i in neg])
            # progress correlation against the subtask labels
            rho, pooled_p, pooled_g = [], [], []
            for i in demos:
                e = self.eps[i]
                gt = D.progress_from_subtasks(e["length"], e["sub_end"])
                rho.append(Mx.spearman(out_ep[i]["p"], gt))
                pooled_p.append(out_ep[i]["p"])
                pooled_g.append(gt)
            r["progress_spearman_mean"] = Mx.mean_with_ci(rho, n_boot)
            r["progress_spearman_pooled"] = Mx.spearman(np.concatenate(pooled_p), np.concatenate(pooled_g))
            # fork ranking (between actions only)
            per_f, per_v = [], []
            for (task, demo, t), g in groups:
                ref = self.ref_of("libero_spatial", task, demo)
                fs = sc.fork(g, self.goals(ref)[-2])
                y = np.asarray([self.eps[i]["success"] for i in g], bool)
                per_f.append(Mx.pair_counts(fs["f"], y))
                if "value" in fs:
                    per_v.append(Mx.pair_counts(fs["value"], y))
            r["fork_rank"] = Mx.pairs_with_ci(per_f, n_boot)
            if per_v and kind == "critic":
                r["fork_rank_success_head"] = Mx.pairs_with_ci(per_v, n_boot)
            # same-source success prediction: minhao continuations (one renderer for successes and failures), final
            # progress of the continuation read against the reference demo, labels success_any
            if kind != "time":
                fp, fv, ys = [], [], []
                for (task, demo, t), g in groups:
                    ref = self.ref_of("libero_spatial", task, demo)
                    goals = self.goals(ref)
                    for i in g:
                        s_i = sc.scores(i, goals)
                        _, p_i = self.readout(kind, s_i, refsc_all.get(ref), ref, calib["mode"], calib["param"], len(s_i))
                        fp.append(float(p_i[-1]))
                        fv.append(sc.success_value(i, goals[-2]) if kind in ("critic", "value") else float("nan"))
                        ys.append(bool(self.eps[i]["success"]))
                ys = np.asarray(ys)
                r["minhao_auc_final_progress"] = Mx.auc_with_ci(np.asarray(fp)[ys], np.asarray(fp)[~ys], n_boot)
                if kind in ("critic", "value") and sc.m.value_head is not None:
                    r["minhao_auc_success_head"] = Mx.auc_with_ci(np.asarray(fv)[ys], np.asarray(fv)[~ys], n_boot)
            # stuck (W = 40 steps = 2 s): flagged before the end on successes vs on failures
            st_pos = [bool(R.stuck(out_ep[i]["p"]).any()) for i in pos]
            st_neg = [bool(R.stuck(out_ep[i]["p"]).any()) for i in neg]
            r["stuck_flag_rate"] = {"success": float(np.mean(st_pos)) if st_pos else float("nan"),
                                    "failure": float(np.mean(st_neg)) if st_neg else float("nan")}
            # t = 0 source check: final-progress-free score at the first frame should not separate the sources
            r["first_frame_progress_auc"] = Mx.auc([out_ep[i]["p"][0] for i in pos], [out_ep[i]["p"][0] for i in neg])
            res[name] = r
        # validation (training tasks, demos 40-44 / gxllll rank % 5 == 1): used only to choose variants
        v = {"boundary_f1@10": calib.get("cal_f1@10"),
             "auc_final_progress": Mx.auc([out_ep[i]["final"] for i in vpos], [out_ep[i]["final"] for i in S["cal_auc_neg"]])}
        if kind in ("critic", "value") and sc.m.value_head is not None:
            v["auc_success_head"] = Mx.auc([out_ep[i]["value"] for i in vpos], [out_ep[i]["value"] for i in S["cal_auc_neg"]])
        per_f = []
        for (task, demo, t), g in S["cal_groups"]:
            fs = sc.fork(g, self.goals(self.ref_of("libero_spatial", task, demo))[-2])
            per_f.append(Mx.pair_counts(fs["f"], np.asarray([self.eps[i]["success"] for i in g], bool)))
        v["fork_rank"] = Mx.pairs_with_ci(per_f, 0)["value"] if per_f else float("nan")
        res["val"] = v
        # per held-out task
        per = {}
        for name in ("S1", "S2", "O1", "O2"):
            suite, idx = D.HELDOUT_IDX[name]
            task = D.task_map()[suite][idx]
            demos = [i for i in S["unseen_demos"] if self.eps[i]["task"] == task]
            neg = [i for i in S["unseen_auc_neg"] if self.eps[i]["task"] == task]
            q = {"boundary_f1@10": Mx.f1_from_counts(Mx.f1_counts([out_ep[i]["det"] for i in demos],
                                                                  [self.eps[i]["sub_end"] for i in demos], 10)),
                 "boundary_f1@5": Mx.f1_from_counts(Mx.f1_counts([out_ep[i]["det"] for i in demos],
                                                                 [self.eps[i]["sub_end"] for i in demos], 5)),
                 "auc_final_progress": Mx.auc([out_ep[i]["final"] for i in demos], [out_ep[i]["final"] for i in neg]),
                 "n_success": len(demos), "n_failure": len(neg)}
            if kind in ("critic", "value") and sc.m.value_head is not None:
                q["auc_success_head"] = Mx.auc([out_ep[i]["value"] for i in demos], [out_ep[i]["value"] for i in neg])
            per[name] = q
        res["unseen_per_task"] = per
        curves = {str(i): {"p": out_ep[i]["p"].astype(np.float32).tolist(), "det": out_ep[i]["det"],
                           "value": out_ep[i]["value"]} for i in out_ep}
        return res, curves


def summarize(res: dict) -> dict:
    """Headline numbers of one method (for tables)."""
    out = {"val": res.get("val")}
    for name in ("seen", "unseen", "pu"):
        if name not in res:
            continue
        r = res[name]
        out[name] = {k: (v["value"] if isinstance(v, dict) and "value" in v else v) for k, v in r.items()
                     if k not in ("stuck_flag_rate",)}
    return out
