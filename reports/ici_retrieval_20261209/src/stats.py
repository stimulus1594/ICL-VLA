"""Numbers of the report, computed from data.py and registered in common.N with their sources."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

import data as D
from common import N, rel

SRC_TOP3 = ("ici_vla/data/retrieval/policy_top3.npy、policy_top3_sims.npy、policy_top3.json + data/microdemos.json、"
            "segments.json、index/（本报告 data.train_retrieval 计算）")
SRC_ROUNDS = "ici_vla/outputs/retriever/rounds.json"
SRC_MINED = "ici_vla/outputs/retriever/mined_round_1.json + data/index/frames.npz（DTW 由本报告按 iv/retriever.py 重算）"
SRC_GOAL = "ici_vla/GOAL.md"
SRC_PROGRESS = "ici_vla/PROGRESS.md"


def src_run(run: str, what: str = "retrieval") -> str:
    base = rel(D.RUNS[run][1])
    if what == "layout":
        return f"{base}/*/task_XX.layout.json（trials[].first_close、lifted）"
    if what == "result":
        return f"{base}/*/task_XX.json（num_success、trials[].success）"
    return f"{base}/*/task_XX.json 的 trials[].retrieval（本报告 data.run_queries 计算）"


def lag_stats(x) -> dict:
    x = np.asarray(x, float).ravel()
    return {"n": int(len(x)), "median": float(np.median(x)), "p10": float(np.percentile(x, 10)),
            "p90": float(np.percentile(x, 90)), "overlap": float(np.mean(np.abs(x) < 25)),
            "behind50": float(np.mean(x >= 50))}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compute(fig: dict) -> dict:
    S: dict = {}
    put = N.put

    # ---- success
    succ = {}
    for r in D.RUNS:
        tasks = D.run_tasks(r)
        s = sum(t["num_success"] for t in tasks)
        n = sum(t["num_trials"] for t in tasks)
        succ[r] = (put(f"success.{r}.n", s, src_run(r, "result")), put(f"success.{r}.trials", n, src_run(r, "result")))
        put(f"success.{r}.rate", s / n, src_run(r, "result"))
    S["succ"] = succ
    by = {r: {(t["suite"], t["task_id"], tr["init_state"]): tr["success"] for t in D.run_tasks(r) for tr in t["trials"]}
          for r in ("r1", "r3_vlm")}
    keys = sorted(by["r1"])
    b = sum(by["r1"][k] and not by["r3_vlm"][k] for k in keys)
    c = sum(by["r3_vlm"][k] and not by["r1"][k] for k in keys)
    both = sum(by["r1"][k] and by["r3_vlm"][k] for k in keys)
    p = mcnemar_exact(b, c)
    src_pair = src_run("r1", "result") + " 与 " + src_run("r3_vlm", "result") + "，按初始状态配对"
    S["pair"] = {"r1_only": put("pair.r1_only", b, src_pair),
                 "r3_only": put("pair.r3_only", c, src_pair), "both": put("pair.both", both, src_pair),
                 "p": put("pair.mcnemar_p", p, src_pair + "（精确 McNemar，双侧）")}

    # ---- training retrieval
    tr = D.train_retrieval()
    S["train"] = {"n_queries": put("train.n_queries", len(tr["q"]), SRC_TOP3),
                  "n_library": put("train.n_library", tr["meta"]["num_library"], SRC_TOP3),
                  "seconds": put("train.retrieve_seconds", tr["meta"]["seconds"], SRC_TOP3),
                  "same_task": [put(f"train.same_task.rank{i + 1}", float(tr["same_task"][:, i].mean()), SRC_TOP3)
                                for i in range(3)],
                  "same_key": [put(f"train.same_key.rank{i + 1}", float(tr["same_key"][:, i].mean()), SRC_TOP3)
                               for i in range(3)],
                  "cos": [put(f"train.cos_mean.rank{i + 1}", float(tr["sims"][:, i].mean()), SRC_TOP3)
                          for i in range(3)],
                  "used": put("train.library_used", int(len(np.unique(tr["top"]))), SRC_TOP3)}
    ls = lag_stats(tr["lag"])
    S["train"]["lag"] = {k: put(f"train.lag.{k}", v, SRC_TOP3) for k, v in ls.items()}
    f = tr["q"][:, 1]
    S["train"]["early"] = {}
    for ff in (25, 50, 75):
        m = f == ff
        S["train"]["early"][ff] = {
            "overlap": put(f"train.lag.frame{ff}.overlap", float(np.mean(np.abs(tr["lag"][m]) < 25)), SRC_TOP3),
            "median": put(f"train.lag.frame{ff}.median", float(np.median(tr["lag"][m])), SRC_TOP3)}
    nlib_eps = sum(len(d["library"]) for d in D.splits()["tasks"].values() if d["role"] == "train")
    ntask = sum(1 for d in D.splits()["tasks"].values() if d["role"] == "train")
    S["lib"] = {"eps": put("library.episodes", nlib_eps, "ici_vla/data/splits.json"),
                "tasks": put("library.tasks", ntask, "ici_vla/data/splits.json"),
                "per_task": put("library.segments_per_task", tr["meta"]["num_library"] / ntask,
                                SRC_TOP3 + " / data/splits.json")}

    # ---- training example (fig 2)
    ex = fig["train_ex"]
    S["train_ex"] = ex
    put("train_ex.episode", ex["ep"], "ici_vla/data/splits.json（TO2 策略训练划分的第一个回合）")
    put("train_ex.frame", ex["f"], "ici_vla/data/index/frames.npz（第一次合夹爪前 10 帧）")
    put("train_ex.first_close", ex["first_close_ep"], "ici_vla/data/index/frames.npz")
    for j, c_ in enumerate(ex["cols"]):
        put(f"train_ex.col{j}.close_at", c_["close_at"], "ici_vla/data/index/frames.npz（动作的夹爪维）")
        if c_["kind"] == "demo":
            put(f"train_ex.demo{j}.id", c_["id"], SRC_TOP3)
            put(f"train_ex.demo{j}.cos", c_["sim"], SRC_TOP3)
            put(f"train_ex.demo{j}.start", c_["f"], "ici_vla/data/microdemos.json")

    # ---- recall and mining
    rd = D.rounds()
    r0, r1 = rd["rounds"][0], rd["rounds"][1]
    S["recall"] = {"raw1": put("recall.raw.at1", r0["val"]["recall@1"], SRC_ROUNDS),
                   "raw5": put("recall.raw.at5", r0["val"]["recall@5"], SRC_ROUNDS),
                   "r1_1": put("recall.round1.at1", r1["val"]["recall@1"], SRC_ROUNDS),
                   "r1_5": put("recall.round1.at5", r1["val"]["recall@5"], SRC_ROUNDS),
                   "n": put("recall.n", r0["val"]["n"], SRC_ROUNDS),
                   "n_val": put("recall.n_val_segments", rd["config"]["val"], SRC_ROUNDS),
                   "anchors": put("mining.anchors", rd["config"]["anchors"], SRC_ROUNDS),
                   "changed": put("mining.round2.positive_changed", r1["positive_changed"], SRC_ROUNDS),
                   "stop": put("mining.stop_change", rd["config"]["stop_change"], SRC_ROUNDS),
                   "pool": put("mining.pool", rd["config"]["pool"], SRC_ROUNDS),
                   "n_neg": put("mining.n_neg", rd["config"]["n_neg"], SRC_ROUNDS),
                   "mean_same_key_negs": put("mining.round1.mean_same_key_negs", r0["mean_same_key_negs"], SRC_ROUNDS),
                   "loss_first": put("mining.round1.loss_first", r0["loss_first"], SRC_ROUNDS),
                   "loss_last": put("mining.round1.loss_last", r0["loss_last"], SRC_ROUNDS),
                   "steps": put("mining.round1.train_steps", r0["train_steps"], SRC_ROUNDS)}
    from figs import PAPER_RECALL
    for k, (a, b_) in PAPER_RECALL.items():
        put(f"recall.paper.{k}.at1", a, SRC_GOAL + " 第 4.1 节（论文 RoboTwin）")
        put(f"recall.paper.{k}.at5", b_, SRC_GOAL + " 第 4.1 节（论文 RoboTwin）")
    mx = fig["mining_ex"]
    S["mining_ex"] = mx
    for j, r_ in enumerate(mx["rows"]):
        put(f"mining_ex.row{j}.id", r_["id"], SRC_MINED)
        put(f"mining_ex.row{j}.dtw", r_["dtw"], SRC_MINED)
    put("mining_ex.same_key_in_pool", mx["anchor"]["same_key_in_pool"], SRC_MINED)

    # ---- closed-loop retrieval
    S["runs"] = {}
    for r in ("r3_vlm", "r3_gt", "r3_gt8"):
        Q = D.run_queries(r)
        now = [q for q in Q if q["now"]]
        rs = Counter(tuple(q["reasons"]) for q in now)
        ages = [q["age"] for q in Q if not q["now"]]
        d = {"n": put(f"{r}.queries", len(Q), src_run(r)), "now": put(f"{r}.retrievals", len(now), src_run(r)),
             "first": put(f"{r}.retrievals.first", rs.get(("first",), 0), src_run(r)),
             "t_sub": put(f"{r}.retrievals.t_sub", rs.get(("t_sub",), 0), src_run(r)),
             "conf": put(f"{r}.retrievals.confidence", sum(v for k, v in rs.items() if "confidence" in k), src_run(r)),
             "now_frac": put(f"{r}.retrieval_frac", len(now) / len(Q), src_run(r)),
             "reuse_frac": put(f"{r}.reuse_frac", 1 - len(now) / len(Q), src_run(r)),
             "age_median": put(f"{r}.age.median", float(np.median(ages)), src_run(r)),
             "age_max": put(f"{r}.age.max", int(max(ages)), src_run(r)),
             "same_task": put(f"{r}.same_task", float(np.mean([x for q in Q for x in q["same_task"]])), src_run(r)),
             "same_key": put(f"{r}.same_key", float(np.mean([x for q in Q for x in q["same_key"]])), src_run(r))}
        for nm, x in (("all", [l for q in Q for l in q["lag"]]), ("now", [l for q in now for l in q["lag"]]),
                      ("reused", [l for q in Q if not q["now"] for l in q["lag"]])):
            d[f"lag_{nm}"] = {k: put(f"{r}.lag.{nm}.{k}", v, src_run(r)) for k, v in lag_stats(x).items()}
        d["early"] = {}
        for qi in (1, 2, 3):
            x = [l for q in Q if q["query"] == qi for l in q["lag"]]
            nn = sum(1 for q in Q if q["query"] == qi and q["now"])
            d["early"][qi] = {"now": put(f"{r}.query{qi}.retrieved", nn, src_run(r)),
                              "overlap": put(f"{r}.query{qi}.overlap", float(np.mean(np.abs(x) < 25)), src_run(r)),
                              "median": put(f"{r}.query{qi}.lag_median", float(np.median(x)), src_run(r))}
        conf = np.asarray([q["confidence"] for q in Q])
        d["conf_min"] = put(f"{r}.confidence.min", float(conf.min()), src_run(r))
        d["conf_median"] = put(f"{r}.confidence.median", float(np.median(conf)), src_run(r))
        d["conf_lt065"] = put(f"{r}.confidence.below_0.65", float(np.mean(conf < 0.65)), src_run(r))
        al = [q["confidence"] for q in Q if max(abs(l) for l in q["lag"]) < 25]
        st = [q["confidence"] for q in Q if min(q["lag"]) >= 100]
        d["conf_aligned"] = put(f"{r}.confidence.aligned.median", float(np.median(al)), src_run(r))
        d["conf_stale"] = put(f"{r}.confidence.stale100.median", float(np.median(st)), src_run(r))
        d["n_aligned"] = put(f"{r}.confidence.aligned.n", len(al), src_run(r))
        d["n_stale"] = put(f"{r}.confidence.stale100.n", len(st), src_run(r))
        from scipy.stats import mannwhitneyu

        u = mannwhitneyu(st, al, alternative="two-sided")
        d["conf_auc"] = put(f"{r}.confidence.auc_stale_vs_aligned", float(u.statistic / (len(st) * len(al))), src_run(r))
        d["conf_auc_p"] = put(f"{r}.confidence.auc_p", float(u.pvalue), src_run(r) + "（Mann-Whitney U，双侧）")
        S["runs"][r] = d
    thr_rule = S["runs"]["r3_vlm"]["conf_median"]
    S["thr_rule"] = thr_rule
    for r in ("r3_vlm", "r3_gt"):
        conf = np.asarray([q["confidence"] for q in D.run_queries(r)])
        S["runs"][r]["conf_lt_rule"] = put(f"{r}.confidence.below_rule_threshold", float(np.mean(conf < thr_rule)),
                                           src_run(r) + "（阈值 = R3 val 置信度中位数）")

    # ---- T_sub switches and gripper closes
    S["close"] = {}
    for r in ("r1", "r3_vlm", "r3_gt", "r3_gt8"):
        T = D.trial_summary(r)
        fc = [t["first_close"] for t in T if t["first_close"] is not None]
        d = {"n_close": put(f"{r}.trials_with_close", len(fc), src_run(r, "layout")),
             "fc_median": put(f"{r}.first_close.median", float(np.median(fc)), src_run(r, "layout")),
             "lifted": put(f"{r}.trials_lifted", sum(bool(t["lifted"]) for t in T), src_run(r, "layout"))}
        if r != "r1":
            sw = [t for t in T if t["first_tsub_change"] is not None]
            d["n_switch"] = put(f"{r}.trials_with_switch", len(sw), src_run(r))
            d["switch_steps"] = dict(sorted(Counter(t["first_tsub_change"] for t in sw).items()))
            for k_, v_ in d["switch_steps"].items():
                put(f"{r}.first_switch_at.{k_}", v_, src_run(r))
            both = [t for t in sw if t["first_close"] is not None]
            eq = sum(t["first_close"] == t["first_tsub_change"] for t in both)
            before = sum(t["first_close"] < t["first_tsub_change"] for t in both)
            after = sum(t["first_close"] > t["first_tsub_change"] for t in both)
            noclose = sum(t["first_close"] is None for t in sw)
            src_sw = src_run(r) + " + " + src_run(r, "layout")
            d.update(eq=put(f"{r}.close_at_switch", eq, src_sw),
                     before=put(f"{r}.close_before_switch", before, src_sw),
                     after=put(f"{r}.close_after_switch", after, src_sw),
                     noclose=put(f"{r}.switch_without_close", noclose, src_sw),
                     premature=put(f"{r}.switch_before_any_close", eq + after + noclose, src_sw))
            d["at50"] = put(f"{r}.first_close_at_50", sum(1 for x in fc if x == 50), src_run(r, "layout"))
        S["close"][r] = d

    # demos handed over at the first switch of each trial
    S["switch_demos"] = {}
    from figs import demo_desc
    for r in ("r3_vlm", "r3_gt"):
        firsts = {}
        for q in D.run_queries(r):
            if q["now"] and q["reasons"] == ["t_sub"]:
                firsts.setdefault((q["suite"], q["task_id"], q["init_state"]), q)
        dd = [demo_desc(i) for q in firsts.values() for i in q["ids"]]
        src_d = src_run(r) + " + ici_vla/data/microdemos.json、segments.json、index/frames.npz"
        S["switch_demos"][r] = {
            "n": put(f"{r}.first_switch.demos", len(dd), src_d),
            "closed_phase": put(f"{r}.first_switch.closed_phase", sum(x["phase"] == "closed" for x in dd), src_d),
            "closed_first": put(f"{r}.first_switch.closed_at_step1", float(np.mean([x["closed_first"] for x in dd])),
                                src_d),
            "has_close": put(f"{r}.first_switch.contains_close", float(np.mean([x["close_at"] is not None for x in dd])),
                             src_d)}
        first_q = [demo_desc(i) for q in D.run_queries(r) if q["now"] and q["reasons"] == ["first"] for i in q["ids"]]
        S["switch_demos"][r]["first_open"] = put(f"{r}.first_query.demos_all_open",
                                                 float(np.mean([x["close_at"] is None for x in first_q])), src_d)
    import json

    fit = json.load(open(f"{D.OUT}/m3/offline_fit_r3.json"))
    src_fit = "ici_vla/outputs/m3/offline_fit_r3.json"
    S["fit"] = {"n": put("fit.n", fit["n"], src_fit), "policy": put("fit.r3.mae_xyz_rot", fit["policy"]["mae_bins_xyz_rot"], src_fit),
                "copy": put("fit.copy_first_demo.mae_xyz_rot", fit["copy_first_demo"]["mae_bins_xyz_rot"], src_fit)}
    put("threshold.paper", 0.65, SRC_GOAL + " 第 1、4.3 节（论文的阈值）")
    put("auc.chance", 0.5, "AUC 的随机水平")
    put("threshold.every_query", 1.01, "本报告的建议：任何大于 1 的阈值都会让每次查询重新检索（iv/server.py 的触发条件）")
    # checks the text relies on
    assert S["close"]["r3_vlm"]["noclose"] == 0
    for t in D.run_tasks("r3_vlm"):
        assert D.plan_phase(t["task_index"], 0) == "open", t["prompt"]
    return S
