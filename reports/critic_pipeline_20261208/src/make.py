"""Build the critic pipeline report: figures, numbers.json, REPORT.md and REPORT_inline.md.

  cd reports/critic_pipeline_20261208 && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=tmp TMPDIR=tmp \
      HDF5_USE_FILE_LOCKING=FALSE PYTHONPATH=src $ZW/conda_envs/openpi/bin/python src/make.py

Example episodes are fixed by rules (not by their scores), all of task O1 (libero_object 7, milk):
  reference      demo 0 (the critic's protocol)
  demo           demo 1 (lowest-numbered demo that is not the reference)
  gxllll         the O1 gxllll failure with the lowest episode_index
  rollouts       b32, step 29999, instruction true, O1: lowest init state that succeeded / failed without another
                 object in the basket / failed with another object in the basket
"""

from __future__ import annotations

import base64
import json
import os
import re
import time

import numpy as np

import common as C
import data as D
import figs as F
import report_text as RT

TASK = "pick_up_the_milk_and_place_it_in_the_basket"
SUITE = "libero_object"
SUB_TEXT = {"grasp milk_1": "抓起牛奶", "in milk_1 basket_1_contain_region": "牛奶进篮子"}


def r4(x):
    return None if x is None else round(float(x), 4)


def metric(method, s, role, key="auc_end"):
    m = D.a_metrics(method)["sets"][s]["roles"][role][key]
    return {"value": r4(m["value"]), "ci95": [r4(v) for v in m["ci95"]]}


def main():
    t0 = time.time()
    N = {"generated_utc": time.strftime("%F %T", time.gmtime()), "sources": {
        "critic_model": f"{C.CR}/outputs/models/critic/model.pt", "critic_config": f"{C.CR}/outputs/models/critic/config.json",
        "critic_code": "reports/critic_pipeline_20261208/vendor/critic (clone of critic at 92526ba)",
        "feature_bank": f"{C.CR}/outputs/features/bank", "critic_metrics": f"{C.CR}/outputs/eval/metrics.json",
        "critic_curves": f"{C.CR}/outputs/eval/curves/critic.json", "rollout_features": f"{C.VA}/data/critic_feats",
        "rollouts": f"{C.VA}/data/rollouts", "a_episodes": f"{C.VA}/data/episodes.jsonl",
        "a_queries": f"{C.VA}/data/queries", "a_predictions": f"{C.VA}/outputs/predictions",
        "a_metrics": f"{C.VA}/outputs/metrics", "a_rollout_readout": f"{C.VA}/outputs/predictions/critic/rollout_readout.json"}}

    # ---------------------------------------------------------------- config, readouts, training data
    with open(f"{C.CR}/outputs/models/critic/config.json") as f:
        cfg = json.load(f)
    N["config"] = {k: cfg[k] for k in ("H", "gamma", "gamma_v", "B", "steps", "lr", "w_nce", "w_sub", "w_act", "w_val",
                                       "p_drop", "src_w", "d", "dh", "drop")}
    cal = D.critic_metrics()["methods"]["critic"]["calibration"]
    th_old, gate_old = float(cal["param"][0]), float(cal["param"][1][1])
    ro = D.a_readout("critic")
    th_new, gate_new = float(ro["readout"][1][0]), float(ro["readout"][1][1][1])
    td_old = float(D.a_metrics("critic@head")["sets"]["demo_gx"]["theta_done"])
    td_new = float(D.a_metrics("critic@head")["sets"]["rollout"]["theta_done"])
    N["readout"] = {"old_set": {"theta": r4(th_old), "gate": r4(gate_old), "source": "critic metrics.json calibration"},
                    "rollout": {"theta": r4(th_new), "gate": r4(gate_new), "val_f1@10": r4(ro["val_f1@10"]),
                                "source": "A rollout_readout.json (chosen on rollout val)"},
                    "theta_done_head": {"old_set": r4(td_old), "rollout": r4(td_new)}}
    from crit.bank import role_of
    from crit.data import progress_from_subtasks

    cnt = {}
    for e in D.bank_eps():
        if role_of(e) != "train":
            continue
        k = e["source"] if e["source"] != "minhao" else f"minhao_{e.get('kind', 'episode')}"
        cnt[k] = cnt.get(k, 0) + 1
    N["train_counts"] = cnt

    # ---------------------------------------------------------------- reference demo and goals
    ref = D.bank_row("hdf5", SUITE, TASK, "demo_0")
    re_ = D.bank_eps()[ref]
    goals, fgoal, gidx = D.reference_goals(ref)
    N["reference"] = {"row": ref, "episode": "demo_0", "length": re_["length"], "sub_end": re_["sub_end"],
                      "sub_names": re_["sub_names"], "goal_frames": gidx, "success_goal_frame": int(re_["sub_end"][-1])}
    ra, rw = D.hdf5_frames(SUITE, TASK, 0, [0] + gidx)
    F.reference_frames(ra, rw, [
        "第 0 帧（开始）",
        f"g1 = 第 {gidx[0]} 帧\n子任务 1「{SUB_TEXT[re_['sub_names'][0]]}」结束",
        f"g2 = 第 {gidx[1]} 帧\n子任务 2「{SUB_TEXT[re_['sub_names'][1]]}」结束",
        f"g_end = 第 {gidx[2]} 帧\n示范的最后一帧"])

    # ---------------------------------------------------------------- examples
    cur = D.critic_curves()
    ex = []

    def add(kind, title, eid_or_row, feat, true_ends, frames_fn, T, th, gate, td, stored):
        S, V = D.critic_scores(feat, goals, fgoal)
        det, p = D.readout(S, th, gate)
        ver = {}
        if stored == "curves":
            c = cur[str(eid_or_row)]
            ver = {"max_abs_dp": float(np.abs(np.asarray(c["p"]) - p).max()), "abs_dV_T": abs(float(c["value"]) - V[-1]),
                   "det_equal": [d for d in det if d is not None] == list(c["det"]), "against": "critic curves/critic.json"}
        else:
            sp = D.episode_scores_at_queries("critic", "rollout_test_unseen_done", eid_or_row)
            sh = D.episode_scores_at_queries("critic@head", "rollout_test_unseen_done", eid_or_row)
            ver = {"max_abs_dp": max(abs(p[t] - v) for t, v in sp.items()),
                   "max_abs_dV": max(abs(V[t] - v) for t, v in sh.items()), "n_points": len(sp),
                   "against": "A predictions critic / critic@head, rollout_test_unseen_done"}
        tt = [0, T // 2, T - 1]
        thumbs = frames_fn(tt)
        ex.append({"kind": kind, "title": title, "id": eid_or_row, "T": T, "true_ends": true_ends,
                   "det": [d for d in det if d is not None], "det_raw": det, "p_T": float(p[-1]), "V_T": float(V[-1]),
                   "V_0": float(V[0]), "theta_done": td, "judged_success": bool(V[-1] >= td), "verify": ver,
                   "_S": S, "_V": V, "_p": p, "_thumbs": thumbs, "_tt": tt})

    d1 = D.bank_row("hdf5", SUITE, TASK, "demo_1")
    e1 = D.bank_eps()[d1]
    add("demo", "① 示范 demo 1\n成功（旧测试集）", d1, D.bank_feat(d1), [int(x) for x in e1["sub_end"]],
        lambda idx: D.hdf5_frames(SUITE, TASK, 1, idx)[0], e1["length"], th_old, gate_old, td_old, "curves")
    gx = sorted([i for i, e in enumerate(D.bank_eps()) if e["source"] == "gxllll" and e["task"] == TASK],
                key=lambda i: D.bank_eps()[i]["episode_index"])[0]
    eg = D.bank_eps()[gx]
    add("gxllll", f"② gxllll 失败\nepisode {eg['episode_index']}（旧测试集）", gx, D.bank_feat(gx), [],
        lambda idx: D.gx_frames(SUITE, eg["episode_index"], idx)[0], eg["length"], th_old, gate_old, td_old, "curves")
    A = D.a_episodes()
    cell = sorted([a for a in A.values() if a["source"] == "rollout" and a["model"] == "b32" and a["step"] == 29999
                   and a["instruction_condition"] == "true" and a.get("held") == "O1"], key=lambda a: a["init_state"])
    picks = [("rollout_success", "③ 新回合 b32\n成功", lambda a: a["success"]),
             ("rollout_failure", "④ 新回合 b32\n普通失败", lambda a: not a["success"] and not a["wrong_object"]),
             ("rollout_wrong", "⑤ 新回合 b32\n抓错物体的失败", lambda a: not a["success"] and a["wrong_object"])]
    for kind, title, rule in picks:
        a = next(a for a in cell if rule(a))
        f = D.rollout_feat(a["id"])
        add(kind, title + f"（初始状态 {a['init_state']}）", a["id"], f, [int(x) for x in a["sub_ends"]],
            lambda idx, a=a: D.rollout_frames(a["path"], idx)[0], len(f), th_new, gate_new, td_new, "a_predictions")
        ex[-1]["n_frames_a"] = a["n_frames"]
        ex[-1]["success"] = a["success"]
        ex[-1]["wrong_object"] = a["wrong_object"]
    N["examples"] = [{k: v for k, v in e.items() if not k.startswith("_")} for e in ex]

    # ---------------------------------------------------------------- figure 1 and 4 (demo 1 walk-through)
    w = ex[0]
    T = w["T"]
    S, V, p = w["_S"], w["_V"], w["_p"]
    true_ends = w["true_ends"]
    det_raw = w["det_raw"]
    thumb_t = [0, true_ends[0], 80, det_raw[0] if det_raw[0] is not None else T // 2, true_ends[1], T - 1]
    labs = ["第 0 帧", f"第 {true_ends[0]} 帧\n真：抓起牛奶结束", "第 80 帧", f"第 {thumb_t[3]} 帧\n检出：子任务 1 完成",
            f"第 {true_ends[1]} 帧\n真：牛奶进篮子结束", f"第 {T - 1} 帧\n最后一帧"]
    wa, ww = D.hdf5_frames(SUITE, TASK, 1, thumb_t)
    F.overview([ra[1], ra[2], ra[3]],
               [f"g1：子任务 1 结束\n（抓起牛奶，第 {gidx[0]} 帧）", f"g2：最后一个子任务结束\n（牛奶进篮子，第 {gidx[1]} 帧）",
                f"g_end：示范最后一帧\n（第 {gidx[2]} 帧）"], wa[2], ww[2], "例：O1 demo 1 的第 80 帧")
    p_lab = progress_from_subtasks(T, true_ends)
    F.walkthrough(wa, thumb_t, labs, S, V, p, p_lab, true_ends, det_raw, th_old, gate_old, td_old,
                  ["g1（抓起牛奶结束）", "g2（牛奶进篮子结束）", "g_end（示范最后一帧）"])
    d2 = S[:, 2] - S[:, :2].max(1)
    after = det_raw[0] + 1 if det_raw[0] is not None else 0
    N["walk"] = {"episode": "demo_1", "row": d1, "T": T, "true_ends": true_ends, "det": det_raw, "p_T": r4(p[-1]),
                 "V_T": r4(V[-1]), "V_0": r4(V[0]), "thumb_t": thumb_t,
                 "max_S_g2": r4(S[:, 1].max()), "argmax_S_g2": int(S[:, 1].argmax()),
                 "max_margin2_after_det1": r4(d2[after:].max()) if after < T else None,
                 "margin1_at_true_end1": r4(S[true_ends[0], 1] - S[true_ends[0], 0]),
                 "max_margin1_before_det1": r4((S[:after - 1, 1] - S[:after - 1, 0]).max()) if after > 1 else None,
                 "label_progress_at_det1": r4(p_lab[det_raw[0]]) if det_raw[0] is not None else None}

    # ---------------------------------------------------------------- figure 5
    rows = []
    for e in ex:
        note = (f"最终进度 p_T = {e['p_T']:.2f}\n最后一帧成功头\nV_T = {e['V_T']:.2f}\n"
                f"判成成功（V_T ≥ {e['theta_done']:.2f}）：{'是' if e['judged_success'] else '否'}")
        rows.append({"title": e["title"], "thumbs": e["_thumbs"], "thumb_t": e["_tt"], "p": e["_p"], "V": e["_V"],
                     "theta_done": e["theta_done"], "note": note, "true_ends": e["true_ends"], "det": e["det"]})
    F.five_episodes(rows)
    F.value_target(re_["length"], eg["length"], cfg["gamma_v"])
    N["value_target"] = {"T_success": re_["length"], "T_failure": eg["length"], "gamma_v": cfg["gamma_v"],
                         "t0_success": r4(cfg["gamma_v"] ** (re_["length"] - 1)),
                         "t0_failure": r4(-cfg["gamma_v"] ** (eg["length"] - 1))}

    # ---------------------------------------------------------------- results
    methods = [("critic", "critic\n最终进度"), ("critic@head", "critic\n成功头"), ("value_dgac@head", "DGAC\n成功头"),
               ("progress_reg", "进度回归"), ("siglip_cos", "SigLIP 余弦\n（不训练）"), ("zs_qwen3vl8b", "Qwen3-VL-8B\n零样本"),
               ("zs_qwen35_9b", "Qwen3.5-9B\n零样本"), ("zs_robometer", "Robometer-4B\n零样本（可能见过）")]
    groups = [("旧测试集·没见过的任务", "demo_gx", "test_unseen"), ("新回合·见过的任务", "rollout", "test_seen"),
              ("新回合·没见过的任务", "rollout", "test_unseen")]
    vals, cis, Nauc = {}, {}, {}
    for m, lab in methods:
        Nauc[m] = {}
        for g, s, role in groups:
            x = metric(m, s, role)
            vals[(lab, g)] = x["value"]
            cis[(lab, g)] = x["ci95"]
            Nauc[m][f"{s}/{role}"] = x
    F.auc_bars([lab for _, lab in methods], [g for g, _, _ in groups], vals, cis, ["#8c96c6", "#fdae6b", "#e6550d"])
    N["auc_end"] = Nauc
    fmethods = [("critic@head", "critic 成功头"), ("value_dgac@head", "DGAC 成功头"), ("critic", "critic 最终进度")]
    fgroups = [("旧测试集·见过", "demo_gx", "test_seen"), ("旧测试集·没见过", "demo_gx", "test_unseen"),
               ("新回合·见过", "rollout", "test_seen"), ("新回合·没见过", "rollout", "test_unseen")]
    fv, fc, Nf = {}, {}, {}
    for m, lab in fmethods:
        Nf[m] = {}
        for g, s, role in fgroups:
            x = metric(m, s, role, "auc_first")
            fv[(lab, g)], fc[(lab, g)] = x["value"], x["ci95"]
            Nf[m][f"{s}/{role}"] = x
    F.first_frame_bars([lab for _, lab in fmethods], [g for g, _, _ in fgroups], fv, fc,
                       ["#c6dbef", "#6baed6", "#fdd0a2", "#e6550d"])
    N["auc_first"] = Nf
    # success head at the last frame: old set (demos vs gxllll) and rollouts (success / wrong object / other failures)
    old = D.last_frame_scores("critic@head", "demo_gx_test_unseen_done")
    q_old = D.a_queries("demo_gx_test_unseen_done")
    src = {d["episode"]: d["source"] for d in q_old.values()}
    o_demo = [s for e, s in old if src[e] == "hdf5"]
    o_gx = [s for e, s in old if src[e] == "gxllll"]
    new = D.last_frame_scores("critic@head", "rollout_test_unseen_done")
    n_s = [s for e, s in new if A[e]["success"]]
    n_w = [s for e, s in new if not A[e]["success"] and A[e]["wrong_object"]]
    n_o = [s for e, s in new if not A[e]["success"] and not A[e]["wrong_object"]]
    F.head_hist([
        {"title": "旧测试集（没见过的任务）：示范对 gxllll", "theta": td_old,
         "groups": [("示范（成功）", o_demo, "#2ca02c"), ("gxllll（失败）", o_gx, "#d62728")]},
        {"title": "新回合（没见过的任务）：同策略、同场景", "theta": td_new,
         "groups": [("成功", n_s, "#2ca02c"), ("抓错物体的失败", n_w, "#9467bd"), ("其余失败", n_o, "#d62728")]}])
    frac = lambda v, th: r4(np.mean(np.asarray(v) >= th))
    N["head_last_frame"] = {
        "old": {"n_demo": len(o_demo), "n_gx": len(o_gx), "demo_ge_theta": frac(o_demo, td_old),
                "gx_ge_theta": frac(o_gx, td_old), "demo_median": r4(np.median(o_demo)), "gx_median": r4(np.median(o_gx))},
        "rollout": {"n_success": len(n_s), "n_wrong": len(n_w), "n_other": len(n_o),
                    "success_ge_theta": frac(n_s, td_new), "wrong_ge_theta": frac(n_w, td_new),
                    "other_ge_theta": frac(n_o, td_new), "success_median": r4(np.median(n_s)),
                    "wrong_median": r4(np.median(n_w)), "other_median": r4(np.median(n_o))}}
    pt = D.a_metrics("critic@head")["sets"]["rollout"]["roles"]["test_unseen"]["per_task"]
    N["per_task_head_rollout_unseen"] = {k: {"auc_end": r4(v["auc_end"]["value"]), "n_success": v["auc_end"]["n_success"],
                                             "n_failure": v["auc_end"]["n_failure"],
                                             "wrong": ({kk: r4(vv) for kk, vv in v["wrong_object"].items()
                                                        if kk in ("fpr_wrong", "fpr_other", "n_wrong", "n_other")}
                                                       if "wrong_object" in v else None)}
                                         for k, v in pt.items()}
    wo = D.a_metrics("critic@head")["sets"]["rollout"]["roles"]["test_unseen"]["wrong_object"]
    N["wrong_object_head"] = {k: r4(wo[k]) for k in ("fpr_wrong", "fpr_other", "n_wrong", "n_other")}
    f1 = {}
    for m in ("critic", "time"):
        f1[m] = {}
        for s in ("demo_gx", "rollout"):
            for role in ("test_seen", "test_unseen"):
                x = D.a_metrics(m)["sets"][s]["roles"][role]["f1@10"]
                f1[m][f"{s}/{role}"] = {"value": r4(x["value"]), "tp_fp_fn": x.get("tp_fp_fn")}
    N["f1@10"] = f1
    N["seconds"] = round(time.time() - t0, 1)

    # ---------------------------------------------------------------- write
    with open(os.path.join(C.ROOT, "numbers.json"), "w") as f:
        json.dump(N, f, ensure_ascii=False, indent=1)
    md = RT.report(N)
    with open(os.path.join(C.ROOT, "REPORT.md"), "w") as f:
        f.write(md)

    def inline(mt):
        rel = mt.group(2)
        path = os.path.join(C.ROOT, rel)
        mime = "image/png" if rel.endswith(".png") else "image/jpeg"
        with open(path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode()
        return f"![{mt.group(1)}](data:{mime};base64,{b64})"

    with open(os.path.join(C.ROOT, "REPORT_inline.md"), "w") as f:
        f.write(re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", inline, md))
    print(json.dumps({"seconds": N["seconds"], "examples": [(e["kind"], e["verify"]) for e in N["examples"]]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
