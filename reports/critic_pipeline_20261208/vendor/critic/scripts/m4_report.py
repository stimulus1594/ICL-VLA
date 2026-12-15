"""M4: figures and metric tables for the report, all read from outputs/ (metrics.json, curves, training logs).

Writes
  outputs/report/figures/training_curves.png   validation losses of the critic and its ablations
  outputs/report/figures/progress_examples.png progress curves of test demos and failures (seen and unseen tasks)
  outputs/report/figures/score_profiles.png    critic scores against the reference subgoals for two demos
  outputs/report/tables.md                     metric tables (values with bootstrap 95% intervals)
"""

from __future__ import annotations

import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from crit import data as D  # noqa: E402

OUT = f"{D.CR}/outputs"
FIG = f"{OUT}/report/figures"
ROWS = [("critic", "critic (main)"), ("critic@act", "critic, read out with actions"),
        ("critic_thr", "critic, plain threshold readout"),
        ("critic_no_act", "ablation: no action contrast"), ("critic_no_sub", "ablation: no subgoal positives"),
        ("critic_no_val", "ablation: no success head"), ("time", "baseline: t / T"),
        ("progress_reg", "baseline: progress regression"), ("siglip_cos", "baseline: SigLIP cosine"),
        ("value_dgac", "baseline: DGAC value"), ("critic_s2k", "variant: critic, 2,000 steps (pseudo-unseen choice)"),
        ("critic_reg", "variant: critic, dropout 0.3, wd 1e-3")]


def fmt(v, ci=True, nd=3):
    if v is None:
        return "–"
    if isinstance(v, dict):
        x = v.get("value")
        if x is None or x != x:
            return "–"
        if ci and "ci95" in v and v["ci95"][0] == v["ci95"][0]:
            return f"{x:.{nd}f} [{v['ci95'][0]:.{nd}f}, {v['ci95'][1]:.{nd}f}]"
        return f"{x:.{nd}f}"
    if v != v:
        return "–"
    return f"{v:.{nd}f}"


def tables(metrics: dict) -> str:
    M = metrics["methods"]
    lines = []
    for sec, title in (("seen", "Seen tasks (held-out demos 45-49 of the 126 training tasks)"),
                       ("unseen", "Unseen tasks (S1, S2, O1, O2)")):
        lines += [f"### {title}", "",
                  "| method | boundary F1 ±10 | boundary F1 ±5 | AUC final progress | AUC success head | fork ranking | "
                  "Spearman (mean per demo) | Spearman (pooled) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for key, name in ROWS:
            if key not in M:
                continue
            r = M[key][sec]
            lines.append(f"| {name} | {fmt(r['boundary_f1@10'])} | {fmt(r['boundary_f1@5'])} | "
                         f"{fmt(r['auc_final_progress'])} | {fmt(r.get('auc_success_head'))} | {fmt(r['fork_rank'])} | "
                         f"{fmt(r['progress_spearman_mean'])} | {fmt(r['progress_spearman_pooled'], ci=False)} |")
        lines.append("")
    lines += ["### Unseen tasks, per task", "",
              "| method | S1 F1 ±10 | S2 F1 ±10 | O1 F1 ±10 | O2 F1 ±10 | S1 AUC | S2 AUC | O1 AUC | O2 AUC |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, name in ROWS:
        if key not in M:
            continue
        p = M[key]["unseen_per_task"]
        lines.append(f"| {name} | " + " | ".join(fmt(p[t]["boundary_f1@10"], ci=False) for t in ("S1", "S2", "O1", "O2"))
                     + " | " + " | ".join(fmt(p[t]["auc_final_progress"], ci=False) for t in ("S1", "S2", "O1", "O2")) + " |")
    lines += ["", "### Source checks and same-source success prediction", "",
              "| method | seen: first-frame AUC (progress) | seen: first-frame AUC (success head) | unseen: first-frame AUC (progress) | "
              "unseen: first-frame AUC (success head) | seen: minhao AUC final progress | seen: minhao AUC success head | "
              "unseen: minhao AUC final progress | unseen: minhao AUC success head |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, name in ROWS:
        if key not in M:
            continue
        s, u = M[key]["seen"], M[key]["unseen"]
        lines.append(f"| {name} | {fmt(s.get('first_frame_progress_auc'))} | {fmt(s.get('first_frame_success_head_auc'))} | "
                     f"{fmt(u.get('first_frame_progress_auc'))} | {fmt(u.get('first_frame_success_head_auc'))} | "
                     f"{fmt(s.get('minhao_auc_final_progress'))} | {fmt(s.get('minhao_auc_success_head'))} | "
                     f"{fmt(u.get('minhao_auc_final_progress'))} | {fmt(u.get('minhao_auc_success_head'))} |")
    lines += ["", "### Readout calibration (val: demos 40-44 of the training tasks, gxllll rank % 5 == 1)", "",
              "| method | readout | parameters | val F1 ±10 | val AUC final progress | val fork ranking |",
              "| --- | --- | --- | --- | --- | --- |"]
    for key, name in ROWS:
        if key not in M:
            continue
        c, v = M[key]["calibration"], M[key].get("val", {})
        lines.append(f"| {name} | {c.get('mode')} | {json.dumps(c.get('param'))} | {fmt(c.get('cal_f1@10'), ci=False)} | "
                     f"{fmt(c.get('cal_auc_final_progress'), ci=False)} | {fmt(v.get('fork_rank'), ci=False)} |")
    lines += ["", "### Stuck flag (W = 40 steps): share of episodes flagged at least once", "",
              "| method | seen successes | seen failures | unseen successes | unseen failures |", "| --- | --- | --- | --- | --- |"]
    for key, name in ROWS:
        if key not in M:
            continue
        s, u = M[key]["seen"]["stuck_flag_rate"], M[key]["unseen"]["stuck_flag_rate"]
        lines.append(f"| {name} | {fmt(s['success'])} | {fmt(s['failure'])} | {fmt(u['success'])} | {fmt(u['failure'])} |")
    return "\n".join(lines) + "\n"


def training_curves():
    names = ["critic", "critic_no_act", "critic_no_sub", "critic_no_val", "value_dgac", "progress_reg"]
    keys = [("val_nce", "InfoNCE (val)"), ("val_sub", "subgoal positives (val)"), ("val_act", "action contrast (val)"),
            ("val_val", "success head MSE (val)"), ("val_act_pair_acc", "action pair accuracy (val)"),
            ("val_prog", "progress MSE (val)")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (k, title) in zip(axes.ravel(), keys):
        for n in names:
            p = f"{OUT}/models/{n}/train_log.jsonl"
            if not os.path.exists(p):
                continue
            L = [json.loads(x) for x in open(p)]
            if k not in L[-1]:
                continue
            ax.plot([x["step"] for x in L], [x[k] for x in L], label=n)
            tk = k.replace("val_", "train_")
            if n == "critic" and tk in L[-1]:
                ax.plot([x["step"] for x in L], [x[tk] for x in L], "k--", lw=0.8, label="critic (train)")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("step", fontsize=8)
        ax.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(f"{FIG}/training_curves.png", dpi=110)
    plt.close()


def progress_examples(metrics):
    from crit.bank import Bank

    bank = Bank(device="cpu", load_feat=False)
    eps = bank.eps
    cur = {}
    for n in ("critic", "time", "progress_reg"):
        p = f"{OUT}/eval/curves/{n}.json"
        if os.path.exists(p):
            with open(p) as f:
                cur[n] = json.load(f)
    rng = np.random.default_rng(3)
    pick = []
    for role, src, n in (("test_seen", "hdf5", 3), ("test_unseen", "hdf5", 3), ("test_seen", "gxllll", 2),
                         ("test_unseen", "gxllll", 2)):
        ids = [e["id"] for e in eps if e["role"] == role and e["source"] == src]
        pick += [(role, src, int(i)) for i in rng.choice(ids, n, replace=False)]
    fig, axes = plt.subplots(5, 2, figsize=(13, 15))
    for ax, (role, src, i) in zip(axes.T.ravel(), pick):
        e = eps[i]
        T = e["length"]
        for n, style in (("critic", "C0-"), ("progress_reg", "C2-"), ("time", "C7:")):
            if n in cur and str(i) in cur[n]:
                ax.plot(cur[n][str(i)]["p"], style, label=n)
        if "critic" in cur and str(i) in cur["critic"]:
            for d in cur["critic"][str(i)]["det"]:
                ax.axvline(d, color="C0", lw=0.8, alpha=0.6)
        if src == "hdf5":
            ax.plot(D.progress_from_subtasks(T, e["sub_end"]), "k--", lw=1, label="label progress")
            for x in e["sub_end"]:
                ax.axvline(x, color="k", ls="--", lw=0.6)
        tag = D.heldout_tasks().get((e["suite"], e["task"]), "seen")
        ax.set_title(f"{'demo' if src == 'hdf5' else 'gxllll failure'} [{tag}] {e['task'][:55]} {e['episode']}", fontsize=7)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=6, loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{FIG}/progress_examples.png", dpi=100)
    plt.close()


def score_profiles():
    import torch

    from crit.bank import Bank
    from crit.evaluate import Evaluator, Scorer
    from crit.train import load_model

    bank = Bank()
    ev = Evaluator(bank)
    m, cfg = load_model("critic")
    sc = Scorer("critic", bank, m, cfg)
    seen = [e["id"] for e in bank.eps if e["role"] == "test_seen" and e["source"] == "hdf5" and len(e["sub_end"]) >= 2]
    unseen = [e["id"] for e in bank.eps if e["role"] == "test_unseen" and e["source"] == "hdf5"]
    rng = np.random.default_rng(5)
    pick = [int(rng.choice(seen)), int(rng.choice(unseen))]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    for ax, i in zip(axes, pick):
        e = bank.eps[i]
        ref = ev.ref_of(e["suite"], e["task"], e["demo"])
        s = sc.scores(i, ev.goals(ref))
        names = [f"g{k + 1}: {n[:30]}" for k, n in enumerate(bank.eps[ref]["sub_names"])] + ["end frame of the reference"]
        for k in range(s.shape[1]):
            ax.plot(s[:, k], label=names[k])
        for x in e["sub_end"]:
            ax.axvline(x, color="k", ls="--", lw=0.8)
        tag = D.heldout_tasks().get((e["suite"], e["task"]), "seen task")
        ax.set_title(f"[{tag}] {e['task'][:70]} {e['episode']}: f(o_t, g_k), dashed = labelled subtask ends", fontsize=8)
        ax.set_xlabel("step (20 Hz)")
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{FIG}/score_profiles.png", dpi=100)
    plt.close()
    del torch


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    with open(f"{OUT}/eval/metrics.json") as f:
        metrics = json.load(f)
    with open(f"{OUT}/report/tables.md", "w") as f:
        f.write(tables(metrics))
    training_curves()
    progress_examples(metrics)
    score_profiles()
    print("ok")


if __name__ == "__main__":
    main()
