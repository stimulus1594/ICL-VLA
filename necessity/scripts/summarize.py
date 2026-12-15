"""M3: aggregate the loss files -> outputs/report/summary.json, scatter_{train,held}.png, scatter.json, steps.png.

Per query frame the loss is the mean over its 8 noise keys. For a model, checkpoint and instruction setting:
  L(c)        mean over query frames of the loss with demo condition c
  N_swap      mean[L(swap) - L(correct)]: train with the random other-task demo (swap_random), held with the paired
              held-out task's demo; N_swap_scene: train, same-scene other-task demo, on the 960 query frames of the
              12 tasks that share their scene (compared with N_swap_random on the same frames)
  N_none      mean[L(none) - L(correct)]
  95% intervals: bootstrap over query frames (10,000 resamples, GOAL.md 4) and, as a check, over query episodes
  (the 8 frames of an episode share their demo).
B0: L_B0 on the same frames; L_B0 - L_model(correct) is the N_pair reference (B0 has another architecture and
schedule; see the report).
Scatter: x = N_swap at the last checkpoint (train / held), y = c1 - c3 on the held-out tasks (closed_loop.json),
instruction setting of the closed-loop runs (CF: with, video models: without); Spearman rho with a bootstrap over
models (10,000 resamples) and an exact-enumeration-free permutation p-value (100,000 permutations).

  source necessity/env_demo_swap_m1.sh; python necessity/scripts/summarize.py
"""

from __future__ import annotations

import json
import os
import pathlib
import socket
import time

import numpy as np
from scipy import stats

from nec import queries as Q
from nec.registry import HELD, NE, RUNS

B = 10_000
SMOKE = "NEC_LOSS_DIR" in os.environ  # smoke test on partial files
OUT = pathlib.Path(os.environ.get("NEC_REPORT_DIR", f"{NE}/outputs/report"))  # override only for smoke tests
RNG = np.random.default_rng(20261204)


def boot_mean(d: np.ndarray, clusters: np.ndarray | None = None) -> list[float]:
    """95% percentile interval of the mean of d over B resamples of its elements (or of whole clusters)."""
    d = np.asarray(d, np.float64)
    if clusters is None:
        idx = RNG.integers(0, len(d), (B, len(d)))
        m = d[idx].mean(1)
    else:
        u, inv = np.unique(clusters, return_inverse=True)
        s = np.bincount(inv, weights=d, minlength=len(u))
        n = np.bincount(inv, minlength=len(u)).astype(np.float64)
        idx = RNG.integers(0, len(u), (B, len(u)))
        m = s[idx].sum(1) / n[idx].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def est(a: np.ndarray, b: np.ndarray, groups: np.ndarray, base: np.ndarray | None = None) -> dict:
    """mean[a - b] with intervals; rel = mean[a - b] / mean[base] (base: the correct-demo loss)."""
    d = a - b
    out = {"mean": float(d.mean()), "ci": boot_mean(d), "ci_episode": boot_mean(d, groups), "n": int(len(d)),
           "frac_positive": float((d > 0).mean())}
    if base is not None:
        out["rel"] = float(d.mean() / base.mean())
    return out


def load(run_key: str, step: int):
    p = pathlib.Path(RUNS[run_key].loss_file(step))
    if not p.exists():
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files if k != "meta"} | {"meta": json.loads(str(z["meta"]))}


def per_query(z: dict, split: str, cond: str, instr: str) -> np.ndarray:
    return z[f"{split}__{cond}__{instr}"].mean(1)  # mean over the 8 noise keys (NaN rows stay NaN)


def summarize_run(z: dict, qs: dict, instr: str) -> dict:
    qrow = {s: np.asarray(z[f"qid_{s}"]) for s in ("train", "held")}
    out = {}
    for split in ("train", "held"):
        L = {c: per_query(z, split, c, instr) for c in (Q.TRAIN_CONDS if split == "train" else Q.HELD_CONDS)}
        valid = ~np.isnan(L["correct"])  # every row of a complete file; smoke-test files (limit_groups) have a few
        if SMOKE:
            L = {c: v[valid] for c, v in L.items()}
        else:
            assert valid.all() and all(not np.isnan(v).any() for c, v in L.items() if c != "swap_scene"), "incomplete file"
        qq = [qs["queries"][int(q)] for q in qrow[split][valid]]
        groups = np.array([q["group"] for q in qq])
        tasks = np.array([q["task"] if split == "train" else q["name"] for q in qq])
        swap = "swap_random" if split == "train" else "swap"
        rec = {"L": {c: float(np.nanmean(v)) for c, v in L.items()},
               "N_swap": est(L[swap], L["correct"], groups, L["correct"]),
               "N_none": est(L["none"], L["correct"], groups, L["correct"])}
        if split == "train" and (~np.isnan(L["swap_scene"])).any():
            m = ~np.isnan(L["swap_scene"])
            rec["scene_n"] = int(m.sum())
            rec["L_scene_subset"] = {c: float(L[c][m].mean()) for c in ("correct", "swap_random", "swap_scene", "none")}
            rec["N_swap_scene"] = est(L["swap_scene"][m], L["correct"][m], groups[m], L["correct"][m])
            rec["N_swap_random_scene_subset"] = est(L["swap_random"][m], L["correct"][m], groups[m], L["correct"][m])
            rec["scene_minus_random"] = est(L["swap_scene"][m], L["swap_random"][m], groups[m])
            # the other 24 training tasks (their scene is not shared with another training task)
            rec["N_swap_random_unique_scene"] = est(L["swap_random"][~m], L["correct"][~m], groups[~m], L["correct"][~m])
            rec["N_none_unique_scene"] = est(L["none"][~m], L["correct"][~m], groups[~m], L["correct"][~m])
            rec["N_none_scene_subset"] = est(L["none"][m], L["correct"][m], groups[m], L["correct"][m])
        if split == "train":
            suites = np.array([q["suite"] for q in qq])
            rec["per_suite"] = {su: {"n": int((suites == su).sum()), "L_correct": float(L["correct"][suites == su].mean()),
                                     "N_swap": float((L[swap] - L["correct"])[suites == su].mean()),
                                     "N_none": float((L["none"] - L["correct"])[suites == su].mean())}
                                for su in dict.fromkeys(suites.tolist())}
        rec["per_task"] = {}
        for t in dict.fromkeys(tasks.tolist()):
            m = tasks == t
            pt = {"n": int(m.sum()), "L_correct": float(L["correct"][m].mean()),
                  "N_swap": float((L[swap][m] - L["correct"][m]).mean()),
                  "N_swap_ci": boot_mean(L[swap][m] - L["correct"][m]),
                  "N_none": float((L["none"][m] - L["correct"][m]).mean())}
            if split == "train" and not np.isnan(L["swap_scene"][m]).any():
                pt["N_swap_scene"] = float((L["swap_scene"][m] - L["correct"][m]).mean())
            rec["per_task"][str(t)] = pt
        out[split] = rec
    return out


def spearman_with_ci(x: np.ndarray, y: np.ndarray) -> dict:
    rho, p = stats.spearmanr(x, y)
    n = len(x)
    rs = []
    for _ in range(B):
        i = RNG.integers(0, n, n)
        if np.ptp(x[i]) == 0 or np.ptp(y[i]) == 0:
            continue
        rs.append(stats.spearmanr(x[i], y[i])[0])
    rs = np.asarray(rs, np.float64)
    rs = rs[~np.isnan(rs)]
    if len(rs) == 0:
        rs = np.array([np.nan])
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    perm = np.array([stats.pearsonr(rx, RNG.permutation(ry))[0] for _ in range(100_000)])
    pearson = stats.pearsonr(x, y)
    return {"n": int(n), "rho": float(rho), "p_scipy": float(p), "ci": [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))],
            "bootstrap_valid": int(len(rs)), "p_perm_two_sided": float((np.abs(perm) >= abs(rho) - 1e-12).mean()),
            "pearson_r": float(pearson[0]), "pearson_p": float(pearson[1])}


def main() -> None:
    qs = Q.load()
    cl = json.loads(pathlib.Path(NE, "outputs/report/closed_loop.json").read_text())["runs"]
    summary = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()), "doc": __doc__,
               "runs": {}, "missing": [], "b0": {}, "pair_ref": {}}
    files = {}
    for key, r in RUNS.items():
        for step in r.steps:
            z = load(key, step)
            if z is None:
                summary["missing"].append(f"{key}_{step}")
                continue
            files[(key, step)] = z
    # demo models
    for key, r in RUNS.items():
        if r.kind is None:
            continue
        rs = {"paper": r.paper, "family": r.family, "kind": r.kind, "config": r.config, "seed": r.seed, "steps": {}}
        for step in r.steps:
            if (key, step) not in files:
                continue
            z = files[(key, step)]
            rs["steps"][str(step)] = {i: summarize_run(z, qs, i) for i in z["meta"]["instr_settings"]}
            rs["steps"][str(step)]["meta"] = {k: z["meta"][k] for k in ("checkpoint", "code_tag", "code_commit", "host",
                                                                        "seconds", "time_utc", "checks")}
        summary["runs"][key] = rs
    # B0
    b0 = RUNS["b0_s42"]
    for step in b0.steps:
        if ("b0_s42", step) not in files:
            continue
        z = files[("b0_s42", step)]
        rec = {}
        for split in ("train", "held"):
            L = per_query(z, split, "model", "instr")
            valid = ~np.isnan(L)
            assert SMOKE or valid.all(), "incomplete B0 file"
            L = L[valid]
            qq = [qs["queries"][int(q)] for q in z[f"qid_{split}"][valid]]
            tasks = np.array([q["task"] if split == "train" else q["name"] for q in qq])
            rec[split] = {"L": float(L.mean()), "per_task": {str(t): float(L[tasks == t].mean()) for t in dict.fromkeys(tasks.tolist())}}
        rec["meta"] = {k: z["meta"][k] for k in ("checkpoint", "code_tag", "code_commit", "host", "seconds", "time_utc", "checks")}
        summary["b0"][str(step)] = rec
    # N_pair reference: L_B0 - L_model(correct), B0 at the same step (10000 <-> 10000, 19999 <-> 20000) and at 29999
    for key, r in RUNS.items():
        if r.kind is None:
            continue
        summary["pair_ref"][key] = {}
        for step in r.steps:
            if (key, step) not in files:
                continue
            z = files[(key, step)]
            ref = {}
            for b0_step in ({10000: 10000, 19999: 20000}[step], 29999):
                if ("b0_s42", b0_step) not in files:
                    continue
                zb = files[("b0_s42", b0_step)]
                for instr in z["meta"]["instr_settings"]:
                    for split in ("train", "held"):
                        lb = per_query(zb, split, "model", "instr")
                        lm = per_query(z, split, "correct", instr)
                        v = ~np.isnan(lb) & ~np.isnan(lm)
                        if not v.any():
                            continue
                        groups = np.array([qs["queries"][int(q)]["group"] for q in z[f"qid_{split}"][v]])
                        ref[f"b0_{b0_step}__{instr}__{split}"] = est(lb[v], lm[v], groups, lm[v])
            summary["pair_ref"][key][str(step)] = ref
    # scatter: N_swap at the last checkpoint vs c1 - c3
    sc = {"doc": "x: N_swap (absolute loss difference) at the last checkpoint, y: c1 - c3 (successes of 200, held-out "
                 "tasks), instruction setting of the closed-loop runs (CF with, video models without)", "points": []}
    for key, r in RUNS.items():
        if r.kind is None or not r.c3 or key not in summary["runs"]:
            continue
        st = summary["runs"][key]["steps"].get(str(r.steps[-1]))
        if st is None:
            continue
        instr = "instr" if r.family == "CF" else "noinstr"
        c = cl[key]
        sc["points"].append({"run": key, "paper": r.paper, "family": r.family, "instr": instr,
                             "c1": c["c1_total"], "c3": c["c3_total"], "y": c["c1_minus_c3"],
                             "x_train": st[instr]["train"]["N_swap"]["mean"], "x_train_ci": st[instr]["train"]["N_swap"]["ci"],
                             "x_held": st[instr]["held"]["N_swap"]["mean"], "x_held_ci": st[instr]["held"]["N_swap"]["ci"],
                             "x_train_rel": st[instr]["train"]["N_swap"]["rel"], "x_held_rel": st[instr]["held"]["N_swap"]["rel"],
                             "x_train_scene": st[instr]["train"].get("N_swap_scene", {}).get("mean", np.nan),
                             "per_task": {n: {"x_held": st[instr]["held"]["per_task"][n]["N_swap"],
                                              "y": c["c1"]["tasks"][n]["success"] - c["c3"]["tasks"][n]["success"]}
                                          for n in HELD if n in st[instr]["held"]["per_task"]}})
    pts = sc["points"]
    if len(pts) >= 4:
        y = np.array([p["y"] for p in pts], np.float64)
        for xk in ("x_train", "x_held", "x_train_rel", "x_held_rel", "x_train_scene"):
            x = np.array([p[xk] for p in pts], np.float64)
            if not np.isnan(x).any():
                sc[f"spearman_{xk}"] = spearman_with_ci(x, y)
        for fam in ("CF", "V"):  # within one family (CF: 4 models, video: 8)
            sub = [p for p in pts if p["family"] == fam]
            if len(sub) >= 4:
                yy = np.array([p["y"] for p in sub], np.float64)
                for xk in ("x_train", "x_held"):
                    sc[f"spearman_{xk}_{fam}"] = spearman_with_ci(np.array([p[xk] for p in sub]), yy)
        xs = np.array([p["per_task"][n]["x_held"] for p in pts for n in p["per_task"]])
        ys = np.array([p["per_task"][n]["y"] for p in pts for n in p["per_task"]], np.float64)
        print("per-task held points:", list(zip(xs.round(5).tolist(), ys.tolist())))
        sc["spearman_per_task_held"] = spearman_with_ci(xs, ys)
        sc["spearman_per_task_held"]["note"] = "48 points (12 models x 4 held-out tasks), not independent"
        _plots(sc)
    summary["scatter"] = sc
    (OUT / "scatter.json").write_text(json.dumps(sc, indent=1))
    _steps_plot(summary)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT / 'summary.json'}; missing loss files: {summary['missing']}")


COLORS = {"CF": "#1f77b4", "V": "#d62728"}


def _plots(sc: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    two_seeds = {RUNS[k].config for k in RUNS if RUNS[k].seed == "s43"}
    for split in ("train", "held"):
        fig, ax = plt.subplots(figsize=(7.6, 5.4))
        xs_all = []
        for p in sc["points"]:
            x, (lo, hi) = p[f"x_{split}"], p[f"x_{split}_ci"]
            xs_all += [lo, hi]
            ax.errorbar([x], [p["y"]], xerr=[[x - lo], [hi - x]], fmt="o", color=COLORS[p["family"]], ms=6, capsize=2)
            r = RUNS[p["run"]]
            label = r.paper.replace(", human video", "").replace(", robot video", " robot")
            if r.config in two_seeds:
                label += f" {r.seed}"
            ax.annotate(label, (x, p["y"]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
        s = sc[f"spearman_x_{split}"]
        ax.axhline(0, color="#555", lw=0.7)
        ax.axvline(0, color="#555", lw=0.7)
        ax.set_xscale("symlog", linthresh=1e-3)
        ax.set_xlim(min(-2e-3, 1.5 * min(xs_all)), 2.5 * max(xs_all))
        ax.set_xlabel(f"N_swap, {'training distribution (random other-task demo)' if split == 'train' else 'held-out tasks (paired task demo)'}"
                      ", last checkpoint\n(symmetric log axis, linear within +-1e-3; bars: 95% CI over query frames)")
        ax.set_ylabel("c1 - c3 on the held-out tasks (successes of 200)")
        ax.set_title(f"Spearman rho = {s['rho']:.2f} [{s['ci'][0]:.2f}, {s['ci'][1]:.2f}], permutation p = {s['p_perm_two_sided']:.3f}, "
                     f"n = {s['n']}\nblue: CF (with instruction), red: video demo (no instruction)", fontsize=9)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / f"scatter_{split}.png", dpi=150)
        plt.close(fig)


def _steps_plot(summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    icl = json.load(open("/high_perf_store3/users/fuhu/zero-wam/outputs/icl_exploration_20261126/numbers.json"))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, split in zip(axes[:2], ("train", "held")):
        for key, rs in summary["runs"].items():
            instr = "instr" if rs["family"] == "CF" else "noinstr"
            pts = [(int(s), v[instr][split]["N_swap"]["mean"]) for s, v in rs["steps"].items()]
            if len(pts) < 2:
                continue
            xs, ys = zip(*sorted(pts))
            ax.plot(xs, ys, marker="o", color=COLORS[rs["family"]], alpha=0.8)
            ax.annotate(key.replace("_s42", "").replace("_s43", " s43"), (xs[-1], ys[-1]), fontsize=7, xytext=(3, 0),
                        textcoords="offset points")
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.axhline(0, color="#555", lw=0.7)
        ax.set_xticks([10000, 20000], ["10k", "20k"])
        ax.set_xlim(8000, 24000)
        ax.set_title(f"N_swap ({split}), CF with / video without instruction\nsymmetric log axis, linear within +-1e-3",
                     fontsize=10)
        ax.grid(alpha=0.25)
    ax = axes[2]
    for name, mk in (("v2", "o"), ("v3，带指令", "s"), ("v3，只给示范", "D")):
        for other, ls in (("random", "-"), ("other_task", "--")):
            pts = sorted((int(k.rsplit("/", 1)[1]), v[0]) for k, v in icl.items() if k.startswith(f"gap_training/{name}/{other}/"))
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, marker=mk, ls=ls, label=f"{name.replace('，带指令', ' with instr').replace('，只给示范', ' demo only')} vs {other}")
    ax.set_xscale("log")
    ax.set_xticks([1000, 2000, 5000, 10000], ["1k", "2k", "5k", "10k"])
    ax.axhline(0, color="#555", lw=0.7)
    ax.set_title("icl RICL-pi0.5 probe gap (action error, other context - kNN)\noutputs/icl_exploration_20261126/numbers.json", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "steps.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
