"""Figures of the paper from the result files.

  source relayout/env.sh; python paper/scripts/make_figures.py
  figures/toy.pdf      two-dimensional model: (a) unseen-task success vs the share of decoupled pairs (per-episode colour
                       features), (b) unseen-task success vs the number of training target colours (learned features,
                       decoupled pairs); toy/runs/{sweep,tr,div}_*.json
  figures/gen.pdf      re-arranged demonstrations: first frame of an original demonstration and of re-arranged ones, and the
                       frame of the first gripper closure; data/relayout_v1, contextflow_pi05/data/libero4
  figures/teaser.pdf   held-out success under the perturbations for replay, CF*, the coupled control, ours and B1
                       (outputs/report/layout_tables.json; drawn only when the new models are evaluated)
"""

from __future__ import annotations

import collections
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
RL = ZW / "relayout"
FIG = RL / "paper" / "figures"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
COND = [("none", "none", "#4c72b0"), ("shift", "shift", "#dd8452"), ("swap", "swap", "#c44e52")]


def toy_runs():
    out = collections.defaultdict(list)
    for f in sorted((RL / "toy" / "runs").glob("*.json")):
        if not f.name.startswith(("sweep_", "tr_", "div_", "jit_")):
            continue
        d = json.loads(f.read_text())
        if "evals" not in d or d["evals"][-1]["step"] != d["args"]["steps"]:
            continue  # unfinished
        a = d["args"]
        key = (a["features"], float(a["p_dec"]), int(a.get("n_train_colors", 8)), int(a.get("n_held_colors", 4)),
               float(a.get("sigma", 0.02)))
        out[key].append(d["evals"][-1])
    return out


def fig_toy():
    runs = toy_runs()
    fig, axes = plt.subplots(1, 5, figsize=(6.75, 1.85), gridspec_kw={"width_ratios": [1.2, 1, 1, 1, 1]})
    ax = axes[0]
    ps = sorted({k[1] for k in runs if k[0] == "episodic" and k[2] == 8 and k[4] == 0.02})
    for cond, lab, col in COND:
        m, lo, hi = [], [], []
        for p in ps:
            v = [100 * ev[f"held_tasks/{cond}"]["success"] for ev in runs[("episodic", p, 8, 4, 0.02)]]
            m.append(np.mean(v)), lo.append(min(v)), hi.append(max(v))
        xs = np.arange(len(ps))
        ax.plot(xs, m, "-o", color=col, label=lab, ms=3)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
    ax.set_xticks(np.arange(len(ps)), [f"{p:g}".replace("0.", ".") if p not in (0, 1) else f"{p:g}" for p in ps], fontsize=6)
    ax.set_xlabel("decoupled share")
    ax.set_ylabel("unseen-task success (%)")
    ax.set_title("(a) decoupled share $p_{\\mathrm{dec}}$")
    ax.set_ylim(-3, 103)
    ax = axes[1]
    sg = sorted({k[4] for k in runs if k[0] == "episodic" and k[1] == 0.0 and k[2] == 8})
    for cond, lab, col in COND:
        m, lo, hi = [], [], []
        for x in sg:
            v = [100 * ev[f"held_tasks/{cond}"]["success"] for ev in runs[("episodic", 0.0, 8, 4, x)]]
            m.append(np.mean(v)), lo.append(min(v)), hi.append(max(v))
        xs = np.arange(len(sg))
        ax.plot(xs, m, "-o", color=col, ms=3)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
    ax.set_xticks(np.arange(len(sg)), [f"{x:g}" for x in sg], fontsize=6)
    ax.set_xlabel("jitter $\\sigma$")
    ax.set_title("(b) coupled, jitter $\\sigma$")
    ax.set_ylim(-3, 103)
    ax = axes[2]
    ns = sorted({k[2] for k in runs if k[0] == "learned" and k[1] == 1.0})
    for cond, lab, col in COND:
        m, lo, hi = [], [], []
        for n in ns:
            key = ("learned", 1.0, n, 8 if n != 8 else 4, 0.02)
            v = [100 * ev[f"held_tasks/{cond}"]["success"] for ev in runs.get(key, [])]
            m.append(np.mean(v) if v else np.nan), lo.append(min(v) if v else np.nan), hi.append(max(v) if v else np.nan)
        ax.plot(ns, m, "-o", color=col, label=lab, ms=3)
        ax.fill_between(ns, lo, hi, color=col, alpha=0.15, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns], fontsize=6)
    ax.set_xlabel("target colours")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("(c) decoupled, learned")
    ax.set_ylim(-3, 103)
    # (d) the replayability of the training pairs (toy/toy_replayability.py: error of the observation-blind nearest-state
    # replay predictor on the training distribution, no model) against the behaviour of the policies trained on them
    ax = axes[3]
    rp = json.loads((RL / "toy" / "runs" / "replayability.json").read_text())["results"]
    for cond, lab, col in COND:
        for sweep, mk in (("p", "o"), ("sigma", "s")):
            pts = [(r["replay_loss"], 100 * r["behaviour"][f"held_tasks/{cond}"]) for r in rp if r["behaviour"]
                   and ((sweep == "p" and r["sigma"] == 0.02) or (sweep == "sigma" and r["p_dec"] == 0.0 and r["sigma"] > 0.02))]
            ax.plot([x for x, _ in pts], [y for _, y in pts], mk, color=col, ms=3.2, mfc="none" if sweep == "sigma" else col)
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 1, 2], ["0.3", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlabel("replay loss")
    ax.set_title("(d) replayability")
    ax.set_ylim(-3, 103)
    ax.plot([], [], "o", color="0.4", ms=3.2, label="(a) sweep")
    ax.plot([], [], "s", color="0.4", ms=3.2, mfc="none", label="(b) sweep")
    ax.legend(frameon=False, loc="center right")
    shape_info = None
    if len(axes) > 4:
        shape_info = toy_shape_panel(axes[4])
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "toy.pdf")
    plt.close(fig)
    return {"episodic_p": ps, "sigma": sg, "learned_n": ns, "shape": shape_info,
            "replayability": [(r["p_dec"], r["sigma"], round(r["replay_loss"], 4)) for r in rp]}


SHAPE_LEVELS = [("kept", "shape_fixmix0.4_s*"), ("0.7", "shapejit1_fixmix0.4_s*"), ("1.5", "shapejit2_fixmix0.4_s*"),
                ("2.9", "shapejit4_fixmix0.4_s*"), ("same", "shapesame_fixmix0.4_s*")]


def toy_shape_panel(ax):
    """(e) decoupled pairs, 40% of the pairs with re-drawn colours, objects with a shape feature: kept on the re-drawn
    pairs, perturbed by noise of 0.7 / 1.5 / 2.9 times the median distance between two objects' shape features, or the
    same for every object of a re-drawn pair; unseen-task success at 10k steps (every such run is evaluated there)."""
    out = {}
    for cond, lab, col in COND:
        m, lo, hi = [], [], []
        for name, pat in SHAPE_LEVELS:
            by_seed = {}
            for f in sorted((RL / "toy" / "runs").glob(pat + ".json")):
                if "instr" in f.name:
                    continue
                d = json.loads(f.read_text())
                ev = [e for e in d.get("evals", []) if e["step"] == 10000]
                if not ev:
                    continue
                seed, short = d["args"]["seed"], d["args"]["steps"] == 10000
                if seed not in by_seed or (short and not by_seed[seed][0]):  # one run per seed, the 10k schedule first
                    by_seed[seed] = (short, 100 * ev[0][f"held_tasks/{cond}"]["success"])
            v = [x for _, x in by_seed.values()]
            out[(name, cond)] = v
            m.append(np.mean(v) if v else np.nan), lo.append(min(v) if v else np.nan), hi.append(max(v) if v else np.nan)
        xs = np.arange(len(SHAPE_LEVELS))
        ax.plot(xs, m, "-o", color=col, ms=3)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
    ax.set_xticks(np.arange(len(SHAPE_LEVELS)), [n for n, _ in SHAPE_LEVELS], fontsize=6)
    ax.set_xlabel("shape noise / same")
    ax.set_title("(e) kept identity cue")
    ax.set_ylim(-3, 103)
    return {f"{k[0]}/{k[1]}": v for k, v in out.items()}


def fig_gen():
    rows = []
    for tid in (120, 130):
        tdir = RL / "data" / "relayout_v1" / f"task_{tid}"
        plan = json.loads((tdir / "plan.json").read_text())
        nat = sorted((ZW / "contextflow_pi05" / "data" / "libero4" / f"task_{tid}").glob("ep_*"))[0]
        tiles = [(np.load(nat / "top_image.npy", mmap_mode="r")[0], "original")]
        by_kind = {}
        for m in plan["modes"]:
            by_kind.setdefault(m["kind"], []).append(m)
        pick = [by_kind["shift"][0]] + by_kind.get("place", [])[:1] + (by_kind.get("swap", []) or by_kind["shift"][1:])[:1]
        for m in pick:
            eps = sorted((tdir / f"mode_{m['mode']:02d}").glob("ep_s*"))
            meta = json.loads((eps[0] / "meta.json").read_text())
            img = np.load(eps[0] / "top_image.npy", mmap_mode="r")
            ph = next(s for s in plan["sources"] if s["index"] == meta["source"])["phases"]
            lab = (f"swap with {m['partner'].replace('_1', '').replace('_', ' ')}" if m["kind"] == "swap"
                   else f"{m['kind']} {100 * m['distance']:.0f} cm")
            tiles.append((img[0], lab))
            tiles.append((img[min(ph["tc"], len(img) - 1)], "first close"))
        rows.append(tiles[:7])
    ncol = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(6.75, 1.05 * len(rows)))
    for i, r in enumerate(rows):
        for j in range(ncol):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(r):
                ax.imshow(r[j][0][16:208, 16:208])
                ax.set_title(r[j][1], fontsize=6, pad=2)
    fig.tight_layout(pad=0.1, w_pad=0.1, h_pad=0.3)
    fig.savefig(FIG / "gen.pdf", dpi=200)
    plt.close(fig)


def fig_teaser():
    p = RL / "outputs" / "report" / "layout_tables.json"
    if not p.exists():
        return None
    t = json.loads(p.read_text())["tables"]
    models = [("replay_open", "replay (no model)"), ("cf_a2", "CF$^\\star$"), ("rl_cpl", "coupled pairs"),
              ("rl_dec", "decoupled pairs (ours)"), ("b1", "B1 (fine-tuned)")]
    models = [(m, l) for m, l in models if f"{m}|held|none" in t and f"{m}|held|swap" in t]
    if not any(m == "rl_dec" for m, _ in models):
        return None
    fig, ax = plt.subplots(figsize=(3.25, 1.6))
    w = 0.8 / len(models)
    for i, (m, lab) in enumerate(models):
        v = [100 * t[f"{m}|held|{c}"]["rate"] for c in ("none", "shift5", "shift10", "swap")]
        ax.bar(np.arange(4) + (i - (len(models) - 1) / 2) * w, v, w, label=lab)
    ax.set_xticks(np.arange(4), ["none", "shift 5 cm", "shift 10 cm", "swap"])
    ax.set_ylabel("held-out success (%)")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "teaser.pdf")
    plt.close(fig)
    return [m for m, _ in models]


# the policy trained with all pair changes shown in Fig. 1a, averaged over its training seeds (the runs that exist)
FINAL, FINAL_LABEL, FINAL_SEEDS = "rl_mate_nat_shf", "CF$^\\star$-LDNS", ("", "_s43")


def fig_replay():
    """Figure 1: (a) held-out success of open-loop replay, the released ContextFlow (mean of 3 runs, cf_official), CF*
    and B1 when nothing moves, after a 10 cm shift and after a swap; (b) training tasks after the 10 cm shift: CF*,
    the same data with coupled and with decoupled pairs (outputs/report/layout_tables.json)."""
    t = json.loads((RL / "outputs" / "report" / "layout_tables.json").read_text())["tables"]
    off = json.loads((ZW / "cf_official" / "outputs" / "report" / "numbers.json").read_text())["agg"]
    runs = ("official", "official_run2", "official_run3")

    def rate(m, g, p):
        if m == "official":
            s = sum(off[f"{r}/{p}/{g}"]["success"] for r in runs)
            n = sum(off[f"{r}/{p}/{g}"]["n"] for r in runs)
            return 100 * s / n
        if m == FINAL:
            ks = [f"{m}{sd}|{g}|{p}" for sd in FINAL_SEEDS if f"{m}{sd}|{g}|{p}" in t]
            return 100 * sum(t[k]["success"] for k in ks) / sum(t[k]["n"] for k in ks)
        return 100 * t[f"{m}|{g}|{p}"]["rate"]

    fig, axes = plt.subplots(1, 2, figsize=(3.25, 1.45), gridspec_kw={"width_ratios": [2.1, 1]})
    ax = axes[0]
    models = [("replay_open", "open-loop replay", "0.55"), ("official", "ContextFlow (released)", "#4c72b0"),
              ("cf_a2", "CF$^\\star$ (reproduction)", "#8fb3de"), ("b1", "B1 (fine-tuned)", "#55a868"),
              (FINAL, f"{FINAL_LABEL} (our pairs, 2 seeds)", "#c44e52")]
    conds = [("none", "none"), ("shift10", "shift 10 cm"), ("swap", "swap")]
    w = 0.8 / len(models)
    for i, (m, lab, col) in enumerate(models):
        v = [rate(m, "held", p) for p, _ in conds]
        xs = np.arange(3) + (i - (len(models) - 1) / 2) * w
        ax.bar(xs, v, w, label=lab, color=col)
        for x, y in zip(xs, v):
            if y < 0.5:
                ax.text(x, 1.5, "0", ha="center", va="bottom", fontsize=4.5, color=col)
    ax.set_xticks(np.arange(3), [l for _, l in conds])
    ax.set_ylabel("success (%)")
    ax.set_ylim(0, 136)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(a) unseen tasks", fontsize=7, pad=2)
    ax.legend(frameon=False, fontsize=4.6, loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=2, handlelength=0.9,
              columnspacing=0.5, borderaxespad=0.1, handletextpad=0.3, labelspacing=0.2)
    ax = axes[1]
    mods = [("cf_a2", "CF$^\\star$", "#8fb3de"), ("rl_cpl", "coupled", "#dd8452"), ("rl_dec", "decoupled", "#c44e52")]
    v = [rate(m, "train", "shift10") for m, _, _ in mods]
    ax.bar(np.arange(len(mods)), v, 0.6, color=[c for _, _, c in mods])
    ax.set_xticks(np.arange(len(mods)), [l for _, l, _ in mods], fontsize=5.5, rotation=25)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(b) training tasks,\nshift 10 cm", fontsize=6.5, pad=2)
    fig.tight_layout(pad=0.25, w_pad=0.6)
    fig.savefig(FIG / "replay.pdf")
    plt.close(fig)
    return {m: [round(rate(m, "held", p), 1) for p, _ in conds] for m, _, _ in models}


def fig_frames(models=(("cf_a2", "CF$^\\star$"), ("track_oracle", "trajectory transfer (oracle)")), perturb="swap",
               suite="libero_object", tid=7, name="frames"):
    """Trial 0 of one cell for each model: first frame and the frame of the first gripper closure (from the eval
    videos, which record every policy step of trial 0, and the layout records)."""
    import imageio.v2 as iio

    rows = []
    for m, lab in models:
        if suite == "libero_novel":  # R9 (relayout.novel) and R8 (relayout.l90) cells have their own output roots
            root = RL / "outputs" / "eval_novel"
        elif suite == "libero_90":
            root = RL / "outputs" / "eval_l90"
        else:
            root = (ZW / "layout_test" / "outputs" / "eval") if m in ("cf_a2", "cf_a2_demo_siglip", "b1", "vid_a_robot", "b0") \
                else (RL / "outputs" / "eval")
        d = root / m / perturb / suite
        vids = sorted((d / "videos").glob(f"task_{tid:02d}_trial_0_*.mp4"))
        lay = d / f"task_{tid:02d}.layout.json"
        if not vids or not lay.exists():
            continue
        t0 = json.loads(lay.read_text())["trials"][0]
        fc = t0["first_close"]
        frames = iio.mimread(vids[0], memtest=False)
        k = min(fc["step"], len(frames) - 1) if fc else len(frames) - 1
        rows.append((lab, frames[0], frames[k], frames[min(k + 30, len(frames) - 1)], "success" in vids[0].name,
                     fc["nearest_object_now"] if fc else None))
    if not rows:
        return None
    fig, axes = plt.subplots(len(rows), 3, figsize=(3.25, 1.12 * len(rows)))
    axes = np.atleast_2d(axes)
    for i, (lab, a, b, c, ok, near) in enumerate(rows):
        for j, (im, t) in enumerate(((a, "start"), (b, "first closure"), (c, "+30 steps"))):
            ax = axes[i, j]
            ax.imshow(im[16:208, 16:208])
            ax.axis("off")
            if i == 0:
                ax.set_title(t, fontsize=6, pad=2)
        axes[i, 0].text(-8, 96, lab, rotation=90, va="center", ha="right", fontsize=6)
    fig.tight_layout(pad=0.1, w_pad=0.1, h_pad=0.2)
    fig.savefig(FIG / f"{name}.pdf", dpi=200)
    plt.close(fig)
    return [r[0] for r in rows]


MEMORY_BARS = [("shapepool_fixmix0.4", "random\nlooks"), ("shapepool_absent_fixmix0.4", "unseen\nabsent"),
               ("bankpool_fixmix0.4", "bank,\nnever\ntarget"), ("banktex_fixmix0.4", "bank,\nany\nlook"),
               ("bankheld_fixmix0.4", "+ held-out\nshape 2%"), ("shapesame_fixmix0.4", "any\nshape")]
PROBE_BARS = [("pr2cpl", "coupled"), ("pr2fix", "decoupled"), ("pr2fixshuf1.0", "decoupled\n+ shuffled\nscenes"),
              ("pr2shape0.4", "decoupled\n+ re-drawn\n(shape kept)"), ("pr2mix0.4", "decoupled\n+ re-drawn")]
# Same-layout probe (toy probe_sl, project repository 4c788fe): the test layout is the demonstration's up to jitter and the
# demonstrated slot holds a third object, as in the LIBERO probe, so replay shows as a grasp at that object. The pr2* runs
# train bit-identically to the pr* runs (their "probe" entries are equal) and add "probe_sl".
PROBE_KEY = "probe_sl"


def _toy_final(prefix):
    """Last evaluation of every 10k-step run toy/runs/<prefix>_s<seed>_10k.json."""
    import re as _re

    out = []
    for f in sorted((RL / "toy" / "runs").glob(f"{prefix}_s*_10k.json")):
        if not _re.fullmatch(_re.escape(prefix) + r"_s\d+_10k\.json", f.name):
            continue
        d = json.loads(f.read_text())
        if d.get("evals") and d["evals"][-1]["step"] == 10000:
            out.append(d["evals"][-1])
    return out


def fig_toy_memory():
    """Two-dimensional model, (a) memory of non-targets: unseen-task success (unperturbed, mean and range over seeds)
    when re-drawn pairs use random looks, when the unseen tasks' objects are absent from training, when they borrow
    other objects' looks without ever giving a target a held-out object's look (the LIBERO v4 / v5 rule), with any
    look, additionally with a held-out shared shape in 2% of the re-drawn pairs, and with any shared shape;
    (b) scene-versus-demonstration probe with task-specific scenes: first grasps at the demonstrated task's target, the
    scene's target or the object at the demonstrated position."""
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.75), gridspec_kw={"width_ratios": [1.5, 1.25]})
    ax = axes[0]
    info = {}
    xs, means, lo, hi, labs = [], [], [], [], []
    for i, (pre, lab) in enumerate(MEMORY_BARS):
        ev = _toy_final(pre)
        if not ev:
            continue
        v = [100 * e["held_tasks/none"]["success"] for e in ev]
        info[pre] = v
        xs.append(len(xs)), means.append(np.mean(v)), lo.append(min(v)), hi.append(max(v)), labs.append(lab)
    ax.bar(xs, means, color="#4c72b0", width=0.65)
    ax.errorbar(xs, means, yerr=[np.array(means) - lo, np.array(hi) - means], fmt="none", ecolor="k", elinewidth=0.7, capsize=2)
    for x, h_, m_ in zip(xs, hi, means):
        ax.text(x, h_ + 2, f"{m_:.0f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(xs, labs, fontsize=5.5)
    ax.set_ylabel("unseen-task success (%)")
    ax.set_ylim(0, 110)
    ax.set_title("(a) re-drawn pairs: which looks and shapes")
    ax = axes[1]
    cats = [("demo_target", "demonstrated object", "#55a868"), ("scene_target", "scene's target", "#c44e52"),
            ("demo_position", "at demonstrated position", "#8172b2")]
    bottoms = None
    shown = []
    for pre, lab in PROBE_BARS:
        ev = [e for e in _toy_final(pre) if PROBE_KEY in e]
        if ev:
            shown.append((pre, lab, ev))
    for k, (key, name, col) in enumerate(cats):
        vals = [100 * np.mean([e[PROBE_KEY][key] for e in ev]) for _, _, ev in shown]
        b = np.zeros(len(vals)) if bottoms is None else bottoms
        ax.bar(np.arange(len(vals)), vals, bottom=b, color=col, width=0.65, label=name)
        bottoms = b + np.array(vals)
        for (pre, _, ev), v in zip(shown, vals):
            info[f"probe/{pre}/{key}"] = [round(100 * e[PROBE_KEY][key], 1) for e in ev]
    for pre, _, ev in shown:
        info[f"probe/{pre}/none"] = [round(100 * e[PROBE_KEY]["none"], 1) for e in ev]
    ax.set_xticks(np.arange(len(shown)), [lab for _, lab, _ in shown], fontsize=5)
    ax.set_ylim(0, 103)
    ax.set_ylabel("first grasps (%)")
    ax.set_title("(b) scene vs demonstration")
    ax.legend(frameon=False, fontsize=5.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "toy_memory.pdf")
    plt.close(fig)
    return info


TC_STEPS = (4000, 8000, 10000, 12000, 16000, 20000)  # scripts/timecourse.sh steps, the 10k check and the final checkpoint
TOY_TC = (("fixmix0.4", "all cues re-drawn", "#4c72b0"), ("shape_fixmix0.4", "shape kept", "#dd8452"),
          ("banktex_fixmix0.4", "bank of looks", "#55a868"), ("bankpool_fixmix0.4", "bank, targets' looks only", "#c44e52"))


def _toy_tc(cond: str) -> dict:
    """{seed: [(step, unseen-task success none, swap)]} of the toy time-course runs (toy/runs/tc_<cond>_s<seed>_10k.json,
    or the evaluation lines of logs/toy/tc_<name>_s<seed>.log while a run is going)."""
    out = {}
    name = cond.replace("_fixmix0.4", "").replace("fixmix0.4", "fixmix")
    for s in (0, 1):
        f = RL / "toy" / "runs" / f"tc_{cond}_s{s}_10k.json"
        if f.exists():
            ev = json.loads(f.read_text())["evals"]
        else:
            lg = RL / "logs" / "toy" / f"tc_{name}_s{s}.log"
            ev = [json.loads(line) for line in lg.read_text().splitlines() if line.startswith('{"step"')] if lg.exists() else []
        if ev:
            out[s] = [(e["step"], 100 * e["held_tasks/none"]["success"], 100 * e["held_tasks/swap"]["success"]) for e in ev]
    return out


def fig_timecourse():
    """App. figure: success over training steps. (a) LIBERO, empty instruction: the held-out swaps of O1 and O2 (of 100)
    and of N1-N3 (of 150) for CF*-LDRS (rl_mate_rtx_shf, checkpoints kept every 2000 steps; scripts/timecourse.sh and the
    10k check) and CF*-LDNS (rl_mate_nat_shf at 10k and at the end); (b) two-dimensional model: unseen-task success
    (unperturbed and swap) over training steps for four kinds of re-drawing (toy/runs/tc_*). Drawn once some points exist."""
    import sys

    sys.path.insert(0, str(RL / "code"))
    from relayout import grasps as _grasps

    def pts(base):
        res = []
        for st in TC_STEPS:
            m = f"{base}_np" if st == 20000 else f"{base}_np_{st}"
            o = [_grasps.cell(m, "swap", k) for k in ("O1", "O2")]
            nv = [_grasps.cell(m, "swap", k) for k in ("N1", "N2", "N3")]
            if all(c is not None for c in o):
                res.append((st, sum(c["success"] for c in o), None if any(c is None for c in nv) else sum(c["success"] for c in nv)))
        return res

    lib = {"rl_mate_rtx_shf": pts("rl_mate_rtx_shf"), "rl_mate_nat_shf": pts("rl_mate_nat_shf")}
    toy = {c: _toy_tc(c) for c, _, _ in TOY_TC}
    if not any(lib.values()) and not any(toy.values()):
        return None
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.7))
    for ax, j, title in ((axes[0], 1, "(a) LIBERO, O1 + O2 swap"), (axes[1], 2, "(b) LIBERO, N1--N3 swap")):
        for base, lab, col in (("rl_mate_rtx_shf", "CF$^\\star$-LDRS", "#c44e52"), ("rl_mate_nat_shf", "CF$^\\star$-LDNS", "#4c72b0")):
            p = [(q[0], q[j]) for q in lib[base] if q[j] is not None]
            if p:
                ax.plot([x / 1000 for x, _ in p], [y for _, y in p], "o-", color=col, label=lab, ms=3, lw=1)
        ax.set_xlabel("training steps (k)")
        ax.set_ylabel("successes" + (" of 100" if j == 1 else " of 150"))
        ax.set_title(title, fontsize=7, pad=2)
        ax.set_xlim(0, 21)
        ax.set_ylim(0, (50 if j == 1 else 30) if not any(lib.values()) else
                    max(10, 1.15 * max([q[j] for v in lib.values() for q in v if q[j] is not None] or [10])))
        ax.legend(frameon=False, fontsize=5.5)
    ax = axes[2]
    for c, lab, col in TOY_TC:
        for s, ev in toy[c].items():
            ax.plot([e[0] / 1000 for e in ev], [e[2] for e in ev], "-", color=col, lw=1, alpha=0.9,
                    label=lab if s == 0 else None)
    ax.set_xlabel("training steps (k)")
    ax.set_ylabel("unseen-task swaps (%)")
    ax.set_title("(c) two-dimensional model", fontsize=7, pad=2)
    ax.set_ylim(-3, 103)
    ax.legend(frameon=False, fontsize=5.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "timecourse.pdf")
    plt.close(fig)
    return {"libero": lib, "toy": {c: {s: ev[-1] for s, ev in v.items()} for c, v in toy.items()}}


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    print("toy", fig_toy())
    print("toy_memory", fig_toy_memory())
    print("replay", fig_replay())
    fig_gen()
    print("teaser", fig_teaser())
    print("frames", fig_frames())
    # R9: CF* and the appearance-group model (empty instruction) on a novel object after the 10 cm shift (once evaluated)
    print("frames_novel", fig_frames(models=(("cf_a2", "CF$^\\star$"), ("rl_app_np", "CF$^\\star$-LDA, demo only")),
                                     perturb="shift10", suite="libero_novel", tid=2, name="frames_novel"))
    print("timecourse", fig_timecourse())
