"""Collect the results added on 2026-12-07 and write them as LaTeX (run on the experiment machine, not on Overleaf).

    /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python scripts/collect_results.py

Reads only (paths relative to /high_perf_store3/users/fuhu/zero-wam):
  relayout/outputs/report/layout_tables.json          layout tests of CF*, CF*+DS, V-R, B1, replay, trajectory transfer
  cf_official/outputs/report/numbers.json             released ContextFlow weights (three training runs), per trial
  critic/outputs/eval/metrics.json, fork_rung_prior.json   critic and baselines (E1.1)
  latent_e51/ll/outputs/report/e51_stats.json, numbers_e51_train.json   LIBERO-Latent (E5.0, E5.1)
  libero_latent/outputs/report/numbers_e71.json      ordinary tasks (E7.1)
  pi0_check/report/numbers.json, pi0_check/A/outputs/eval/official_client/a32/*.json   instruction-only pi0 baselines

Writes (this repository only):
  generated/macros.tex      \\res{<key>} for every number quoted in the text
  generated/tab_layout.tex, tab_b.tex, tab_b_controls.tex, tab_critic.tex, tab_pi0.tex   table bodies
  generated/results.json    every value with its source file
  figures/b_curves.pdf      success within k attempts for (B)
"""

from __future__ import annotations

import ast
import json
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
ROOT = pathlib.Path(__file__).resolve().parents[1]
GEN, FIG = ROOT / "generated", ROOT / "figures"

SRC = {
    "layout": ZW / "relayout/outputs/report/layout_tables.json",
    "cf_official": ZW / "cf_official/outputs/report/numbers.json",
    "critic": ZW / "critic/outputs/eval/metrics.json",
    "critic_prior": ZW / "critic/outputs/eval/fork_rung_prior.json",
    "e51": ZW / "latent_e51/ll/outputs/report/e51_stats.json",
    "e51_numbers": ZW / "latent_e51/ll/outputs/report/numbers_e51_train.json",
    "e71": ZW / "libero_latent/outputs/report/numbers_e71.json",
    "pi0": ZW / "pi0_check/report/numbers.json",
    "pi0_official_client": ZW / "pi0_check/A/outputs/eval/official_client/a32",
}

C_BLUE, C_ORANGE, C_GREEN, C_VERM, C_SKY, C_GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#999999"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

RES: dict[str, str] = {}      # key -> LaTeX text
VAL: dict[str, dict] = {}     # key -> {"value": ..., "source": ...}


def load(name: str):
    return json.loads(SRC[name].read_text())


def put(key: str, text, source: str, value=None) -> str:
    text = str(text)
    assert key not in RES or RES[key] == text, key
    RES[key] = text
    VAL[key] = {"value": text if value is None else value, "source": source}
    return text


def pct(k: float, n: float, nd: int = 1) -> str:
    return f"{100.0 * k / n:.{nd}f}"


def pfmt(p: float) -> str:
    """p-values as in the draft: two significant digits, scientific below 0.001."""
    if p < 1e-3:
        e = math.floor(math.log10(p))
        m = p / 10 ** e
        return f"{m:.1f}\\times10^{{{e}}}"
    return f"{p:.2g}" if p < 0.1 else f"{p:.2f}"


def mcnemar(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ----------------------------------------------------------------------------------------------------------------
# E0: layout tests


def layout() -> None:
    lt, cfo = load("layout"), load("cf_official")
    src_lt, src_cf = "relayout/outputs/report/layout_tables.json", "cf_official/outputs/report/numbers.json"
    perts = ["none", "shift5", "shift10", "swap"]
    ours = [("replay_open", r"Replay, open loop"), ("cf_a2", r"\cfs{}"), ("cf_a2_demo_siglip", r"\cfsd{}"),
            ("vid_a_robot", r"\vr{}, robot video"), ("b1", r"B1 (fine-tuned)"),
            ("track_dino", r"Transfer, DINOv2"), ("track_oracle", r"Transfer, true poses")]
    rows = {}
    for m, _ in ours:
        rows[m] = {}
        for p in perts:
            t = lt["tables"][f"{m}|held|{p}"]
            rows[m][p] = (t["success"], t["n"], t.get("first_close", {}).get("old", 0))
    runs = ["official", "official_run2", "official_run3"]
    off = {p: [(cfo["agg"][f"{r}/{p}/held"]["success"], cfo["agg"][f"{r}/{p}/held"]["n"],
                cfo["agg"][f"{r}/{p}/held"]["first_close"].get("old", 0)) for r in runs] for p in perts}
    lines = []

    def cells(vals):  # vals: {pert: (k, n, old)}
        out = [pct(vals[p][0], vals[p][1]) for p in perts]
        out.append(pct(vals["shift10"][2], vals["shift10"][1], 0))
        out.append(pct(vals["swap"][2], vals["swap"][1], 0))
        return out

    order = ["replay_open", "OFFICIAL", "cf_a2", "cf_a2_demo_siglip", "vid_a_robot", "b1", "track_dino", "track_oracle"]
    names = dict(ours)
    for m in order:
        if m == "OFFICIAL":
            mean = {p: (sum(x[0] for x in off[p]) / 3, off[p][0][1], sum(x[2] for x in off[p]) / 3) for p in perts}
            lines.append(r"ContextFlow, released & " + " & ".join(cells(mean)) + r" \\")
            continue
        if m == "b1":
            lines.append(r"\midrule")
        lines.append(f"{names[m]} & " + " & ".join(cells(rows[m])) + r" \\")
        if m == "replay_open":
            lines.append(r"\midrule")
    (GEN / "tab_layout.tex").write_text("\n".join(lines) + "\n")
    # numbers for the text
    for m, _ in ours:
        for p in perts:
            k, n, old = rows[m][p]
            put(f"lay.{m}.{p}", pct(k, n), src_lt, [k, n])
            put(f"lay.{m}.{p}.old", pct(old, n, 0), src_lt, [old, n])
    for p in perts:
        ks = [x[0] for x in off[p]]
        put(f"lay.official.{p}.mean", pct(sum(ks) / 3, off[p][0][1]), src_cf, ks)
        put(f"lay.official.{p}.runs", ", ".join(str(k) for k in ks), src_cf, ks)
    olds = [x[2] for x in off["shift10"]]
    put("lay.official.shift10.oldmean", pct(sum(olds) / 3, 200, 0), src_cf, olds)
    # share of shifted / swapped episodes whose first closure is nearer the old place, learned in-context policies
    learned10 = [rows[m]["shift10"][2] / 200 for m in ("cf_a2", "cf_a2_demo_siglip", "vid_a_robot")] + [o / 200 for o in olds]
    swap_old = [rows[m]["swap"][2] / 100 for m in ("cf_a2", "cf_a2_demo_siglip", "vid_a_robot")] + \
               [x[2] / 100 for x in off["swap"]]
    put("lay.learned.shift10.old.min", f"{100 * min(learned10):.0f}", src_lt + ", " + src_cf, learned10)
    put("lay.learned.shift10.old.max", f"{100 * max(learned10):.0f}", src_lt + ", " + src_cf, learned10)
    put("lay.learned.swap.old.min", f"{100 * min(swap_old):.0f}", src_lt + ", " + src_cf, swap_old)
    put("lay.learned.swap.old.max", f"{100 * max(swap_old):.0f}", src_lt + ", " + src_cf, swap_old)
    # paired tests against open-loop replay, unperturbed (200 pairs by task and initial state)
    pr = lt["paired"]["cf_a2|replay_open|held|none"]
    put("lay.p.cfs_vs_replay", pfmt(pr["p"]), src_lt, pr)
    cells_cf = cfo["cells"]
    tasks = ["S1", "S2", "O1", "O2"]

    def succ(run, t):
        d = cells_cf[f"{run}/none/{t}"]["succ"]
        d = ast.literal_eval(d) if isinstance(d, str) else d
        return [bool(d[str(i)]) for i in range(50)]

    ps = []
    for r in runs:
        a_only = b_only = 0
        for t in tasks:
            for x, y in zip(succ(r, t), succ("replay_open", t)):
                a_only += x and not y
                b_only += y and not x
        ps.append(mcnemar(a_only, b_only))
    put("lay.p.official_vs_replay", ", ".join(f"${pfmt(p)}$" for p in ps), src_cf + " (cells, per trial)", ps)
    diffs = [off["none"][i][0] - rows["replay_open"]["none"][0] for i in range(3)]
    put("lay.official.minus_replay", ", ".join(f"{d:+d}" for d in diffs), src_cf, diffs)


# ----------------------------------------------------------------------------------------------------------------
# E1: critic


def critic() -> None:
    m, prior = load("critic"), load("critic_prior")
    src = "critic/outputs/eval/metrics.json"
    rows = [("time", r"Time $t/T$"), ("progress_reg", "Progress regression"), ("siglip_cos", "SigLIP similarity"),
            ("value_dgac", "DGAC value"), ("critic", "Ours"), ("critic_no_act", r"\quad no action contrast"),
            ("critic_no_sub", r"\quad no subgoal positives"), ("critic_no_val", r"\quad no success head")]

    def g(meth, split, key):
        v = m["methods"][meth][split].get(key)
        if isinstance(v, dict):
            v = v.get("value")
        return None if v is None or v != v else float(v)

    def f2(x):
        return "--" if x is None else f"{x:.2f}"

    lines = []
    for meth, name in rows:
        if meth == "critic":
            lines.append(r"\midrule")
        u = [g(meth, "unseen", k) for k in ("boundary_f1@5", "boundary_f1@10", "auc_final_progress", "fork_rank",
                                            "progress_spearman_mean")]
        s = [g(meth, "seen", k) for k in ("boundary_f1@5", "auc_final_progress")]
        if meth == "time":  # t/T cannot rank the continuations of one branch point (all ties)
            u[3] = None
        lines.append(f"{name} & " + " & ".join(f2(x) for x in u + s) + r" \\")
        for k, x in zip(("f1_5", "f1_10", "auc", "branch", "rho"), u):
            if x is not None:
                put(f"crit.{meth}.unseen.{k}", f"{x:.2f}", src, x)
        for k, x in zip(("f1_5", "auc"), s):
            if x is not None:
                put(f"crit.{meth}.seen.{k}", f"{x:.2f}", src, x)
    pu = prior["test_unseen"]["rung_prior_fork_rank"]["value"]
    ps = prior["test_seen"]["rung_prior_fork_rank"]["value"]
    lines.insert(4, r"Perturbation type only & -- & -- & -- & " + f"{pu:.2f}" + r" & -- & -- & -- \\")
    put("crit.prior.unseen.branch", f"{pu:.2f}", "critic/outputs/eval/fork_rung_prior.json", pu)
    put("crit.prior.seen.branch", f"{ps:.2f}", "critic/outputs/eval/fork_rung_prior.json", ps)
    put("crit.seen.f1_10", f"{g('critic', 'seen', 'boundary_f1@10'):.2f}", src)
    ts = m["test_sets"]
    put("crit.n.unseen_demos", ts["unseen_demos"], src)
    put("crit.n.unseen_fail", ts["unseen_auc_neg"], src)
    (GEN / "tab_critic.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------------------------
# B: LIBERO-Latent (E5.0, E5.1) and ordinary tasks (E7.1)


def part_b() -> None:
    s, n51, e71 = load("e51"), load("e51_numbers"), load("e71")
    src51, src71 = "latent_e51/ll/outputs/report/e51_stats.json", "libero_latent/outputs/report/numbers_e71.json"
    B = s["blocks"]
    cols = [("l1_trained", 0), ("l1_trained", 3), ("l1_wine", 3), ("l2_train", 3), ("l2_t15", 3), ("l2_t45", 3),
            ("e71", 3)]
    br71 = e71["branches"]

    def cum(block, branch, k):
        if block == "e71":
            v = br71[branch]
            return v["cumulative_counts"][k], v["scenes"]
        v = B[block]["branches"][branch]
        return v["cumulative_counts"][k], v["scenes"]

    lines = []
    labels = [("H", r"H (history)"), ("R", r"R (no history)"), ("NH", r"NH (same data)"), ("R0", r"R0 (B0)")]
    for br, name in labels:
        cells = []
        for blk, k in cols:
            c, n = cum(blk, br, k)
            cells.append(pct(c, n))
            put(f"b.{blk}.{br}.k{k + 1}", pct(c, n), src71 if blk == "e71" else src51, [c, n])
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    # Oracle: one attempt with the hidden variable given
    cells = []
    for blk, k in cols:
        if blk == "e71":
            cells.append("--")
            continue
        o = B[blk]["oracle"]
        cells.append(pct(o["successes"], o["n"]))
        put(f"b.{blk}.oracle", pct(o["successes"], o["n"]), src51, [o["successes"], o["n"]])
    lines.append(r"Oracle & " + " & ".join(cells) + r" \\")
    for ref, name in (("posterior", r"Bayes, all failures"), ("last_only", r"Bayes, last failure")):
        cells = []
        for blk, k in cols:
            if not blk.startswith("l1"):
                cells.append("--")
                continue
            v = B[blk]["bayes"]["pooled"][ref][k]
            cells.append(f"{100 * v:.1f}")
            put(f"b.{blk}.bayes_{ref}.k{k + 1}", f"{100 * v:.1f}", src51, v)
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    (GEN / "tab_b.tex").write_text("\n".join(lines) + "\n")
    # appendix: every block, every branch, k = 1..4, with the paired test of H against R within four attempts
    full = []
    blocks = [("l1_bowl", "L1 bowl ($N{=}3$)"), ("l1_switch", "L1 switch ($N{=}2$)"), ("l1_wine", "L1 wine (new)"),
              ("l2_train", "L2 training angles"), ("l2_t15", r"L2 15$^\circ$"), ("l2_t45", r"L2 45$^\circ$"),
              ("e71", "Ordinary (E7.1)")]
    for blk, name in blocks:
        nsc = br71["H"]["scenes"] if blk == "e71" else B[blk]["scenes"]
        for j, (br, lab) in enumerate((("H", "H"), ("R", "R"), ("NH", "NH"), ("R0", "R0"))):
            vals = [pct(*cum(blk, br, k)) for k in range(4)]
            head = f"{name} & {nsc}" if j == 0 else " & "
            if br == "H":
                mc = (e71["mcnemar"]["H-R"]["within_4"] if blk == "e71" else B[blk]["mcnemar"]["H-R"]["within_4"])
                ptxt = f"${pfmt(mc['p_exact'])}$"
            else:
                ptxt = ""
            full.append(f"{head} & {lab} & " + " & ".join(vals) + f" & {ptxt} \\\\")
        if blk != "e71":
            full.append(r"\addlinespace")
    (GEN / "tab_b_full.tex").write_text("\n".join(full) + "\n")
    for blk in ("l1_bowl", "l1_switch"):
        for br in ("H", "R"):
            put(f"b.{blk}.{br}.k4", pct(*cum(blk, br, 3)), src51)
        put(f"b.{blk}.p_HR", pfmt(B[blk]["mcnemar"]["H-R"]["within_4"]["p_exact"]), src51)
    for blk in ("l1_trained", "l1_wine", "l2_train", "l2_t15", "l2_t45"):
        put(f"b.{blk}.scenes", B[blk]["scenes"], src51)
        mc = B[blk]["mcnemar"]["H-R"]["within_4"]
        put(f"b.{blk}.p_HR", pfmt(mc["p_exact"]), src51, mc)
    put("b.e71.scenes", br71["H"]["scenes"], src71)
    for pair in ("H-R", "H-NH", "NH-R0"):
        mc = e71["mcnemar"][pair]["within_4"]
        put(f"b.e71.p_{pair.replace('-', '')}", pfmt(mc["p_exact"]), src71, mc)
    for pair in ("H-NH", "H-R0"):
        mc = B["l1_trained"]["mcnemar"][pair]["within_4"]
        put(f"b.l1_trained.p_{pair.replace('-', '')}", pfmt(mc["p_exact"]), src51, mc)
    g2 = s["g2"]["K4"]
    put("b.g2.gain", f"{g2['H_minus_R_points']:.1f}", src51 + " (g2)", g2["H_minus_R_points"])
    put("b.g2.gap_bayes", f"{-g2['H_minus_bayes_points']:.1f}", src51 + " (g2)", g2["H_minus_bayes_points"])
    put("b.g2.gap_last", f"{-g2['H_minus_last_only_points']:.1f}", src51 + " (g2)", g2["H_minus_last_only_points"])
    # controls: second attempt after a failed first attempt
    clines = []
    for blk, name in (("l1_trained", "L1, trained groups"), ("l2_train", "L2, training angles"),
                      ("l2_t45", r"L2, 45$^\circ$")):
        cA = B[blk]["controls"]["A"]
        cB = B[blk]["controls"].get("B")
        n = cA["used"]
        put(f"b.{blk}.ctrl.n", n, src51)
        for key, k in (("H", cA["H_successes"]), ("R", cA["R_successes"]), ("A", cA["control_successes"])):
            put(f"b.{blk}.ctrl.{key}", pct(k, n), src51, [k, n])
        put(f"b.{blk}.ctrl.pAH", pfmt(cA["vs_H"]["p_exact"]), src51, cA["vs_H"])
        put(f"b.{blk}.ctrl.pAR", pfmt(cA["vs_R"]["p_exact"]), src51, cA["vs_R"])
        bcell = "--"
        if cB is not None:
            nb = cB["used"]
            bcell = pct(cB["control_successes"], nb)
            put(f"b.{blk}.ctrl.B", bcell, src51, [cB["control_successes"], nb])
            put(f"b.{blk}.ctrl.pBR", pfmt(cB["vs_R"]["p_exact"]), src51, cB["vs_R"])
        clines.append(f"{name} & {n} & {pct(cA['H_successes'], n)} & {pct(cA['R_successes'], n)} & "
                      f"{pct(cA['control_successes'], n)} & {bcell} \\\\")
    (GEN / "tab_b_controls.tex").write_text("\n".join(clines) + "\n")
    # first attempt without history: completed one of the candidate goals?
    ch = B["l1_trained"]["l1_choices"]["first_attempt"]["R"]
    none = ch["counts"].get("none", 0)
    put("b.l1.R.first.none", none, src51 + " (l1_choices)")
    put("b.l1.R.first.n", ch["init_states"], src51 + " (l1_choices)")
    ol = s["offline_labels"]["none_attempts"]
    for g in ("bowl", "switch"):
        h = ol[g]["e51t_h"]
        put(f"b.l1.{g}.H.attempts", h["attempts"], src51 + " (offline_labels)")
        put(f"b.l1.{g}.H.none", h["none"], src51 + " (offline_labels)")
        put(f"b.l1.{g}.H.other", h["none_with_other_goal"], src51 + " (offline_labels)")
    # offline probes at the final checkpoint: (b) another scene's attempt minus (a) the scene's own failure
    pr = n51["probe"]["9999"]
    for lv in ("l1", "l2"):
        d = pr[lv]["b_minus_a"]
        put(f"b.probe.{lv}.ba", f"{d['mean']:+.4f}", "latent_e51/ll/outputs/report/numbers_e51_train.json", d["mean"])
        put(f"b.probe.{lv}.ba.ci", f"[{d['ci95_scene_bootstrap'][0]:+.4f}, {d['ci95_scene_bootstrap'][1]:+.4f}]",
            "latent_e51/ll/outputs/report/numbers_e51_train.json", d["ci95_scene_bootstrap"])
    d = e71["probe"]["9999"]["b_minus_a"]
    put("b.probe.e71.ba", f"{d['mean']:+.5f}", src71, d["mean"])
    put("b.probe.e71.ba.ci", f"[{d['ci95_scene_bootstrap'][0]:+.5f}, {d['ci95_scene_bootstrap'][1]:+.5f}]", src71,
        d["ci95_scene_bootstrap"])
    # figure
    panels = [("l1_trained", f"L1, trained groups ({B['l1_trained']['scenes']})"),
              ("l2_train", f"L2, training angles ({B['l2_train']['scenes']})"),
              ("l2_t45", f"L2, 45$^\\circ$ ({B['l2_t45']['scenes']})"), ("e71", f"Ordinary ({br71['H']['scenes']})")]
    sty = {"H": (C_BLUE, "-", "o"), "R": (C_ORANGE, "-", "s"), "NH": (C_GREEN, "--", "^"), "R0": (C_GREY, ":", "v")}
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 1.6), sharey=True)
    for ax, (blk, title) in zip(axes, panels):
        for br, (col, ls, mk) in sty.items():
            ys = [100 * cum(blk, br, k)[0] / cum(blk, br, k)[1] for k in range(4)]
            ax.plot(range(1, 5), ys, color=col, ls=ls, marker=mk, ms=3, lw=1.2, label=br)
        if blk.startswith("l1"):
            for ref, ls in (("posterior", (0, (4, 2))), ("last_only", (0, (1, 1.5)))):
                ys = [100 * v for v in B[blk]["bayes"]["pooled"][ref]]
                ax.plot(range(1, 5), ys, color="black", ls=ls, lw=0.9,
                        label={"posterior": "Bayes, all failures", "last_only": "Bayes, last failure"}[ref])
        ax.set_title(title)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("attempts $k$")
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("success within $k$ (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.6)
    fig.savefig(FIG / "b_curves.pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------
# Instruction-only pi0 baselines (pi0_check)


def pi0() -> None:
    n = load("pi0")
    src = "pi0_check/report/numbers.json"
    paper = n["paper"]["per_task"]
    rows = [("paper", r"\pizero{}, ContextFlow paper", "--", "--", "--"),
            ("A32", "A32", r"\pizero{}", "ContextFlow", "32"), ("B32", "B32", r"\pizero{}", "ours", "32"),
            ("B36", "B36", r"\pizero{}", "ours", "36"), ("B0", "B0", r"\pifive{}", "ours", "36"),
            ("A40", "A40", r"\pizero{}", "ContextFlow", "40 (all)")]
    tasks = ["S1", "S2", "O1", "O2"]
    lines = []
    for key, name, base, code, ntask in rows:
        if key == "paper":
            per = paper
            obj = n["paper"]["Object"]
            cks = ["--", "--"]
            gate = "--"
            src_row = n["paper"]["source"]
        else:
            per = {t: n["summary"][key][t] for t in tasks}
            obj = n["summary"][key]["Object"]
            cks = []
            for step in ("10000", "20000"):
                o = sum(n["cells"][f"{key}/{step}/true/{t}"]["k"] for t in ("O1", "O2"))
                cks.append(str(o))
                put(f"pi0.{key}.object.{step}", str(o), src, o)
            gate = pct(n["summary"][key]["gate"], 200)
            src_row = src
            lo, hi = wilson(obj, 100)
            put(f"pi0.{key}.object.ci", f"{100 * lo:.0f}--{100 * hi:.0f}", src, [lo, hi])
            put(f"pi0.{key}.gate", gate, src, n["summary"][key]["gate"])
        allp = sum(per[t] for t in tasks) / 2
        cells = [pct(per[t], 50, 0) for t in tasks] + [f"{allp:.1f}", str(obj)] + cks + [gate]
        lines.append(f"{name} & {base} & {code} & {ntask} & " + " & ".join(cells) + r" \\")
        for t in tasks:
            put(f"pi0.{key}.{t}", pct(per[t], 50, 0), src_row, per[t])
        put(f"pi0.{key}.all", f"{allp:.1f}", src_row, allp)
        put(f"pi0.{key}.object", str(obj), src_row, obj)
        if key == "paper":
            lines.append(r"\midrule")
    (GEN / "tab_pi0.tex").write_text("\n".join(lines) + "\n")
    for q, c in (("Q2", "base"), ("Q3", "code"), ("Q4", "split"), ("Q5", "seen")):
        v = n["comparisons"][f"{q}/Object"]
        put(f"pi0.cmp.{c}.p", pfmt(v["p"]), src, v)
        put(f"pi0.cmp.{c}.a", v["a"], src)
        put(f"pi0.cmp.{c}.b", v["b"], src)
    # swapped instructions at step 29999: O1 = milk into the basket, O2 = tomato sauce into the basket
    for key in ("A32", "A40", "B32", "B36", "B0"):
        for ins in ("butter", "empty"):
            for t in ("O1", "O2"):
                k = n["cells"][f"{key}/29999/{ins}/{t}"]["k"]
                put(f"pi0.{key}.{ins}.{t}", pct(k, 50, 0), src, k)
    pi_models = ("A32", "A40", "B32", "B36")
    o1 = [int(n["cells"][f"{k}/29999/butter/O1"]["k"]) * 2 for k in pi_models]
    put("pi0.butter.O1.min", min(o1), src, o1)
    put("pi0.butter.O1.max", max(o1), src, o1)
    fate = n["fate"]
    # under "pick up the butter": butter in the basket, and first closure nearest the milk (O1 / O2 scenes)
    for key in ("B0",) + pi_models:
        for t in ("O1", "O2"):
            pi = fate[f"{key}/{t}"]["per_instruction"]["butter"]
            assert pi["n"] == 50
            put(f"pi0.{key}.butter_in_basket.{t}", pct(pi["in_basket"].get("butter_1", 0), 50, 0), src,
                pi["in_basket"])
            put(f"pi0.{key}.butter_near_milk.{t}", pct(pi["nearest_at_first_close"].get("milk_1", 0), 50, 0), src,
                pi["nearest_at_first_close"])
    milk = [fate[f"{k}/{t}"]["per_instruction"]["butter"]["nearest_at_first_close"].get("milk_1", 0)
            for k in pi_models for t in ("O1", "O2")]
    put("pi0.butter.near_milk.min", min(milk), src, milk)
    put("pi0.butter.near_milk.max", max(milk), src, milk)
    oc = json.loads((SRC["pi0_official_client"] / "libero_object.json").read_text())
    k = {t["task_id"]: t["successes"] for t in oc["per_task_results"]}
    put("pi0.A32.official_client.object", str(k[7] + k[5]), str(SRC["pi0_official_client"]) + "/libero_object.json",
        [k[7], k[5]])


def write_macros() -> None:
    lines = [r"% generated by scripts/collect_results.py -- do not edit", r"\makeatletter",
             r"\newcommand{\res}[1]{\@ifundefined{res@#1}{\textbf{\color{red}??#1}}{\csname res@#1\endcsname}}",
             r"\makeatother"]
    for k in sorted(RES):
        lines.append(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{RES[k]}}}")
    (GEN / "macros.tex").write_text("\n".join(lines) + "\n")
    (GEN / "results.json").write_text(json.dumps({"sources": {k: str(v) for k, v in SRC.items()}, "values": VAL},
                                                 indent=1, default=str))


def main() -> None:
    GEN.mkdir(exist_ok=True)
    layout()
    critic()
    part_b()
    pi0()
    write_macros()
    print(f"{len(RES)} values -> {GEN / 'macros.tex'}")


if __name__ == "__main__":
    main()
