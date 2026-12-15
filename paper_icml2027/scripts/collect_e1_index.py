"""Results added on 2026-12-13: VLM critics (E1.3) and the demonstration index (E0). Run on the experiment machine:

    /high_perf_store3/users/fuhu/zero-wam/conda_envs/openpi/bin/python scripts/collect_e1_index.py

Reads (read only; paths relative to /high_perf_store3/users/fuhu/zero-wam):
  reports/vlm_critic_20261209/numbers.json   VLM critics; every value with its bootstrap ci95 and its source file
  ctx_index/outputs/report/numbers.json      which frames of one demonstration enter the context of CF* (U, K, L, GL)
  pi05_stage_retrieval/outputs/eval/         stage-conditioned retrieval of micro-demonstrations (B, G, R, K), per trial
Writes:
  generated/macros_e1_index.tex   \\res{<key>} values (vc.*, ix.*, sr.*)
  generated/tab_vlm_critic.tex, tab_index.tex, tab_stage.tex, tab_stage_pairs.tex   table rows
  generated/results_e1_index.json each value with its source
  figures/vlm_critic.pdf, figures/demo_index.pdf
The paired statistics of the stage-retrieval runs (no report of that run existed on 2026-12-13) use the functions of
ctx_index/scripts/ci_stats.py (Wilson interval, exact McNemar, Newcombe's paired interval, method 10) and the decision
rule of pi05_stage_retrieval/GOAL.md section 11 (the same as ctx_index).
"""

from __future__ import annotations

import collections
import glob
import json
import math
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
ROOT = pathlib.Path(__file__).resolve().parents[1]
GEN, FIG = ROOT / "generated", ROOT / "figures"
VC_FILE = ZW / "reports/vlm_critic_20261209/numbers.json"
CI_FILE = ZW / "ctx_index/outputs/report/numbers.json"
PSR_EVAL = ZW / "pi05_stage_retrieval/outputs/eval"

C_BLUE, C_ORANGE, C_GREEN, C_VERM, C_SKY, C_GREY, C_PURPLE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9",
                                                              "#999999", "#CC79A7")
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

RES: dict[str, dict] = {}


def put(key: str, text: str, raw, source: str) -> str:
    RES[key] = {"tex": text, "value": raw, "source": source}
    return text


def em(s: str) -> str:
    return r"\ensuremath{" + s + "}"


def f3(x: float) -> str:
    return f"{x:.3f}"


def signed(x: float, nd: int = 1) -> str:
    return em(f"{x:+.{nd}f}")


def pfmt(p: float) -> str:
    """p >= 0.1: two decimals; 0.001 <= p < 0.1: two significant digits; smaller: a x 10^b."""
    if p >= 0.1:
        return em(f"{p:.2f}")
    if p >= 0.001:
        return em(f"{p:.2g}")
    m, e = f"{p:.1e}".split("e")
    return em(rf"{m}\times10^{{{int(e)}}}")


# ---------------------------------------------------------------------------------------------------------------------
# statistics (copied from ctx_index/scripts/ci_stats.py)

Z = 1.959963984540054


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def newcombe_paired(a: int, b: int, c: int, d: int, z: float = Z) -> tuple[float, float, float]:
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    if num > 0:
        num = max(num - n / 2, 0.0)
    phi = 0.0 if den == 0 else num / math.sqrt(den)
    diff = p1 - p2
    lo = diff - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = diff + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return diff, max(-1.0, lo), min(1.0, hi)


def paired(sa: dict, sb: dict) -> dict:
    assert set(sa) == set(sb), (len(sa), len(sb))
    a = sum(sa[k] and sb[k] for k in sa)
    b = sum(sa[k] and not sb[k] for k in sa)
    c = sum(not sa[k] and sb[k] for k in sa)
    d = sum(not sa[k] and not sb[k] for k in sa)
    n = a + b + c + d
    _, lo, hi = newcombe_paired(a, b, c, d)
    return {"n": n, "success_a": a + b, "success_b": a + c, "only_a": b, "only_b": c,
            "diff_pp": 100 * (b - c) / n, "ci_pp": [100 * lo, 100 * hi], "p": mcnemar_exact(b, c)}


def classify(diff_pp: float, p: float) -> str:
    diff_pp = round(diff_pp, 9)
    if diff_pp >= 10 and p < 0.01:
        return "higher"
    if diff_pp <= -10 and p < 0.01:
        return "lower"
    if abs(diff_pp) < 5 and p >= 0.05:
        return "no clear difference"
    return "inconclusive"


# ---------------------------------------------------------------------------------------------------------------------
# VLM critics (E1.3)

VC_METHODS = [  # (key in the report, label, group)
    ("critic@head", "Critic, success head (E1.1)", "base"),
    ("critic", "Critic, final progress (E1.1)", "base"),
    ("value_dgac@head", "DGAC value, success head", "base"),
    ("siglip_cos", "SigLIP similarity", "base"),
    ("zs_qwen3vl8b", "Qwen3-VL-8B", "zs"),
    ("zs_qwen3vl8b_cot", "Qwen3-VL-8B, reasoning", "zs"),
    ("zs_qwen35_9b", "Qwen3.5-9B", "zs"),
    ("zs_roboreward", "RoboReward-8B", "zs"),
    ("zs_sole", "SOLE-R1-8B", "zs"),
    ("zs_robometer", "Robometer-4B$^\\dagger$", "zs"),
    ("sft_demo", "SFT: demonstrations", "ft"),
    ("sft_x", "SFT: + other-policy failures", "ft"),
    ("sft_s", "SFT: + same-source rollouts", "ft"),
    ("rl_base", "GRPO from the base model", "ft"),
    ("rl_sft", "GRPO from SFT (same-source)", "ft"),
]


def vc_load() -> dict:
    return json.loads(VC_FILE.read_text())


def vc_get(d: dict, key: str):
    e = d[key]
    return e["value"], e.get("ci95"), f"reports/vlm_critic_20261209/numbers.json[{key}]"


def collect_vc() -> dict:
    d = vc_load()
    out = {}
    for n_key, mkey in (("data/rollout/test_unseen/episodes", "vc.n.roll_unseen"),
                        ("data/rollout/test_unseen/success", "vc.n.roll_unseen_success"),
                        ("data/rollout/train/episodes", "vc.n.roll_train"),
                        ("data/demo_gx/test_unseen/success", "vc.n.dgx_unseen_demos")):
        v, _, src = vc_get(d, n_key)
        put(mkey, f"{int(v):,}".replace(",", "{,}"), int(v), src)
    n_fail = d["data/rollout/test_unseen/episodes"]["value"] - d["data/rollout/test_unseen/success"]["value"]
    put("vc.n.roll_unseen_fail", f"{int(n_fail):,}".replace(",", "{,}"), int(n_fail),
        "data/rollout/test_unseen/episodes minus .../success")
    for m, label, grp in VC_METHODS:
        row = {"label": label, "group": grp}
        for metric, path, fmt in (("roll", "rollout/test_unseen/auc_end", f3), ("roll_seen", "rollout/test_seen/auc_end", f3),
                                  ("dgx", "demo_gx/test_unseen/auc_end", f3), ("first", "demo_gx/test_unseen/auc_first", f3),
                                  ("f1_dgx", "demo_gx/test_unseen/f1@10", f3), ("f1_roll", "rollout/test_unseen/f1@10", f3),
                                  ("fpr_wrong", "rollout/test_unseen/wrong_object/fpr_wrong", None),
                                  ("fpr_other", "rollout/test_unseen/wrong_object/fpr_other", None),
                                  ("false_alarm", "rollout/test_unseen/false_alarm", None),
                                  ("early", "rollout/test_unseen/early", None)):
            key = f"{m}/{path}"
            if key not in d:
                row[metric] = None
                continue
            v, ci, src = vc_get(d, key)
            row[metric] = (v, ci)
            short = m.replace("@", "_")
            if fmt:
                put(f"vc.{short}.{metric}", f3(v), v, src)
                if ci:
                    put(f"vc.{short}.{metric}.ci", f"[{f3(ci[0])}, {f3(ci[1])}]", ci, src)
            else:
                put(f"vc.{short}.{metric}", f"{100 * v:.1f}", 100 * v, src)
        out[m] = row
    for pk, mk in (("paired/rl_sft-critic@head/rollout/test_unseen/auc_end", "vc.d.rlsft_critic"),
                   ("paired/rl_sft-sft_s/rollout/test_unseen/auc_end", "vc.d.rlsft_sfts"),
                   ("paired/sft_s-sft_x/rollout/test_unseen/auc_end", "vc.d.sfts_sftx"),
                   ("paired/sft_s-sft_demo/rollout/test_unseen/auc_end", "vc.d.sfts_sftdemo"),
                   ("paired/zs_qwen35_9b-critic@head/rollout/test_unseen/auc_end", "vc.d.qwen35_critic"),
                   ("paired/rl_base-sft_s/rollout/test_unseen/auc_end", "vc.d.rlbase_sfts")):
        v, ci, src = vc_get(d, pk)
        put(mk, signed(v, 3), v, src)
        put(mk + ".ci", f"[{f3(ci[0])}, {f3(ci[1])}]", ci, src)
    v, _, src = vc_get(d, "derived/n_fooled")
    put("vc.n_fooled", str(int(v)), int(v), src)
    put("vc.n_methods", str(20), 20, "reports/vlm_critic_20261209/REPORT.md sec. 3.1 (20 methods)")
    return out


def tab_vlm_critic(rows: dict) -> None:
    lines = []
    prev = None
    for m, label, grp in VC_METHODS:
        r = rows[m]
        if prev is not None and grp != prev:
            lines.append(r"\midrule")
        prev = grp

        def cell(x, pct=False):
            if x is None:
                return "--"
            v = x[0]
            return f"{100 * v:.1f}" if pct else f3(v)

        roll = r["roll"]
        roll_txt = f"{f3(roll[0])} [{f3(roll[1][0])}, {f3(roll[1][1])}]" if roll and roll[1] else cell(roll)
        if m == "rl_sft":
            roll_txt = r"\textbf{" + roll_txt + "}"
        lines.append(" & ".join([label, roll_txt, cell(r["roll_seen"]), cell(r["dgx"]), cell(r["first"]), cell(r["f1_dgx"]),
                                 cell(r["f1_roll"]), cell(r["fpr_wrong"], True), cell(r["fpr_other"], True)]) + r" \\")
    (GEN / "tab_vlm_critic.tex").write_text("\n".join(lines) + "\n")


def fig_vlm_critic(rows: dict) -> None:
    order = ["critic@head", "critic", "value_dgac@head", "siglip_cos", "zs_qwen3vl8b", "zs_qwen35_9b", "zs_robometer",
             "sft_demo", "sft_x", "sft_s", "rl_base", "rl_sft"]
    labels = {"critic@head": "critic, success head", "critic": "critic, final progress",
              "value_dgac@head": "DGAC value", "siglip_cos": "SigLIP similarity", "zs_qwen3vl8b": "Qwen3-VL-8B",
              "zs_qwen35_9b": "Qwen3.5-9B", "zs_robometer": "Robometer-4B$^\\dagger$", "sft_demo": "SFT: demos",
              "sft_x": "SFT: + other-policy fail.", "sft_s": "SFT: + same-source", "rl_base": "GRPO from base",
              "rl_sft": "GRPO from SFT"}
    gcol = {"base": C_GREY, "zs": C_SKY, "ft": C_BLUE}
    fig, ax = plt.subplots(figsize=(3.3, 2.55))
    ys = list(range(len(order)))[::-1]
    for y, m in zip(ys, order):
        r = rows[m]
        col = gcol[r["group"]]
        x_roll, ci = r["roll"]
        x_dgx = r["dgx"][0]
        ax.plot([x_dgx, x_roll], [y, y], color=col, lw=0.8, alpha=0.7, zorder=1)
        ax.scatter([x_dgx], [y], s=14, facecolor="white", edgecolor=col, lw=0.9, zorder=3)
        ax.errorbar([x_roll], [y], xerr=[[x_roll - ci[0]], [ci[1] - x_roll]], fmt="o", ms=3.6, color=col,
                    ecolor=col, elinewidth=0.9, capsize=1.5, zorder=4)
    for x, ls in ((0.5, ":"), (0.8, "--")):
        ax.axvline(x, color="black", lw=0.6, ls=ls, zorder=0)
    ax.text(0.805, -0.62, "gate", fontsize=5.8, ha="left", va="bottom")
    ax.text(0.505, -0.62, "chance", fontsize=5.8, ha="left", va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels([labels[m] for m in order], fontsize=6.3)
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(-0.7, len(order) - 0.1)
    ax.set_xlabel("success AUC at the last frame (held-out tasks)")
    for y0, y1, txt in ((ys[3] - 0.45, ys[0] + 0.45, "baselines"), (ys[6] - 0.45, ys[4] + 0.45, "zero-shot"),
                        (ys[11] - 0.45, ys[7] + 0.45, "fine-tuned\nQwen3-VL-8B")):
        ax.annotate("", xy=(1.05, y0), xytext=(1.05, y1), xycoords=("axes fraction", "data"),
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="black"), annotation_clip=False)
        ax.text(1.07, (y0 + y1) / 2, txt, transform=ax.get_yaxis_transform(), rotation=90, ha="left", va="center",
                fontsize=5.8)
    handles = [Line2D([], [], marker="o", ls="", color="black", ms=3.6, label="same-source rollouts (95% CI)"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="black", ms=3.6,
                      label="demonstrations vs. other-policy failures")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.0), frameon=False, ncol=1, fontsize=6,
              handletextpad=0.3, borderaxespad=0.1)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "vlm_critic.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# demonstration index on CF* (ctx_index)

IX_MODELS = [("cf_a2", "U", "42"), ("ci_u_s43", "U", "43"), ("ci_k", "K", "42"), ("ci_k_s43", "K", "43"),
             ("ci_l", "L", "42"), ("ci_gl", "GL", "42"),
             ("replay_open", "replay, open loop", "--"), ("replay_phase", "replay, phase-aligned", "--")]
IX_METRICS = ["held|none", "held|shift5", "held|shift10", "held|swap", "train|none", "train|shift10"]


def collect_ix() -> dict:
    d = json.loads(CI_FILE.read_text())
    src = "ctx_index/outputs/report/numbers.json"
    t = d["tables"]
    for model, name, seed in IX_MODELS:
        for metric in IX_METRICS:
            c = t[model][metric]
            key = f"ix.{model}.{metric.replace('|', '.')}"
            put(key, f"{100 * c['success'] / c['n']:.1f}", c["success"] / c["n"], f"{src}[tables][{model}][{metric}]")
            put(key + ".k", str(c["success"]), c["success"], f"{src}[tables][{model}][{metric}]")
    for metric in ("held|none", "held|shift10"):
        m = metric.replace("|", ".")
        e = d["q1"]["best"][metric]["pooled"]
        put(f"ix.k_vs_u.pooled.{m}", signed(e["diff_pp"]), e["diff_pp"], f"{src}[q1][best][{metric}][pooled]")
        put(f"ix.k_vs_u.pooled.{m}.ci", f"[{signed(e['ci_pp'][0])}, {signed(e['ci_pp'][1])}]", e["ci_pp"],
            f"{src}[q1][best][{metric}][pooled]")
        put(f"ix.k_vs_u.pooled.{m}.p", pfmt(e["p"]), e["p"], f"{src}[q1][best][{metric}][pooled]")
        for model in ("ci_l", "ci_gl", "ci_k"):
            e = d["q1"]["single_seed"][model][metric]
            put(f"ix.{model}_vs_u.{m}", signed(e["diff_pp"]), e["diff_pp"], f"{src}[q1][single_seed][{model}][{metric}]")
            put(f"ix.{model}_vs_u.{m}.ci", f"[{signed(e['ci_pp'][0])}, {signed(e['ci_pp'][1])}]", e["ci_pp"],
                f"{src}[q1][single_seed][{model}][{metric}]")
            put(f"ix.{model}_vs_u.{m}.p", pfmt(e["p"]), e["p"], f"{src}[q1][single_seed][{model}][{metric}]")
    for metric in ("held|none", "held|shift10", "held|shift5", "train|none", "train|shift5"):
        for part in ("seed42", "seed43", "pooled"):
            e = d["q1"]["best"][metric][part]
            key = f"ix.k_vs_u.{part}.{metric.replace('|', '.')}"
            put(key, signed(e["diff_pp"]), e["diff_pp"], f"{src}[q1][best][{metric}][{part}]")
            put(key + ".p", pfmt(e["p"]), e["p"], f"{src}[q1][best][{metric}][{part}]")
    up = d["q5"]["pooled_ci_upper_pp"]
    for metric, v in up.items():
        put(f"ix.k_vs_u.pooled.{metric.replace('|', '.')}.upper", signed(v), v, f"{src}[q5][pooled_ci_upper_pp]")
    dd = d["q2"]["d"]
    for model in ("cf_a2", "ci_k"):
        for cond in ("task", "dact", "dimg"):
            c = dd[model][cond]
            put(f"ix.swap.{model}.{cond}", str(c["success"]), c["success"], f"{src}[q2][d][{model}][{cond}]")
    sh = d["q2"]["shift10"]
    for model in ("cf_a2", "ci_k", "ci_l", "ci_gl"):
        put(f"ix.old.{model}", f"{100 * sh[model]['nearer_old_frac']:.1f}", sh[model]["nearer_old_frac"],
            f"{src}[q2][shift10][{model}][nearer_old_frac]")
    return d


def tab_index(d: dict) -> None:
    t = d["tables"]
    lines = []
    for model, name, seed in IX_MODELS:
        if model == "replay_open":
            lines.append(r"\midrule")
        cells = []
        for metric in IX_METRICS:
            c = t[model][metric]
            cells.append(f"{100 * c['success'] / c['n']:.1f}")
        lines.append(" & ".join([name, seed] + cells) + r" \\")
    (GEN / "tab_index.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# stage-conditioned retrieval of micro-demonstrations (pi05_stage_retrieval)

HELD = {("libero_spatial", 3): "S1", ("libero_spatial", 8): "S2", ("libero_object", 7): "O1", ("libero_object", 5): "O2"}
TRAIN = {("libero_spatial", 6): "TS1", ("libero_spatial", 4): "TS2", ("libero_object", 9): "TO1",
         ("libero_object", 4): "TO2"}
SR_MODELS = [("b", "B", "no demonstration"), ("r", "R", "random segments"), ("k", "K", "retrieved segments"),
             ("g", "G", "whole demonstration")]
PERTS = ["none", "shift5", "shift10", "swap"]


def sr_cell(cell: str) -> dict:
    """{perturbation: {(suite, task_id, init_state): success}} of one evaluation directory."""
    out = collections.defaultdict(dict)
    base = PSR_EVAL / cell
    for f in sorted(glob.glob(str(base / "*" / "*" / "task_*.json"))):
        if f.endswith(".layout.json"):
            continue
        pert = pathlib.Path(f).parts[-3]
        j = json.loads(pathlib.Path(f).read_text())
        assert j["num_trials"] == 50, f
        for tr in j["trials"]:
            out[pert][(j["suite"], j["task_id"], tr["init_state"])] = bool(tr["success"])
    return out


def sr_main_cell(m: str, seed: str) -> str:
    return f"psr_{m}_s{seed}_" + ("L0" if m == "b" else "L1")


def sr_retrieval_share(cell: str) -> dict:
    """Share of retrieved (unmasked) segments that come from the support demonstration of the target task."""
    n = sup = 0
    q = 0
    for f in sorted(glob.glob(str(PSR_EVAL / cell / "none" / "*" / "task_*.json"))):
        if f.endswith(".layout.json"):
            continue
        j = json.loads(pathlib.Path(f).read_text())
        for tr in j["trials"]:
            for r in tr.get("retrieval") or []:
                q += 1
                for s, mk in zip(r.get("src") or [], r.get("mask") or []):
                    if mk:
                        n += 1
                        sup += bool(s.get("support"))
    return {"queries": q, "segments": n, "support": sup, "share": sup / n if n else float("nan")}


def collect_sr() -> dict:
    src_root = "pi05_stage_retrieval/outputs/eval"
    res = {"main": {}, "diag": {}, "pairs": {}, "share": {}}
    for m, name, _ in SR_MODELS:
        for seed in ("42", "43"):
            cell = sr_main_cell(m, seed)
            held = sr_cell(cell)
            train = sr_cell(f"psr_{m}_s{seed}_train")
            row = {}
            for pert in PERTS:
                sel = {k: v for k, v in held[pert].items() if (k[0], k[1]) in HELD}
                assert len(sel) == (100 if pert == "swap" else 200), (cell, pert, len(sel))
                k_ = sum(sel.values())
                row[pert] = (k_, len(sel), sel)
                put(f"sr.{m}{seed}.{pert}", f"{100 * k_ / len(sel):.1f}", k_ / len(sel), f"{src_root}/{cell}/{pert}/")
                put(f"sr.{m}{seed}.{pert}.k", str(k_), k_, f"{src_root}/{cell}/{pert}/")
            tsel = {k: v for k, v in train["none"].items() if (k[0], k[1]) in TRAIN}
            assert len(tsel) == 200, (m, seed, len(tsel))
            row["train"] = (sum(tsel.values()), 200, tsel)
            put(f"sr.{m}{seed}.train", f"{100 * sum(tsel.values()) / 200:.1f}", sum(tsel.values()) / 200,
                f"{src_root}/psr_{m}_s{seed}_train/none/")
            res["main"][(m, seed)] = row
    for m, cond in (("k", "L0"), ("k", "L10"), ("k", "supp"), ("k", "L1_nofilter"), ("k", "L1_nodemo"),
                    ("r", "L0"), ("r", "L10"), ("r", "supp"), ("g", "L0"), ("g", "L10")):
        cell = f"psr_{m}_s42_{cond}"
        h = sr_cell(cell)
        row = {}
        for pert in ("none", "shift10"):
            if pert not in h:
                continue
            sel = {k: v for k, v in h[pert].items() if (k[0], k[1]) in HELD}
            assert len(sel) == 200, (cell, pert, len(sel))
            row[pert] = (sum(sel.values()), 200)
            put(f"sr.diag.{m}.{cond}.{pert}", f"{100 * sum(sel.values()) / 200:.1f}", sum(sel.values()) / 200,
                f"{src_root}/{cell}/{pert}/")
        res["diag"][(m, cond)] = row
    for a, b in (("k", "r"), ("k", "g"), ("k", "b"), ("g", "b")):
        for metric in ("none", "shift10", "swap", "train"):
            per = {}
            pooled_a, pooled_b = {}, {}
            for seed in ("42", "43"):
                sa = res["main"][(a, seed)][metric][2]
                sb = res["main"][(b, seed)][metric][2]
                per[seed] = paired(sa, sb)
                pooled_a.update({(seed,) + k: v for k, v in sa.items()})
                pooled_b.update({(seed,) + k: v for k, v in sb.items()})
            pooled = paired(pooled_a, pooled_b)
            pooled["class"] = classify(pooled["diff_pp"], pooled["p"])
            res["pairs"][(a, b, metric)] = {"42": per["42"], "43": per["43"], "pooled": pooled}
            key = f"sr.{a}_vs_{b}.{metric}"
            src = f"{src_root}/psr_{{{a},{b}}}_s{{42,43}}_*; paired by seed, task, init state"
            for s in ("42", "43"):
                put(f"{key}.s{s}", signed(per[s]["diff_pp"]), per[s]["diff_pp"], src)
            put(f"{key}.pooled", signed(pooled["diff_pp"]), pooled["diff_pp"], src)
            put(f"{key}.pooled.ci", f"[{signed(pooled['ci_pp'][0])}, {signed(pooled['ci_pp'][1])}]", pooled["ci_pp"], src)
            put(f"{key}.pooled.p", pfmt(pooled["p"]), pooled["p"], src)
            put(f"{key}.pooled.class", pooled["class"], pooled["class"], src + "; rule of GOAL.md sec. 11")
    for m in ("k", "r"):
        parts = [sr_retrieval_share(f"psr_{m}_s{seed}_L1") for seed in ("42", "43")]
        sh = {"queries": sum(x["queries"] for x in parts), "segments": sum(x["segments"] for x in parts),
              "support": sum(x["support"] for x in parts)}
        sh["share"] = sh["support"] / sh["segments"]
        res["share"][m] = sh
        put(f"sr.share.{m}", f"{100 * sh['share']:.1f}", sh["share"],
            f"{src_root}/psr_{m}_s{{42,43}}_L1/none/ (trials[].retrieval[].src[].support over unmasked segments, both "
            f"seeds, {sh['segments']} segments)")
    return res


def tab_stage(res: dict) -> None:
    lines = []
    for m, name, desc in SR_MODELS:
        for seed in ("42", "43"):
            row = res["main"][(m, seed)]
            cells = [f"{100 * row[p][0] / row[p][1]:.1f}" for p in PERTS] + [f"{100 * row['train'][0] / 200:.1f}"]
            lines.append(" & ".join([name if seed == "42" else "", desc if seed == "42" else "", seed] + cells) + r" \\")
    (GEN / "tab_stage.tex").write_text("\n".join(lines) + "\n")
    names = {"k": "K", "r": "R", "g": "G", "b": "B"}
    plines = []
    for a, b in (("k", "r"), ("k", "g"), ("k", "b"), ("g", "b")):
        for metric, mname in (("none", "none"), ("shift10", "10\\,cm")):
            e = res["pairs"][(a, b, metric)]
            pooled = e["pooled"]
            plines.append(" & ".join([f"{names[a]} vs.\\ {names[b]}" if metric == "none" else "", mname,
                                      signed(e["42"]["diff_pp"]), signed(e["43"]["diff_pp"]),
                                      f"{signed(pooled['diff_pp'])} [{signed(pooled['ci_pp'][0])}, {signed(pooled['ci_pp'][1])}]",
                                      pfmt(pooled["p"]), pooled["class"]]) + r" \\")
    (GEN / "tab_stage_pairs.tex").write_text("\n".join(plines) + "\n")


def fig_demo_index(ix: dict, sr: dict) -> None:
    fig = plt.figure(figsize=(6.9, 2.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.38)
    # (a) what each index puts into the context, on the O1 demonstration
    ax = fig.add_subplot(gs[0])
    info = ix["index_figure"]
    L = info["length"]
    rows = {r["index"] + ("" if r["t"] is None else f"@{r['t']}"): r for r in info["rows"]}
    show = [("U", "U (uniform)", rows["U"]), ("K", "K (gripper events)", rows["K"]),
            ("L@80", "L (local, $t{=}80$)", rows["L@80"]), ("GL@80", "GL (both, $t{=}80$)", rows["GL@80"])]
    close, opn = info["bounds"][1], info["bounds"][2]
    for i, (_, lab, r) in enumerate(show):
        y = len(show) - 1 - i
        steps = [s for s in r["steps"] if 0 <= s < L]
        ax.scatter(steps, [y - 0.17] * len(steps), s=1.6, marker="|", color="#555555", lw=0.4)
        frames = [f for f in r["frames"] if 0 <= f < L]
        ax.scatter(frames, [y + 0.12] * len(frames), s=14, marker="s", color=C_BLUE, zorder=3, lw=0)
        if r["t"] is not None:
            ax.scatter([r["t"]], [y + 0.40], s=12, marker="v", color=C_VERM, zorder=4, lw=0)
    for x, txt in ((close, "gripper closes"), (opn, "opens")):
        ax.axvline(x, color="black", lw=0.6, ls="--", zorder=0)
        ax.text(x + 2, -0.78, txt, fontsize=5.6, ha="left", va="bottom")
    ax.set_yticks(range(len(show)))
    ax.set_yticklabels([lab for _, lab, _ in show][::-1], fontsize=6.3)
    ax.set_xlim(-3, L + 2)
    ax.set_ylim(-0.85, len(show) + 0.45)
    ax.set_xlabel(f"step of the demonstration (O1, {L} steps)")
    ax.legend(handles=[Line2D([], [], marker="s", ls="", color=C_BLUE, ms=3.5, label="frame"),
                       Line2D([], [], marker="|", ls="", color="#555555", ms=4, label="state/action step"),
                       Line2D([], [], marker="v", ls="", color=C_VERM, ms=3.5, label="current phase")],
              loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=5.8, handletextpad=0.2,
              columnspacing=0.8, borderaxespad=0.1)
    ax.set_title("(a) context index", loc="left", fontsize=7.5)

    def bars(ax, groups, title, ylabel=True):
        w = 0.36
        for k, (metric, mlab, col) in enumerate((("none", "no shift", C_BLUE), ("shift10", "10 cm shift", C_ORANGE))):
            for i, g in enumerate(groups):
                x = i + (k - 0.5) * w
                kk, n = g[metric]
                lo, hi = wilson(kk, n)
                ax.bar([x], [100 * kk / n], w, color=col, label=mlab if i == 0 else None)
                ax.errorbar([x], [100 * kk / n], yerr=[[100 * (kk / n - lo)], [100 * (hi - kk / n)]], fmt="none",
                            ecolor="black", elinewidth=0.6, capsize=1.2)
                if g.get(metric + "_s43") is not None:
                    k2, n2 = g[metric + "_s43"]
                    ax.scatter([x], [100 * k2 / n2], marker="D", s=10, facecolor="white", edgecolor="black", lw=0.6,
                               zorder=5)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g["label"] for g in groups], fontsize=6.5)
        ax.set_ylim(0, 100)
        if ylabel:
            ax.set_ylabel("held-out success (%)")
        ax.set_title(title, loc="left", fontsize=7.5)

    t = ix["tables"]
    gi = []
    for lab, m42, m43 in (("U", "cf_a2", "ci_u_s43"), ("K", "ci_k", "ci_k_s43"), ("L", "ci_l", None),
                          ("GL", "ci_gl", None)):
        g = {"label": lab}
        for metric in ("none", "shift10"):
            c = t[m42][f"held|{metric}"]
            g[metric] = (c["success"], c["n"])
            g[metric + "_s43"] = (t[m43][f"held|{metric}"]["success"], t[m43][f"held|{metric}"]["n"]) if m43 else None
        gi.append(g)
    ax = fig.add_subplot(gs[1])
    bars(ax, gi, r"(b) one demonstration, CF$^\star$")
    ax.legend(loc="upper right", frameon=False, fontsize=6, handlelength=1.0)
    gs_ = []
    short = {"b": "B", "r": "R", "k": "K", "g": "G"}
    for m, name, _ in SR_MODELS:
        g = {"label": short[m]}
        for metric in ("none", "shift10"):
            k42, n42, _ = sr["main"][(m, "42")][metric]
            k43, n43, _ = sr["main"][(m, "43")][metric]
            g[metric] = (k42, n42)
            g[metric + "_s43"] = (k43, n43)
        gs_.append(g)
    ax = fig.add_subplot(gs[2])
    bars(ax, gs_, "(c) stage-conditioned retrieval", ylabel=False)
    ax.scatter([], [], marker="D", s=10, facecolor="white", edgecolor="black", lw=0.6, label="second seed")
    ax.legend(loc="upper left", frameon=False, fontsize=6, handletextpad=0.2)
    fig.savefig(FIG / "demo_index.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------

def write_macros() -> None:
    lines = ["% generated by scripts/collect_e1_index.py -- do not edit (\\res is defined in generated/macros.tex)"]
    for k in sorted(RES):
        lines.append(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{RES[k]['tex']}}}")
    (GEN / "macros_e1_index.tex").write_text("\n".join(lines) + "\n")
    (GEN / "results_e1_index.json").write_text(json.dumps(RES, indent=1, sort_keys=True, default=str) + "\n")


def main() -> None:
    vc = collect_vc()
    tab_vlm_critic(vc)
    fig_vlm_critic(vc)
    ix = collect_ix()
    tab_index(ix)
    sr = collect_sr()
    tab_stage(sr)
    fig_demo_index(ix, sr)
    write_macros()
    print(f"{len(RES)} values; wrote generated/macros_e1_index.tex, tab_vlm_critic.tex, tab_index.tex, tab_stage.tex, "
          f"tab_stage_pairs.tex, results_e1_index.json, figures/vlm_critic.pdf, figures/demo_index.pdf")
    for (a, b, metric), e in sr["pairs"].items():
        if metric in ("none", "shift10"):
            p = e["pooled"]
            print(f"  {a} vs {b} {metric}: s42 {e['42']['diff_pp']:+.1f}, s43 {e['43']['diff_pp']:+.1f}, pooled "
                  f"{p['diff_pp']:+.2f} [{p['ci_pp'][0]:+.1f}, {p['ci_pp'][1]:+.1f}] p={p['p']:.2g} {p['class']}")
    print("  retrieval share from the support demo:", {m: round(v["share"], 3) for m, v in sr["share"].items()})


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
