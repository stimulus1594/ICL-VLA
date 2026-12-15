"""Make the paper figures from the raw evaluation files (run on the experiment machine, not on Overleaf).

    source /high_perf_store3/users/fuhu/zero-wam/video_icl/env.sh
    python scripts/make_figures.py            # writes figures/*.pdf and figures/numbers.json

Every number in the figures is recomputed here from the per-episode result files
(<run>/<condition>/<suite>/task_XX.json, 50 trials each, init states 0-49, env seed 7); the retry figure is
recomputed from outputs/dpt_probe/run1/<task>/scenes.jsonl (Zero-WAM, RoboTwin, 80 scenes x 4 attempts).
"""

from __future__ import annotations

import json
import math
import pathlib
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ZW = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam")
OUT = pathlib.Path(__file__).resolve().parents[1] / "figures"
HELD = [("libero_spatial", 3, "S1"), ("libero_spatial", 8, "S2"), ("libero_object", 7, "O1"), ("libero_object", 5, "O2")]
TRAIN = [("libero_spatial", 6, "TS1"), ("libero_spatial", 4, "TS2"), ("libero_object", 9, "TO1"), ("libero_object", 4, "TO2")]

# Okabe-Ito colour-blind safe palette
C_BLUE, C_ORANGE, C_GREEN, C_VERM, C_SKY, C_GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#999999"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def cell(path: pathlib.Path) -> dict:
    j = json.loads(path.read_text())
    trials = j["trials"]
    assert j["num_trials"] == 50 and [t["init_state"] for t in trials] == list(range(50)), path
    return {"success": sum(bool(t["success"]) for t in trials),
            "other": sum(bool(t.get("other_success")) for t in trials)}


def total(root: pathlib.Path, tasks=HELD) -> dict:
    per = {name: cell(root / suite / f"task_{tid:02d}.json") for suite, tid, name in tasks}
    return {"per_task": per, "success": sum(v["success"] for v in per.values()),
            "other": sum(v["other"] for v in per.values())}


def swap_figure(numbers: dict) -> None:
    conds = [("all_task", "none\n(own demo)"), ("img_mm", "images"), ("state_mm", "states"), ("act_mm", "actions"),
             ("state_act_mm", "states +\nactions"), ("all_mm", "all")]
    models = [("cf_a2", r"CF$^\star$", C_BLUE), ("cf_a2_demo_siglip", r"CF$^\star$+DS", C_ORANGE)]
    res = {m: {c: total(ZW / "demo_swap/outputs/eval" / m / c) for c, _ in conds} for m, _, _ in models}
    numbers["demo_swap"] = res
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    w = 0.38
    for k, (m, label, col) in enumerate(models):
        xs = [i + (k - 0.5) * w for i in range(len(conds))]
        succ = [res[m][c]["success"] for c, _ in conds]
        oth = [res[m][c]["other"] for c, _ in conds]
        ax.bar(xs, succ, w, color=col, label=label)
        ax.bar(xs, oth, w, bottom=succ, color="white", edgecolor=col, hatch="////", linewidth=0.6)
        for x, s, o in zip(xs, succ, oth):
            ax.text(x, s + o + 3, f"{s}", ha="center", va="bottom", fontsize=5.5)
    ax.bar([0], [0], color="white", edgecolor="black", hatch="////", linewidth=0.6,
           label="completed the paired task instead")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([n for _, n in conds])
    ax.set_xlabel("swapped parts of the demonstration")
    ax.set_ylabel("held-out episodes (of 200)")
    ax.set_ylim(0, 200)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False, ncol=3, handlelength=1.2,
              columnspacing=0.8, fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "demo_swap.pdf")
    plt.close(fig)


def video_figure(numbers: dict) -> None:
    V = ZW / "video_icl/outputs/eval"
    groups = [  # (tick label, family, [(model, seed)], held-out conds (this / paired / none), train conds (this / none))
        ("human", "random", [("vid_a", "s42"), ("vid_a", "s43")], ("h4", "h5", "h6"), ("h4", "h6")),
        ("human\n+demo SigLIP", "random", [("vid_a_ds", "s42")], ("h4", "h5", "h6"), ("h4", "h6")),
        ("robot", "random", [("vid_a_robot", "s42")], ("r4", "r5", "r6"), ("r4", "r6")),
        ("human", "pretrained", [("vid_b", "s42"), ("vid_b", "s43")], ("h4", "h5", "h6"), ("h4", "h6")),
        ("human\n+demo SigLIP", "pretrained", [("vid_b_ds", "s42")], ("h4", "h5", "h6"), ("h4", "h6")),
        ("robot", "pretrained", [("vid_b_robot", "s42")], ("r4", "r5", "r6"), ("r4", "r6")),
    ]
    held, train = [], []
    for label, fam, runs, hc, tc in groups:
        h = [sum(total(V / m / s / "held" / c)["success"] for m, s in runs) / (2 * len(runs)) for c in hc]
        t = [sum(total(V / m / s / "train" / c, TRAIN)["success"] for m, s in runs) / (2 * len(runs)) for c in tc]
        held.append(h)
        train.append(t)
        numbers.setdefault("video", {})[f"{fam} / {label.replace(chr(10), ' ')}"] = {
            "runs": runs, "held_pct (this, paired, none)": h, "train_pct (this, none)": t}
    pos = [0, 1, 2, 3.5, 4.5, 5.5]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.95), gridspec_kw={"width_ratios": [1.25, 1]})
    for k, (name, col) in enumerate([("demo of this task", C_GREEN), ("demo of the paired task", C_VERM),
                                     ("no demo", C_GREY)]):
        axes[0].bar([p + (k - 1) * 0.27 for p in pos], [h[k] for h in held], 0.27, color=col, label=name)
    for k, (name, col) in enumerate([("demo of this task", C_GREEN), ("no demo", C_GREY)]):
        axes[1].bar([p + (k - 0.5) * 0.36 for p in pos], [t[k] for t in train], 0.36, color=col)
    axes[0].set_title("Held-out tasks (no instruction)")
    axes[1].set_title("Training tasks (no instruction)")
    for ax in axes:
        ax.set_xticks(pos)
        ax.set_xticklabels([g[0] for g in groups], fontsize=5.5)
        ax.set_ylim(0, 100)
        ax.set_ylabel("success (%)")
        for x, txt in ((1, "random-init context expert"), (4.5, "pretrained context expert")):
            ax.text(x, -0.30, txt, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6,
                    style="italic")
    axes[0].legend(loc="upper left", frameon=False, fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(bottom=0.30)
    fig.savefig(OUT / "video_demos.pdf")
    plt.close(fig)


def _beta_binomial_mle(x: list[int], n: int) -> tuple[float, float]:
    """Maximum-likelihood Beta(a, b) for per-scene success counts x out of n (coarse-to-fine grid in log space)."""
    counts = {v: x.count(v) for v in set(x)}

    def lbeta(a, b):
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

    def ll(a, b):
        return sum(c * (lbeta(v + a, n - v + b) - lbeta(a, b)) for v, c in counts.items())

    lo, hi, best = (-4.0, -4.0), (4.0, 4.0), None
    for _ in range(6):
        grid_a = [lo[0] + (hi[0] - lo[0]) * i / 80 for i in range(81)]
        grid_b = [lo[1] + (hi[1] - lo[1]) * i / 80 for i in range(81)]
        best = max(((ll(math.exp(la), math.exp(lb)), la, lb) for la in grid_a for lb in grid_b))
        da, db = (hi[0] - lo[0]) / 20, (hi[1] - lo[1]) / 20
        lo, hi = (best[1] - da, best[2] - db), (best[1] + da, best[2] + db)
    return math.exp(best[1]), math.exp(best[2])


def retry_figure(numbers: dict) -> None:
    """Independent retries of the official Zero-WAM checkpoint on RoboTwin (outputs/dpt_probe/run1)."""
    rows = []
    for f in sorted((ZW / "outputs/dpt_probe/run1").glob("*/scenes.jsonl")):
        rows += [json.loads(line)["results"] for line in f.read_text().splitlines() if line.strip()]
    K = 4
    assert len(rows) == 80 and all(len(r) == K for r in rows)
    first = [next((k for k, s in enumerate(r) if s), None) for r in rows]  # index of the first success
    cum = [sum(f is not None and f < k for f in first) / len(rows) for k in range(1, K + 1)]
    cond_k = [(sum(r[k] for r, f in zip(rows, first) if f is None or f >= k),
               sum(1 for f in first if f is None or f >= k)) for k in range(K)]
    x = [sum(r) for r in rows]
    a, b = _beta_binomial_mle(x, K)
    pbar = sum(x) / (K * len(rows))
    beta_cum = [1 - math.prod((b + j) / (a + b + j) for j in range(k)) for k in range(1, K + 1)]
    beta_cond = [a / (a + b + k) for k in range(K)]
    rng = random.Random(0)
    boot = []
    for _ in range(2000):
        s = [first[rng.randrange(len(first))] for _ in first]
        boot.append([sum(f is not None and f < k for f in s) / len(s) for k in range(1, K + 1)])
    ci = [sorted(v[k] for v in boot) for k in range(K)]
    ci = [(c[49], c[1949]) for c in ci]
    numbers["retry"] = {
        "scenes": len(rows), "per_attempt": [sum(r[k] for r in rows) for k in range(K)],
        "cumulative": cum, "conditional (successes, at risk)": cond_k, "beta_mle": [a, b], "mean_p": pbar,
        "beta_cumulative": beta_cum, "beta_conditional": beta_cond,
        "homogeneous_cumulative": [1 - (1 - pbar) ** k for k in range(1, K + 1)],
        "always_fail": x.count(0), "always_success": x.count(K), "bootstrap_ci_cumulative": ci}
    ks = list(range(1, K + 1))
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.55))
    ax = axes[0]
    ax.plot(ks, [100 * (1 - (1 - pbar) ** k) for k in ks], ls=":", color=C_GREY, marker="^", ms=3,
            label="equal $p$ for all scenes")
    ax.plot(ks, [100 * v for v in beta_cum], ls="--", color=C_GREEN, label=f"Beta({a:.2f}, {b:.2f})")
    ax.errorbar(ks, [100 * v for v in cum], yerr=[[100 * (v - c[0]) for v, c in zip(cum, ci)],
                                                  [100 * (c[1] - v) for v, c in zip(cum, ci)]],
                color="black", marker="o", ms=3, lw=1, capsize=1.5, label="measured")
    ax.set_ylim(0, 100)
    ax.set_xticks(ks)
    ax.set_xlabel("attempts $K$")
    ax.set_ylabel("success within $K$ (%)")
    ax.legend(frameon=False, fontsize=5.5, loc="upper left", handlelength=1.6, borderaxespad=0.1)
    ax = axes[1]
    succ = [c[0] for c in cond_k]
    risk = [c[1] for c in cond_k]
    lo_hi = [_wilson(s, n) for s, n in zip(succ, risk)]
    rate = [100 * s / n for s, n in zip(succ, risk)]
    ax.plot(ks, [100 * pbar] * K, ls=":", color=C_GREY, marker="^", ms=3)
    ax.plot(ks, [100 * v for v in beta_cond], ls="--", color=C_GREEN)
    ax.errorbar(ks, rate, yerr=[[r - 100 * l for r, (l, _) in zip(rate, lo_hi)],
                                [100 * h - r for r, (_, h) in zip(rate, lo_hi)]],
                color="black", marker="o", ms=3, lw=1, capsize=1.5)
    for k, s, n in zip(ks, succ, risk):
        ax.text(k + 0.08, 100 * s / n + 2, f"{s}/{n}", fontsize=5)
    ax.set_ylim(0, 60)
    ax.set_xticks(ks)
    ax.set_xlabel("attempt $k$")
    ax.set_ylabel("success at $k$ after\n$k-1$ failures (%)")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(OUT / "retry_selection.pdf")
    plt.close(fig)


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    OUT.mkdir(exist_ok=True)
    numbers: dict = {}
    swap_figure(numbers)
    video_figure(numbers)
    retry_figure(numbers)
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1, default=str))
    print(json.dumps({k: (v if k != "demo_swap" else {m: {c: (x["success"], x["other"]) for c, x in d.items()}
                                                          for m, d in v.items()}) for k, v in numbers.items()}, indent=1,
                     default=str)[:3000])


if __name__ == "__main__":
    main()
