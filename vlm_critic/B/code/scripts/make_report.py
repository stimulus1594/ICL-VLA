"""Merged report of vlm_critic (GOAL.md 6, 7): every method of A (DONE_A.json) and of B, the section 6 comparisons with
their pre-registered verdicts, the answers to the 6 questions of section 0, figures.

  python scripts/make_report.py      # after DONE_A.json, vc_code checked out at the vc version DONE_A.json names,
                                     # B's metrics rescored with it (scripts/score.py --m5 --out_dir outputs/metrics_final)

Writes vlm_critic/report/REPORT.md, REPORT_inline.md (figures embedded as base64), numbers.json (every number of the
report with its source file) and figures/*.png. Inputs: A's metrics and predictions (paths from DONE_A.json, under
vlm_critic/A/outputs), B's rescored metrics (vlm_critic/B/outputs/metrics_final) and predictions
(vlm_critic/B/outputs/predictions), B's training logs, and for the critic rows of GOAL.md 1 the result files named
there. Every comparison is vc.score.paired (the same cluster resamples for both methods, 1000 resamples, GOAL.md 6
thresholds: higher / lower |d| >= 0.05 and the 95% interval excludes 0; no clear difference |d| < 0.02 and the interval
includes 0; otherwise uncertain).

Checks (a real run stops when one fails): vc_code is at the commit DONE_A.json names and clean; A's metrics files have
the sha256 DONE_A.json records; every 3-decimal number in REPORT.md is a value or interval end stored in numbers.json.
"""

from __future__ import annotations

import base64
import collections
import datetime
import fractions
import glob
import hashlib
import json
import os
import re
import socket
import subprocess
import sys

import numpy as np

VB = "/high_perf_store3/users/fuhu/zero-wam/vlm_critic/B"
VA = "/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A"
REP = os.environ.get("VC_REPORT_DIR", "/high_perf_store3/users/fuhu/zero-wam/vlm_critic/report")  # override: dry runs
B_METRICS = os.environ.get("VB_METRICS_DIR", f"{VB}/outputs/metrics_final")
B_METRICS_M4 = f"{VB}/outputs/metrics"
DONE_A_PATH = os.environ.get("VC_DONE_A", f"{VA}/DONE_A.json")
REAL_RUN = DONE_A_PATH == f"{VA}/DONE_A.json"
FIG = f"{REP}/figures"
B_METHODS = ("sft_demo", "sft_x", "sft_s", "rl_base", "rl_sft")
ZS_DONE = ("zs_qwen3vl8b", "zs_qwen3vl8b_cot", "zs_roboreward", "zs_sole", "zs_robometer", "zs_qwen35_9b")
ZS_SUB = ("zs_qwen3vl8b", "zs_qwen3vl8b_cot", "zs_qwen35_9b")
VLM_EXCLUDED = ("zs_gvl",)
SETS = ("demo_gx", "rollout", "branch")
HELD = ("S1", "S2", "O1", "O2")
N_BOOT = 1000
RM_DATA = f"{VA}/outputs/m3/reward_model_data.json"
CR_METRICS = "/high_perf_store3/users/fuhu/zero-wam/critic/outputs/eval/metrics.json"

NUM: dict = {}  # numbers.json: key -> {value, ci95?, source}


def put(key: str, value, source: str, ci=None):
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    NUM[key] = {"value": value, "source": source}
    if ci is not None:
        NUM[key]["ci95"] = [None if x is None else float(x) for x in ci]
    return value


def jload(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def rel(p: str) -> str:
    return os.path.relpath(p, os.path.dirname(REP))


def fmt(v, c=None, nd=3) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "无"
    s = f"{v:.{nd}f}"
    if c and all(x is not None and x == x for x in c):
        s += f" [{c[0]:.{nd}f}, {c[1]:.{nd}f}]"
    return s


def frac_str(f) -> str:
    return "无" if f is None else str(fractions.Fraction(f).limit_denominator(64))


def table(rows, head) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def parse_done_a(d: dict) -> dict[str, dict]:
    """DONE_A.json method list -> {name: {metrics, predictions_root, ...}} (a dict or a list of dicts)."""
    ms = d.get("methods")
    out = {}
    if isinstance(ms, dict):
        for k, v in ms.items():
            out[k] = dict(v) if isinstance(v, dict) else {"metrics": v}
    elif isinstance(ms, list):
        for v in ms:
            out[v["name"]] = dict(v)
    for v in out.values():
        for kk in ("metrics_path", "path", "metrics_json"):
            if "metrics" not in v and kk in v:
                v["metrics"] = v[kk]
        if isinstance(v.get("metrics"), str) and not v["metrics"].startswith("/"):
            v["metrics"] = f"{VA}/{v['metrics']}"
        if "predictions_dir" in v and "predictions_root" not in v:
            v["predictions_root"] = os.path.dirname(v["predictions_dir"].rstrip("/"))
        v.setdefault("predictions_root", f"{VA}/outputs/predictions")
    return out


def b_info(n: str) -> dict:
    """B model: subset fraction (outputs/plans), chosen GRPO step and its val answer length (outputs/sweeps)."""
    plan = jload(f"{VB}/outputs/plans/{n}.json") or {}
    sw = jload(f"{VB}/outputs/sweeps/{n}/summary.json") or {}
    step = sw.get("chosen_step")
    row = (sw.get("steps") or {}).get(str(step)) or {}
    return {"fraction": plan.get("fraction"), "chosen_step": step, "val_auc_end_at_step": row.get("auc_end"),
            "val_mean_tokens_at_step": row.get("mean_tokens")}


class M:
    """All methods: name -> {metrics, path, root, owner, fraction}."""

    def __init__(self, done_a: dict):
        self.m: dict[str, dict] = {}
        for name, info in parse_done_a(done_a).items():
            self.m[name] = {"metrics": jload(info["metrics"]), "path": info["metrics"], "root": info["predictions_root"],
                            "owner": "A", "group": info.get("group"), "fraction": info.get("subset_fraction")}
        for name in B_METHODS:
            p = f"{B_METRICS}/{name}.json"
            self.m[name] = {"metrics": jload(p), "path": p, "root": f"{VB}/outputs/predictions", "owner": "B",
                            "group": "trained", "fraction": b_info(name)["fraction"]}

    def has(self, n):
        return n in self.m and self.m[n]["metrics"] is not None

    def get(self, n, s, role, metric, held=None, part="value"):
        try:
            r = self.m[n]["metrics"]["sets"][s]["roles"][role]
            if held:
                r = r["per_task"][held]
            x = r[metric]
            return x.get(part) if isinstance(x, dict) else (x if part == "value" else None)
        except (KeyError, TypeError):
            return None

    def theta(self, n, s) -> dict:
        try:
            sr = self.m[n]["metrics"]["sets"][s]
            return {"theta_sub": sr.get("theta_sub"), "theta_done": sr.get("theta_done")}
        except (KeyError, TypeError):
            return {}

    def wrong(self, n, role="test_unseen") -> dict | None:
        try:
            return self.m[n]["metrics"]["sets"]["rollout"]["roles"][role]["wrong_object"]
        except (KeyError, TypeError):
            return None

    def src(self, n) -> str:
        return rel(self.m[n]["path"]) if n in self.m else "无"


def paired(ms: M, a: str, b: str, s: str, role: str, metric: str, held=None) -> dict:
    from vc import score as SC

    if not (a and b and ms.has(a) and ms.has(b)):
        return {"metric": metric, "a": a, "b": b, "verdict": "无", "reason": "method missing"}
    r = SC.paired(a, b, s, role, metric, held=held, root_a=ms.m[a]["root"], root_b=ms.m[b]["root"], n_boot=N_BOOT,
                  theta_a=ms.theta(a, s), theta_b=ms.theta(b, s))
    key = f"paired/{a}-{b}/{s}/{role}/{metric}" + (f"/{held}" if held else "")
    put(key, {k: r.get(k) for k in ("value_a", "value_b", "diff", "ci95", "verdict", "n_episodes")},
        f"vc.score.paired on predictions {ms.m[a]['root']}/{a} and {ms.m[b]['root']}/{b}")
    return r


def pstr(r: dict) -> str:
    if r.get("verdict") == "无":
        return "无"
    return f"{fmt(r['diff'])} [{fmt(r['ci95'][0])}, {fmt(r['ci95'][1])}]，{r['verdict']}"


def dstr(r: dict) -> str:
    if r.get("verdict") == "无":
        return "无"
    return f"{fmt(r['diff'])} [{fmt(r['ci95'][0])}, {fmt(r['ci95'][1])}]"


def vq(r: dict) -> str:
    """The GOAL.md 6 verdict, quoted."""
    return f"“{r.get('verdict', '无')}”"


# ---------------------------------------------------------------------------------------------------------------------
# input checks

def input_checks(done_a: dict) -> dict:
    def git(*a):
        return subprocess.run(["git", "--no-optional-locks", "-C", f"{VB}/vc_code", *a], capture_output=True,
                              text=True).stdout.strip()

    vcv = done_a.get("vc_version") or {}
    out = {"vc_code_head": git("rev-parse", "HEAD"), "vc_code_describe": git("describe", "--tags", "--always", "--dirty"),
           "vc_code_local_changes": git("status", "--porcelain"), "done_a_vc_tag": vcv.get("tag"),
           "done_a_vc_commit": vcv.get("commit")}
    out["vc_code_at_done_a"] = out["vc_code_head"] == vcv.get("commit") and out["vc_code_local_changes"] == ""
    bad = []
    methods = done_a.get("methods") or {}
    for name, info in methods.items():
        p, want = info.get("metrics"), info.get("metrics_sha256")
        if not (p and want and os.path.exists(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == want):
            bad.append(name)
    out["a_metrics_files_checked"] = len(methods)
    out["a_metrics_sha256_mismatch"] = bad
    resc = {}
    for n in B_METHODS:
        a, b = jload(f"{B_METRICS_M4}/{n}.json"), jload(f"{B_METRICS}/{n}.json")
        if a is None or b is None:
            resc[n] = {"identical_except_vc_version": None}
            continue
        va, vb = a.pop("vc_version", None), b.pop("vc_version", None)
        resc[n] = {"m4_vc_version": va, "final_vc_version": vb, "identical_except_vc_version": a == b}
    out["b_rescore"] = resc
    out["b_final_at_done_a_tag"] = all(v.get("final_vc_version") == vcv.get("tag") for v in resc.values())
    return out


def b_changes_after_tests() -> dict:
    """Files of B/code changed after the first M4 test run (commits since then and uncommitted changes)."""
    starts = []
    for p in glob.glob(f"{VB}/logs/m4/tests_*.log"):
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) tests ", open(p).readline())
        if m:
            starts.append((m.group(1), os.path.basename(p)))
    if not starts:
        return {}
    first, log = min(starts)

    def git(*a):
        return subprocess.run(["git", "--no-optional-locks", "-C", f"{VB}/code", *a], capture_output=True,
                              text=True).stdout

    commits = []
    for blk in git("log", f"--since={first} +0000", "--format=@@%h %ad", "--date=format:%Y-%m-%d %H:%M",
                   "--name-only").split("@@")[1:]:
        lines = [x for x in blk.strip().splitlines() if x.strip()]
        commits.append({"commit": lines[0], "files": lines[1:]})
    unc = [x[3:] for x in git("status", "--porcelain").splitlines() if x.strip()]
    files = sorted({f for c in commits for f in c["files"]} | set(unc))
    runs = {}
    for n in B_METHODS:
        cnt = collections.Counter()
        for p in glob.glob(f"{VB}/outputs/predictions/{n}/run_*.meta.json"):
            for f in (jload(p) or {}).get("files", {}):
                cnt[f] += 1
        runs[n] = {f: c for f, c in sorted(cnt.items()) if "_test_" in f}
    return {"first_test_run_utc": first, "log": f"logs/m4/{log}", "commits": commits, "uncommitted": unc,
            "files": files, "report_scripts_only": all(re.match(r"scripts/make_report(_b)?\.py$", f) for f in files),
            "test_runs_per_file": runs,
            "each_test_file_once": all(len(r) == 10 and set(r.values()) == {1} for r in runs.values())}


# ---------------------------------------------------------------------------------------------------------------------
# figures

RESCALE = {"critic@head": (lambda v: (v + 1) / 2, "(v+1)/2"), "value_dgac@head": (lambda v: (v + 1) / 2, "(v+1)/2"),
           "zs_sole": (lambda v: v / 100, "v/100"), "zs_roboreward": (lambda v: (v - 1) / 4, "(v-1)/4")}


def roc_points(ms: M, n: str, s="rollout", role="test_unseen"):
    from vc import score as SC

    preds = SC.load_predictions(n, s, role, "done", ms.m[n]["root"])
    done = SC.episode_done(s, role, preds)
    pairs = [(d["end"], d["label_end"]) for d in done.values() if "end" in d and d["end"] == d["end"]]
    if not pairs:
        return None
    sc = np.array([p[0] for p in pairs])
    y = np.array([p[1] for p in pairs], bool)
    th = np.unique(sc)[::-1]
    tpr = [0.0] + [float((sc[y] >= t).mean()) for t in th]
    fpr = [0.0] + [float((sc[~y] >= t).mean()) for t in th]
    return fpr, tpr


def fig_roc(ms: M, names: list[str]) -> str:
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    for i, n in enumerate(names):
        pts = roc_points(ms, n)
        if not pts:
            continue
        a = ms.get(n, "rollout", "test_unseen", "auc_end")
        b = ms.m[n]["owner"] == "B"
        base = not (n.startswith("zs_") or b)
        ax.plot(pts[0], pts[1], color=cmap(i % 20), lw=2.0 if b else 1.0, ls="--" if base else "-",
                label=f"{n} ({fmt(a)})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("rollout test_unseen: last-frame done score (AUC_end)\n"
                 "dashed: A baselines, thin: A zero-shot, thick: B models", fontsize=9)
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    p = f"{FIG}/roc_rollout_unseen.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def example_episodes() -> dict[str, str]:
    """One success, one other failure, one wrong-object failure of rollout test_unseen with sub queries (the first in
    id order among O1 episodes of the sub subset; S1 when O1 has none)."""
    from vc import episodes as E
    from vc import queries as Q

    eps = E.by_id()
    sub_eps = sorted({q["episode"] for q in Q.load("rollout", "test_unseen", "sub")})
    out = {}
    for held in ("O1", "S1", "O2", "S2"):
        cand = [eps[e] for e in sub_eps if eps[e]["held"] == held]
        for kind, cond in (("success", lambda e: e["success"]),
                           ("failure", lambda e: not e["success"] and e.get("wrong_object") is False),
                           ("wrong_object", lambda e: not e["success"] and e.get("wrong_object") is True)):
            if kind not in out:
                c = [e for e in cand if cond(e)]
                if c:
                    out[kind] = c[0]["id"]
    return out


def fig_curves(ms: M, done_names: list[str], sub_names: list[str]) -> tuple[str, dict]:
    """Rows: the example episodes; left column: done scores; column 1 + k: sub scores of the reference's k-th subtask."""
    import matplotlib.pyplot as plt

    from vc import episodes as E
    from vc import queries as Q
    from vc import score as SC

    exs = example_episodes()
    eps = E.by_id()
    texts: dict[str, dict] = collections.defaultdict(dict)
    for q in Q.load("rollout", "test_unseen", "sub"):
        if q["episode"] in exs.values():
            texts[q["episode"]][q["k"]] = (q["subtask"], q["subtask_text"])
    done = {n: SC.episode_done("rollout", "test_unseen", SC.load_predictions(n, "rollout", "test_unseen", "done",
                                                                            ms.m[n]["root"])) for n in done_names}
    sub = {n: SC.episode_sub("rollout", "test_unseen", SC.load_predictions(n, "rollout", "test_unseen", "sub",
                                                                          ms.m[n]["root"])) for n in sub_names}
    colors = {n: plt.get_cmap("tab10")(i % 10) for i, n in enumerate(dict.fromkeys(done_names + sub_names))}
    n_k = max([len(v) for v in texts.values()] + [1])
    fig, axes = plt.subplots(len(exs), 1 + n_k, figsize=(5.2 * (1 + n_k), 3.3 * len(exs)), squeeze=False)
    for i, (kind, eid) in enumerate(exs.items()):
        e = eps[eid]
        for n in done_names:
            d = done[n].get(eid)
            if not d:
                continue
            f, how = RESCALE.get(n, (lambda v: v, ""))
            axes[i, 0].plot([t for t, _ in d["curve"]], [f(s) for _, s in d["curve"]], color=colors[n], lw=1.2,
                            label=f"{n} {how}".strip())
        for n in sub_names:
            sb = sub[n].get(eid)
            if not sb:
                continue
            for k in range(sb["S"].shape[1]):
                axes[i, 1 + k].plot(sb["times"], sb["S"][:, k], color=colors[n], lw=1.2, label=n)
        for ax in axes[i]:
            if e.get("success_frame") is not None:
                ax.axvline(e["success_frame"], color="k", ls="--", lw=0.8)
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel("frame", fontsize=7)
        for k, (name, text) in sorted(texts[eid].items()):
            if name in (e.get("sub_names") or []):
                axes[i, 1 + k].axvline(e["sub_ends"][e["sub_names"].index(name)], color="gray", ls=":", lw=1.2)
            axes[i, 1 + k].set_title(f"sub k={k}: {text}", fontsize=8)
        axes[i, 0].set_title(f"{kind}: {eid} - done", fontsize=8)
        if i == 0:
            axes[i, 0].legend(fontsize=6)
            if n_k:
                axes[i, 1].legend(fontsize=6)
    fig.tight_layout()
    p = f"{FIG}/example_curves.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p, exs


def rl_logs(n: str) -> list[dict]:
    p = f"{VB}/outputs/checkpoints/{n}/log_history.jsonl"
    if not os.path.exists(p):
        return []
    return [r for r in (json.loads(x) for x in open(p)) if "reward" in r]


def fig_rl() -> str | None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
    any_ = False
    for n in ("rl_base", "rl_sft"):
        rows = rl_logs(n)
        if not rows:
            continue
        xs = [r["step"] for r in rows]
        k = 10
        sm = lambda v: np.convolve(v, np.ones(k) / k, mode="valid") if len(v) >= k else np.array(v)  # noqa: E731
        axes[0].plot(xs[k - 1:] if len(xs) >= k else xs, sm([r["rewards/accuracy_reward/mean"] for r in rows]), label=n)
        axes[1].plot(xs[k - 1:] if len(xs) >= k else xs, sm([r["completions/mean_length"] for r in rows]), label=n)
        sw = jload(f"{VB}/outputs/sweeps/{n}/summary.json")
        if sw:
            st = sorted(sw["steps"], key=int)
            line, = axes[2].plot([int(s) for s in st], [sw["steps"][s]["auc_end"] for s in st], "o-", label=n)
            c = str(sw.get("chosen_step"))
            if c in sw["steps"]:
                axes[2].plot([int(c)], [sw["steps"][c]["auc_end"]], "*", ms=14, color=line.get_color())
        any_ = True
    if not any_:
        plt.close(fig)
        return None
    axes[0].set_title("train accuracy reward (10-step mean)")
    axes[1].set_title("answer length (tokens, 10-step mean)")
    axes[2].set_title("rollout val AUC_end per checkpoint (star: chosen)")
    for ax in axes:
        ax.set_xlabel("step")
        ax.legend(fontsize=7)
    fig.tight_layout()
    p = f"{FIG}/rl_curves.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------------------------------------------------
# methods

DESC = {
    "critic": "critic 主模型，最终进度读出（A）", "critic@head": "critic 主模型，成功概率头（A）",
    "critic_s2k": "critic 第 2,000 步的变体（A）", "value_dgac": "DGAC 价值，最终进度读出（A）",
    "value_dgac@head": "DGAC 价值，成功概率头（A）", "progress_reg": "进度回归（A）", "siglip_cos": "SigLIP 余弦（A）",
    "time": "t/T（A）", "zs_qwen3vl8b": "Qwen3-VL-8B-Instruct 零样本，只答模式（A）",
    "zs_qwen3vl8b_cot": "Qwen3-VL-8B-Instruct 零样本，推理模式（A）",
    "zs_gvl": "Qwen3-VL-8B-Instruct，GVL 式 16 帧进度（A，只作描述）", "zs_roboreward": "RoboReward-8B 零样本，1–5 分期望（A）",
    "zs_sole": "SOLE-R1-8B 零样本，进度 %（A）", "zs_robometer": "Robometer-4B 零样本，最后一帧成功概率（A）",
    "zs_robometer@progress": "Robometer-4B 进度头（A，只用来算 ρ）", "zs_qwen35_9b": "Qwen3.5-9B 零样本，只答模式（A）",
    "sft_demo": "SFT（LoRA），只用 HDF5 示范，只答模式（B）", "sft_x": "SFT（LoRA），示范 + gxllll 失败，只答模式（B）",
    "sft_s": "SFT（LoRA），示范 + 同来源新回合 + Minhao 续写，只答模式（B）",
    "rl_base": "GRPO（LoRA）从底座起，数据 s，推理模式（B）", "rl_sft": "GRPO（LoRA）从 sft_s 起，数据 s，推理模式（B）",
}


def desc(n: str) -> str:
    s = DESC.get(n, "")
    if n in ("rl_base", "rl_sft"):
        step = b_info(n)["chosen_step"]
        if step is not None:
            s += f"，选第 {step} 步"
    return s


def libero_seen() -> set[str]:
    """Methods whose training data contain LIBERO (A's evidence file): their unseen numbers are marked 可能见过."""
    d = jload(RM_DATA) or {}
    out = set()
    for name, v in (d.get("models") or {}).items():
        tr = v.get("training") or {}
        ds = v.get("dataset") or {}
        if v.get("model_card_mentions_libero") or tr.get("libero_train_sources") or ds.get("file_names_with_libero"):
            out.add(name)
            out.add(f"{name}@progress")
    return out


SEEN_LIBERO: set[str] = set()


def lab(n: str) -> str:
    return f"{n}（可能见过）" if n in SEEN_LIBERO else n


def critic_for_section6(ms: M, done_a: dict) -> str:
    """The critic readout that enters section 6: A's choice if DONE_A.json names it, else the one of critic (final
    progress) and critic@head (success head) with the higher rollout val AUC_end (GOAL.md 4.3)."""
    for k in ("critic_section6", "critic_for_section6", "critic_selected"):
        if isinstance(done_a.get(k), str) and ms.has(done_a[k]):
            return done_a[k]
    cands = [c for c in ("critic", "critic@head") if ms.has(c)]
    vals = {c: ms.get(c, "rollout", "val", "auc_end") for c in cands}
    vals = {c: v for c, v in vals.items() if v is not None}
    return max(vals, key=vals.get) if vals else (cands[0] if cands else "critic")


def vlm_methods(ms: M) -> list[str]:
    """Every VLM method of A and B for the 'best VLM' (GOAL.md 6): not zs_gvl, not the progress-head readout that
    DONE_A.json marks as only for rho."""
    return [n for n in ms.m if (n.startswith("zs_") or n in B_METHODS) and n not in VLM_EXCLUDED
            and not n.endswith("@progress") and ms.has(n)]


def best_by(ms: M, names, s, role, metric) -> str | None:
    vals = {n: ms.get(n, s, role, metric) for n in names}
    vals = {n: v for n, v in vals.items() if v is not None and v == v}
    return max(vals, key=vals.get) if vals else None


def source_cue(ms: M, n: str) -> tuple[str, float | None, list | None]:
    v = ms.get(n, "demo_gx", "test_unseen", "auc_first")
    c = ms.get(n, "demo_gx", "test_unseen", "auc_first", part="ci95")
    if v is None:
        return "无", None, None
    excl = c is not None and c[0] is not None and (c[0] > 0.5 or c[1] < 0.5)
    return ("有" if abs(v - 0.5) >= 0.1 and excl else "没有"), v, c


# ---------------------------------------------------------------------------------------------------------------------
# report

def build(ms: M, done_a: dict, chk: dict) -> str:
    global SEEN_LIBERO
    SEEN_LIBERO = libero_seen()
    put("libero_seen_methods", sorted(SEEN_LIBERO), rel(RM_DATA))
    crit = critic_for_section6(ms, done_a)
    crit_f1 = "critic"  # DONE_A.json selection_rules: boundaries are critic's own boundary readout
    names = [n for n in ms.m if ms.has(n) and n != "zs_gvl"]
    put("critic_for_section6", crit, "critic / critic@head by rollout val AUC_end (metrics files), DONE_A.json "
                                     "selection_rules.critic_for_section_6")
    for n in names:
        for s, metric in (("rollout", "auc_end"), ("demo_gx", "f1@10"), ("demo_gx", "auc_end"), ("branch", "auc_end")):
            put(f"{n}/{s}/val/{metric}", ms.get(n, s, "val", metric), ms.src(n))
        put(f"{n}/rollout/theta_done", ms.theta(n, "rollout").get("theta_done"), ms.src(n))
        put(f"{n}/subset_fraction", ms.m[n]["fraction"],
            "DONE_A.json subset_fraction" if ms.m[n]["owner"] == "A" else f"B/outputs/plans/{n}.json")
    vcv = done_a.get("vc_version") or {}
    resc = chk.get("b_rescore") or {}
    same = bool(resc) and all(v.get("identical_except_vc_version") for v in resc.values())
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
    yn = {True: "是", False: "否"}
    md = ["# VLM critic：零样本、SFT、GRPO 和 critic 在没见过的任务上的比较", "",
          f"脚本 `vlm_critic/B/code/scripts/make_report.py` 生成（{socket.gethostname()}，{now} UTC）。A 的方法和指标来自 "
          "`vlm_critic/A/DONE_A.json`，B 的来自 `vlm_critic/B/outputs/metrics_final/`；全部数字（含区间）和来源在 `numbers.json`。"
          "区间是按簇 bootstrap 1000 次的 95% 区间；两个方法的比较用同一组重采样（`vc.score.paired`，差 = 前者 − 后者）。", "",
          f"- vc 版本：`{vcv.get('tag')}`（{str(vcv.get('commit'))[:7]}，`DONE_A.json`；A 记下它的 vc 包和 vc_a_m2 相同："
          f"{yn.get(vcv.get('vc_package_identical_to_vc_a_m2'), '无')}）。`B/vc_code` 在这个提交上、没有本地改动："
          f"{yn[bool(chk.get('vc_code_at_done_a'))]}。",
          f"- A 的 {chk.get('a_metrics_files_checked')} 个指标文件的 sha256 和 `DONE_A.json` 记下的"
          + ("全部一致。" if not chk.get("a_metrics_sha256_mismatch") else f"不一致：{chk.get('a_metrics_sha256_mismatch')}。"),
          "- B 的 5 个模型的指标用这个版本重算（`scripts/score.py --m5`，只重算分数，不重跑推理）："
          + ("和 M4 用 vc_a_m2 算的 `B/outputs/metrics/` 相比，除版本号以外逐项相同。" if same else
             f"和 M4 的结果有差别：{json.dumps(resc, ensure_ascii=False)}。"),
          f"- 第 6 节的 critic 用 `{crit}`：按 rollout val 的 AUC_end 在两种读法里选（最终进度 "
          f"{fmt(ms.get('critic', 'rollout', 'val', 'auc_end'))}，成功概率头 {fmt(ms.get('critic@head', 'rollout', 'val', 'auc_end'))}）；"
          f"比边界 F1 时用 critic 自己的边界读出（`{crit_f1}`）。",
          f"- 训练数据含 LIBERO 的方法（A 的 `outputs/m3/reward_model_data.json`）：{'、'.join(sorted(SEEN_LIBERO)) or '没有'}，"
          "它们在没见过的任务上的数标“可能见过”。", ""]
    md += ["## 方法", "", "f 是 val 和 test_seen 按第 3.4 节缩小的回合比例，test_unseen 都是全部回合。", "",
           table([[lab(n), desc(n), frac_str(ms.m[n]["fraction"]), rel(ms.m[n]["path"])] for n in ms.m if ms.has(n)],
                 ["方法", "说明", "f", "指标文件"]), ""]
    # ---- overview tables
    for role, title in (("test_unseen", "没见过的任务（test_unseen）"), ("test_seen", "见过的任务（test_seen）")):
        rows = []
        for n in names:
            cells = [lab(n), ms.m[n]["owner"]]
            for s in SETS:
                for metric in ("auc_end", "auc_first", "f1@10", "rho"):
                    if s == "branch" and metric in ("f1@10", "rho"):
                        continue
                    v, c = ms.get(n, s, role, metric), ms.get(n, s, role, metric, part="ci95")
                    put(f"{n}/{s}/{role}/{metric}", v, ms.src(n), c)
                    cells.append(fmt(v, c))
            fr, fc = ms.get(n, "branch", role, "fork_rank"), ms.get(n, "branch", role, "fork_rank", part="ci95")
            put(f"{n}/branch/{role}/fork_rank", fr, ms.src(n), fc)
            cells.append(fmt(fr, fc))
            if role == "test_unseen":
                w = ms.wrong(n)
                cells.append(f"{fmt(w['fpr_wrong'], (w.get('ci95') or {}).get('fpr_wrong'))} / "
                             f"{fmt(w['fpr_other'], (w.get('ci95') or {}).get('fpr_other'))}" if w else "无")
            rows.append(cells)
        head = ["方法", "谁"] + [f"{s} {m}" for s in SETS for m in ("AUC_end", "AUC_first", "F1@10", "ρ")
                                if not (s == "branch" and m in ("F1@10", "ρ"))] + ["branch 分叉排序"]
        if role == "test_unseen":
            head.append("rollout FPR_wrong / 其余失败")
        md += [f"## 总表：{title}", "", table(rows, head), ""]
    md += ["`branch` 只有 `done` 查询，没有 F1 和 ρ；critic 和基线在 `branch` 上没有逐条续写的分数，引用的数见下面“branch 上的 critic”一节。"
           "`zs_gvl` 只作描述，不进表和第 6 节。", ""]
    # ---- main metric per held-out task
    rows = []
    for n in names:
        cells = [lab(n), fmt(ms.get(n, "rollout", "test_unseen", "auc_end"),
                             ms.get(n, "rollout", "test_unseen", "auc_end", part="ci95"))]
        for h in HELD:
            v, c = (ms.get(n, "rollout", "test_unseen", "auc_end", held=h),
                    ms.get(n, "rollout", "test_unseen", "auc_end", held=h, part="ci95"))
            put(f"{n}/rollout/test_unseen/auc_end/{h}", v, ms.src(n), c)
            cells.append(fmt(v, c))
        rows.append(cells)
    md += ["## 主指标的每个留出任务（rollout test_unseen AUC_end）", "", table(rows, ["方法", "合并"] + list(HELD)), ""]
    # ---- critic on branch: cited from critic's metrics.json (no per-continuation scores)
    cm = jload(CR_METRICS)
    if cm:
        rows = []
        for n in ("critic", "critic_s2k", "value_dgac", "progress_reg", "siglip_cos"):
            for split in ("unseen", "seen"):
                r = cm["methods"].get(n, {}).get(split, {})
                cells = [n, split]
                for k in ("minhao_auc_final_progress", "minhao_auc_success_head", "fork_rank"):
                    x = r.get(k)
                    put(f"cited/critic_metrics/{n}/{split}/{k}", x, "critic/outputs/eval/metrics.json")
                    cells.append(fmt(x["value"], x.get("ci95")) if x else "无")
                rows.append(cells)
        rows2 = []
        for n in names:
            v = ms.get(n, "branch", "test_unseen", "auc_end_any")
            if v is None:
                continue
            cells = [lab(n)]
            for role in ("test_unseen", "test_seen"):
                v, c = ms.get(n, "branch", role, "auc_end_any"), ms.get(n, "branch", role, "auc_end_any", part="ci95")
                put(f"{n}/branch/{role}/auc_end_any", v, ms.src(n), c)
                cells.append(fmt(v, c))
            rows2.append(cells)
        md += ["## branch 上的 critic（引用）", "",
               "critic 没有存逐条续写的分数，这里引用 `critic/outputs/eval/metrics.json`（第 1 节）的 `minhao_auc_*` 和 `fork_rank`，"
               "不做成对比较。它的 AUC 用的是续写的 `success_any` 标签（本报告 `branch` 的 AUC_end 用 `success_final`）；它的分叉排序看的是"
               "动作块（事前预测），本报告的分叉排序看的是续写的画面（事后）。unseen 是 S1、S2 的续写。", "",
               table(rows, ["方法", "划分", "AUC（最终进度）", "AUC（成功概率头）", "分叉排序（动作块）"]), "",
               "同样用 `success_any` 标签时 VLM 方法在 `branch` 上的 AUC_end（`auc_end_any`），供和上表对照：", "",
               table(rows2, ["方法", "unseen", "seen"]), ""]
    gv = ms.m.get("zs_gvl", {}).get("metrics")
    if gv:
        r1 = gv["sets"].get("demo_gx", {}).get("roles", {}).get("test_unseen", {})
        r2 = gv["sets"].get("rollout", {}).get("roles", {}).get("test_unseen", {})
        g1, g2 = r1.get("rho", {}), r2.get("auc_final_progress", {})
        put("zs_gvl/demo_gx/test_unseen/rho", g1.get("value"), ms.src("zs_gvl"), g1.get("ci95"))
        put("zs_gvl/rollout/test_unseen/auc_final_progress", g2.get("value"), ms.src("zs_gvl"), g2.get("ci95"))
        md += [f"`zs_gvl`（只作描述，不进第 6 节）：demo_gx unseen 示范上的 ρ {fmt(g1.get('value'), g1.get('ci95'))}，rollout unseen "
               f"最终进度的 AUC {fmt(g2.get('value'), g2.get('ci95'))}（`{ms.src('zs_gvl')}`）。", ""]
    # ---- section 6
    md += ["## 第 6 节的比较", "", "主指标：`rollout` test_unseen 的 AUC_end（4 个留出任务合并）。判定：差的绝对值 ≥ 0.05 且 95% 区间不含 0 为"
           "“高于/低于”；绝对值 < 0.02 且区间含 0 为“没有明显差别”；其余“不确定”。F1@10 用同样的阈值。标“补充”的比较不在第 6 节的规则里，"
           "只用来帮助回答第 0 节的问题。", ""]
    ans = {}
    # Q1
    zs_all = [n for n in ZS_DONE if ms.has(n)]
    zs_sub = [n for n in ZS_SUB if ms.has(n)]
    b1 = best_by(ms, zs_all, "rollout", "val", "auc_end")
    b1f = best_by(ms, zs_sub, "demo_gx", "val", "f1@10")
    put("q1/best_zero_shot_by_rollout_val_auc_end", b1, "derived: argmax of numbers.json <m>/rollout/val/auc_end over " + ", ".join(zs_all))
    put("q1/best_zero_shot_with_sub_by_demo_gx_val_f1@10", b1f, "derived: argmax of numbers.json <m>/demo_gx/val/f1@10 over " + ", ".join(zs_sub))
    q1 = [paired(ms, b1, crit, s, "test_unseen", "auc_end") for s in ("rollout", "demo_gx")]
    q1 += [paired(ms, b1f, crit_f1, s, "test_unseen", "f1@10") for s in ("demo_gx", "rollout")]
    b1x = best_by(ms, [n for n in zs_all if n not in SEEN_LIBERO], "rollout", "val", "auc_end")
    q1x = []
    if b1 in SEEN_LIBERO and b1x:
        put("q1/best_zero_shot_without_libero", b1x, "derived: argmax of numbers.json <m>/rollout/val/auc_end over zero-shot methods not in libero_seen_methods")
        q1x = [paired(ms, b1x, crit, s_, "test_unseen", "auc_end") for s_ in ("rollout", "demo_gx")]
    zs_vals = "，".join(f"{n} {fmt(ms.get(n, 'rollout', 'val', 'auc_end'))}" for n in zs_all)
    zs_f1 = "，".join(f"{n} {fmt(ms.get(n, 'demo_gx', 'val', 'f1@10'))}" for n in zs_sub)
    md += ["### 问题 1：零样本对 critic", "",
           f"- 零样本方法的 rollout val AUC_end：{zs_vals}；最高的是 `{lab(b1)}`。"
           + ("它的训练数据含 LIBERO，没见过的任务上的数标“可能见过”；另外按同样的规则在不含 LIBERO 的零样本方法里选一次"
              f"（`{b1x}`），作补充。" if q1x else ""),
           f"- 有 `sub` 的零样本方法的 demo_gx val F1@10：{zs_f1}；最高的是 `{b1f}`。", "",
           table([[f"{b1} − {crit}", "rollout unseen AUC_end", pstr(q1[0])],
                  [f"{b1} − {crit}", "demo_gx unseen AUC_end", pstr(q1[1])],
                  [f"{b1f} − {crit_f1}（边界读出）", "demo_gx unseen F1@10", pstr(q1[2])],
                  [f"{b1f} − {crit_f1}（边界读出）", "rollout unseen F1@10", pstr(q1[3])]]
                 + [[f"{b1x} − {crit}（补充）", f"{s_} unseen AUC_end", pstr(r)] for s_, r in zip(("rollout", "demo_gx"), q1x)],
                 ["比较", "指标", "差 [95% 区间]，结论"]), ""]
    ans[1] = (f"按主指标，rollout val 上最好的零样本方法 `{lab(b1)}` 对 critic（`{crit}`）：同来源的 rollout unseen 上{vq(q1[0])}"
              f"（AUC_end 差 {dstr(q1[0])}）；critic 原来的 demo_gx unseen（成功全是示范，失败全是 gxllll）上{vq(q1[1])}"
              f"（差 {dstr(q1[1])}）。边界 F1@10：`{b1f}` 对 critic（`{crit_f1}`）：demo_gx unseen 上{vq(q1[2])}（差 {dstr(q1[2])}），"
              f"rollout unseen 上{vq(q1[3])}（差 {dstr(q1[3])}；两者的 F1@10 是 {fmt(q1[3].get('value_a'))} 和 "
              f"{fmt(q1[3].get('value_b'))}）。")
    if q1x:
        ans[1] += (f"不算训练数据含 LIBERO 的 `{b1}`，最好的零样本方法 `{b1x}` 对 critic：rollout unseen 上{vq(q1x[0])}"
                   f"（差 {dstr(q1x[0])}），demo_gx unseen 上{vq(q1x[1])}（差 {dstr(q1x[1])}）。")
    if q1[0].get("verdict") == "高于" and q1[1].get("verdict") == "低于":
        ans[1] += "也就是说，在同来源的 rollout 上零样本方法好于 critic，在 critic 原来的 demo_gx 上不如 critic。"
    # Q2
    rows, cues = [], {}
    for n in names:
        cue, v, c = source_cue(ms, n)
        cues[n] = cue
        put(f"q2/{n}/source_cue", cue, ms.src(n))
        dg, ro = ms.get(n, "demo_gx", "test_unseen", "auc_end"), ms.get(n, "rollout", "test_unseen", "auc_end")
        ch = put(f"q2/{n}/rollout_minus_demo_gx_auc_end", None if dg is None or ro is None else ro - dg, ms.src(n))
        rows.append([lab(n), fmt(dg), fmt(ro), fmt(ch), fmt(v, c), cue,
                     fmt(ms.get(n, "rollout", "test_unseen", "auc_first"),
                         ms.get(n, "rollout", "test_unseen", "auc_first", part="ci95")),
                     fmt(ms.get(n, "branch", "test_unseen", "auc_end"))])
    prior, prior_c = None, None
    for n in names:
        if prior is None and ms.get(n, "rollout", "test_unseen", "init_prior_auc") is not None:
            prior = ms.get(n, "rollout", "test_unseen", "init_prior_auc")
            prior_c = ms.get(n, "rollout", "test_unseen", "init_prior_auc", part="ci95")
    put("q2/rollout_unseen_init_prior_auc", prior, "vc.score init_prior_auc (A/outputs/metrics/*.json)", prior_c)
    md += ["### 问题 2：来源混淆", "",
           "“有来源线索”：demo_gx unseen 上 |AUC_first − 0.5| ≥ 0.1 且 95% 区间不含 0.5。rollout 的第 0 帧在同一个（任务，初始状态）"
           f"的各条件下相同，它的 AUC_first 反映初始状态难不难，只作对照：初始状态先验的 AUC = {fmt(prior, prior_c)}。", "",
           table(rows, ["方法", "demo_gx unseen AUC_end", "rollout unseen AUC_end", "变化", "demo_gx unseen AUC_first",
                        "来源线索", "rollout unseen AUC_first", "branch unseen AUC_end"]), ""]
    with_cue = [n for n in names if cues[n] == "有"]
    ro_first = {n: ms.get(n, "rollout", "test_unseen", "auc_first") for n in names}
    ro_first = {n: v for n, v in ro_first.items() if v is not None}
    half_in = [n for n in ro_first if (c := ms.get(n, "rollout", "test_unseen", "auc_first", part="ci95"))
               and c[0] <= 0.5 <= c[1]]
    lo_n, hi_n = min(ro_first, key=ro_first.get), max(ro_first, key=ro_first.get)
    put("q2/n_methods", len(cues), "derived: count of numbers.json q2/<m>/source_cue")
    put("q2/n_with_source_cue", len(with_cue), "derived: count of numbers.json q2/<m>/source_cue == 有")
    put("q2/rollout_unseen_auc_first_min", ro_first[lo_n], ms.src(lo_n))
    put("q2/rollout_unseen_auc_first_max", ro_first[hi_n], ms.src(hi_n))
    put("q2/n_rollout_unseen_auc_first_ci_contains_half", len(half_in), "derived: count of numbers.json <m>/rollout/test_unseen/auc_first whose ci95 contains 0.5")
    best_vlm = best_by(ms, vlm_methods(ms), "rollout", "val", "auc_end")
    show = list(dict.fromkeys([crit, "critic", b1, best_vlm]))
    ans[2] = ("从 demo_gx unseen 换到同来源的 rollout unseen，AUC_end："
              + "，".join(f"`{n}` {fmt(ms.get(n, 'demo_gx', 'test_unseen', 'auc_end'))} → "
                         f"{fmt(ms.get(n, 'rollout', 'test_unseen', 'auc_end'))}" for n in show if ms.has(n))
              + "（全部方法见上表）。"
              f"{len(cues)} 个方法里 {len(with_cue)} 个在 demo_gx unseen 上只看第 0 帧就有来源线索（第 0 帧的 AUC 离 0.5 至少 0.1，区间不含 0.5）："
              + "、".join(f"`{n}`（{fmt(ms.get(n, 'demo_gx', 'test_unseen', 'auc_first'))}）" for n in with_cue)
              + f"；其余 {len(cues) - len(with_cue)} 个没有。rollout unseen 的第 0 帧：各方法的 AUC_first 在 {fmt(ro_first[lo_n])}"
              f"（`{lo_n}`）到 {fmt(ro_first[hi_n])}（`{hi_n}`）之间，{len(half_in)} 个方法的区间含 0.5；"
              + (f"都低于初始状态先验的 AUC {fmt(prior)}：没有方法的第 0 帧分数比“同一初始状态在其他条件下的成功率”更能区分成败。"
                 if prior is not None and ro_first[hi_n] < prior else f"初始状态先验的 AUC 是 {fmt(prior)}。"))
    # Q3
    q3 = [("sft_s", "zs_qwen3vl8b"), ("sft_s", "sft_demo"), ("sft_x", "sft_demo"), ("sft_s", "sft_x")]
    rows, res3 = [], {}
    for a, b in q3:
        r = paired(ms, a, b, "rollout", "test_unseen", "auc_end")
        rf = paired(ms, a, b, "rollout", "test_unseen", "f1@10")
        rd = paired(ms, a, b, "demo_gx", "test_unseen", "auc_end")
        rb = paired(ms, a, b, "branch", "test_unseen", "auc_end")
        res3[(a, b)] = r
        rows.append([f"{a} − {b}" + ("（补充）" if (a, b) == ("sft_s", "sft_x") else ""), pstr(r), pstr(rf), pstr(rd), pstr(rb)])
    md += ["### 问题 3：SFT", "", table(rows, ["比较", "rollout unseen AUC_end", "rollout unseen F1@10",
                                              "demo_gx unseen AUC_end", "branch unseen AUC_end"]), ""]
    r_sd, r_sz, r_xd, r_sx = (res3[("sft_s", "sft_demo")], res3[("sft_s", "zs_qwen3vl8b")], res3[("sft_x", "sft_demo")],
                              res3[("sft_s", "sft_x")])
    ans[3] = (f"`sft_s`（加入训练任务上同来源的成功和失败）的 rollout unseen AUC_end 是 {fmt(r_sd.get('value_a'))}。"
              f"它对只用示范的 `sft_demo`（{fmt(r_sd.get('value_b'))}）：{vq(r_sd)}，差 {dstr(r_sd)}；对零样本底座 "
              f"`zs_qwen3vl8b`（{fmt(r_sz.get('value_b'))}）：{vq(r_sz)}，差 {dstr(r_sz)}。`sft_x`（加入 gxllll 失败，"
              f"{fmt(r_xd.get('value_a'))}）对 `sft_demo`：{vq(r_xd)}，差 {dstr(r_xd)}。补充比较 `sft_s` 对 `sft_x`：{vq(r_sx)}，"
              f"差 {dstr(r_sx)}"
              + ("，同来源数据带来的提高比 gxllll 失败多。" if r_sx.get("verdict") == "高于" else "。")
              + "`sft_x` 在 demo_gx unseen 上 AUC_end "
              f"{fmt(ms.get('sft_x', 'demo_gx', 'test_unseen', 'auc_end'))}、AUC_first {fmt(ms.get('sft_x', 'demo_gx', 'test_unseen', 'auc_first'))}"
              f"（来源线索：{cues.get('sft_x')}）；只用示范的 `sft_demo` 在 rollout unseen 上的 AUC_end 是 "
              f"{fmt(ms.get('sft_demo', 'rollout', 'test_unseen', 'auc_end'))}"
              + ("，低于 0.5。" if (ms.get('sft_demo', 'rollout', 'test_unseen', 'auc_end') or 1) < 0.5 else "。"))
    # Q4
    half = [n for n in names if ms.m[n]["fraction"] is not None and ms.m[n]["fraction"] < 1]
    q4 = [("rl_base", "sft_s"), ("rl_sft", "sft_s"), ("rl_base", "zs_qwen3vl8b_cot"), ("rl_sft", "rl_base")]
    rows, res4 = [], {}
    for a, b in q4:
        r = paired(ms, a, b, "rollout", "test_unseen", "auc_end")
        rs = paired(ms, a, b, "rollout", "test_seen", "auc_end")
        res4[(a, b)] = (r, rs)
        rows.append([f"{a} − {b}" + ("（补充）" if (a, b) == ("rl_sft", "rl_base") else ""), pstr(r), pstr(rs),
                     str(rs.get("n_episodes", "无"))])
    gap = {}
    for n in ("sft_s", "rl_base", "rl_sft", "zs_qwen3vl8b_cot", "zs_qwen3vl8b", "sft_demo", "sft_x"):
        se, un = ms.get(n, "rollout", "test_seen", "auc_end"), ms.get(n, "rollout", "test_unseen", "auc_end")
        gap[n] = put(f"q4/gap/{n}", None if se is None or un is None else se - un, ms.src(n) if ms.has(n) else "无")
    md += ["### 问题 4：RL", "", table(rows, ["比较", "rollout unseen AUC_end", "rollout seen AUC_end", "seen 的回合数"]), "",
           "seen 的成对比较只用两边都有的回合（" + "、".join(f"`{n}`" for n in half)
           + " 的 val 和 test_seen 只做了一半回合，f = 1/2）。", "",
           table([[n, fmt(ms.get(n, 'rollout', 'test_seen', 'auc_end')), fmt(ms.get(n, 'rollout', 'test_unseen', 'auc_end')),
                   fmt(gap[n])] for n in gap if ms.has(n)], ["模型", "seen AUC_end", "unseen AUC_end", "差距 seen − unseen"]), ""]
    rl_better = []
    for a in ("rl_base", "rl_sft"):
        r, rs = res4[(a, "sft_s")]
        cond_un = r.get("verdict") == "高于"
        cond_seen = rs.get("verdict") == "没有明显差别" or (
            gap.get(a) is not None and gap.get("sft_s") is not None and gap["sft_s"] - gap[a] >= 0.05)
        if cond_un and cond_seen:
            rl_better.append(a)
    put("q4/rl_generalizes_better", rl_better, "GOAL.md 6 rule on numbers.json paired/<rl>-sft_s/rollout/test_unseen|test_seen/auc_end and q4/gap/*")
    red = put("q4/gap_reduction/rl_sft_vs_sft_s", None if gap.get("sft_s") is None or gap.get("rl_sft") is None
              else gap["sft_s"] - gap["rl_sft"], "derived: numbers.json q4/gap/sft_s - q4/gap/rl_sft")
    (rb_s, _), (rs_s, _), (rb_c, _), (rr, _) = (res4[q] for q in q4)
    ans[4] = (f"`rl_base`（从底座直接 GRPO）对 `sft_s`：{vq(rb_s)}（rollout unseen AUC_end 差 {dstr(rb_s)}）；"
              f"`rl_sft`（SFT 之后再 GRPO）对 `sft_s`：{vq(rs_s)}（差 {dstr(rs_s)}"
              + ("：区间不含 0，但不到 0.05）；" if rs_s.get("verdict") == "不确定" and rs_s.get("ci95") and
                 (rs_s["ci95"][0] > 0 or rs_s["ci95"][1] < 0) else "）；")
              + f"`rl_base` 对同样用推理提示的零样本 `zs_qwen3vl8b_cot`：{vq(rb_c)}（差 {dstr(rb_c)}）"
              + ("，RL 训练在推理提示之外带来的提高不到 0.05。" if rb_c.get("diff") is not None and abs(rb_c["diff"]) < 0.05 else "。")
              + f"从底座直接 RL 和 SFT 之后再 RL 比（补充）：`rl_sft` 对 `rl_base`：{vq(rr)}，差 {dstr(rr)}"
              + ("，SFT 之后再 RL 更好。" if rr.get("verdict") == "高于" else "。")
              + f"见过和没见过的差距（rollout test_seen − test_unseen 的 AUC_end）：`sft_s` {fmt(gap.get('sft_s'))}，"
              f"`rl_sft` {fmt(gap.get('rl_sft'))}，`rl_base` {fmt(gap.get('rl_base'))}；`rl_sft` 比 `sft_s` 小 {fmt(red)}"
              + ("，不到规则要求的 0.05" if red is not None and red < 0.05 else "") + "。按第 6 节的规则，“RL 泛化更好”"
              + ("成立：" + "、".join(rl_better) if rl_better else "不成立") + "。")
    # Q5
    rows, fooled, q5 = [], [], {}
    for n in names:
        w = ms.wrong(n)
        if not w:
            continue
        c = w.get("ci95") or {}
        d, dc = w.get("diff"), c.get("diff")
        f = d is not None and d >= 0.10 and dc is not None and (dc[0] > 0 or dc[1] < 0)
        if f:
            fooled.append(n)
        th = ms.theta(n, "rollout").get("theta_done")
        q5[n] = w
        put(f"q5/{n}", {"fpr_wrong": w.get("fpr_wrong"), "fpr_wrong_ci95": c.get("fpr_wrong"), "fpr_other": w.get("fpr_other"),
                        "fpr_other_ci95": c.get("fpr_other"), "diff": d, "diff_ci95": dc, "theta_done": th,
                        "n_wrong": w.get("n_wrong"), "n_other": w.get("n_other"), "fooled": f}, ms.src(n))
        rows.append([lab(n), fmt(w.get("fpr_wrong"), c.get("fpr_wrong")), fmt(w.get("fpr_other"), c.get("fpr_other")),
                     fmt(d, dc), fmt(th), "是" if f else "否"])
    nw = next((w.get("n_wrong") for w in q5.values() if w.get("n_wrong") is not None), None)
    no = next((w.get("n_other") for w in q5.values() if w.get("n_other") is not None), None)
    put("q5/n_wrong_object_failures", nw, "numbers.json q5/<m>.n_wrong (the same in every metrics file)")
    put("q5/n_other_failures", no, "numbers.json q5/<m>.n_other (the same in every metrics file)")
    md += ["### 问题 5：抓错物体", "",
           f"rollout test_unseen 的失败里，{nw} 条在结束时别的物体在目标区域（抓错物体），其余 {no} 条。θ_done 在 rollout val 上按"
           "平衡准确率选；FPR_wrong = 抓错物体的失败里最后一帧分数 ≥ θ_done 的比例。“会被抓错物体骗”：FPR_wrong 比其余失败高 10 个百分点"
           "以上且差的 95% 区间不含 0。", "",
           table(rows, ["方法", "FPR_wrong", "其余失败", "差", "θ_done", "会被骗"]), ""]
    b_fooled = [n for n in B_METHODS if n in fooled]
    not_fooled = [n for n in q5 if n not in fooled]
    best_b = min((n for n in B_METHODS if n in q5), key=lambda n: q5[n]["fpr_wrong"], default=None)
    ans[5] = (f"会。按规则，{len(q5)} 个方法里 {len(fooled)} 个“会被抓错物体骗”："
              + "、".join(f"`{n}`" for n in fooled) + f"，包括 B 的 {len(b_fooled)} 个模型。"
              + (f"B 里 FPR_wrong 最低的 `{best_b}`：抓错物体的失败里 {fmt(q5[best_b]['fpr_wrong'], (q5[best_b].get('ci95') or {}).get('fpr_wrong'))} "
                 f"被判成功，其余失败 {fmt(q5[best_b]['fpr_other'], (q5[best_b].get('ci95') or {}).get('fpr_other'))}。" if best_b else "")
              + "没被判“会被骗”的："
              + "、".join(f"`{n}`（{fmt(q5[n]['fpr_wrong'])} / {fmt(q5[n]['fpr_other'])}，θ_done {fmt(ms.theta(n, 'rollout').get('theta_done'))}）"
                         for n in not_fooled)
              + "（FPR_wrong / 其余失败）"
              + ("，它们的 FPR_wrong 都不高于其余失败" if all(q5[n]["diff"] <= 0 for n in not_fooled) else "")
              + "".join(f"；{'、'.join(f'`{n}`' for n in grp)} {txt}" for grp, txt in (
                  ([n for n in not_fooled if q5[n]["fpr_wrong"] <= 0.1 and q5[n]["fpr_other"] <= 0.1],
                   "几乎把所有失败都判成没完成（两项都 ≤ 0.1），这项判断对它们说明不了什么"),
                  ([n for n in not_fooled if q5[n]["fpr_wrong"] >= 0.9 and q5[n]["fpr_other"] >= 0.9],
                   "几乎把所有失败都判成完成（两项都 ≥ 0.9）")) if grp)
              + "。")
    # Q6
    rows, ok6, all6 = [], [], {}
    for n in names:
        f1, a = ms.get(n, "demo_gx", "test_unseen", "f1@10"), ms.get(n, "rollout", "test_unseen", "auc_end")
        if f1 is None or a is None:
            continue
        ok = f1 >= 0.7 and a >= 0.8
        all6[n] = (f1, a)
        if ok:
            ok6.append(n)
        put(f"q6/{n}", {"demo_gx_unseen_f1@10": f1, "rollout_unseen_auc_end": a, "meets_E1.3": ok}, ms.src(n))
        rows.append([lab(n), fmt(f1), fmt(a), "是" if ok else "否"])
    md += ["### 问题 6：计划 E1.3 的标准", "", "没见过的任务上 demo_gx F1@10 ≥ 0.7 且 rollout AUC_end ≥ 0.8（点估计）。", "",
           table(rows, ["方法", "demo_gx unseen F1@10", "rollout unseen AUC_end", "达标"]), ""]
    zs6 = {n: v for n, v in all6.items() if n.startswith("zs_")}
    zbest = max(zs6, key=lambda n: zs6[n][0]) if zs6 else None
    ans[6] = ("能，" if ok6 else "不能。") + (
        "达到的方法：" + "，".join(f"`{n}`（F1@10 {fmt(all6[n][0])}，AUC_end {fmt(all6[n][1])}）" for n in ok6) + "；" if ok6 else "") + (
        f"critic 是 F1@10 {fmt(all6['critic'][0])}、AUC_end {fmt(all6['critic'][1])}，没有达到" if "critic" in all6 else "") + (
        f"；零样本方法的 F1@10 最高只有 {fmt(zs6[zbest][0])}（`{zbest}`）" if zbest else "") + "。" + (
        "达标的方法里有来源线索的：" + "、".join(f"`{n}`" for n in ok6 if cues.get(n) == "有") + "。"
        if any(cues.get(n) == "有" for n in ok6) else "")
    # overall
    put("overall/best_vlm_by_rollout_val_auc_end", best_vlm, "derived: argmax of numbers.json <m>/rollout/val/auc_end over " + ", ".join(vlm_methods(ms)))
    rc = paired(ms, best_vlm, crit, "rollout", "test_unseen", "auc_end") if best_vlm else {"verdict": "无"}
    a_un = ms.get(best_vlm, "rollout", "test_unseen", "auc_end") if best_vlm else None
    cue = cues.get(best_vlm, "无")
    if rc.get("verdict") == "高于" and a_un is not None and a_un >= 0.8 and cue == "没有":
        concl = "VLM 当 critic 在没见过的任务上明显好于 critic，值得接进 A、B"
    elif rc.get("verdict") == "高于":
        concl = "比 critic 好，但还不够用，或者有来源线索"
    elif rc.get("verdict") in ("没有明显差别", "低于"):
        concl = "在这个数据量下，VLM 没带来好处"
    else:
        concl = "不确定"
    put("overall/conclusion", concl, "GOAL.md 6 table on numbers.json paired/<best>-<critic>/rollout/test_unseen/auc_end, "
        "<best>/rollout/test_unseen/auc_end and q2/<best>/source_cue")
    vl_vals = "，".join(f"{n} {fmt(ms.get(n, 'rollout', 'val', 'auc_end'))}" for n in vlm_methods(ms))
    md += ["## 总结论", "",
           f"“最好的 VLM”在 A 和 B 的全部 VLM 方法里（不含 zs_gvl）按 rollout val 的 AUC_end 选：{vl_vals}。最高的是 `{best_vlm}`。"
           f"它对 `{crit}`：rollout unseen AUC_end 差 {pstr(rc)}；它自己的 rollout unseen AUC_end {fmt(a_un)}（≥ 0.8："
           f"{'是' if a_un is not None and a_un >= 0.8 else '否'}）；demo_gx unseen 上的来源线索：{cue}（AUC_first "
           f"{fmt(ms.get(best_vlm, 'demo_gx', 'test_unseen', 'auc_first'), ms.get(best_vlm, 'demo_gx', 'test_unseen', 'auc_first', part='ci95'))}）。"
           "按第 6 节的表取第一条符合的：", "", f"**结论：{concl}。**", ""]
    md += ["## 逐条回答第 0 节的问题", ""] + [f"{i}. {ans[i]}" for i in range(1, 7)] + [""]
    # ---- figures
    p_roc = fig_roc(ms, [n for n in names if ms.get(n, "rollout", "test_unseen", "auc_end") is not None])
    md += ["## 图", "", f"![ROC](figures/{os.path.basename(p_roc)})", "",
           "每个方法在 rollout test_unseen 上最后一帧 `done` 分数的 ROC（图例里是 AUC_end）。虚线是 A 的基线，细实线是 A 的零样本方法，粗实线是 B 的模型。",
           ""]
    done_names = [n for n in dict.fromkeys([crit, b1, "zs_qwen3vl8b", *B_METHODS]) if n and ms.has(n)]
    sub_names = [n for n in ("zs_qwen3vl8b", *B_METHODS) if ms.has(n) and ms.get(n, "rollout", "test_unseen", "f1@10") is not None]
    p_cur, exs = fig_curves(ms, done_names, sub_names)
    for k, e in exs.items():
        put(f"figures/example_episode/{k}", e, "vc.queries rollout_test_unseen_sub (first in id order, O1 first)")
    md += [f"![曲线](figures/{os.path.basename(p_cur)})", "",
           "rollout test_unseen 的三条回合：sub 子集里按回合编号取 O1 的第一条成功、第一条普通失败和第一条抓错物体的失败（"
           + "，".join(f"{k} `{e}`" for k, e in exs.items()) + "）。左列是 `done` 分数（"
           + "、".join(f"{lab(n)}" for n in done_names) + "；分数不在 0–1 的按图例里的式子换算，只为画在同一张图上）；右边各列是对参照示范"
           "第 k 个子任务的 `sub` 分数（" + "、".join(sub_names) + "）。黑色虚线是成功帧，灰色点线是这条回合自己同名子任务的结束帧。", ""]
    p_rl = fig_rl()
    if p_rl:
        md += [f"![RL](figures/{os.path.basename(p_rl)})", "",
               "rl_base、rl_sft 每步的训练准确率奖励和回答长度（10 步平均，`B/outputs/checkpoints/<模型>/log_history.jsonl`），"
               "以及每 50 步检查点的 rollout val AUC_end（`B/outputs/sweeps/<模型>/summary.json`），星号是选中的检查点。", ""]
    # ---- limitations
    fr = {}
    for n in ("rl_base", "rl_sft"):
        rows_ = rl_logs(n)
        fr[n] = put(f"rl/{n}/format_reward_mean", float(np.mean([r["rewards/format_reward/mean"] for r in rows_])) if rows_ else None,
                    f"B/outputs/checkpoints/{n}/log_history.jsonl")
        bi = b_info(n)
        put(f"rl/{n}/chosen_step", bi["chosen_step"], f"B/outputs/sweeps/{n}/summary.json")
        put(f"rl/{n}/val_auc_end_at_chosen_step", bi["val_auc_end_at_step"], f"B/outputs/sweeps/{n}/summary.json")
        put(f"rl/{n}/val_mean_tokens_at_chosen_step", bi["val_mean_tokens_at_step"], f"B/outputs/sweeps/{n}/summary.json")
    md += ["## 局限", "",
           "- 每个模型只训了一次（一个 seed）。",
           "- 新回合只来自 B 侧三个策略（b32、b36、b0）和 36 个训练任务；rollout 的 unseen 只有 S1、S2、O1、O2 四个任务。",
           "- `rl_*` 用推理模式而 `sft_*` 用只答模式；RL 的作用和推理提示的作用只能用 `zs_qwen3vl8b_cot` 部分分开。只答模式训出来的 SFT 模型"
           f"在推理提示下几乎不写 `<answer>`，`rl_sft` 从这样的起点开始；它选中的第 {b_info('rl_sft')['chosen_step']} 步在 val 上平均只回答 "
           f"{fmt(b_info('rl_sft')['val_mean_tokens_at_step'], nd=1)} 个 token（`<answer>yes|no</answer>`），不写推理。",
           f"- GRPO 的格式奖励（0.1 分）在 400 步里的平均值：rl_base {fmt(fr.get('rl_base'), nd=6)}，rl_sft {fmt(fr.get('rl_sft'), nd=6)}"
           "（底座不写 `<think>`），所以奖励实际上只有答对的 1 分。",
           "- " + "、".join(f"`{n}`" for n in half) + " 的 val 和 test_seen 按第 3.4 节的规则只做了一半回合（f = 1/2），test_unseen 是全部；"
           "它们的 seen 数和差距基于一半回合。",
           "- Robometer-4B 的训练集含 LIBERO（包括 S1、S2、O1、O2 所在的 Spatial、Object 套件），它在没见过的任务上的数标“可能见过”。",
           "- critic 在 `branch` 上只能引用（`success_any` 标签；分叉排序用的是动作块），不做成对比较。",
           "- Minhao 的分叉续写用的是另一个渲染器（机械臂颜色不同）。", ""]
    # ---- fixes after results
    ch = b_changes_after_tests()
    put("fixes/b_code_changes_after_first_test_run", ch, "git -C B/code log --since <first M4 test run>; git status")
    if ch:
        line = (f"- B：第一次跑测试是 {ch['first_test_run_utc']} UTC（`B/{ch['log']}`）。之后 `B/code` 里改过的文件："
                + ("、".join(f"`{f}`" for f in ch["files"]) or "没有")
                + ("（提交 " + "、".join(c["commit"] for c in ch["commits"]) + "）" if ch["commits"] else "")
                + (f"，未提交的改动：{'、'.join(ch['uncommitted'])}" if ch["uncommitted"] else "") + "。"
                + ("这些都是报告脚本，推理、读出、打分和训练的代码在看到测试结果以后没有改过。" if ch["report_scripts_only"] else
                   "其中有报告脚本以外的文件，见 `numbers.json` 的 `fixes/b_code_changes_after_first_test_run`。")
                + ("每个模型的 10 个测试查询文件都只跑了一次（`B/outputs/predictions/<模型>/run_*.meta.json`）。"
                   if ch["each_test_file_once"] else "有的测试查询文件跑了不止一次，见 `numbers.json`。"))
    else:
        line = "- B：没有找到测试运行的日志。"
    md += ["## 看到结果以后改过的东西", "", line, "- A：修过的问题见 `vlm_critic/A/outputs/report/REPORT_A.md` 第 8 节。", ""]
    return "\n".join(md) + "\n"


# ---------------------------------------------------------------------------------------------------------------------

def _numbers(x, out: set) -> None:
    if isinstance(x, bool) or x is None:
        return
    if isinstance(x, (int, float)):
        if x == x:
            out.add(f"{x:.3f}")
            out.add(f"{x:.1f}")
            out.add(f"{x:.6f}")
        return
    if isinstance(x, dict):
        for v in x.values():
            _numbers(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _numbers(v, out)


def check_traceable(md: str) -> dict:
    """Every decimal number with 3 or 6 decimals in the report (the fmt output) is a stored value or interval end."""
    known: set[str] = set()
    for v in NUM.values():
        _numbers(v.get("value"), known)
        _numbers(v.get("ci95"), known)
    found = re.findall(r"(?<![\w.])-?\d+\.(?:\d{6}|\d{3})(?![\d])", md)
    bad = sorted({x for x in found if x not in known})
    return {"decimals_in_report": len(found), "distinct": len(set(found)), "untraceable": bad,
            "note": "numbers with 1-2 decimals in the text are the GOAL.md 6 rule constants (0.05, 0.02, 0.1, 0.7, 0.8, 0.5)"}


def inline(md: str) -> str:
    def rep(m):
        p = os.path.join(REP, m.group(2))
        if not os.path.exists(p):
            return m.group(0)
        b = base64.b64encode(open(p, "rb").read()).decode()
        return f"![{m.group(1)}](data:image/png;base64,{b})"

    return re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.png)\)", rep, md)


def main() -> None:
    from vcb import guard

    guard.install("m5" if REAL_RUN else "test")
    os.makedirs(FIG, exist_ok=True)
    done_a = jload(DONE_A_PATH)
    if done_a is None:
        raise SystemExit("no DONE_A.json yet")
    chk = input_checks(done_a)
    put("checks/inputs", chk, "git -C B/vc_code; sha256 of A's metrics files vs DONE_A.json; B/outputs/metrics vs "
                              "B/outputs/metrics_final")
    if REAL_RUN and not (chk["vc_code_at_done_a"] and not chk["a_metrics_sha256_mismatch"] and chk["b_final_at_done_a_tag"]):
        raise SystemExit(f"input checks failed: {json.dumps(chk, indent=1)}")
    ms = M(done_a)
    md = build(ms, done_a, chk)
    tr = check_traceable(md)
    NUM["_check_traceable"] = {"value": tr, "source": "make_report.check_traceable on REPORT.md"}
    open(f"{REP}/REPORT.md", "w").write(md)
    open(f"{REP}/REPORT_inline.md", "w").write(inline(md))
    json.dump(NUM, open(f"{REP}/numbers.json", "w"), indent=1, default=str, ensure_ascii=False)
    print(f"{REP}/REPORT.md, {len(NUM)} numbers; traceability: {json.dumps(tr, ensure_ascii=False)}")
    if REAL_RUN and tr["untraceable"]:
        raise SystemExit(f"untraceable numbers in REPORT.md: {tr['untraceable']}")


if __name__ == "__main__":
    sys.exit(main())
