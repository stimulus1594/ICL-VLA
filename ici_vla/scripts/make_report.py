"""M5 report (GOAL.md 6, 7): outputs/report/REPORT.md, REPORT_inline.md (figures inlined as base64), numbers.json and
figures/*.png, generated from the result files only. VLM environment (matplotlib; transformers for the prompt example):

  source env.sh; envs/vlm/bin/python scripts/make_report.py

Inputs, all read only:
  - our cells outputs/eval/<model>/<library>/<planner>/<suite>/task_XX.json (+ task_XX.layout.json) and their check
    outputs/report/cells_check_m4.json; the VLA-0 check (outputs/eval/vla0/none/none, cells_check_vla0.json,
    outputs/m1/vla0_hub_results.json);
  - outputs/m1 (pipeline check, planner tuning, throughput, prompt tokens, $LR check), outputs/retriever/rounds.json,
    outputs/policy/<r1|r2|r3>/train_log.jsonl and step_<S>/ici_vla_train.json, outputs/m3 (val, thresholds, freeze);
  - data/ (splits, segments, micro-demos, names, stats) for the data section and the prompt example;
  - the existing models' trial files of GOAL.md 6 (B0, B36, B32, CF*, A40, in other projects' directories).
A missing cell is shown as "—" and a comparison that needs it is marked incomplete, so the script also runs before M4
is complete. The rules of GOAL.md 6 are fixed below (verdict, question 1 bands, question 4 table) and were written
before the test cells ran.
"""

from __future__ import annotations

import base64
import collections
import json
import math
import pathlib
import re
import statistics
import subprocess
import sys

import numpy as np

IV = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ici_vla")
sys.path.insert(0, str(IV))
ZW = IV.parent
OUT = IV / "outputs"
REP = OUT / "report"
FIG = REP / "figures"
DATA = IV / "data"

from iv.consts import HELD_OUT, SUITES  # noqa: E402
from iv.tasks import libero_of  # noqa: E402

HELD_ORDER = ("S1", "S2", "O1", "O2")
HELD = {v[0]: (v[1], v[2], k) for k, v in HELD_OUT.items()}  # key -> (suite, task_id, task_index)
SUITE_NAME = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "Long"}
PAPER = {  # GOAL.md 1.1 (ICI-VLA v1 tables 1 and 2), 1.2 (VLA-0's own paper); success rate %
    "ICI-VLA（论文）": (98.5, 98.7, 98.0, 96.8, 97.7),
    "VLA-0 w/ Naive ICL（论文）": (72.8, 76.5, 73.1, 63.5, 71.5),
    "VLA-0（ICI-VLA 表 1 引用）": (98.2, 96.3, 97.5, 86.1, 94.5),
    "VLA-0（VLA-0 论文，每任务 50 次）": (97.0, 97.8, 96.2, 87.6, 94.7),
}
EXISTING = {  # GOAL.md 1.3 / 6: per-trial result files of the existing models (read only)
    "B0": (ZW / "relayout/outputs/eval/b0h/none", "π0.5，只给指令，36 个训练任务"),
    "B36": (ZW / "pi0_check/B/outputs/eval/b36/29999/true", "π0，只给指令，36 个训练任务"),
    "B32": (ZW / "pi0_check/B/outputs/eval/b32/29999/true", "π0，只给指令，32 个训练任务"),
    "CF*": (ZW / "layout_test/outputs/eval/cf_a2/none", "我们的方法，给一条示范"),
    "A40": (ZW / "pi0_check/A/outputs/eval/a40/29999/true", "π0，训练里见过这 4 个任务"),
}
# our conditions: label -> (model, library, planner, task set, figure label)
COND = {
    "R1": ("r1", "none", "none", "train", "R1"),
    "R2": ("r2", "train", "vlm", "train", "R2"),
    "R3": ("r3", "train", "vlm", "train", "R3"),
    "R1（留出）": ("r1", "none", "none", "held", "R1"),
    "R3-L0": ("r3", "L0", "vlm", "held", "R3-L0"),
    "R3-L1": ("r3", "L1", "vlm", "held", "R3-L1"),
    "R3-L_all": ("r3", "L_all", "vlm", "held", "R3-Lall"),
    "R2-L1": ("r2", "L1", "vlm", "held", "R2-L1"),
    "R2-L_all": ("r2", "L_all", "vlm", "held", "R2-Lall"),
    "R3-L1 真值": ("r3", "L1", "gt", "held", "R3-L1-GT"),
    "R3-L_all 真值": ("r3", "L_all", "gt", "held", "R3-Lall-GT"),
}
HELD_CONDS = [k for k, v in COND.items() if v[3] == "held"]
CUT_ORDER = ("R2-L_all", "R3-L_all 真值", "R3-L_all")  # GOAL.md 4.4: the cells cut first


# ----------------------------------------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p (binomial test of b against Bin(b + c, 1/2))."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def verdict(diff_pp: float, p: float) -> str:
    """GOAL.md 6: higher / lower: |difference| >= 10 percentage points and p < 0.01; no clear difference:
    |difference| < 5 points and p >= 0.05; otherwise undecided."""
    if diff_pp >= 10 and p < 0.01:
        return "高于"
    if diff_pp <= -10 and p < 0.01:
        return "低于"
    if abs(diff_pp) < 5 and p >= 0.05:
        return "没有明显差别"
    return "不确定"


def q1_band(mean_pct: float) -> str:
    """GOAL.md 6, question 1: >= 95 consistent with the paper, 90-95 close to it, < 90 not reproduced."""
    if mean_pct >= 95:
        return "和论文一致"
    if mean_pct >= 90:
        return "接近论文"
    return "没有复现"


def pct(k: int, n: int) -> float:
    return 100.0 * k / n if n else float("nan")


def fmt_p(p: float) -> str:
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"


def fmt_rate(k: int, n: int, ci: bool = False) -> str:
    if not n:
        return "—"
    s = f"{k}/{n}（{pct(k, n):.1f}%"
    if ci:
        lo, hi = wilson(k, n)
        s += f"，[{100 * lo:.1f}, {100 * hi:.1f}]"
    return s + "）"


# ----------------------------------------------------------------------------------------------- loading
def rel(p) -> str:
    p = pathlib.Path(p)
    try:
        return "$IV/" + str(p.relative_to(IV))
    except ValueError:
        return "$ZW/" + str(p.relative_to(ZW))


def load_cell(path: pathlib.Path) -> dict | None:
    if not path.exists():
        return None
    d = json.load(open(path))
    lay = path.with_name(path.stem + ".layout.json")
    d["_path"] = path
    d["_layout"] = json.load(open(lay)) if lay.exists() else None
    return d


def our_path(model: str, library: str, planner: str, suite: str, tid: int) -> pathlib.Path:
    return OUT / "eval" / model / library / planner / suite / f"task_{tid:02d}.json"


def tasks_of(which: str, splits: dict) -> list[tuple[str, int]]:
    if which == "train":
        return [libero_of(t) for t in splits["train_tasks"]]
    return [HELD[k][:2] for k in HELD_ORDER]


class Condition:
    """The cells of one condition: {(suite, task_id): cell}; trials {(suite, task_id, init_state): success}."""

    def __init__(self, label: str, cells: dict, expected: list[tuple[str, int]], n_expected: int):
        self.label, self.cells, self.expected, self.n_expected = label, cells, expected, n_expected
        self.trials = {(s, t, tr["init_state"]): bool(tr["success"])
                       for (s, t), c in cells.items() for tr in c["trials"]}

    def k_n(self, tasks=None) -> tuple[int, int]:
        ks = [(s, t) for (s, t) in self.cells if tasks is None or (s, t) in tasks]
        return (sum(self.cells[x]["num_success"] for x in ks), sum(self.cells[x]["num_trials"] for x in ks))

    def task(self, s: str, t: int):
        c = self.cells.get((s, t))
        return None if c is None else (c["num_success"], c["num_trials"])

    @property
    def complete(self) -> bool:
        return all(x in self.cells and self.cells[x]["num_trials"] == self.n_expected for x in self.expected)


def load_conditions(splits: dict) -> dict[str, Condition]:
    out = {}
    for label, (m, lib, pl, which, _) in COND.items():
        exp = tasks_of(which, splits)
        cells = {}
        for s, t in exp:
            c = load_cell(our_path(m, lib, pl, s, t))
            if c is not None:
                cells[(s, t)] = c
        out[label] = Condition(label, cells, exp, 10 if which == "train" else 50)
    for label, (root, _) in EXISTING.items():
        exp = tasks_of("held", splits)
        cells = {}
        for s, t in exp:
            c = load_cell(root / s / f"task_{t:02d}.json")
            if c is not None:
                cells[(s, t)] = c
        out[label] = Condition(label, cells, exp, 50)
    return out


def compare(a: Condition, b: Condition) -> dict | None:
    keys = sorted(set(a.trials) & set(b.trials))
    if not keys:
        return None
    ka = sum(a.trials[x] for x in keys)
    kb = sum(b.trials[x] for x in keys)
    a_only = sum(a.trials[x] and not b.trials[x] for x in keys)
    b_only = sum(b.trials[x] and not a.trials[x] for x in keys)
    p = mcnemar(a_only, b_only)
    d = 100.0 * (ka - kb) / len(keys)
    return {"a": a.label, "b": b.label, "n": len(keys), "k_a": ka, "k_b": kb, "rate_a": pct(ka, len(keys)),
            "rate_b": pct(kb, len(keys)), "diff_pp": d, "a_only": a_only, "b_only": b_only, "p": p,
            "verdict": verdict(d, p), "complete": a.complete and b.complete}


# ----------------------------------------------------------------------------------------------- per-query records
def queries(cell: dict):
    for tr in cell["trials"]:
        for q in tr.get("retrieval") or []:
            yield tr, q


def query_stats(cell: dict) -> dict:
    ti = (cell.get("demo") or {}).get("task_index")
    n_q = rep = n_ret = 0
    reasons = collections.Counter()
    conf, from_task, demos, q_any = [], 0, 0, 0
    for _, q in queries(cell):
        n_q += 1
        rep += bool(q.get("repaired"))
        if q.get("retrieved_now"):
            n_ret += 1
            reasons.update(q.get("retrieve_reason") or [])
        if q.get("confidence") is not None:
            conf.append(q["confidence"])
        r = q.get("retrieved") or []
        demos += len(r)
        k = sum(d["task_index"] == ti for d in r)
        from_task += k
        q_any += k > 0
    return {"task_index": ti, "queries": n_q, "repaired": rep, "retrievals": n_ret, "reasons": dict(reasons),
            "confidence_mean": statistics.mean(conf) if conf else None, "confidence_sum": sum(conf),
            "confidence_n": len(conf), "demos": demos, "demos_from_task": from_task,
            "queries_with_task_demo": q_any}


# ----------------------------------------------------------------------------------------------- first close
BASKET = "basket_1"
NO_CLOSE = "(no close)"
OBJ_CN = {"milk_1": "牛奶", "tomato_sauce_1": "番茄酱罐", "butter_1": "黄油", "cream_cheese_1": "奶油奶酪",
          "bbq_sauce_1": "烧烤酱", "orange_juice_1": "橙汁", "chocolate_pudding_1": "巧克力布丁", "ketchup_1": "番茄酱瓶",
          "alphabet_soup_1": "字母汤", "salad_dressing_1": "沙拉酱", BASKET: "篮子", NO_CLOSE: "没合夹爪",
          "akita_black_bowl_1": "目标碗", "akita_black_bowl_2": "另一个碗", "cookies_1": "饼干盒", "plate_1": "盘子",
          "glazed_rim_porcelain_ramekin_1": "小烤碗"}


def fate(cell: dict) -> dict | None:
    """Per cell (from task_XX.layout.json): the nearest object at the first gripper close (the basket not counted;
    no close separate), the lifted objects (max lift > 5 cm) and the objects whose goal predicate became true."""
    L = cell.get("_layout")
    if not L:
        return None
    near, lifted, goal = collections.Counter(), collections.Counter(), collections.Counter()
    target = None
    for t in L["trials"]:
        target = t.get("target", target)
        fc = t.get("first_close")
        if fc is None:
            near[NO_CLOSE] += 1
        else:
            d = {k: v for k, v in fc["dist_objects_now"].items() if k != BASKET}
            near[min(d, key=d.get)] += 1
        lifted.update(t.get("lifted") or [])
        goal.update(k for k, g in (t.get("goal_predicates") or {}).items() if g.get("first_step") is not None)
    return {"n": len(L["trials"]), "target": target, "nearest": dict(near.most_common()),
            "lifted": dict(lifted.most_common()), "goal_true": dict(goal.most_common())}


def show_counts(d: dict) -> str:
    return "，".join(f"{OBJ_CN.get(k, k)} {v}" for k, v in d.items()) or "—"


def first_close_steps(root: pathlib.Path) -> list:
    """The policy step of the first gripper close of every trial under root (<suite>/task_XX.layout.json); None if
    the gripper never closed."""
    out = []
    for f in sorted(root.glob("*/task_*.layout.json")):
        for t in json.load(open(f))["trials"]:
            fc = t.get("first_close")
            out.append(None if fc is None else int(fc["step"]))
    return out


# ----------------------------------------------------------------------------------------------- figures
def figures_setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    return plt


def fig_train(plt, conds: dict, path: pathlib.Path, train_tasks) -> None:
    labels = ["Spatial", "Object", "Goal", "Long", "Mean"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4))
    series = []
    for lab in ("R1", "R2", "R3"):
        c = conds[lab]
        vals = []
        for s in SUITES:
            k, n = c.k_n([t for t in train_tasks if t[0] == s])
            vals.append(pct(k, n) if n else np.nan)
        vals.append(np.nanmean(vals[:4]) if not all(np.isnan(vals[:4])) else np.nan)
        series.append((lab, vals))
    paper = [("ICI-VLA (paper)", PAPER["ICI-VLA（论文）"]), ("Naive ICL (paper)", PAPER["VLA-0 w/ Naive ICL（论文）"])]
    w = 0.16
    for i, (lab, vals) in enumerate(series):
        ax.bar(x + (i - 2) * w, vals, w, label=lab)
    for i, (lab, vals) in enumerate(paper):
        ax.bar(x + (i + 1) * w, vals, w, label=lab, hatch="//", alpha=0.5)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("success rate (%)")
    ax.set_title("Training tasks (36 tasks x init states 0-9)")
    ax.legend(fontsize=8, ncol=5, loc="upper center")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_held(plt, conds: dict, path: pathlib.Path) -> None:
    labs = [k for k in HELD_CONDS] + list(EXISTING)
    names = [COND[k][4] if k in COND else k for k in labs]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    x = np.arange(len(labs))
    w = 0.18
    for i, key in enumerate(HELD_ORDER):
        s, t, _ = HELD[key]
        vals = []
        for lab in labs:
            r = conds[lab].task(s, t)
            vals.append(pct(*r) if r else np.nan)
        ax.bar(x + (i - 1.5) * w, vals, w, label=key)
    tot = []
    for lab in labs:
        k, n = conds[lab].k_n()
        tot.append(pct(k, n) if n else np.nan)
    ax.plot(x, tot, "k_", markersize=22, mew=2, label="all 4 tasks")
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("success rate (%)")
    ax.set_title("Held-out tasks (init states 0-49)")
    ax.legend(fontsize=8, ncol=5)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_sources(plt, conds: dict, path: pathlib.Path) -> None:
    labs = [k for k in HELD_CONDS if COND[k][0] != "r1"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(labs))
    w = 0.2
    for i, key in enumerate(HELD_ORDER):
        s, t, _ = HELD[key]
        vals = []
        for lab in labs:
            c = conds[lab].cells.get((s, t))
            st = query_stats(c) if c else None
            vals.append(100.0 * st["demos_from_task"] / st["demos"] if st and st["demos"] else np.nan)
        ax.bar(x + (i - 1.5) * w, vals, w, label=key)
    ax.set_xticks(x, [COND[k][4] for k in labs])
    ax.set_ylim(0, 105)
    ax.set_ylabel("retrieved demos from the task (%)")
    ax.set_title("Held-out tasks: share of the in-context demos (3 per query) that come from the task itself")
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def timeline_cases(conds: dict) -> list[tuple[str, str, int]]:
    out = []
    for lab in ("R3-L1", "R3-L1 真值", "R3-L_all"):
        for key in ("S1", "O1"):
            s, t, _ = HELD[key]
            if (s, t) in conds[lab].cells:
                out.append((lab, key, 0))
    return out


def fig_timelines(plt, conds: dict, path: pathlib.Path) -> list[dict]:
    cases = timeline_cases(conds)
    rows = []
    if not cases:
        return rows
    fig, axes = plt.subplots(len(cases), 1, figsize=(11, 1.9 * len(cases)), squeeze=False)
    for ax, (lab, key, trial) in zip(axes[:, 0], cases):
        s, t, ti = HELD[key]
        cell = conds[lab].cells[(s, t)]
        tr = cell["trials"][trial]
        qs = tr.get("retrieval") or []
        xs = [q.get("t", q.get("step", 0)) for q in qs]
        ptr = [q.get("pointer", 0) for q in qs]
        ax.step(xs, ptr, where="post", color="k", lw=1)
        for j, q in enumerate(qs):
            for r, d in enumerate(q.get("retrieved") or []):
                col = "tab:green" if d["task_index"] == ti else "tab:red"
                ax.scatter(xs[j], -0.9 - 0.35 * r, s=14, color=col, marker="s")
            if q.get("retrieved_now"):
                ax.axvline(xs[j], color="tab:blue", lw=0.5, alpha=0.5)
        plan = next((q["plan"] for q in qs if q.get("plan")), None) or []
        top = max([len(plan) - 1] + ptr)
        ax.set_yticks(range(top + 1))
        if plan:  # the T_sub of every pointer position (the plan sent with the episode's first query)
            ax.set_yticklabels([f"{j}: {p[:38]}" for j, p in enumerate(plan)] + [str(j) for j in range(len(plan), top + 1)])
        ax.set_ylim(-2.0, top + 0.5)
        ax.set_title(f"{COND[lab][4]} {key} init {tr['init_state']}: {'success' if tr['success'] else 'failure'} "
                     f"({tr['steps']} steps); line: subtask pointer; squares: the 3 demos (green: this task, red: "
                     f"other tasks); blue: retrieval", fontsize=7)
        ax.tick_params(labelsize=7)
        rows.append({"label": lab, "key": key, "init_state": tr["init_state"], "success": tr["success"],
                     "queries": [{"step": q.get("t"), "t_sub": q.get("t_sub"), "pointer": q.get("pointer"),
                                  "demo_tasks": [d["task_index"] for d in q.get("retrieved") or []],
                                  "retrieved_now": q.get("retrieved_now"), "reason": q.get("retrieve_reason"),
                                  "confidence": q.get("confidence")} for q in qs]})
    axes[-1, 0].set_xlabel("policy step of the query")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return rows


def fig_loss(plt, runs: dict, path: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for name, recs in runs.items():
        if not recs:
            continue
        st = np.asarray([r["step"] for r in recs])
        lo = np.asarray([r["loss"] for r in recs])
        k = 50
        sm = np.convolve(lo, np.ones(k) / k, mode="valid") if len(lo) >= k else lo
        ax.plot(st[len(st) - len(sm):], sm, label=f"{name.upper()} (moving mean of {k} steps)")
    ax.set_xlabel("step")
    ax.set_ylabel("token cross-entropy")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.set_title("Policy training loss (target action tokens that are not masked, and <|im_end|>)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- the prompt example
def prompt_example() -> str:
    """A complete R3 training sample (policy-split query 0's retrieved demos) in Qwen3-VL's chat template, the
    images as their placeholder tokens (49 <|image_pad|> each)."""
    from transformers import AutoProcessor

    from iv import prompts
    from iv.policy_data import Corpus, build_messages, set_pixels

    c = Corpus()
    q = c.policy_queries()
    top3 = np.load(DATA / "retrieval" / "policy_top3.npy")
    i = 0
    ep, f = (int(x) for x in q[i])
    msgs, _ = build_messages(c, "r3", ep, f, top3[i])
    proc = AutoProcessor.from_pretrained(IV / "models" / "Qwen3-VL-4B-Instruct")
    set_pixels(proc, 224 * 224)
    chat = proc.apply_chat_template(prompts.strip_images(msgs), tokenize=False)
    head = (f"# policy-split query 0: episode {ep}, frame {f}; demos {', '.join(str(int(x)) for x in top3[i])} "
            f"(micro-demo ids). Each <|vision_start|><|image_pad|><|vision_end|> becomes 49 visual tokens of a "
            f"224x224 image in the processor.\n")
    return head + chat


# ----------------------------------------------------------------------------------------------- main
def git(*args) -> str:
    r = subprocess.run(["git", "-C", str(IV), *args], capture_output=True, text=True)
    return r.stdout.strip()


def jload(p, default=None):
    p = pathlib.Path(p)
    return json.load(open(p)) if p.exists() else default


def main() -> None:
    splits = json.load(open(DATA / "splits.json"))
    train_tasks = tasks_of("train", splits)
    conds = load_conditions(splits)
    plt = figures_setup()
    num: dict = {"conditions": {}, "comparisons": {}, "sources": {}}
    L: list[str] = []
    w = L.append

    # -- numbers per condition
    for lab, c in conds.items():
        per_task = {f"{s}/{t}": {"success": cc["num_success"], "trials": cc["num_trials"], "file": rel(cc["_path"])}
                    for (s, t), cc in sorted(c.cells.items())}
        k, n = c.k_n()
        num["conditions"][lab] = {"success": k, "trials": n, "complete": c.complete, "tasks": per_task}

    # ============================================================== header
    S = None
    tl = {}
    for run in ("r3", "r1", "r2"):
        f = OUT / "policy" / run / "train_log.jsonl"
        tl[run] = [json.loads(x) for x in open(f)] if f.exists() else []
    meta = {}
    for run in ("r3", "r1", "r2"):
        ds = sorted((OUT / "policy" / run).glob("step_*/ici_vla_train.json"), key=lambda p: int(p.parent.name[5:]))
        if ds:
            meta[run] = json.load(open(ds[-1]))
            S = meta[run]["steps"]
    freeze = jload(OUT / "m3" / "freeze.json", {})
    val = jload(OUT / "m3" / "val_summary.json", {})
    w("# ICI-VLA 复现和没见过的任务（LIBERO，r5hcz）")
    w("")
    w(f"由 `scripts/make_report.py` 生成（代码版本 `{git('describe', '--tags', '--always', '--dirty')}`）。任务书 `$IV/GOAL.md`，执行记录 "
      f"`$IV/PROGRESS.md`。`$IV=/high_perf_store3/users/fuhu/zero-wam/ici_vla`，`$ZW=/high_perf_store3/users/fuhu/zero-wam`。"
      "成功次数后面括号里是成功率和 Wilson 95% 区间；比较都是同一批（任务，初始状态）配对的双侧精确 McNemar。"
      "数字的出处写在各处：`$IV/outputs/` 下的结果文件、`$IV/data/`（本任务 M1 建的数据）、任务书第 1 节列的论文和已有结果；"
      "报告里的数也都写进了 `$IV/outputs/report/numbers.json`。")
    w("")

    # ============================================================== results first: the answers
    answers = []  # filled below, written into section 0 at the end
    ans_at = len(L)
    w("")

    # ============================================================== 1. implementation
    w("## 1. 实现")
    w("")
    w("### 1.1 和论文不同、或论文没写而由我们定的做法")
    w("")
    thr_txt = "—"
    if val:
        thr_txt = "；".join(f"{m.upper()} {val[m]['threshold']:.3g}（val 上 {100 * val[m]['frac_below_0_65']:.0f}% 的查询低于 0.65）"
                           for m in ("r3", "r2") if m in val and "threshold" in val[m])
    passes = {r: (meta[r]["passes"] if r in meta else None) for r in ("r1", "r2", "r3")}
    pass_txt = "，".join(f"{r.upper()} {passes[r]:.3f} 遍" for r in ("r3", "r2", "r1") if passes[r] is not None) or "—"
    rows = [
        ("示范库", "LIBERO、RoboTwin 2.0、真机约 11,200 条轨迹，约 139,659 段微示范",
         "只有 LIBERO：36 个训练任务的建库回合（每任务第 0–9 条，360 条）切出的 2,640 段；留出任务测试时再放进 L1（第 0 条）或 L_all（全部）", "GOAL 3.1、`data/microdemos.json`"),
        ("轨迹在 5 个划分之间怎么分（论文没写）", "只说互不重叠",
         "每个训练任务按 `episode_index` 排序：第 0–9 条建库，10–14 检索器训练，15–16 离线 val，其余策略训练；留出任务只在测试时进库", "GOAL 3.1、`data/splits.json`"),
        ("子任务切分（论文没写）", "Qwen3-VL 启发式切分",
         "按夹爪指令开合切段，短于 5 帧的段并掉；每段的指令由 Qwen3-VL-8B-Instruct 零样本生成（提示词版本 3，只在 40 条训练任务回合上调过）", "`iv/dataset.py`、`iv/segment_names.py`、`data/segments.json`、`data/subtask_names.json`"),
        ("图像分辨率（论文没写）", "—", "俯视和腕部各 224×224（`resize_with_pad`），处理器 min = max pixels = 224²，每张 49 个视觉 token；策略、检索器、规划器相同", "GOAL 3.2、`outputs/m1/prompt_tokens.json`"),
        ("动作离散化（论文没写）", "照 VLA-0 写成数字文本",
         "照 VLA-0：每维按训练数据（训练任务的策略训练 + 建库，207,681 帧）的最小、最大值线性映射到 0–1000 取整；我们另外截断到 0–1000（状态和别的划分会出界）", "`iv/text.py`、`data/stats.json`"),
        ("语义候选池", "在整个库里按余弦取 64 个", "限定在锚点自己任务的库里按余弦取 64 个（每个任务的库只有约 73 段）", "GOAL 4.1"),
        ("检索器的轮数", "5 轮", "第 2 轮挖出的正例只有 1.6% 变了（< 5%），按规则停，用第 1 轮的编码器", "`outputs/retriever/rounds.json`"),
        ("检索器的其他设置", "InfoNCE τ 0.07，全局 batch 128", "相同；另定 AdamW lr 1e-5、每轮把锚点过 2 遍、第 1 轮预热 5 步、梯度裁剪 1.0", "`iv/train_retriever.py`"),
        ("Target Action Masking 的比例（论文没写）", "随机遮掉目标里的一些位置",
         "每个样本从 [0, 0.5] 均匀抽一个比例，遮掉目标动作 token 里这个比例的位置（换成 `[MASK]`，loss 不算这些位置）；R1 用同样的遮挡", "GOAL 4.2、`iv/policy_data.py`"),
        ("策略训练的步数、batch（论文没写）", "AdamW，wd 0.01，峰值 2e-5，线性 warmup + cosine",
         f"同样的优化器；全局 batch 64，S = {S if S else '—'} 步（R3 测速后按 20 小时定），warmup 3%；相当于 {pass_txt}", "GOAL 4.4、`outputs/policy/*/step_*/ici_vla_train.json`"),
        ("不看示范的基线", "VLA-0：Qwen2.5-VL-3B，64 遍，batch 192，lr 5e-6，horizon 8 + ensemble",
         "R1：Qwen3-VL-4B，和 R3 相同的配方和步数，k = 25，不做 ensemble；训练数据是建库 + 策略训练（它没有库）", "GOAL 4.2"),
        ("检索器的输入和池化", "⟨T, T_sub, O, Z⟩，不含动作", "照模型卡的参考实现：system 是我们写的检索指令，user 是 [俯视图, 腕部图, “Task / Subtask / State 8 个整数”]，取最后一个有效 token 的隐状态，L2 归一化", "`iv/retriever.py`"),
        ("Recall@K 的真值（论文没写）", "—", "离线 val 的每段：库里子任务键（任务，第几个子任务）相同的段中 25 步末端位置 DTW 最小的那一段；检索范围是训练任务的整个库，真值不随编码器变", "GOAL 4.1"),
        ("训练时怎么检索（论文没写）", "—",
         "策略训练划分的每一帧都用冻结的 RD-Encoder 按它自己的 ⟨T, T_sub（这一帧所在段的名字）, 画面, 状态⟩ 从训练任务的库里取前 3 段（146,036 个查询），所以训练时示范和当前相位总是对得上；评测时按下面“什么时候检索”沿用", "`iv/retrieve_policy.py`、`data/retrieval/policy_top3.npy`"),
        ("`[MASK]` 和 loss（论文没写）", "只对没被换掉的位置算 loss",
         "`[MASK]` 是加进分词器的一个新 token（id 151669，在原词表矩阵的空余行里）；loss 是全局 batch 里所有没遮的目标 token（和助手的 `<|im_end|>`）的平均交叉熵", "`iv/policy_data.py`、`iv/train_policy.py`"),
        ("提示的格式", "系统指令、3 段示范、当前查询", "系统提示照 VLA-0 的写法改成 25 步、7 维、0–1000，R2 / R3 加一句说明示范；每段示范和查询写成“Task / Subtask / 两张图 / State / Actions”，完整例子见第 2 节", "`iv/prompts.py`"),
        ("每次执行几步再重新查询（论文没写）", "k = 25", "执行完整的 25 步再查下一次；贪心解码，只允许数字、空格和 `<|im_end|>`（VLA-0 的 NumberSpaceOnlyProcessor）", "GOAL 4.3、`iv/server.py`"),
        ("读出", "—", "取前 175 个整数，截到 0–1000；不够 175 个时缺的步用最后一个完整的步补齐（记为修补）；`max_new_tokens` = 890（预期长度 684.4 的 1.3 倍）", "`iv/text.py`、`data/text_lengths.json`"),
        ("置信度和阈值（论文没写怎么算）", "低于 0.65 时重新检索",
         f"置信度 = 生成的数字 token 概率的平均；阈值按 GOAL 4.3 的规则在各模型自己的闭环 val 上定：{thr_txt}", "`outputs/m3/val_summary.json`"),
        ("什么时候检索", "置信度低时重新检索", "每个回合的第一次查询、T_sub 变了、上一次的置信度低于阈值；其余时候沿用上一次的 3 段", "GOAL 4.3"),
        ("视觉规划器（论文没写）", "把指令拆成子任务、按画面判断完成",
         "Qwen3-VL-8B-Instruct 零样本；子任务列表：库里有这个任务的示范时用它第 0 条示范的子任务指令，没有时（L0）由规划器拆解指令；每次查询前看“这个子任务开始时的俯视图 + 现在的俯视和腕部图”判断完成（提示词在训练任务的离线 val 上选，贪心准确率 0.696）", "`iv/planner.py`、`outputs/m1/planner_tune.json`"),
        ("真值规划器（论文没有）", "—", "只用于问题 5：仿真器里任务物体被抓住（且夹爪指令为合）时从“接近”进到“搬运”，放开或目标谓词为真时进到“放下之后”", "`iv/gt_planner.py`"),
        ("评测", "每任务 10 次", "训练任务初始状态 0–9（每任务 10 次），留出任务 0–49；我们的评测循环 + layout_eval（不扰动）+ 纹理颜色修正，seed 7", "GOAL 1.3、5"),
        ("硬件", "8 × A100 80 GB", "8 × H20（97,871 MiB），驱动 535.261.03", "`logs/m0/gpus.txt`、`outputs/m0/render_check.json`"),
    ]
    w("| 项目 | 论文 | 我们 | 出处 |")
    w("|---|---|---|---|")
    for r in rows:
        w("| " + " | ".join(x.replace("|", "\\|") for x in r) + " |")
    w("")
    w("### 1.2 版本和环境")
    w("")
    w(f"- 代码：`$IV` 的 tag：{', '.join(git('tag').split()) or '—'}；冻结（`iv_m3`）的提交 {freeze.get('commit', '—')}。"
      "克隆：`pb_code` = `$PB/code` 的 `pc_b_m1`（c000691）+ 分支 `ici_vla` 上把旧 shared 路径换成 `$SH`；`layout_lib` = `$LT` 的 `layout_m1`（5d22a59）；"
      "`pa` = `$PA` 的 149cd9c；`third_party/vla0` = NVlabs/vla0 b78db19。")
    w("- 模型（hf-mirror，逐个文件对镜像核对过 sha256 / git blob）：Qwen3-VL-4B-Instruct ebb281e，Qwen3-VL-Embedding-2B 9f2f7e7，Qwen3-VL-8B-Instruct 0c351dd，ankgoyal/vla0-libero 6c62a51（`$IV/models/*/VERIFY.json`）。")
    w("- 环境：VLM 环境 Python 3.11.18、torch 2.10.0+cu128、vllm 0.19.1、transformers 5.5.4（`$IV/logs/m0/pip_freeze_vlm.txt`）；VLA-0 环境 torch 2.7.1、transformers 4.51.3；评测客户端 `$ZW/conda_envs/openpi`（只用不改）。")
    w("")
    w("### 1.3 预算")
    w("")
    if tl.get("r3"):
        w("| 模型 | 训练查询 | 步数 | 遍数 | 每步（中位数，s） | 合计（h） | 最后 100 步的平均 loss |")
        w("|---|---|---|---|---|---|---|")
        for run in ("r3", "r1", "r2"):
            recs = tl[run]
            if not recs:
                w(f"| {run.upper()} | — | — | — | — | — | — |")
                continue
            m = meta.get(run, {})
            secs = [r["seconds"] for r in recs]
            w(f"| {run.upper()} | {m.get('queries', 0):,} | {len(recs)} / {m.get('steps', S)} | "
              f"{m.get('passes', float('nan')):.3f} | {statistics.median(secs):.2f} | {sum(secs) / 3600:.1f} | "
              f"{statistics.mean(r['loss'] for r in recs[-100:]):.4f} |")
            num.setdefault("training", {})[run] = {"steps_logged": len(recs), "median_s_per_step": statistics.median(secs),
                                                   "hours": sum(secs) / 3600, "meta": m,
                                                   "loss_last100": statistics.mean(r["loss"] for r in recs[-100:]),
                                                   "nonfinite": sum(not math.isfinite(r["loss"]) for r in recs),
                                                   "file": rel(OUT / "policy" / run / "train_log.jsonl")}
        w("")
        w("测速（GOAL 4.4）：R3 micro-batch 8、50 步，中位数 15.6 s/步（`$IV/outputs/policy/speed_r3/train_log.jsonl`）；20 小时 ÷ 15.6 s = 4,615 步，取 S = 4000。"
          "第 S/2 和第 S 步各存一个检查点，测试只用第 S 步。")
        w("")
    if freeze:
        w("### 1.4 冻结（tag `iv_m3`）")
        w("")
        sums = freeze.get("sha256", {})
        code = sorted(k for k in sums if k.startswith("code/"))
        tree = __import__("hashlib").sha256("".join(f"{k} {sums[k]}\n" for k in code).encode()).hexdigest()
        w(f"`$IV/outputs/m3/freeze.json`：提交 {freeze.get('commit')}，S = {freeze.get('steps')}，阈值 "
          f"{json.dumps(freeze.get('thresholds'))}，规划器提示词版本 {freeze.get('planner_version')}。受版本管理的 {len(code)} 个代码文件"
          f"逐个记在 freeze.json 里（把“路径 sha256”逐行排好再取 sha256：`{tree}`）；其余文件：")
        w("")
        w("| 文件 | sha256 |")
        w("|---|---|")
        for k in sorted(k for k in sums if not k.startswith("code/")):
            w(f"| `{k}` | `{sums[k]}` |")
        w("")
        w("提示词的 sha256：" + "，".join(f"{k} `{v[:16]}…`" for k, v in freeze.get("prompts_sha256", {}).items()) + "。")
        w("")

    # ============================================================== 2. data
    w("## 2. 数据")
    w("")
    demos = json.load(open(DATA / "microdemos.json"))
    ix = json.load(open(DATA / "index" / "episodes.json"))
    eplen = {e["episode_index"]: e["length"] for e in ix["episodes"]}
    split_eps = collections.defaultdict(list)
    for t, d in splits["tasks"].items():
        if d["role"] == "train":
            for s in ("library", "retriever", "val", "policy"):
                split_eps[s] += d[s]
        else:
            split_eps["held_out"] += d["L_all"]
    md_count = collections.Counter(d["split"] for d in demos)
    w("| 划分 | 回合 | 帧 | 微示范（25 步） |")
    w("|---|---|---|---|")
    names = {"library": "建库", "retriever": "检索器训练（锚点）", "val": "离线 val", "policy": "策略训练",
             "held_out": "留出任务（测试时的 L1 / L_all）"}
    num["data"] = {}
    for s in ("library", "retriever", "val", "policy", "held_out"):
        n_ep, n_fr = len(split_eps[s]), sum(eplen[e] for e in split_eps[s])
        w(f"| {names[s]} | {n_ep} | {n_fr:,} | {md_count[s]:,} |")
        num["data"][s] = {"episodes": n_ep, "frames": n_fr, "microdemos": md_count[s]}
    w("")
    w("出处：`$IV/data/splits.json`、`$IV/data/index/episodes.json`、`$IV/data/microdemos.json`。留出任务的 L1 是每个任务按 "
      "`episode_index` 排的第 0 条。")
    w("")
    segs = json.load(open(DATA / "segments.json"))
    nseg = collections.Counter(len(v["segments"]) for v in segs.values())
    w("**子任务切分**：按夹爪指令的开合切段，短于 5 帧的段并掉；每条回合的段数："
      + "，".join(f"{k} 段 {v} 条" for k, v in sorted(nseg.items())) + "（`$IV/data/segments.json`）。每段的指令由 "
      "Qwen3-VL-8B-Instruct 生成（`$IV/data/subtask_names.json`）。目检图（每个套件随机 5 条训练任务回合，每段的首尾帧和指令）：")
    w("")
    for s in SUITES:
        if (FIG / f"segments_{s}.png").exists():
            w(f"![segments {s}](figures/segments_{s}.png)")
            w("")
    num["data"]["segments_per_episode"] = dict(sorted(nseg.items()))
    try:
        ex = prompt_example()
        (REP / "prompt_example.txt").write_text(ex)
        w("**一个完整的提示例子**（R3 的训练样本：3 段检索到的示范 + 当前查询 + 目标；`$IV/outputs/report/prompt_example.txt`）：")
        w("")
        w("```")
        w(ex)
        w("```")
        w("")
    except Exception as e:  # noqa: BLE001
        w(f"（提示例子没生成：{e!r}）")
        w("")

    # ============================================================== 3. retriever
    w("## 3. 检索器（RD-Encoder）")
    w("")
    rr = jload(OUT / "retriever" / "rounds.json")
    if rr:
        w("| 轮 | 挖掘和测 Recall 用的编码器 | Recall@1 | Recall@5 | 正例变化的锚点 | 同键负例不足 15 个的锚点 | 池里没有同键段的锚点 |")
        w("|---|---|---|---|---|---|---|")
        for r in rr["rounds"]:
            pc = "—" if r.get("positive_changed") is None else f"{100 * r['positive_changed']:.1f}%"
            enc = {"raw": "原始 Qwen3-VL-Embedding-2B"}.get(r["encoder"], r["encoder"].replace("round_", "第 ") + " 轮之后" if r["encoder"].startswith("round_") else r["encoder"])
            w(f"| {r['round']} | {enc} | {100 * r['val']['recall@1']:.1f} | {100 * r['val']['recall@5']:.1f} | {pc} | "
              f"{r['anchors_short_of_15_same_key_negs']} | {r['anchors_without_same_key_in_pool']} |")
        c = rr["config"]
        w("")
        w(f"锚点 {c['anchors']:,} 段，库 {c['library']:,} 段，离线 val {c['val']} 段（其中 {c['val_with_gt']} 段在库里有同子任务键的段，Recall 只算这些）。"
          f"最终的编码器：`{rr['final_encoder']}`。论文在 RoboTwin 上是原始 27.8 / 52.4 → 5 轮后 70.8 / 90.1。出处 `$IV/outputs/retriever/rounds.json`。")
        w("")
        num["retriever"] = rr

    # ============================================================== 4. training
    w("## 4. 训练")
    w("")
    if any(tl.values()):
        fig_loss(plt, tl, FIG / "loss.png")
        w("![loss](figures/loss.png)")
        w("")
    if val:
        w("**闭环 val**（8 个训练任务 × 初始状态 40–44，共 40 次；`$IV/outputs/m3/val_summary.json`）：")
        w("")
        w("| 模型 | 成功 | 查询 | 修补 | 低于 0.65 的查询 | 置信度中位数 | 定下的阈值 |")
        w("|---|---|---|---|---|---|---|")
        for m in ("r3", "r1", "r2"):
            v = val.get(m)
            if not v:
                continue
            extra = ("—", "—", "—")
            if "threshold" in v:
                extra = (f"{100 * v['frac_below_0_65']:.1f}%", f"{v['median_confidence']:.3f}", f"{v['threshold']:.3g}")
            w(f"| {m.upper()} | {fmt_rate(v['success'], v['trials'])} | {v['queries']} | {v['repaired_queries']} | "
              + " | ".join(extra) + " |")
        w("")
        w("阈值规则（GOAL 4.3，M4 之前定）：val 上低于 0.65 的查询占 10%–90% 就用 0.65，否则用 val 上置信度的中位数；对 R2、R3 各自的 val 分别用。"
          "val 跑的时候阈值是 0.65。")
        w("")
        vt = sorted({k for m in val.values() for k in m.get("tasks", {})})
        w("逐个任务（每格初始状态 40–44）：")
        w("")
        w("| 模型 | " + " | ".join(k.replace("libero_", "") for k in vt) + " | 合计 |")
        w("|---|" + "---|" * (len(vt) + 1))
        for m in ("r3", "r1", "r2"):
            v = val.get(m)
            if v:
                w(f"| {m.upper()} | " + " | ".join(f"{v['tasks'][k]['success']}/{v['tasks'][k]['trials']}" if k in v["tasks"] else "—"
                                                    for k in vt) + f" | {v['success']}/{v['trials']} |")
        w("")
        fcs = {}
        for m in ("r3", "r1", "r2"):
            lib, pl = ("none", "none") if m == "r1" else ("train", "vlm")
            st = first_close_steps(OUT / "val" / m / lib / pl)
            if st:
                closed = [x for x in st if x is not None]
                fcs[m] = {"trials": len(st), "closed": len(closed), "at_chunk_start": sum(x % 25 == 0 for x in closed),
                          "median_step": statistics.median(closed) if closed else None}
        if fcs:
            w("第一次合夹爪的时刻（val 的 `task_XX.layout.json`；“块的开头”= 第 25 的倍数步，即一次查询返回的 25 步动作的第一步）："
              + "；".join(f"{m.upper()} {v['closed']}/{v['trials']} 次合过夹爪，其中 {v['at_chunk_start']} 次在块的开头，中位数第 {v['median_step']:g} 步"
                         for m, v in fcs.items()) + "。")
            w("")
        num["val"] = val
        num["val_first_close"] = fcs
        r3v = val.get("r3")
        if r3v and r3v["trials"] and r3v["success"] / r3v["trials"] < 0.6:
            w(f"**第 9 节的门槛**：R3 的闭环 val {r3v['success']}/{r3v['trials']} 低于 60%（任务书第 9 节：“模型没训好，留出任务上的结论没有意义”，先报告再问要不要继续 M4）。"
              "12-09 报告以后，用户 12-10 选了第一个选项：照原计划继续（R1、R2 训完，阈值按规则定，冻结，跑完 M4，报告照实写）。"
              "所以下面训练任务和留出任务上的结果，都来自一个在训练任务的 val 上就只有这个成功率的 R3。")
            w("")
        dg = []
        for name, label in (("gt_r25", "真值规划器（其余同 val）"), ("gt_r8", "真值规划器 + 每次执行 8 步"),
                            ("vlm_rr", "VLM 规划器 + 每次查询都重新检索（阈值设成 1.01）"),
                            ("gt_rr", "真值规划器 + 每次查询都重新检索（阈值设成 1.01）")):
            files = [f for f in sorted((OUT / "diag" / name / "r3" / "train").glob("*/*/task_*.json"))
                     if not f.name.endswith(".layout.json")]
            if files:
                rs = [json.load(open(f)) for f in files]
                dg.append((label, sum(r["num_success"] for r in rs), sum(r["num_trials"] for r in rs), rel(OUT / "diag" / name)))
        fits = {m: jload(OUT / "m3" / f"offline_fit_{m}.json") for m in ("r3", "r1", "r2")}
        fits = {m: v for m, v in fits.items() if v}
        if dg or fits:
            w("**诊断**（R3 的 val 之后做的，只为解释，不用于任何选择；初始状态和 val 相同，不碰测试用的 0–9、0–49）：")
            w("")
            for label, k, n, where in dg:
                w(f"- R3 + {label}，同样的 40 次：{k}/{n}（`{where}`）。")
            if fits:
                w("- 离线拟合（`scripts/offline_fit.py`）：随机 96 个策略训练样本（seed 0），用训练时的提示贪心生成，和目标比（刻度 0–1000）：")
                w("")
                w("| | xyz + 转角的平均绝对误差 | 第一步的误差 | 夹爪的开合对的比例 | 文件 |")
                w("|---|---|---|---|---|")
                for m, v in fits.items():
                    x = v["policy"]
                    w(f"| {m.upper()} | {x['mae_bins_xyz_rot']:.1f} | {x['mae_first_step_xyz_rot']:.1f} | {100 * x['gripper_sign_match']:.1f}% | `{rel(OUT / 'm3' / f'offline_fit_{m}.json')}` |")
                b = next(iter(fits.values()))
                for key, label in (("copy_first_demo", "照抄检索到的第一段示范"), ("repeat_target_first_action", "把目标的第一步重复 25 次")):
                    x = b[key]
                    w(f"| {label} | {x['mae_bins_xyz_rot']:.1f} | {x['mae_first_step_xyz_rot']:.1f} | {100 * x['gripper_sign_match']:.1f}% | 同上 |")
                w("")
                if "r1" in fits and "r3" in fits and val.get("r1") and val.get("r3"):
                    e1, e3 = fits["r1"]["policy"]["mae_bins_xyz_rot"], fits["r3"]["policy"]["mae_bins_xyz_rot"]
                    w(f"离线看，R3 和 R1 拟合训练样本的误差差不多（{e3:.1f} 对 {e1:.1f} 个刻度，都比照抄示范的 {b['copy_first_demo']['mae_bins_xyz_rot']:.1f} 好），"
                      f"闭环 val 却是 {val['r3']['success']}/{val['r3']['trials']} 对 {val['r1']['success']}/{val['r1']['trials']}，所以 R3 比 R1 差不能用离线拟合得更差来解释。"
                      "闭环时 R3 的输入和训练时有两处不同：训练时 T_sub 是这一帧所在段的名字，闭环时来自规划器；训练时每帧的 3 段示范都是按这一帧检索的，"
                      "闭环时示范在同一子任务里沿用到下一次重新检索。"
                      + ("上面“真值规划器”和“每次查询都重新检索”的几行诊断分别拿掉这两处不同（都只在 val 的初始状态上跑，结果不用于任何选择）。"
                         if any("重新检索" in d[0] for d in dg) else ""))
                    w("")
            num["diagnostics"] = {"closed_loop": [{"label": l, "success": k, "trials": n, "dir": d} for l, k, n, d in dg],
                                  "offline_fit": {m: {k: v[k] for k in ("policy", "copy_first_demo", "repeat_target_first_action")}
                                                  for m, v in fits.items()}}

    # ============================================================== 5. pipeline checks
    w("## 5. 评测管线核对")
    w("")
    pc = jload(OUT / "m1" / "pipeline_check.json")
    if pc:
        w(f"- 不用模型（`$IV/outputs/m1/pipeline_check.json`，{'通过' if pc['ok'] else '没通过'}）：全部 {pc['part1']['windows']:,} 段微示范的 25 × 7 个动作 → 文本 → 服务端的读出，"
          f"训练范围内的最大误差 {', '.join(f'{x:.2f}' for x in pc['part1']['max_err_ticks_in_range'])} 个刻度；经 websocket（官方客户端 → 回放示范的假服务端 → 客户端）"
          f"{pc['part2']['requests']:,} 次请求，最大误差 {', '.join(f'{x:.2f}' for x in pc['part2']['max_err_ticks'])} 个刻度（要求 ≤ 1）。")
    vc = jload(REP / "cells_check_vla0.json")
    if vc:
        per = "，".join(f"{r['cell']['suite'].replace('libero_', '')} {r['cell']['task_id']} {r['success']}/{r['trials']}" for r in vc["results"])
        w(f"- VLA-0 官方检查点（`ankgoyal/vla0-libero`，它自己的推理代码和图像处理，发 256 图，replan 8，不做 ensemble；`$IV/outputs/eval/vla0/none/none/`，核对 `$IV/outputs/report/cells_check_vla0.json` {vc['ok']}/{vc['cells']} 格通过）："
          f"**{vc['success']}/{vc['trials']}**（{per}；要求 ≥ 85%）。")
        num["vla0_check"] = {"success": vc["success"], "trials": vc["trials"], "file": rel(REP / "cells_check_vla0.json")}
    hub = jload(OUT / "m1" / "vla0_hub_results.json")
    if hub:
        g = {k: v for k, v in hub["gate_tasks"].items() if k.startswith("model_last.pth_ah_8_eval_libero/")}
        k = sum(v.get("success", 0) for v in g.values())
        n = sum(v.get("success", 0) + v.get("failure", 0) for v in g.values())
        w(f"- 参照：VLA-0 在 hub 上放的它自己评测循环的录像（`$IV/outputs/m1/vla0_hub_results.json`），horizon 8、不做 ensemble 时这 4 个任务 {k}/{n}。")
    w("")

    # ============================================================== 6. results
    w("## 6. 结果")
    w("")
    w("### 6.1 训练任务（36 个任务 × 初始状态 0–9）")
    w("")
    w("| 模型 | Spatial | Object | Goal | Long | 四个套件的平均 | 360 次合并 |")
    w("|---|---|---|---|---|---|---|")
    num["train"] = {}
    for lab in ("R1", "R2", "R3"):
        c = conds[lab]
        cells_txt, rates = [], []
        for s in SUITES:
            k, n = c.k_n([t for t in train_tasks if t[0] == s])
            cells_txt.append(fmt_rate(k, n, ci=True))
            if n:
                rates.append(pct(k, n))
        k, n = c.k_n()
        mean = statistics.mean(rates) if len(rates) == 4 else None
        w(f"| {lab}{'' if c.complete else '（不全）'} | " + " | ".join(cells_txt) + f" | {'—' if mean is None else f'{mean:.1f}%'} | {fmt_rate(k, n, ci=True)} |")
        num["train"][lab] = {"suite_rates": dict(zip(SUITES, rates)) if len(rates) == 4 else None, "mean": mean,
                             "success": k, "trials": n, "complete": c.complete}
    for lab, v in PAPER.items():
        w(f"| {lab} | " + " | ".join(f"{x:.1f}%" for x in v[:4]) + f" | {v[4]:.1f}% | — |")
    w("")
    if (conds["R1"].cells or conds["R2"].cells or conds["R3"].cells):
        fig_train(plt, conds, FIG / "train_success.png", train_tasks)
        w("![training tasks](figures/train_success.png)")
        w("")

    w("### 6.2 留出任务（初始状态 0–49）")
    w("")
    w("| 模型 | 库 | 规划器 | S1 | S2 | O1 | O2 | 合计 /200 |")
    w("|---|---|---|---|---|---|---|---|")
    for lab in HELD_CONDS + list(EXISTING):
        c = conds[lab]
        if lab in COND:
            m, lib, pl = COND[lab][:3]
            head = f"| {lab} | {lib} | {pl} |"
        else:
            head = f"| {lab}（{EXISTING[lab][1]}） | — | — |"
        vals = []
        for key in HELD_ORDER:
            s, t, _ = HELD[key]
            r = c.task(s, t)
            vals.append("—" if r is None else f"{r[0]}/{r[1]}")
        k, n = c.k_n()
        w(head + " " + " | ".join(vals) + f" | {fmt_rate(k, n, ci=True) if n else '—'} |")
    w("")
    w("已有模型的出处：B0 `$ZW/relayout/outputs/eval/b0h/none/`，B36、B32 `$ZW/pi0_check/B/outputs/eval/{b36,b32}/29999/true/`，CF* "
      "`$ZW/layout_test/outputs/eval/cf_a2/none/`，A40 `$ZW/pi0_check/A/outputs/eval/a40/29999/true/`（它们的模型、训练数据和 replan（5）都和我们不同，只作参照）。")
    w("")
    if any(conds[k].cells for k in HELD_CONDS):
        fig_held(plt, conds, FIG / "held_success.png")
        w("![held-out tasks](figures/held_success.png)")
        w("")

    # -- comparisons of GOAL.md 6
    comps = {
        "q2_train": ("R3", "R2"), "q2_L1": ("R3-L1", "R2-L1"), "q2_L_all": ("R3-L_all", "R2-L_all"),
        "q3_train": ("R3", "R1"), "q3_L1": ("R3-L1", "R1（留出）"), "q3_L_all": ("R3-L_all", "R1（留出）"),
        "q4_L1_vs_L0": ("R3-L1", "R3-L0"), "q4_L1_vs_R1": ("R3-L1", "R1（留出）"), "q4_Lall_vs_L1": ("R3-L_all", "R3-L1"),
        "q5_L1_gt_vs_vlm": ("R3-L1 真值", "R3-L1"), "q5_Lall_gt_vs_vlm": ("R3-L_all 真值", "R3-L_all"),
    }
    for key, (a, b) in comps.items():
        num["comparisons"][key] = compare(conds[a], conds[b])
    ref = {}
    for a in ("R3-L1", "R3-L_all", "R3-L0", "R1（留出）"):
        for b in EXISTING:
            ref[f"{a} vs {b}"] = compare(conds[a], conds[b])
    num["comparisons_reference"] = ref

    def comp_row(name: str, c: dict | None) -> str:
        if c is None:
            return f"| {name} | — | — | — | — | — | 还没有结果 |"
        inc = "" if c["complete"] else "（格子不全）"
        return (f"| {name}{inc} | {c['n']} | {c['k_a']} 对 {c['k_b']} | {c['diff_pp']:+.1f} | {c['a_only']} / {c['b_only']} | "
                f"{fmt_p(c['p'])} | {c['verdict']} |")

    w("### 6.3 第 6 节的比较")
    w("")
    w("“高于 / 低于”：差 ≥ 10 个百分点并且 p < 0.01；“没有明显差别”：差的绝对值 < 5 个百分点并且 p ≥ 0.05；其他为“不确定”。")
    w("")
    w("| 比较（A 对 B） | 配对数 | 成功次数 | 差（百分点） | 只有 A 成功 / 只有 B 成功 | p | 结论 |")
    w("|---|---|---|---|---|---|---|")
    cn = {"q2_train": "问题 2：R3 对 R2，训练任务", "q2_L1": "问题 2：R3-L1 对 R2-L1", "q2_L_all": "问题 2：R3-L_all 对 R2-L_all",
          "q3_train": "问题 3：R3 对 R1，训练任务", "q3_L1": "问题 3：R3-L1 对 R1", "q3_L_all": "问题 3：R3-L_all 对 R1",
          "q4_L1_vs_L0": "问题 4：R3-L1 对 R3-L0", "q4_L1_vs_R1": "问题 4：R3-L1 对 R1", "q4_Lall_vs_L1": "问题 4：R3-L_all 对 R3-L1",
          "q5_L1_gt_vs_vlm": "问题 5：R3-L1 真值规划器对 VLM 规划器", "q5_Lall_gt_vs_vlm": "问题 5：R3-L_all 真值规划器对 VLM 规划器"}
    for key in comps:
        w(comp_row(cn[key], num["comparisons"][key]))
    w("")
    w("**和已有模型对照**（只作参照）：")
    w("")
    w("| 比较（A 对 B） | 配对数 | 成功次数 | 差（百分点） | 只有 A 成功 / 只有 B 成功 | p | 结论 |")
    w("|---|---|---|---|---|---|---|")
    for k, c in ref.items():
        w(comp_row(k, c))
    w("")

    # -- per-cell query statistics
    w("### 6.4 每格的修补、检索和置信度")
    w("")
    w("| 模型 | 库 | 规划器 | 套件 | 任务 | 成功 | 查询 | 修补 | 检索（第一次 / T_sub 变了 / 置信度低） | 置信度均值 | 来自本任务的示范 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    num["cells"] = {}
    for lab in ("R1", "R2", "R3") + tuple(HELD_CONDS):
        c = conds[lab]
        m, lib, pl = COND[lab][:3]
        tot = collections.Counter()
        for (s, t), cell in sorted(c.cells.items()):
            st = query_stats(cell)
            num["cells"][f"{lab}|{s}/{t}"] = st
            for k2 in ("queries", "repaired", "retrievals", "demos", "demos_from_task", "confidence_sum", "confidence_n"):
                tot[k2] += st[k2]
            for r, v in st["reasons"].items():
                tot["r_" + r] += v
            if lab in HELD_CONDS:
                rs = st["reasons"]
                cm = "—" if st["confidence_mean"] is None else f"{st['confidence_mean']:.3f}"
                src = "—" if not st["demos"] else f"{st['demos_from_task']}/{st['demos']}（{pct(st['demos_from_task'], st['demos']):.1f}%）"
                w(f"| {lab} | {lib} | {pl} | {s.replace('libero_', '')} | {t} | {cell['num_success']}/{cell['num_trials']} | {st['queries']} | "
                  f"{st['repaired']} | {st['retrievals']}（{rs.get('first', 0)} / {rs.get('t_sub', 0)} / {rs.get('confidence', 0)}） | {cm} | {src} |")
        if lab in ("R1", "R2", "R3") and c.cells:
            src = "—" if not tot["demos"] else f"{tot['demos_from_task']}/{tot['demos']}（{pct(tot['demos_from_task'], tot['demos']):.1f}%）"
            k, n = c.k_n()
            cmt = f"{tot['confidence_sum'] / tot['confidence_n']:.3f}" if tot["confidence_n"] else "—"
            w(f"| {lab} | {lib} | {pl} | 36 个训练任务合计 | | {k}/{n} | {tot['queries']} | {tot['repaired']} | "
              f"{tot['retrievals']}（{tot['r_first']} / {tot['r_t_sub']} / {tot['r_confidence']}） | {cmt} | {src} |")
    w("")

    # -- retrieval sources on the held-out tasks (question 5)
    w("### 6.5 留出任务上检索到的示范来自哪里")
    w("")
    w("每次查询放进提示的 3 段示范里来自这个留出任务本身的比例（L0 的库里没有它，所以是 0）；括号里是至少有一段来自它的查询的比例。")
    w("")
    w("| 模型 | S1 | S2 | O1 | O2 | 合计 |")
    w("|---|---|---|---|---|---|")
    for lab in HELD_CONDS:
        if COND[lab][0] == "r1":
            continue
        vals, td, tf, tq, tqa = [], 0, 0, 0, 0
        for key in HELD_ORDER:
            s, t, _ = HELD[key]
            cell = conds[lab].cells.get((s, t))
            if cell is None:
                vals.append("—")
                continue
            st = query_stats(cell)
            td += st["demos"]
            tf += st["demos_from_task"]
            tq += st["queries"]
            tqa += st["queries_with_task_demo"]
            vals.append(f"{pct(st['demos_from_task'], st['demos']):.1f}%（{pct(st['queries_with_task_demo'], st['queries']):.0f}%）" if st["demos"] else "—")
        tot_txt = f"{pct(tf, td):.1f}%（{pct(tqa, tq):.0f}%）" if td else "—"
        num["sources"][lab] = {"demos": td, "demos_from_task": tf, "queries": tq, "queries_with_task_demo": tqa}
        w(f"| {lab} | " + " | ".join(vals) + f" | {tot_txt} |")
    w("")
    if any(conds[k].cells for k in HELD_CONDS if COND[k][0] != "r1"):
        fig_sources(plt, conds, FIG / "retrieval_sources.png")
        w("![retrieval sources](figures/retrieval_sources.png)")
        w("")
        rows_tl = fig_timelines(plt, conds, FIG / "timelines.png")
        if rows_tl:
            w("**检索时间线**（每个格子的第 0 次试验；线是子任务指针，方块是每次查询的 3 段示范，绿 = 来自这个任务，红 = 来自别的任务，蓝线 = 这次查询重新检索了）：")
            w("")
            w("![timelines](figures/timelines.png)")
            w("")
            r0 = rows_tl[0]
            w(f"第一条（{r0['label']}，{r0['key']}，初始状态 {r0['init_state']}，{'成功' if r0['success'] else '失败'}）逐次查询：")
            w("")
            w("| 步 | 指针 | T_sub | 3 段示范的 task_index | 重新检索（原因） | 置信度 |")
            w("|---|---|---|---|---|---|")
            for q in r0["queries"]:
                cf = "—" if q["confidence"] is None else f"{q['confidence']:.3f}"
                w(f"| {q['step']} | {q['pointer']} | {q['t_sub']} | {', '.join(map(str, q['demo_tasks']))} | "
                  f"{'是' if q['retrieved_now'] else '否'}{'（' + '、'.join(q['reason']) + '）' if q['reason'] else ''} | {cf} |")
            w("")
            num["timelines"] = rows_tl

    # -- first close
    w("### 6.6 第一次合夹爪时离哪个物体最近（`task_XX.layout.json` 的 `first_close`）")
    w("")
    w("不算篮子，没合夹爪单独算一类；S1、S2 的目标是 `akita_black_bowl_1`（表里叫“目标碗”）。和 pi0_check 的去向表同样的读法（`$ZW/pi0_check/C/outputs/report/REPORT_C.md` 第 4 节），B0、B32 等的数直接从它们的 `.layout.json` 读。")
    w("")
    w("| 模型 | 任务 | 合夹爪时最近的物体 | 抓起（抬高 > 5 cm） | 目标谓词变真 | 成功 |")
    w("|---|---|---|---|---|---|")
    num["first_close"] = {}
    for lab in HELD_CONDS + list(EXISTING):
        for key in HELD_ORDER:
            s, t, _ = HELD[key]
            cell = conds[lab].cells.get((s, t))
            if cell is None:
                continue
            f = fate(cell)
            if f is None:
                continue
            num["first_close"][f"{lab}|{key}"] = f
            w(f"| {lab} | {key} | {show_counts(f['nearest'])} | {show_counts(f['lifted'])} | {show_counts(f['goal_true'])} | "
              f"{cell['num_success']}/{cell['num_trials']} |")
    w("")

    # -- cuts and the cell check
    chk = jload(REP / "cells_check_m4.json")
    w("### 6.7 格子的核对和砍掉的格子")
    w("")
    if chk:
        w(f"`$IV/outputs/report/cells_check_m4.json`：{chk['ok']}/{chk['cells']} 格通过（次数、初始状态、seed 7、replan 25、`--perturb none`、`layout_m1`、颜色修正、检查点、库、规划器、代码版本）。")
        for r in chk["failed"][:20]:
            w(f"- 没通过：{r['cell']} {r['errors']}")
    else:
        w("（M4 的格子还没核对。）")
    m4log = OUT / "m4" / "m4.log"  # copy of logs/m4/m4.log
    if m4log.exists():
        import datetime as _dt

        stamps = {}
        for line in open(m4log):
            mm = re.match(r"\[m4\] (\w{3} \w{3} +\d+ \d\d:\d\d:\d\d UTC \d{4}) (queue|cell check)", line)
            if mm:
                stamps[mm.group(2)] = _dt.datetime.strptime(re.sub(" +", " ", mm.group(1)), "%a %b %d %H:%M:%S UTC %Y")
        if len(stamps) == 2:
            hrs = (stamps["cell check"] - stamps["queue"]).total_seconds() / 3600
            w(f"M4 的队列从 {stamps['queue']:%m-%d %H:%M} 到 {stamps['cell check']:%m-%d %H:%M}（UTC），{hrs:.1f} 小时（含 8 个服务端的启动；`$IV/outputs/m4/m4.log`，逐格用时在同目录的 `queue_status.json`），在第 4.4 节的 20 小时以内。")
            num["m4_hours"] = hrs
    cut = [k for k in CUT_ORDER if not conds[k].complete]
    w("")
    w("砍掉的格子：" + ("没有。" if not cut else "、".join(cut) + "（GOAL 4.4 的顺序）。"))
    w("")
    num["cut"] = cut

    # ============================================================== 0. the answers
    A: list[str] = []
    a = A.append
    a("## 0. 回答第 0 节的 5 个问题")
    a("")
    t3 = num["train"]["R3"]
    if t3["mean"] is not None:
        band = q1_band(t3["mean"])
        lo, hi = wilson(t3["success"], t3["trials"])
        sr = t3["suite_rates"]
        a(f"**1. 复现：** R3 在 36 个训练任务上四个套件的平均 **{t3['mean']:.1f}%**（Spatial {sr['libero_spatial']:.1f}、Object {sr['libero_object']:.1f}、"
          f"Goal {sr['libero_goal']:.1f}、Long {sr['libero_10']:.1f}；论文 98.5 / 98.7 / 98.0 / 96.8，平均 97.7）；360 次合并 "
          f"{t3['success']}/{t3['trials']} = {pct(t3['success'], t3['trials']):.1f}%（Wilson 95% [{100 * lo:.1f}, {100 * hi:.1f}]）。按第 6 节：**{band}**。"
          "四个套件和论文的差：" + "，".join(f"{SUITE_NAME[s]} {sr[s] - p:+.1f}" for s, p in zip(SUITES, PAPER["ICI-VLA（论文）"][:4]))
          + " 个点（每个套件 80–100 次，Wilson 区间见 6.1 节）。")
        num["answers"] = {"q1": {"mean": t3["mean"], "band": band}}
    else:
        a("**1. 复现：** R3 的训练任务格子还不全。")
    a("")

    def cmp_txt(key: str) -> str:
        c = num["comparisons"][key]
        if c is None:
            return "还没有结果"
        return (f"{c['k_a']}/{c['n']} 对 {c['k_b']}/{c['n']}，差 {c['diff_pp']:+.1f} 个点，不一致的 {c['a_only'] + c['b_only']} 对里只有前者成功 "
                f"{c['a_only']} 对、只有后者成功 {c['b_only']} 对，p = {fmt_p(c['p'])}：**{c['verdict']}**" + ("" if c["complete"] else "（格子不全）"))

    a(f"**2. Target Action Masking：** 训练任务上 R3 对 R2 {cmp_txt('q2_train')}（论文 +26.2 个点：97.7 对 71.5）。"
      f"留出任务 L1：{cmp_txt('q2_L1')}；L_all：{cmp_txt('q2_L_all')}。")
    a("")
    a(f"**3. 上下文本身：** 训练任务上 R3 对 R1 {cmp_txt('q3_train')}。留出任务 L1：{cmp_txt('q3_L1')}；L_all：{cmp_txt('q3_L_all')}。")
    a("")
    c40, c41, c42 = (num["comparisons"][k] for k in ("q4_L1_vs_L0", "q4_L1_vs_R1", "q4_Lall_vs_L1"))
    concl = "不确定"
    if c40 and c41:
        if c40["verdict"] == "高于" and c41["verdict"] == "高于":
            concl = "ICI-VLA 在没见过的任务上用上了给它的示范"
        elif c41["verdict"] == "低于":
            concl = "加上下文在没见过的任务上反而有害"
        elif c40["verdict"] == "没有明显差别":
            concl = "没见过的任务上，给的示范没起作用；成功来自训练任务里学到的动作"
    k0, n0 = conds["R3-L0"].k_n()
    k1, n1 = conds["R3-L1"].k_n()
    ka, na = conds["R3-L_all"].k_n()
    kr, nr = conds["R1（留出）"].k_n()
    why = ""
    if c40 and c41:
        why = ("（第一条要 R3-L1 对 R3-L0 和对 R1 都是“高于”，这里是“" + c40["verdict"] + "”和“" + c41["verdict"]
               + "”；第二条要 R3-L1 对 R1 是“低于”；第三条要 R3-L1 对 R3-L0 是“没有明显差别”。"
               + ("三条都不符合。）" if concl == "不确定" else "）"))
    a(f"**4. 没见过的任务：** 留出的 S1、S2、O1、O2 合计：R3-L0 {fmt_rate(k0, n0)}，R3-L1 {fmt_rate(k1, n1)}，R3-L_all {fmt_rate(ka, na)}，"
      f"不看示范的 R1 {fmt_rate(kr, nr)}。R3-L1 对 R3-L0：{cmp_txt('q4_L1_vs_L0')}；R3-L1 对 R1：{cmp_txt('q4_L1_vs_R1')}；"
      f"R3-L_all 对 R3-L1：{cmp_txt('q4_Lall_vs_L1')}。按第 6 节的表（取第一条符合的）：**{concl}**{why}")
    refs = []
    for b in ("B0", "B32", "CF*"):
        c = ref.get(f"R3-L1 vs {b}")
        kb, nb = conds[b].k_n()
        if c:
            refs.append(f"{b} {kb}/{nb}（R3-L1 对它差 {c['diff_pp']:+.1f} 个点，p = {fmt_p(c['p'])}，{c['verdict']}）")
        else:
            refs.append(f"{b} {kb}/{nb}")
    a("和已有模型（只作参照）：" + "；".join(refs) + "。")
    num.setdefault("answers", {})["q4"] = concl
    a("")
    s5 = []
    for lab in ("R3-L1", "R3-L_all", "R3-L1 真值", "R3-L_all 真值"):
        v = num["sources"].get(lab)
        if v and v["demos"]:
            s5.append(f"{lab} {pct(v['demos_from_task'], v['demos']):.1f}%")
    a(f"**5. 检索和规划：** 留出任务上放进提示的示范来自这个任务本身的比例：{'，'.join(s5) or '还没有结果'}（L0 的库里没有它）。"
      f"真值规划器对 VLM 规划器：L1 {cmp_txt('q5_L1_gt_vs_vlm')}；L_all {cmp_txt('q5_Lall_gt_vs_vlm')}。")
    a("")
    L[ans_at:ans_at] = A

    # ============================================================== 7. limitations
    w("## 7. 局限")
    w("")
    w(f"- 预算远小于论文：每个模型 {S if S else '—'} 步、全局 batch 64（R3、R2 约 1.75 遍，R1 约 1.23 遍），VLA-0 训了 64 遍；论文没写 ICI-VLA 训了多少。")
    w("- 只做 LIBERO：库只有 2,640 段（论文约 139,659 段，含 RoboTwin 和真机）。每个模型只训一次（一个 seed）。")
    w("- 执行步数（25）、置信度的算法和阈值规则、视觉规划器（Qwen3-VL-8B 零样本）、子任务切分、语义候选池（限定在同一任务里）都是我们定的，见 1.1 的表。")
    w("- 检索器在第 1 轮之后就按规则停了（同一任务的库只有约 73 段，DTW 挑出的正例几乎不随编码器变）。")
    if val.get("r3") and val["r3"]["success"] / max(1, val["r3"]["trials"]) < 0.6:
        w(f"- R3 的闭环 val 只有 {val['r3']['success']}/{val['r3']['trials']}，低于第 9 节的 60%；按用户的决定照原计划跑完了 M4。"
          "R3、R2 在训练任务上就远低于论文，留出任务上的比较只能说明这两个没训好的模型的表现，不能代表 ICI-VLA 训好以后的样子。")
    rr = {d["label"]: d for d in (num.get("diagnostics") or {}).get("closed_loop", [])}
    vlm_rr = next((d for l, d in rr.items() if l.startswith("VLM 规划器 + 每次查询都重新检索")), None)
    gt_rr = next((d for l, d in rr.items() if l.startswith("真值规划器 + 每次查询都重新检索")), None)
    extra = ""
    if vlm_rr and gt_rr and val.get("r3") and val.get("r1"):
        extra = (f"事后在 val 的初始状态上把阈值设成 1.01（每次查询都重新检索），R3 从 {val['r3']['success']}/{val['r3']['trials']} 变成 "
                 f"{vlm_rr['success']}/{vlm_rr['trials']}（VLM 规划器）和 {gt_rr['success']}/{gt_rr['trials']}（真值规划器），"
                 f"仍低于 R1 的 {val['r1']['success']}/{val['r1']['trials']}（第 4 节的诊断）。这只是解释，M4 的格子都按冻结的规则跑，没有改。")
    w("- 训练和评测之间的一个差别：训练时每个查询帧都按自己的画面检索 3 段示范（示范的相位和当前对得上）；评测时按第 4.3 节，只在回合开头、"
      "T_sub 变了、上一次置信度低于阈值时重新检索，其余查询沿用之前的示范。论文没写训练时怎么检索。" + extra)
    w("- 已有模型（B0、B36、B32、CF*、A40）的模型、训练数据和 replan（5）都和我们不同，和它们的比较只作参照。")
    w("")

    REP.mkdir(parents=True, exist_ok=True)
    md = "\n".join(L) + "\n"
    (REP / "REPORT.md").write_text(md)

    def inline(m):
        p = REP / m.group(2)
        if not p.exists():
            return m.group(0)
        return f"![{m.group(1)}](data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()})"

    (REP / "REPORT_inline.md").write_text(re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.png)\)", inline, md))

    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, pathlib.Path):
            return rel(x)
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return x

    json.dump(clean(num), open(REP / "numbers.json", "w"), indent=1, ensure_ascii=False)
    print(f"wrote {REP / 'REPORT.md'} ({len(md)} chars), REPORT_inline.md, numbers.json; figures: "
          f"{sorted(p.name for p in FIG.glob('*.png'))}")


if __name__ == "__main__":
    main()
