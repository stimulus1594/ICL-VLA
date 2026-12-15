"""REPORT_C.md of pi0_check C (GOAL_C.md 5): pi0_check/C/outputs/report/REPORT_C.md, REPORT_C_inline.md (the figures
embedded as base64), numbers_c.json, figures/*.png, and pi0_check/C/outputs/DONE_C.json. Every number is computed here
from: B0-32's cells (pi0_check/C/outputs/eval/b0_32/); the existing result files of GOAL_C.md 1.5 (relayout's b0h cells,
contextflow_pi05's B0 training-task cells, pi0_check/B/outputs/eval/{b0,b32,b36}, pi0_check/A/outputs/eval/a32, the
paper's numbers in contextflow_pi05/GOAL.md line 49); and the M1 / M2 records under pi0_check/C/outputs/report and
pi0_check/C/logs (the training and speed-test logs, and B0's training log, are parsed into outputs/report/train_logs_c.json).
The comparisons follow GOAL_C.md 4, fixed before the evaluation. Structure and helpers follow pi0_check/B/scripts/
make_report_b.py and make_report.py (f091566).

  source pi0_check/C/env.sh; JAX_PLATFORMS=cpu python pi0_check/C/scripts/make_report_c.py
  ... --mock --out <dir>   script check before the B0-32 cells exist: B32's cells stand in for B0-32's, no DONE_C.json
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import json
import pathlib
import re
import socket
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pcstats as P  # noqa: E402

PCC = P.PCC
STEPS = (10000, 20000, 29999)
FINAL = 29999
INSTR = ("true", "butter", "empty")
OBJ, SPA = ("O1", "O2"), ("S1", "S2")
KEYS = {**P.HELD, **P.TRAIN}
ORDER = ("A32", "B32", "B36", "B0", "B0-32")  # total table, after the paper
DESC = {"A32": ("π0", "官方", "官方 32"), "B32": ("π0", "我们", "官方 32"), "B36": ("π0", "我们", "36"),
        "B0": ("π0.5", "我们", "36"), "B0-32": ("π0.5", "我们", "官方 32")}
COLORS = {"paper": "#999999", "B0": "#8c564b", "A32": "#1f77b4", "B36": "#d62728", "B32": "#ff9896", "B0-32": "#2ca02c"}
MERGED = P.ZW / "pi0_check" / "report" / "numbers.json"
DONE_A = P.PA / "outputs" / "DONE_A.json"
B0_LOG = P.CF / "logs" / "train_b0.log"
CFG = "pc_b0_32"
CKPT = PCC / "outputs" / "checkpoints" / CFG / "run"
LIMIT_SOURCE = P.ZW / "embodied_icl" / "outputs" / "cf_check" / "REPORT.md"


def git(path, *args) -> str:
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(path), *args], capture_output=True, text=True)
    return r.stdout.strip()


def sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# cells

def cell_path(model: str, step: int, instr: str, key: str, mock: bool = False) -> pathlib.Path:
    """Where a cell's task_XX.json is (GOAL_C.md 1.5 for the existing models)."""
    suite, tid = KEYS[key]
    name = f"task_{tid:02d}.json"
    if model == "B0-32":
        if mock:
            return cell_path("B32", step, instr, key)
        return PCC / "outputs/eval/b0_32" / str(step) / instr / suite / name
    if model == "B0":  # step 29999 true: relayout's b0h (held out), contextflow_pi05's B0 cells (training tasks)
        if step == FINAL and instr == "true":
            return (P.RL / "outputs/eval/b0h/none" if key in P.HELD else P.CF / "outputs/eval/b0") / suite / name
        return P.PB / "outputs/eval/b0" / str(step) / instr / suite / name
    if model in ("B32", "B36"):
        return P.PB / "outputs/eval" / model.lower() / str(step) / instr / suite / name
    if model == "A32":
        return P.PA / "outputs/eval/a32" / str(step) / instr / suite / name
    raise KeyError(model)


def collect(mock: bool) -> dict:
    cells = {}
    for m in ORDER:
        for s in STEPS:
            for i in INSTR:
                for k in KEYS:
                    c = P.load(cell_path(m, s, i, k, mock))
                    if c is not None:
                        cells[(m, s, i, k)] = c
    return cells


def get(cells, m, s, i, keys) -> dict | None:
    out = {k: cells.get((m, s, i, k)) for k in keys}
    return out if all(out.values()) else None


def cross_check(cells) -> dict:
    """The existing models' cells as read here equal the merged pi0_check report (pi0_check/report/numbers.json: success
    counts and files, and the fate tables of B0 and B32) and A's DONE_A.json (A32's success counts and checks)."""
    merged = json.loads(MERGED.read_text())
    diffs, n = [], 0
    for key, v in merged["cells"].items():
        m, st, i, k = key.split("/")
        if m not in ("A32", "B32", "B36", "B0"):
            continue
        n += 1
        c = cells.get((m, int(st), i, k))
        if c is None or c.k != v["k"] or c.n != v["n"] or str(c.path) != v["file"]:
            diffs.append((key, None if c is None else (c.k, str(c.path)), (v["k"], v["file"])))
    for m in ("A32", "B32", "B36", "B0"):
        s = merged["summary"][m]
        mine = {k: cells[(m, FINAL, "true", k)].k for k in KEYS}
        if any(mine[k] != s[k] for k in P.HELD) or sum(mine[k] for k in P.TRAIN) != s["gate"]:
            diffs.append((f"summary/{m}", mine, s))
    nf = 0
    for m in ("B0", "B32"):
        for k in OBJ:
            for i in INSTR:
                nf += 1
                if P.fate(cells[(m, FINAL, i, k)]) != merged["fate"][f"{m}/{k}"]["per_instruction"][i]:
                    diffs.append((f"fate/{m}/{k}/{i}",))
    done = json.loads(DONE_A.read_text())
    na = 0
    for e in done["cells"]:
        if e["model"] != "a32":
            continue
        na += 1
        c = cells.get(("A32", int(e["step"]), e["instruction"], e["task"]))
        if c is None or c.k != e["num_success"] or not e.get("check_ok"):
            diffs.append((f"DONE_A/{e['step']}/{e['instruction']}/{e['task']}", None if c is None else c.k, e["num_success"]))
    return {"merged_numbers": str(MERGED), "merged_generated_utc": merged.get("generated_utc"), "cells_compared": n,
            "fate_tables_compared": nf, "done_a": str(DONE_A), "done_a_cells_compared": na,
            "done_a_checks_all_ok": done.get("checks_all_ok"), "differences": diffs, "ok": not diffs}


# ---------------------------------------------------------------------------------------------------------------------
# training logs (GOAL_C.md 3.4)

STEP_RE = re.compile(r"Step (\d+): grad_norm=([^,]+), loss=([^,]+), param_norm=(\S+)")
RATE_RE = re.compile(r"rate:([0-9.]+)s/it")
TOD_RE = re.compile(r"^(\d\d):(\d\d):(\d\d)\.\d+ \[", re.M)
START_RE = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \S+ start (\S+) on GPUs (\S+)")
END_RE = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) exit (\d+)")
PROG_RE = re.compile(r"(\d\d:\d\d:\d\d)\.\d+ \[I\] Progress on: ([0-9.]+)it/")


def _secs(hms: str) -> int:
    h, m, s = (int(x) for x in hms.split(":"))
    return 3600 * h + 60 * m + s


def parse_train_log(path: pathlib.Path) -> dict:
    """Per-50-step records (each the mean of the last 50 steps), per-1000-step means, tqdm s/it, start / exit lines of
    scripts/train.sh, wall hours (from train.sh's lines, or else from the first and last log timestamps of the day)."""
    if not path.exists():
        return {"log": str(path), "exists": False}
    text = path.read_text(errors="replace").replace("\r", "\n")
    rows = [(int(s), float(g), float(l)) for s, g, l, _ in STEP_RE.findall(text)]
    rates = [float(x) for x in RATE_RE.findall(text)]
    per_k = {}
    for s, g, l in rows:
        per_k.setdefault(s // 1000, []).append((l, g))
    starts, ends = START_RE.findall(text), END_RE.findall(text)
    wall = None
    if starts and ends:
        f = "%Y-%m-%d %H:%M:%S"
        wall = (time.mktime(time.strptime(ends[-1][0], f)) - time.mktime(time.strptime(starts[0][0], f))) / 3600
    else:
        tod = [_secs(":".join(x)) for x in TOD_RE.findall(text)]
        if tod:
            d = tod[-1] - tod[0]
            wall = (d + 86400 if d < 0 else d) / 3600
    finite = all(abs(l) < float("inf") and l == l and g == g and abs(g) < float("inf") for _, g, l in rows)
    return {"log": str(path), "exists": True, "starts": starts, "ends": ends, "wall_hours": wall,
            "steps": [{"step": s, "grad_norm": g, "loss": l} for s, g, l in rows],
            "loss_per_1000": {k * 1000: {"mean_loss": sum(x[0] for x in v) / len(v), "mean_grad_norm": sum(x[1] for x in v) / len(v),
                                         "n_logs": len(v)} for k, v in sorted(per_k.items())},
            "median_s_per_step": statistics.median(rates) if rates else None, "n_rate_samples": len(rates),
            "last_step": rows[-1][0] if rows else None, "all_finite": finite,
            "step0": None if not rows else {"loss": rows[0][2], "grad_norm": rows[0][1]}}


def speed_test() -> dict:
    """M1 speed test (logs/speed_pc_b0_32.log, logs/speed_gpu.csv): s/step, start-up time (train.sh start to the first
    tqdm progress past step 0), step-0 loss, peak GPU memory."""
    p = PCC / "logs" / f"speed_{CFG}.log"
    out = parse_train_log(p)
    if not out.get("exists"):
        return out
    text = p.read_text(errors="replace").replace("\r", "\n")
    prog = [(t, float(n)) for t, n in PROG_RE.findall(text)]
    first = next((t for t, n in prog if n > 0), None)
    if out["starts"] and first:
        st = out["starts"][0][0].split()[1]
        d = _secs(first) - _secs(st)
        out["startup_seconds_to_first_progress"] = d + 86400 if d < 0 else d
        out["first_progress"] = first
    loaded = re.search(r"(\d\d:\d\d:\d\d)\.\d+ \[I\] Initialized data loader", text)
    state = re.search(r"(\d\d:\d\d:\d\d)\.\d+ \[I\] Initialized train state", text)
    out["data_loader_ready"] = loaded and loaded.group(1)
    out["train_state_ready"] = state and state.group(1)
    mem = {}
    gp = PCC / "logs" / "speed_gpu.csv"
    if gp.exists():
        for line in gp.read_text().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[2].endswith("MiB"):
                g, m_ = int(parts[1]), int(parts[2].split()[0])
                mem[g] = max(mem.get(g, 0), m_)
    out["peak_mib_per_gpu"] = mem
    return out


# ---------------------------------------------------------------------------------------------------------------------
# M1 records

def tests_summary() -> dict:
    """outputs/report/tests_c.log (test_pi0_check_c.py) and tests_b0_unchanged.log (test_pi0_check.py -k b0_unchanged)."""
    out = {}
    for name, f in (("test_pi0_check_c", "tests_c.log"), ("b0_unchanged", "tests_b0_unchanged.log")):
        p = PCC / "outputs/report" / f
        if not p.exists():
            out[name] = {"log": str(p), "exists": False}
            continue
        t = p.read_text(errors="replace")
        results, cur = {}, None  # pytest -v -s: "<file>::<test> " then the test's prints, then PASSED / FAILED
        for line in t.splitlines():
            m = re.match(r"\S+\.py::(\w+)", line)
            if m and not line.startswith(("FAILED", "ERROR")):
                cur = m.group(1)
            for word in ("PASSED", "FAILED", "ERROR"):
                if cur and re.search(rf"(^|\s){word}(\s|$)", line) and cur not in results:
                    results[cur] = word
        out[name] = {"log": str(p), "summary": re.findall(r"=+ ((?:\d+ (?:passed|failed|deselected|error|warnings?)[, ]*)+) in [0-9.]+s", t),
                     "results": results}
        for key, pat in (("config_diff", r"config diff pc_b0_32 vs b0: (.*)"), ("datasets", r"training datasets \(tasks, demonstrations, frames\): (.*)"),
                         ("dropped", r"dropped from b0's 36: (.*)"), ("norm_stats", r"norm stats (\S+) sha256 (\w+)"),
                         ("step0", r"step 0 \(dummy sizes, (.*)"), ("policy", r"policy inputs of pc_b0_32 = training samples for frames of tasks (.*)"),
                         ("checkpoint", r"checkpoint (\S+) with --config pc_b0_32: (.*)"), ("b0_bitwise", r"b0 bitwise equal to (\w+): (.*)")):
            m = re.search(pat, t)
            if m:
                out[name][key] = m.groups() if len(m.groups()) > 1 else m.group(1)
    return out


def config_diff() -> dict:
    """pc_b0_32 against b0, every field of TrainConfig and ContextFlowConfig (the config objects of pi0_check/C/code)."""
    from contextflow import config as _cfg

    b0, c = _cfg.get_config("b0"), _cfg.get_config(CFG)
    fields = [f.name for f in dataclasses.fields(_cfg.TrainConfig)]
    train = {k: [str(getattr(b0, k)), str(getattr(c, k))] for k in fields if getattr(b0, k) != getattr(c, k)}
    m0, m1 = dataclasses.asdict(b0.model), dataclasses.asdict(c.model)
    model = {k: [str(m0[k]), str(m1[k])] for k in m0 if m0[k] != m1[k]}
    return {"train_fields": len(fields), "train_diff": train, "train_equal": [k for k in fields if k not in train],
            "model_fields": len(m0), "model_diff": model, "pb_root": _cfg.PB_ROOT, "checkpoint_dir": str(c.checkpoint_dir),
            "splits_path": c.splits_path, "train_task_ids": c.train_task_ids(), "b0_train_task_ids": b0.train_task_ids(),
            "init_params": c.init_params, "norm_stats": f"{c.norm_stats_dir}/norm_stats.json", "data_dir": c.data_dir,
            "lr_schedule": str(c.lr_schedule), "optimizer": str(c.optimizer)}


def versions() -> dict:
    import importlib.metadata as md

    pk = {}
    for name in ("jax", "jaxlib", "flax", "numpy", "mujoco", "optax", "orbax-checkpoint"):
        try:
            pk[name] = md.version(name)
        except md.PackageNotFoundError:
            pk[name] = None
    return {"host": socket.gethostname(), "python": sys.version.split()[0], "packages": pk,
            "code_describe": git(PCC / "code", "describe", "--tags", "--always", "--dirty"),
            "pc_c_m1": git(PCC / "code", "rev-parse", "--short", "pc_c_m1^{commit}"),
            "pc_b_m1": git(PCC / "code", "rev-parse", "--short", "pc_b_m1^{commit}"),
            "branch": git(PCC / "code", "rev-parse", "--abbrev-ref", "HEAD"),
            "layout_lib": git(PCC / "layout_lib", "describe", "--tags", "--always", "--dirty"),
            "openpi": git(P.ZW / "icl" / "openpi", "rev-parse", "--short", "HEAD"),
            "pcc_repo": git(PCC, "rev-parse", "--short", "HEAD")}


# ---------------------------------------------------------------------------------------------------------------------
# figures

def figures(cells, pap, logs, fig_dir: pathlib.Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    # 1. held-out success vs checkpoint: B0, B36, B32, B0-32 (Object and Spatial), paper as a dashed line
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (title, keys) in zip(axes, (("Object (O1+O2)", OBJ), ("Spatial (S1+S2)", SPA))):
        for m in ("B0", "B36", "B32", "B0-32"):
            xs, ys, el, eh = [], [], [], []
            for s in STEPS:
                g = get(cells, m, s, "true", keys)
                if g:
                    k = sum(c.k for c in g.values())
                    lo, hi = P.wilson(k, 100)
                    xs.append(s); ys.append(k); el.append(k - 100 * lo); eh.append(100 * hi - k)
            if xs:
                ax.errorbar(xs, ys, yerr=[el, eh], marker="o", capsize=3, color=COLORS[m], label=m,
                            lw=2.2 if m == "B0-32" else 1.2)
        ax.axhline(sum(pap["per_task"][x] for x in keys), color=COLORS["paper"], ls="--", label="paper pi0")
        ax.set_title(title); ax.set_xticks(STEPS); ax.set_xlabel("checkpoint step"); ax.set_ylim(0, 100); ax.grid(alpha=0.3)
    axes[0].set_ylabel("successes / 100 (Wilson 95%)")
    axes[1].legend(fontsize=8, ncol=2, loc="upper right")
    fig.tight_layout(); fig.savefig(fig_dir / "c_checkpoints.png", dpi=120); plt.close(fig)
    out["checkpoints"] = "figures/c_checkpoints.png"
    # 2. nearest object at the first gripper close, O1 / O2 x three instructions, B0, B32, B0-32 (stacked)
    models = ("B0", "B32", "B0-32")
    fates, objs = {}, set()
    for m in models:
        for k in OBJ:
            for i in INSTR:
                c = cells.get((m, FINAL, i, k))
                if c is not None and c.layout is not None:
                    fates[(m, k, i)] = P.fate(c)["nearest_at_first_close"]
                    objs |= set(fates[(m, k, i)])
    order = sorted(objs, key=lambda o: (o == P.NO_CLOSE, o))
    known = ["alphabet_soup_1", "bbq_sauce_1", "butter_1", "chocolate_pudding_1", "cream_cheese_1", "ketchup_1", "milk_1",
             "orange_juice_1", "salad_dressing_1", "tomato_sauce_1"]  # the ten LIBERO-Object objects, one colour each
    cmap = plt.get_cmap("tab10")
    ocol = {o: ("#dddddd" if o == P.NO_CLOSE else cmap(known.index(o) if o in known else 9)) for o in order}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, k in zip(axes, OBJ):
        labels, pos, x = [], [], 0.0
        for m in models:
            for i in INSTR:
                f = fates.get((m, k, i))
                if f is None:
                    continue
                bottom = 0
                for o in order:
                    v = f.get(o, 0)
                    if v:
                        ax.bar(x, v, bottom=bottom, color=ocol[o], width=0.8)
                        bottom += v
                labels.append(f"{m}\n{i}"); pos.append(x)
                x += 1
            x += 0.5
        ax.set_xticks(pos, labels, fontsize=7)
        ax.set_title(f"{k} (target {P.TARGET[k].replace('_1', '')}): nearest object at the first gripper close")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("trials / 50")
    handles = [plt.Rectangle((0, 0), 1, 1, color=ocol[o]) for o in order]
    fig.legend(handles, [o.replace("_1", "") for o in order], loc="upper center", ncol=min(len(order), 10), fontsize=8,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(fig_dir / "c_nearest.png", dpi=120); plt.close(fig)
    out["nearest"] = "figures/c_nearest.png"
    # 3. training loss, B0-32 next to B0 (50-step means from the training logs)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for name, t, col in (("B0-32 (pc_b0_32)", logs.get("pc_b0_32"), COLORS["B0-32"]), ("B0 (b0)", logs.get("b0"), COLORS["B0"])):
        if t and t.get("steps"):
            ax.plot([r["step"] for r in t["steps"]], [r["loss"] for r in t["steps"]], label=name, lw=0.9, color=col)
    ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("loss (mean of 50 steps)"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir / "c_train_loss.png", dpi=120); plt.close(fig)
    out["loss"] = "figures/c_train_loss.png"
    return out


# ---------------------------------------------------------------------------------------------------------------------
# numbers (GOAL_C.md 4)

COMBINED = [  # GOAL_C.md 4: questions 1 and 2 read together; anything else is written as "不确定"
    ("高于", "没有明显差别", "π0.5 也一样：B0 和论文的差距来自训练任务的划分；官方划分下 π0.5 和 π0 差不多"),
    ("高于", "低于", "划分有影响；官方划分下 π0.5 不如 π0"),
    ("高于", "高于", "划分有影响；官方划分下 π0.5 比 π0 好"),
    ("没有明显差别", "低于", "换成官方划分对 π0.5 不起作用，和 π0 不同"),
]
COMPS = {"Q1": ("B0-32", "B0"), "Q2": ("B0-32", "B32")}
SCOPES = (("Object", OBJ), ("Spatial", SPA), ("all4", tuple(P.HELD)))


def table_row(cells, m) -> dict | None:
    g = {k: cells.get((m, FINAL, "true", k)) for k in KEYS}
    if not all(g[k] for k in P.HELD):
        return None
    r = {k: g[k].k for k in P.HELD}
    r["Spatial"], r["Object"] = r["S1"] + r["S2"], r["O1"] + r["O2"]
    r["total"] = r["Spatial"] + r["Object"]
    r["gate_per_task"] = {k: g[k].k for k in P.TRAIN if g[k]}
    r["gate"] = sum(g[k].k for k in P.TRAIN) if all(g[k] for k in P.TRAIN) else None
    r["files"] = {k: str(c.path) for k, c in g.items() if c}
    return r


def compute(cells, pap) -> dict:
    num = {"summary": {m: table_row(cells, m) for m in ORDER}, "comparisons": {}, "paper_comparisons": {}, "fate": {},
           "checkpoints": {}}
    for q, (a, b) in COMPS.items():
        for scope, keys in SCOPES:
            ga, gb = get(cells, a, FINAL, "true", keys), get(cells, b, FINAL, "true", keys)
            if ga and gb:
                num["comparisons"][f"{q}/{scope}"] = {"model_a": a, "model_b": b, **P.paired(ga, gb, keys)}
    for m in ORDER:
        s = num["summary"][m]
        if s is None:
            continue
        r = {}
        for scope, keys, n in (("Object", OBJ, 100), ("O1", ("O1",), 50), ("O2", ("O2",), 50), ("Spatial", SPA, 100),
                               ("S1", ("S1",), 50), ("S2", ("S2",), 50)):
            k = sum(s[x] for x in keys)
            kp = sum(pap["per_task"][x] for x in keys)
            lo, hi = P.wilson(k, n)
            r[scope] = {"k": k, "n": n, "paper": kp, "wilson": [lo, hi], "verdict": P.paper_side(kp, n, lo, hi)}
        num["paper_comparisons"][m] = r
    v1 = num["comparisons"].get("Q1/Object", {}).get("verdict")
    v2 = num["comparisons"].get("Q2/Object", {}).get("verdict")
    row = next((i for i, (a, b, _) in enumerate(COMBINED) if a == v1 and b == v2), None)
    num["combined"] = {"Q1": v1, "Q2": v2, "row": None if row is None else row + 1,
                       "conclusion": "不确定" if row is None else COMBINED[row][2]}
    for m in ("B0", "B32", "B0-32"):
        for k in OBJ:
            cs = {i: cells.get((m, FINAL, i, k)) for i in INSTR}
            if all(c is not None and c.layout is not None for c in cs.values()):
                fs = {i: P.fate(cs[i]) for i in INSTR}
                num["fate"][f"{m}/{k}"] = {"per_instruction": fs, "rule": P.fate_rule(fs, k),
                                           "success": {i: cs[i].k for i in INSTR}}
    for m in ("B0", "B36", "B32", "B0-32"):
        for s in STEPS:
            g = get(cells, m, s, "true", tuple(P.HELD))
            if g:
                num["checkpoints"][f"{m}/{s}"] = {**{k: g[k].k for k in P.HELD}, "Object": g["O1"].k + g["O2"].k,
                                                  "Spatial": g["S1"].k + g["S2"].k}
    g = num["summary"].get("B0-32")
    num["gate"] = {m: {"total": num["summary"][m]["gate"], "per_task": num["summary"][m]["gate_per_task"],
                       "pass": num["summary"][m]["gate"] is not None and num["summary"][m]["gate"] >= P.GATE}
                   for m in ORDER if num["summary"][m] is not None}
    num["b0_32_gate_ok"] = bool(g and g["gate"] is not None and g["gate"] >= P.GATE)
    return num


def say(a: str, b: str, verdict: str | None) -> str:
    return {"高于": f"{a} 高于 {b}", "低于": f"{a} 低于 {b}", "没有明显差别": f"{a} 和 {b} 没有明显差别"}.get(verdict, f"{a} 对 {b} 不确定")


def ci(k: int, n: int) -> str:
    return P.fmt_ci(k, n)


# ---------------------------------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PCC / "outputs" / "report"))
    ap.add_argument("--mock", action="store_true", help="B32's cells stand in for B0-32's (script check); no DONE_C.json")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out)
    rep = PCC / "outputs" / "report"  # M1 records (render check, tests, re-check, cell checks)
    cells = collect(args.mock)
    pap = P.paper()
    xc = cross_check(cells)
    logs = {"pc_b0_32": parse_train_log(PCC / "logs" / f"train_{CFG}.log"), "b0": parse_train_log(B0_LOG)}
    sp = speed_test()
    ver = versions()
    cdiff = config_diff()
    tests = tests_summary()
    num = {"generated_utc": time.strftime("%F %T", time.gmtime()), "mock": args.mock, "paper": pap, "versions": ver,
           "config_diff_vs_b0": cdiff, "tests": tests, "cross_check": xc, **compute(cells, pap), "cells": {}}
    for (m, s, i, k), c in sorted(cells.items(), key=lambda x: str(x[0])):
        num["cells"][f"{m}/{s}/{i}/{k}"] = {"k": c.k, "n": c.n, "file": str(c.path)}
    S, C, PC_ = num["summary"], num["comparisons"], num["paper_comparisons"]
    md: list[str] = []
    w = md.append
    w("# pi0_check C：在官方的 32 个任务上训的只给指令的 π0.5（B0-32）")
    w("")
    if args.mock:
        w("> **MOCK：脚本检查用，B0-32 的格子用 B32 的代替，数字没有意义。**")
        w("")
    w(f"本报告由 `python pi0_check/C/scripts/make_report_c.py` 在 {num['generated_utc']} UTC 生成（{ver['host']}）。每个数字都由脚本从结果文件算出："
      "B0-32 的格子读自 `pi0_check/C/outputs/eval/b0_32/`；B0 第 29999 步 `true` 读自 relayout 的 b0h 格子（留出任务）和 contextflow_pi05 的 B0 训练任务格子，"
      "B0 的其余格子和 B32、B36 读自 `pi0_check/B/outputs/eval/`，A32 读自 `pi0_check/A/outputs/eval/a32/`（任务书第 1.5 节）；"
      "论文的数读自 `contextflow_pi05/GOAL.md` 第 49 行。M1、M2 的记录读自 `pi0_check/C/outputs/report/` 和训练日志（解析后存在 `outputs/report/train_logs_c.json`）。"
      "全部数字和对应文件在 `outputs/report/numbers_c.json`。任务书 `pi0_check/GOAL_C.md`，执行记录 `pi0_check/C/PROGRESS.md`。")
    w("")
    w("B0-32 和 B0 完全相同（我们的 contextflow_pi05 代码，从 pi05_base 出发，30k 步，batch 32，B0 的学习率、数据、36 个任务的分位数归一化统计量和 loss），"
      "只把训练任务从 B0 的 36 个换成官方的 32 个。")
    w("")

    # --- 1 settings
    w("## 1. 设置")
    w("")
    w("### 1.1 版本和机器")
    w("")
    rc = json.loads((rep / "render_check.json").read_text())
    g0 = rc["gpus"]["0"]
    same = all(v.get("top_sum") == g0["top_sum"] and v.get("wrist_sum") == g0["wrist_sum"] for v in rc["gpus"].values())
    pk = ver["packages"]
    w("| 项目 | 值 |")
    w("|---|---|")
    w(f"| 机器 | {rc['host']}，8 张 H20 |")
    w(f"| 渲染自检（`outputs/report/render_check.json`） | {len(rc['gpus'])} 张卡 top_sum {g0['top_sum']}、wrist_sum {g0['wrist_sum']}，全部相同 = {same} |")
    w(f"| 模型代码 | `pi0_check/C/code`（`pi0_check/B/code` 的克隆），分支 `{ver['branch']}`，从 `pc_b_m1`（{ver['pc_b_m1']}）开出；训练和评测用 tag `pc_c_m1`（{ver['pc_c_m1']}）；当前 `git describe` = `{ver['code_describe']}` |")
    w(f"| 评测外挂 | `layout_eval`（layout_test 的 tag `{ver['layout_lib']}`，自带纹理颜色修正） |")
    w(f"| openpi | `icl/openpi` {ver['openpi']} |")
    w(f"| Python 环境 | Python {ver['python']}，jax {pk['jax']}，jaxlib {pk['jaxlib']}，flax {pk['flax']}，numpy {pk['numpy']}，mujoco {pk['mujoco']}，optax {pk['optax']}，orbax {pk['orbax-checkpoint']} |")
    w("")
    w("### 1.2 B0-32 对 B0 的配置差别")
    w("")
    w(f"`pc_b0_32` 和 `b0` 的配置对象逐字段比较（脚本读 `pi0_check/C/code` 的 `contextflow/config.py` 得出）：`TrainConfig` {cdiff['train_fields']} 个字段里不同的只有下面 {len(cdiff['train_diff'])} 个，"
      f"其余 {len(cdiff['train_equal'])} 个相同；`ContextFlowConfig` {cdiff['model_fields']} 个字段{'全部相同' if not cdiff['model_diff'] else '不同的有 ' + str(cdiff['model_diff'])}。")
    w("")
    w("| 字段 | `b0` | `pc_b0_32` |")
    w("|---|---|---|")
    for k, (a, b) in cdiff["train_diff"].items():
        w(f"| `{k}` | `{a}` | `{b}` |")
    w("")
    w(f"相同的部分（B0 的配方）：从 `{cdiff['init_params']}` 出发；{cdiff['lr_schedule']}；{cdiff['optimizer']}；30k 步，batch 32，无 EMA，seed 42，SigLIP 也训练；"
      f"数据 `{cdiff['data_dir']}`，分位数归一化统计量 `{cdiff['norm_stats']}`（36 个任务的绝对动作，不重算）；只算前 7 维的 loss；π0.5 的提示词格式（状态离散成文字放进前缀）。"
      "训练都在 8 张卡上（FSDP 8，`XLA_PYTHON_CLIENT_PREALLOCATE=false`、`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`）。")
    w("")
    w("### 1.3 划分和数据")
    w("")
    sp_c, sp_b = sha256(PCC / "data/splits.json"), sha256(P.PB / "data/splits.json")
    num["splits"] = {"file": str(PCC / "data/splits.json"), "sha256": sp_c, "b_file": str(P.PB / "data/splits.json"), "b_sha256": sp_b,
                     "official32_train_task_indices": json.loads((PCC / "data/splits.json").read_text())["official32_train_task_indices"]}
    tc = tests.get("test_pi0_check_c", {})
    w(f"- 划分文件 `pi0_check/C/data/splits.json`：sha256 `{sp_c}`，和 `pi0_check/B/data/splits.json`（`{sp_b}`）{'逐字节相同' if sp_c == sp_b else '**不同**'}。"
      f"`official32_train_task_indices`（LeRobot task_index）：{num['splits']['official32_train_task_indices']}。")
    if tc.get("dropped"):
        w(f"- 和 B0 的 36 个比，多去掉的 4 个任务（task_index，指令）：{tc['dropped']}。")
    if tc.get("datasets"):
        w(f"- 训练数据集（`train.CFDataLoader` 拿到的数据集，测试日志 `outputs/report/tests_c.log`；任务数、示范条数、帧数）：{tc['datasets']}。")
    if tc.get("norm_stats"):
        w(f"- 归一化统计量：`{tc['norm_stats'][0]}`，sha256 `{tc['norm_stats'][1]}`，b0 和 pc_b0_32 读的是同一个文件。")
    w("")
    w("### 1.4 测试（任务书第 3.3 节，CPU）")
    w("")
    tb = tests.get("b0_unchanged", {})
    w(f"`contextflow/tests/test_pi0_check_c.py`：{'; '.join(tc.get('summary') or ['（没有日志）'])}；"
      f"`contextflow/tests/test_pi0_check.py -k b0_unchanged`：{'; '.join(tb.get('summary') or ['（没有日志）'])}。")
    w("")
    w("| 测试 | 结果 | 内容 |")
    w("|---|---|---|")
    res_c, res_b = tc.get("results", {}), tb.get("results", {})
    w(f"| 配置只差训练任务（`test_config_differs_only_in_training_tasks`） | {res_c.get('test_config_differs_only_in_training_tasks', '—')} | 不同的字段只有 `name`、`split`、`splits_path`（见 1.2） |")
    w(f"| 数据正好 32 个任务（`test_training_data_is_official32`） | {res_c.get('test_training_data_is_official32', '—')} | {tc.get('datasets', '')}；指令和 pc_b32 的训练数据集逐字相同，等于 40 个任务去掉官方 `LIBERO_UNSEEN_TASKS`；样本和统计量是 b0 的 |")
    w(f"| B0 不变（`test_pi0_check.py::test_b0_unchanged`） | {res_b.get('test_b0_unchanged', '—')} | b0 的配置、数据集样本、真实尺寸模型带增强的 loss 和 `sample_actions` 和 {(tb.get('b0_bitwise') or ['ce84a63'])[0]} 逐位相同 |")
    w(f"| 同一批数据第 0 步一样（`test_step0_same_loss`） | {res_c.get('test_step0_same_loss', '—')} | dummy 尺寸，同一份随机参数、同一批训练帧、同一个 rng：{tc.get('step0', '')} |")
    w(f"| 推理输入和训练相同（`test_policy_inputs_equal_training_inputs_pc_b0_32`） | {res_c.get('test_policy_inputs_equal_training_inputs_pc_b0_32', '—')} | 任务 {tc.get('policy', '')} 的训练帧：`--config pc_b0_32` 的策略发给模型的图像、token、mask 和训练样本逐位相同，也和 `--config b0` 的相同 |")
    ck = tc.get("checkpoint") or ["", ""]
    w(f"| 能加载检查点（`test_checkpoint_loads_with_pc_b0_32`） | {res_c.get('test_checkpoint_loads_with_pc_b0_32', '—')} | `{ck[0]}`：{ck[1]} |")
    w("")
    w("测试里关掉了 JAX 的持久编译缓存：jax 0.5.3 在 CPU 上从缓存加载的可执行文件算 `jax.random.beta` 和新编译的不一样（`outputs/report/jax_cache_probe.log`；"
      "GPU 上两者相同），会让第 0 步的逐位比较失败一次（第一轮的日志 `outputs/report/tests_c_first_run.log`）。训练和评测在 GPU 上，不受影响。")
    w("")
    w("### 1.5 协议复核（任务书第 3.5 节）")
    w("")
    pr = json.loads((rep / "protocol_recheck.json").read_text())
    num["protocol_recheck"] = {k: {kk: v[kk] for kk in ("successes", "difference", "identical_trials", "same_success", "same_steps",
                                                         "same_first_close_step", "same_first_close_nearest", "reference_host",
                                                         "reference_code", "rerun_host", "rerun_code")} for k, v in pr["cells"].items()}
    num["protocol_recheck"]["pass"] = pr["pass"]
    w("B0 第 29999 步，用本机和 `pi0_check/C/code` 重跑 relayout 的 b0h 的 S2、O2 两格，逐次对照（`outputs/report/protocol_recheck.json`）：")
    w("")
    w("| 格子 | b0h | 重跑 | 差 | 成败相同 | 步数相同 | 第一次合夹爪的步数相同 | 合夹爪时最近的物体相同 | 完全相同的试验 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for k, c in pr["cells"].items():
        w(f"| {k} | {c['successes'][0]}/50 | {c['successes'][1]}/50 | {c['difference']:+d} | {c['same_success']}/50 | {c['same_steps']}/50 | "
          f"{c['same_first_close_step']}/50 | {c['same_first_close_nearest']}/50 | {c['identical_trials']}/50 |")
    w("")
    c0 = next(iter(pr["cells"].values()))
    w(f"b0h 在 {c0['reference_host']} 上用 relayout 代码 {c0['reference_code']} 跑；重跑在 {c0['rerun_host']}，代码 `{c0['rerun_code']}`（`pc_c_m1` 的父提交，只差测试文件）。"
      f"差不超过 8 次：{'通过' if pr['pass'] else '**没通过**'}。")
    w("")
    w("### 1.6 训练（和 B0 并排）和速度")
    w("")
    tl_out = {"pc_b0_32": logs["pc_b0_32"], "b0": logs["b0"], "speed_test": sp}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_logs_c.json").write_text(json.dumps(tl_out, indent=0, default=str))
    ckpts = {s: (CKPT / str(s) / "params").is_dir() for s in STEPS}
    num["training"] = {}
    w("| 模型 | 第 0 步 loss | 最后记录的步 | 最后 1000 步平均 loss | 中位 s/步 | 墙钟（小时） | loss 都是有限值 | 日志 |")
    w("|---|---|---|---|---|---|---|---|")
    for name, key, logname in (("B0-32", "pc_b0_32", "`pi0_check/C/logs/train_pc_b0_32.log`"), ("B0", "b0", "`contextflow_pi05/logs/train_b0.log`")):
        t = logs[key]
        if not t.get("steps"):
            w(f"| {name} | — | — | — | — | — | — | {logname}（还没有） |")
            continue
        lk = max(t["loss_per_1000"])
        num["training"][name] = {"step0_loss": t["step0"]["loss"], "last_step": t["last_step"], "last_1000_mean_loss": t["loss_per_1000"][lk]["mean_loss"],
                                 "median_s_per_step": t["median_s_per_step"], "wall_hours": t["wall_hours"], "all_finite": t["all_finite"], "log": t["log"]}
        wh = "—" if t["wall_hours"] is None else f"{t['wall_hours']:.2f}"
        w(f"| {name} | {t['step0']['loss']:.4f} | {t['last_step']} | {t['loss_per_1000'][lk]['mean_loss']:.4f}（{lk}–{lk + 999}） | {t['median_s_per_step']} | "
          f"{wh} | {t['all_finite']} | {logname} |")
    w("")
    w(f"B0-32 的检查点（`pi0_check/C/outputs/checkpoints/pc_b0_32/run/`）：" + "，".join(f"第 {s} 步 {'在' if v else '**不在**'}" for s, v in ckpts.items()) + "。"
      "B0 的墙钟按日志里第一个和最后一个时间戳算。第 0 步 loss 不同是因为第一批数据不同（两个数据集不同，shuffle 出的第一批也不同）。")
    num["training"]["checkpoints"] = {str(s): v for s, v in ckpts.items()}
    w("")
    if sp.get("exists"):
        num["speed_test"] = {k: sp.get(k) for k in ("median_s_per_step", "startup_seconds_to_first_progress", "data_loader_ready",
                                                    "train_state_ready", "first_progress", "peak_mib_per_gpu", "step0", "starts", "ends")}
        mem = sp.get("peak_mib_per_gpu") or {}
        peak = f"{max(mem.values()):,}" if mem else "—"
        w(f"测速（M1，`logs/speed_pc_b0_32.log`，200 步，8 张卡）：中位 {sp['median_s_per_step']} s/步；从启动到第一次进度输出（第 0 步之后）{sp.get('startup_seconds_to_first_progress')} s"
          f"（第一批数据 {sp.get('data_loader_ready')}，训练状态 {sp.get('train_state_ready')}）；第 0 步 loss {sp['step0']['loss']:.4f}；"
          f"每张卡显存峰值 {peak} MiB（`logs/speed_gpu.csv`）。B0 的中位速度见上表。")
        w("")
    w("每 1000 步的平均 loss（每格是该 1000 步里每 50 步一次的 loss 记录的平均）：")
    w("")
    w("| 步 | B0-32 | B0 |")
    w("|---|---|---|")
    ks = sorted(set(logs["pc_b0_32"].get("loss_per_1000", {})) | set(logs["b0"].get("loss_per_1000", {})))
    for k in ks:
        a = logs["pc_b0_32"].get("loss_per_1000", {}).get(k)
        b = logs["b0"].get("loss_per_1000", {}).get(k)
        fa = "—" if a is None else f"{a['mean_loss']:.4f}"
        fb = "—" if b is None else f"{b['mean_loss']:.4f}"
        w(f"| {k}–{k + 999} | {fa} | {fb} |")
    w("")
    figs = figures(cells, pap, logs, out_dir / "figures")
    w(f"![训练 loss：B0-32 和 B0]({figs['loss']})")
    w("")

    # --- 2 summary table
    w("## 2. 总表（第 29999 步，`true` 指令，颜色修正后；每格成功次数 / 50，[ ] 是 Wilson 95% 区间，%）")
    w("")
    w("| 模型 | 底座 | 代码 | 训练任务 | S1 | S2 | O1 | O2 | Spatial（/100） | Object（/100） | 4 个任务合计（/200） | 训练门槛（/200） |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    pt = pap["per_task"]
    w(f"| 论文 π0 | π0 | 官方 | 论文 | {pt['S1']} | {pt['S2']} | {pt['O1']} | {pt['O2']} | {pap['Spatial']} | {pap['Object']} | {pap['total']} | — |")
    for m in ORDER:
        r = S[m]
        if r is None:
            w(f"| {m} | {DESC[m][0]} | {DESC[m][1]} | {DESC[m][2]} | 待评测 | | | | | | | |")
            continue
        gate = "—" if r["gate"] is None else f"{ci(r['gate'], 200)}{'' if r['gate'] >= P.GATE else '（**未过门槛**）'}"
        bold = "**" if m == "B0-32" else ""
        w(f"| {bold}{m}{bold} | {DESC[m][0]} | {DESC[m][1]} | {DESC[m][2]} | {' | '.join(ci(r[k], 50) for k in P.HELD)} | "
          f"{ci(r['Spatial'], 100)} | **{ci(r['Object'], 100)}** | {ci(r['total'], 200)} | {gate} |")
    w("")
    w("- 论文的数是项目页的百分比乘 50（论文没有逐次结果），来源 `contextflow_pi05/GOAL.md` 第 49 行。B0 第 29999 步的留出任务是 relayout 的 b0h 格子；"
      "B0 的训练门槛来自 contextflow_pi05 的格子（没开颜色修正），其余模型的训练门槛都按本协议（颜色修正）。")
    w("- 训练门槛 = TS1（libero_spatial 6）+ TS2（libero_spatial 4）+ TO1（libero_object 9）+ TO2（libero_object 4），要求 ≥ 140/200。"
      + ("B0-32 的门槛：" + ("待评测" if S["B0-32"] is None or S["B0-32"]["gate"] is None else
                           f"{'，'.join(f'{k} {v}/50' for k, v in S['B0-32']['gate_per_task'].items())}，合计 {S['B0-32']['gate']}/200，"
                           + ("**过了**。" if num["b0_32_gate_ok"] else "**没过，按第 4 节不进结论**。"))))
    w("")

    # --- 3 comparisons
    w("## 3. 比较（任务书第 4 节的规则，评测前定好）")
    w("")
    w("主指标是第 29999 步 Object（O1 + O2，100 次）的成功次数。两个模型比：按（任务，初始状态）配对，100 对，双侧精确 McNemar；"
      "差 ≥ 20 次且 p < 0.01 为高于 / 低于，差 < 10 次且 p ≥ 0.05 为没有明显差别，其他为不确定。Spatial、4 个任务合计只作补充。")
    w("")
    w("| 问题 | 比较 | 范围 | 前者 | 后者 | 差 | 不一致的对数（只有前者成功 / 只有后者成功） | p | 结论 |")
    w("|---|---|---|---|---|---|---|---|---|")
    qname = {"Q1": "1 划分（π0.5）", "Q2": "2 底座（官方划分）"}
    for q in COMPS:
        for scope, _ in SCOPES:
            r = C.get(f"{q}/{scope}")
            label = {"Object": "Object", "Spatial": "Spatial（补充）", "all4": "4 个任务（补充）"}[scope]
            if r is None:
                w(f"| {qname[q]} | {COMPS[q][0]} 对 {COMPS[q][1]} | {label} | 待评测 | | | | | |")
                continue
            w(f"| {qname[q]} | {r['model_a']} 对 {r['model_b']} | {label} | {r['a']}/{r['n']} | {r['b']}/{r['n']} | {r['diff']:+d} | "
              f"{r['discordant']}（{r['a_only']} / {r['b_only']}） | {P.fmt_p(r['p'])} | {say(r['model_a'], r['model_b'], r['verdict'])}"
              f"{'' if scope == 'Object' else '（补充）'} |")
    w("")
    cb = num["combined"]
    w("问题 1、2 合起来（第 4 节的表；都不符合就写“不确定”）：")
    w("")
    w("| 问题 1（B0-32 对 B0） | 问题 2（B0-32 对 B32） | 结论 | 本次 |")
    w("|---|---|---|---|")
    for j, (a, b, text) in enumerate(COMBINED):
        w(f"| {a} | {b} | {text} | {'**← 成立**' if cb['row'] == j + 1 else ''} |")
    w("")
    w(f"本次：问题 1 是“{cb['Q1']}”，问题 2 是“{cb['Q2']}”，" + (f"第 {cb['row']} 行成立：**{cb['conclusion']}**。" if cb["row"] else "四行都不成立：**不确定**。"))
    w("")
    w("和论文比：论文没有逐次结果，不能配对。论文的数落在 B0-32 的 Wilson 95% 区间里算“和论文一致”，否则按区间在论文值的哪一侧写“低于论文”或“高于论文”。")
    w("")
    w("| 模型 | 范围 | 成功 | Wilson 95% | 论文 | 结论 |")
    w("|---|---|---|---|---|---|")
    for scope in ("Object", "O1", "O2", "Spatial", "S1", "S2"):
        r = PC_.get("B0-32", {}).get(scope)
        if r is None:
            w(f"| B0-32 | {scope} | 待评测 | | | |")
            continue
        w(f"| B0-32 | {scope}{'' if scope in ('Object', 'O1', 'O2') else '（补充）'} | {r['k']}/{r['n']} | [{100 * r['wilson'][0]:.0f}%, {100 * r['wilson'][1]:.0f}%] | {r['paper']}/{r['n']} | {r['verdict']} |")
    w("")
    w("### 中间检查点（第 10000、20000 步，只作补充，不进结论）")
    w("")
    w(f"![留出任务随检查点的变化]({figs['checkpoints']})")
    w("")
    w("| 模型 | 检查点 | S1 | S2 | O1 | O2 | Spatial | Object |")
    w("|---|---|---|---|---|---|---|---|")
    for m in ("B0", "B36", "B32", "B0-32"):
        for s in STEPS:
            r = num["checkpoints"].get(f"{m}/{s}")
            if r is None:
                w(f"| {m} | {s} | 待评测 | | | | | |")
                continue
            w(f"| {m} | {s} | {r['S1']} | {r['S2']} | {r['O1']} | {r['O2']} | {r['Spatial']} | {r['Object']} |")
    w("")
    w("B0 第 10000、20000 步是 pi0_check B 的小检查（`pi0_check/B/outputs/eval/b0/`），第 29999 步是 relayout 的 b0h。")
    w("")

    # --- 4 fate
    w("## 4. 去向（第 29999 步，O1、O2，三种指令）")
    w("")
    w("每格 50 次：第一次合夹爪时离哪个物体最近（`first_close.dist_objects_now` 里最小的，不算篮子；没合上单独算一类），抓起了什么（`lifted`，抬高超过 5 cm），"
      "什么进过篮子（`goal_predicates` 在某一步为真）。读自各格的 `task_XX.layout.json`。`butter` 是 `pick up the butter and place it in the basket`（libero_object 6，"
      "所有划分里都是训练任务），`empty` 是空指令；“原任务成功”一律按原任务判定（O1：牛奶进篮子；O2：番茄酱罐进篮子）。")
    w("")
    w(f"![第一次合夹爪时最近的物体]({figs['nearest']})")
    w("")
    w("| 模型 | 任务 | 指令 | 合夹爪时最近的物体 | 抓起 | 进篮子 | 原任务成功 |")
    w("|---|---|---|---|---|---|---|")
    show = lambda d: "，".join(f"{P.cn(o)} {x}" for o, x in d.items()) or "—"  # noqa: E731
    for m in ("B0", "B32", "B0-32"):
        for k in OBJ:
            fr = num["fate"].get(f"{m}/{k}")
            for i in INSTR:
                if fr is None:
                    w(f"| {m} | {k} | {i} | 待评测 | | | |")
                    continue
                f = fr["per_instruction"][i]
                w(f"| {m} | {k} | {i} | {show(f['nearest_at_first_close'])} | {show(f['lifted'])} | {show(f['in_basket'])} | {fr['success'][i]}/50 |")
    w("")
    w("| 模型 | 任务 | `true` 离目标最近 | `butter` 离黄油最近 | 最常去的物体（true / butter / empty） | `true` 时最常去的物体在三种指令下的比例 | 判定 |")
    w("|---|---|---|---|---|---|---|")
    for m in ("B0", "B32", "B0-32"):
        for k in OBJ:
            fr = num["fate"].get(f"{m}/{k}")
            if fr is None:
                w(f"| {m} | {k} | 待评测 | | | | |")
                continue
            r = fr["rule"]
            modes = " / ".join(P.cn(r["modes"][i]) for i in INSTR)
            sh = " / ".join(f"{100 * r['mode_shares'][i]:.0f}%" for i in INSTR)
            w(f"| {m} | {k} | {100 * r['target_share_true']:.0f}% | {100 * r['butter_share_butter']:.0f}% | {modes} | {sh} | {r['rule']} |")
    w("")
    w("判定规则（第 4 节）：“按物体名找目标”= `true` 时离目标最近的 ≥ 50%，并且 `butter` 时离黄油最近的 ≥ 50%；"
      "“不看物体名”= 三种指令下最常去的是同一个物体，而且它的比例两两相差都不到 20 个百分点；其他照实写。")
    w("")

    # --- 5 answers
    w("## 5. 回答第 0 节的 5 个问题")
    w("")
    gate_ok = num["b0_32_gate_ok"]
    if not gate_ok:
        w("**注意：B0-32 的训练门槛" + ("还没有结果" if S["B0-32"] is None or S["B0-32"]["gate"] is None else f" {S['B0-32']['gate']}/200 低于 140")
          + "，按第 4 节不进结论。下面只列出数字和按规则算出的判定，不作为结论。**")
        w("")
    ans = {}
    for q, title in (("Q1", "1. 划分对 π0.5 的作用：B0-32 比 B0 高吗？"), ("Q2", "2. 官方划分下底座的作用：B0-32 和 B32 一样吗？")):
        r = C.get(f"{q}/Object")
        a, b = COMPS[q]
        if r is None:
            w(f"**{title}** 待评测。")
            w("")
            continue
        rs = C.get(f"{q}/Spatial")
        ans[q] = {"verdict": r["verdict"], "a": r["a"], "b": r["b"], "diff": r["diff"], "p": r["p"]}
        w(f"**{title}** Object：{a} {r['a']}/100，{b} {r['b']}/100，差 {r['diff']:+d}；不一致的 {r['discordant']} 对里只有 {a} 成功 {r['a_only']} 对、只有 {b} 成功 {r['b_only']} 对，"
          f"p = {P.fmt_p(r['p'])}：**{say(a, b, r['verdict'])}**。"
          + ("" if rs is None else f"（补充：Spatial {rs['a']} 对 {rs['b']}，差 {rs['diff']:+d}，p = {P.fmt_p(rs['p'])}。）"))
        w("")
    w(f"问题 1、2 合起来：问题 1“{cb['Q1']}”、问题 2“{cb['Q2']}”，" + (f"第 4 节的表第 {cb['row']} 行：**{cb['conclusion']}**。" if cb["row"] else "第 4 节的表四行都不符合：**不确定**。"))
    w("")
    pr3 = PC_.get("B0-32")
    if pr3:
        o = pr3["Object"]
        ans["Q3"] = {"verdict": o["verdict"], "k": o["k"], "wilson": o["wilson"], "paper": o["paper"]}
        w(f"**3. 和论文比：** B0-32 的 Object {o['k']}/100（Wilson 95% [{100 * o['wilson'][0]:.0f}%, {100 * o['wilson'][1]:.0f}%]），论文 π0 {o['paper']}/100：**{o['verdict']}**。逐个任务："
          + "；".join(f"{t} {pr3[t]['k']}/50 对论文 {pr3[t]['paper']}/50（[{100 * pr3[t]['wilson'][0]:.0f}%, {100 * pr3[t]['wilson'][1]:.0f}%]），{pr3[t]['verdict']}" for t in ("O1", "O2", "S1", "S2"))
          + "（S1、S2 只作补充）。")
    else:
        w("**3. 和论文比：** 待评测。")
    w("")
    w("**4. 去向**（第 4 节的两张表）：")
    w("")
    for k in OBJ:
        parts = []
        for m in ("B0-32", "B0", "B32"):
            fr = num["fate"].get(f"{m}/{k}")
            if fr is None:
                parts.append(f"{m} 待评测")
                continue
            r = fr["rule"]
            fi = fr["per_instruction"]

            def top(i):
                d = fi[i]["nearest_at_first_close"]
                o = max(d, key=lambda x: (d[x], x))
                return f"{P.cn(o)} {d[o]}/50"
            change = "三种指令下最常去的是同一个物体" if r["same_mode"] else "最常去的物体随指令变了"
            parts.append(f"{m}：`true` 时最常离{top('true')}（离目标{P.cn(P.TARGET[k])} {100 * r['target_share_true']:.0f}%），`butter` 时最常离{top('butter')}（离黄油 "
                         f"{100 * r['butter_share_butter']:.0f}%），`empty` 时最常离{top('empty')}；{change}；判定“{r['rule']}”")
        w(f"- {k}（目标{P.cn(P.TARGET[k])}）　" + "。".join(parts) + "。")
    w("")
    ans["Q4"] = {f"{m}/{k}": num["fate"][f"{m}/{k}"]["rule"]["rule"] for m in ("B0-32", "B0", "B32") for k in OBJ if f"{m}/{k}" in num["fate"]}
    mids = [f"第 {s} 步 Object {num['checkpoints'][f'B0-32/{s}']['Object']}/100、Spatial {num['checkpoints'][f'B0-32/{s}']['Spatial']}/100"
            for s in STEPS if f"B0-32/{s}" in num["checkpoints"]]
    w("**5. 中间检查点（只作补充，不进结论）：** B0-32 " + ("；".join(mids) if mids else "待评测") + "。B0、B36、B32 的见第 3 节末尾的表和图。")
    w("")
    num["answers"] = ans

    # --- 6 limitations
    w("## 6. 局限")
    w("")
    lim = LIMIT_SOURCE.read_text()
    mm = re.search(r"6\. \*\*单次训练的随机波动很大[^\n]*?(\d+)/200 对 (\d+)/200", lim)
    var = f"{mm.group(1)} 对 {mm.group(2)}/200" if mm else "（没读到）"
    num["limitations"] = {"same_config_two_runs_held_out": var, "source": str(LIMIT_SOURCE)}
    w(f"- 每个模型只训了一次。同配置的两次训练在留出任务上差过 {var}（`embodied_icl/outputs/cf_check/REPORT.md` 结论第 6 条）。")
    w("- 统计量用的是 B0 的 36 个任务的（B0-32、B32 都没有按 32 个任务重算；任务书第 8 节不在范围内）。")
    w("- 评测用 MuJoCo 3.8.1 加纹理颜色修正（`eicl.cf_colorspace_eval`），不是论文原本的渲染环境。")
    w("- B0 的训练门槛（contextflow_pi05 的格子）没开颜色修正；B0-32 的门槛按本协议（颜色修正）测。")
    w("- B0-32 对 B32 不只差底座，还差底座带来的状态输入（文字对连续 token）、时间编码（adaRMS 对 MLP）和提示词格式（`pi0_check/GOAL.md` 第 1.4、4.2 节）。")
    w("- 论文没有逐次结果，和论文只能比区间。")
    w("")

    # --- 7 checks and files
    w("## 7. 核对和文件")
    w("")
    checks = {}
    for name in ("recheck", "m3"):
        pth = rep / f"cells_check_{name}.json"
        if pth.exists():
            cc = json.loads(pth.read_text())
            checks[name] = {"ok": cc["ok"], "cells": cc["cells"], "all_ok": cc["all_ok"], "file": str(pth)}
            w(f"- `outputs/report/cells_check_{name}.json`（`scripts/check_cells.py {name}`）：{cc['ok']}/{cc['cells']} 格通过（50 次、初始状态 0–49、seed 7、replan 5、"
              "`--perturb none`、`layout_m1`、配置和检查点、指令条件和实际发给模型的指令、颜色修正、代码版本）。")
        else:
            w(f"- `outputs/report/cells_check_{name}.json`：还没有。")
    num["cells_check"] = checks
    w(f"- 已有模型的数和合并报告对照（`pi0_check/report/numbers.json`，{xc['cells_compared']} 格的成功次数和文件、B0 和 B32 的 {xc['fate_tables_compared']} 张去向表；"
      f"A 的 `DONE_A.json` {xc['done_a_cells_compared']} 格）：{'全部相同' if xc['ok'] else '有不同：' + str(xc['differences'][:5])}。")
    w("- 结果：`pi0_check/C/outputs/eval/b0_32/<步数>/<true|butter|empty>/<suite>/task_XX.json` 和 `.layout.json`；协议复核 `pi0_check/C/outputs/eval/b0h_recheck/29999/true/`。")
    w("- 检查点：`pi0_check/C/outputs/checkpoints/pc_b0_32/run/<10000|20000|29999>`；训练日志 `pi0_check/C/logs/train_pc_b0_32.log`（解析后 `outputs/report/train_logs_c.json`）。")
    w("- 本报告的数字：`outputs/report/numbers_c.json`；图：`outputs/report/figures/`；完成记录 `pi0_check/C/outputs/DONE_C.json`。")
    text = "\n".join(md) + "\n"
    for h in ("## 1. 设置", "## 2. 总表", "## 3. 比较", "## 4. 去向", "## 5. 回答", "## 6. 局限", "## 7. 核对",
              *(f"**{i}. " for i in range(1, 6))):
        assert h in text, f"report section missing: {h}"
    (out_dir / "REPORT_C.md").write_text(text)
    (out_dir / "numbers_c.json").write_text(json.dumps(num, indent=1, ensure_ascii=False, default=str))

    def inline(mo):
        p = out_dir / mo.group(2)
        return f"![{mo.group(1)}](data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()})"

    (out_dir / "REPORT_C_inline.md").write_text(re.sub(r"!\[([^\]]*)\]\((figures/[^)]+\.png)\)", inline, text))
    print(f"wrote {out_dir / 'REPORT_C.md'}, REPORT_C_inline.md, numbers_c.json ({len(cells)} cells); Q1 {cb['Q1']}, Q2 {cb['Q2']}, "
          f"combined: {cb['conclusion']}; gate ok {gate_ok}")
    if not args.mock:
        if gate_ok and checks.get("m3", {}).get("all_ok"):
            write_done(num, checks, ver, out_dir)
        else:  # GOAL_C.md 4 / 7: below the gate (or M3 not checked) there is nothing to conclude; stop and ask
            print(f"DONE_C.json not written: B0-32 gate ok {gate_ok}, M3 checks {checks.get('m3')}")


def write_done(num: dict, checks: dict, ver: dict, out_dir: pathlib.Path) -> None:
    """outputs/DONE_C.json (GOAL_C.md 5): every cell with its path, model, checkpoint path and step, code version,
    completion time and check result."""
    by_key = {v: k for k, v in KEYS.items()}
    cells = []
    for name in ("m3", "recheck"):
        pth = PCC / "outputs/report" / f"cells_check_{name}.json"
        if not pth.exists():
            continue
        for r in json.loads(pth.read_text())["results"]:
            model, step, instr, suite, tid = r["cell"].split(":")
            f = pathlib.Path(r["file"])
            fl = f.with_name(f.name.replace(".json", ".layout.json"))
            res, lay = (json.loads(f.read_text()), json.loads(fl.read_text())) if r["exists"] else ({}, {})
            cells.append({"model": model, "config": res.get("args", {}).get("config"), "step": int(step), "instruction": instr,
                          "task": by_key[(suite, int(tid))], "suite": suite, "task_id": int(tid), "path": str(f), "layout_path": str(fl),
                          "checkpoint": res.get("args", {}).get("checkpoint"), "num_success": res.get("num_success"),
                          "num_trials": res.get("num_trials"), "prompt": (res.get("instruction") or {}).get("prompt"),
                          "code_version": lay.get("model_code_version"), "code_commit": r.get("code_commit"),
                          "layout_eval": lay.get("layout_eval"), "host": lay.get("host"), "finished_utc": lay.get("time_utc"),
                          "check_ok": r["ok"], "failed_checks": [k for k, v in (r.get("checks") or {}).items() if not v]})
    m3 = checks.get("m3", {})
    all_ok = bool(m3.get("all_ok")) and m3.get("cells") == 20 and bool(checks.get("recheck", {}).get("all_ok")) \
        and num["cross_check"]["ok"] and num["protocol_recheck"]["pass"] and all(num["training"]["checkpoints"].values())
    done = {"task": "pi0_check/GOAL_C.md", "root": str(PCC), "host": ver["host"], "time_utc": time.strftime("%F %T", time.gmtime()),
            "code": {"repo": str(PCC / "code"), "branch": ver["branch"], "tag": "pc_c_m1", "commit": ver["pc_c_m1"], "describe": ver["code_describe"]},
            "layout_lib": ver["layout_lib"], "pcc_repo": ver["pcc_repo"],
            "model": {"name": "B0-32", "config": CFG, "checkpoints": {str(s): str(CKPT / str(s)) for s in STEPS},
                      "checkpoints_exist": num["training"]["checkpoints"]},
            "training": {k: v for k, v in num["training"].items() if k != "checkpoints"},
            "report": {"md": str(out_dir / "REPORT_C.md"), "inline": str(out_dir / "REPORT_C_inline.md"), "figures": str(out_dir / "figures")},
            "numbers": str(out_dir / "numbers_c.json"),
            "gate": num["gate"].get("B0-32"), "answers": num["answers"], "combined": num["combined"],
            "checks": {"cells_m3": m3, "cells_recheck": checks.get("recheck"), "protocol_recheck_pass": num["protocol_recheck"]["pass"],
                       "cross_check_existing_results": num["cross_check"]["ok"],
                       "tests": {k: v.get("summary") for k, v in num["tests"].items()}},
            "checks_all_ok": all_ok, "cells": cells}
    (PCC / "outputs" / "DONE_C.json").write_text(json.dumps(done, indent=1, ensure_ascii=False, default=str))
    print(f"wrote {PCC / 'outputs' / 'DONE_C.json'}: {len(cells)} cells, checks_all_ok {all_ok}")


if __name__ == "__main__":
    main()
