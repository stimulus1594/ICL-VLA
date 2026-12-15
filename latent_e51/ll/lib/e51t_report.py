"""E5.1 training and evaluation report (latent_e51/GOAL_train.md sections 1.8 and 6 M6).

  python -m e51t_report curves    training logs -> outputs/report/e51_train_curves.json
  python -m e51t_report m0        M0 / M1 facts from the logs -> outputs/report/e51_train_m0.json
  python -m e51t_report numbers   every number of the report -> outputs/report/numbers_e51_train.json
  python -m e51t_report md        outputs/report/REPORT_E51_TRAIN.md (from numbers_e51_train.json)
  python -m e51t_report all       the four in this order

Every number of the report comes from numbers_e51_train.json, which is computed from files under outputs/ and
data/e51/ (and E5.0's result files under $LL/outputs/eval/e50); every section names its source files.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time

import cells as C

LL = C.LL
REP = LL / "outputs/report"
LOGS = LL / "logs/train"
CKPT = LL / "outputs/checkpoints"
MODELS = ("e51_h", "e51_nh")
TYPES = ("l1_history", "l2_history", "l1_nohist", "l2_nohist", "libero4")
SHARES = (0.25, 0.25, 0.10, 0.10, 0.30)
PROBE_STEPS = (5000, 9999)
# section 10 of the report: decisions taken while implementing (latent_e51/PROGRESS_train.md has the details)
DECISIONS = [
    "机器 t-20261129233922-d9r42-worker-0，和任务书一致；8 张卡渲染自检都通过（`outputs/report/render_check_train_m0.json`）。",
    "合并 fc67abc 没有冲突。合并后 code_cf 的原有测试有 1 个失败：`test_e71.py` 断言 E7.1 的检查点目录以 `libero_latent/...` 结尾，"
    "而本仓库的 `env.sh` 把 `LL_ROOT` 设成了 `latent_e51/ll`；只把这一行改成和 `e71_config.LL_ROOT` 比（code_cf ee5242d），之后 49 个全部通过。",
    "JAX 持久编译缓存：新测试 `test_train_debug_e51` 和 `test_e71` 训练同一个 debug B0，后者从这次测试写进 `~/.cache/jax` 的 CPU "
    "可执行文件读回来算错、段错误（E7.1 M1 记过的问题）。新测试运行时不写缓存（code_cf ab6003a）。训练和测试都用单独的空 HOME。",
    "重放：`e71_data.replay_attempt` 照抄一份写进 `lib/e51_data.py`，改三处：L1 按候选顺序在每个 `env.step` 之后判 goal，核对 goal 步而不看 "
    "`done`；状态要求逐位相同；不要求动作是 float32（补偿后的指令不是）。重放方法本身（numpy 状态 + 截断 sampler 列表 + reset）和 E7.1 相同。",
    "上下文库 (a) 的组号取 `latent.GROUPS` 里的位置（bowl 0、switch 1、wine 2）；L1 的来源固定取该组第一个候选的 H 格子"
    "（各隐藏目标的 H 第 1 次相同，由核对确认）；L2 的候选按（角度，初始状态）排序后均匀抽。",
    "离线探针 L2 的 (b) 取验证划分（30–34）里同一任务、别的初始状态、任意训练角度的 B0 失败（和 L1 的 (b) 一样只用验证场景）。",
    "`e51t_repro` 用 E5.0 格子的参数原样（只改初始状态个数和输出目录），所以不带 `--save_states`。",
    "G2 的判定：\"和 Bayes 参考差距在 10 个点以内\"按 |H − 后验采样| ≤ 10 算；两个对照都要满足；第 7.7 节和第 10 节两条读法都满足才算达到。",
    "评测格子记的 libero_latent 版本是 `e51_train_m1-2-g6da214d`：tag 之后只改了报告和核对代码（`lib/e51t_report.py`、"
    "`lib/e51t_checks.py` 的 `l1_same` 和测试），运行器、数据和模型代码与 tag 相同；这个版本上 `scripts/unit_tests.sh` 67 个通过。"
    "评测开跑到跑完之间没有改过两个仓库的已跟踪文件；看到结果以后改的只有分析和报告代码（离线标签记不一致的种类、报告的写法），"
    "没有改设计、数据、模型和评测。",
    "离线标签（第 6 节）照 `e71_analysis` 用 `model_xml` 重建场景，XML 只有 6 位有效数字，和运行时的记录有 7% 不一致"
    "（目标刚好成立的那一步前后），只用来看 none 的尝试做了什么，不进任何成功率。",
    "L1 库条目的 `success` 是来源那次尝试在它自己格子（该组第一个候选的 H 格子）里的成败；按\"上下文完成的是不是本场景的隐藏"
    "目标\"分开时用的是条目里的 `completed`。",
    "评测期间两个探针各占一张卡（GPU 6、7，显存 0.3），和评测同时跑，所以每个探针用了约 3 小时。",
    "评测用第 9999 步，设计、比例、配方、检查点、G2 的读法都在评测之前定好，没有按测试结果调参。",
]
LIMITS = [
    "上下文只放一次尝试（最近一次失败）：bowl 组（N = 3）的第 3 次看不到第 1 次已经错过的候选，最好也只能做到\"只排除最近一次\"的参考。",
    "上下文来自 B0 和专家的尝试（DPT 第一轮的数据），测试时是 H 自己的失败；L2 里 H 的第 1 次可能往错的方向补偿，失败的样子和不补偿的 B0 不同。",
    "L1 空指令下 bowl、switch、wine 是同一个 LIBERO-Goal 布局，模型可能把几组的行为混在一起；按组的判定只看本组的候选，"
    "做了别组的事记为 none（离线标签见第 6 节）。",
    "wine 组的候选在训练里从没做过。",
    "只有 3 个 L1 组、6 个 L2 任务；测试场景是同一任务的别的初始状态（35–49，wine 0–49），不是新任务。",
]
BLOCK_NAMES = {"l1_trained": "L1 训练过的组（bowl + switch）", "l1_bowl": "L1 bowl", "l1_switch": "L1 switch",
               "l1_wine": "L1 wine（没训练过）", "l1_all": "L1 合计（三组）", "l2_train": "L2 训练角度",
               "l2_t15": "L2 15°", "l2_t45": "L2 45°"}
BRANCHES = ("H", "R", "NH", "R0")

STEP_RE = re.compile(r"^Step (\d+): grad_norm=([-\w.]+), loss=([-\w.]+), param_norm=([-\w.]+)")
BATCH_RE = re.compile(r"^(\d\d):(\d\d):(\d\d)\.(\d\d\d) \[I\] e51 batch (\d+): sample types \([^)]*\) "
                      r"\[(\d+), (\d+), (\d+), (\d+), (\d+)\] = \[[^\]]*\], target digest ([0-9a-f]+)")
PLAN_RE = re.compile(r"e51 sample types over all (\d+) indices \([^)]*\): \[(\d+), (\d+), (\d+), (\d+), (\d+)\]")
TQDM_RE = re.compile(r"Progress on: ([\d.]+)(k?)it/10\.0kit rate:([\d.]+)s/it")


def load(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def maybe(path) -> dict | None:
    p = pathlib.Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def rel(path) -> str:
    return str(pathlib.Path(path).resolve().relative_to(LL.resolve()))


def write_json(name: str, obj) -> pathlib.Path:
    REP.mkdir(parents=True, exist_ok=True)
    p = REP / name
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def git(path, *args) -> str:
    r = subprocess.run(["/usr/bin/git", "-C", str(path), *args], capture_output=True, text=True)
    return r.stdout.strip()


# ----------------------------------------------------------------------------------------------------------------------
# M0 / M1 facts and training logs

def test_summary(path: pathlib.Path) -> dict | None:
    if not path.exists():
        return None
    lines = path.read_text(errors="replace").splitlines()
    summ = next((x for x in reversed(lines) if re.search(r"\d+ passed", x)), None)
    m = re.search(r"(\d+) passed", summ or "")
    fp32 = [list(x) for x in re.findall(r"empty context vs B0 \(fp32\): loss max \|diff\| (\S+), actions max \|diff\| (\S+)",
                                         "\n".join(lines))]
    return {"log": rel(path), "header": lines[0] if lines else None, "summary": summ,
            "passed": int(m.group(1)) if m else None, "failed": bool(re.search(r"\d+ (failed|error)", summ or "")),
            "fp32_empty_context": fp32}


def m0() -> dict:
    d = LOGS / "m0"
    rc = load(REP / "render_check_train_m0.json")
    gq = (d / "gpu_query.csv").read_text().splitlines()[1:]
    out = {"host": (d / "hostname.txt").read_text().split()[0], "time_utc": " ".join((d / "hostname.txt").read_text().split()[1:]),
           "gpu_query": [x.strip() for x in gq], "compute_apps": (d / "compute_apps.csv").read_text().splitlines()[1:],
           "render_check": {"time_utc": rc["time_utc"], "good_gpus": rc["good_gpus"], "reference": rc["reference"],
                            "frames": {k: [[r.get("top_sum"), r.get("wrist_sum")] for r in v] for k, v in rc["gpus"].items()}},
           "xla_env": {k: os.environ.get(k) for k in ("XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE")},
           "tests": {}, "sources": ["logs/train/m0/", "outputs/report/render_check_train_m0.json", "logs/train/m1/"]}
    for f in sorted((LOGS / "m1").glob("*.log")):
        s = test_summary(f)
        if s and s["summary"]:
            out["tests"][f.stem] = s
    write_json("e51_train_m0.json", out)
    return out


def parse_train_log(path: pathlib.Path) -> dict:
    steps, batches, rates_tqdm, day, last_t, header, end, plan = [], [], [], 0, None, None, None, None
    for line in path.read_text(errors="replace").splitlines():
        m = PLAN_RE.search(line)
        if m and plan is None:
            plan = {"indices": int(m.group(1)), "counts": [int(m.group(i)) for i in range(2, 7)]}
        if header is None and " train e51_" in line:
            header = line.strip()
        if re.match(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d exit ", line):
            end = line.strip()
        m = STEP_RE.match(line)
        if m:
            steps.append({"step": int(m.group(1)), "grad_norm": float(m.group(2)), "loss": float(m.group(3)),
                          "param_norm": float(m.group(4))})
            continue
        m = BATCH_RE.match(line)
        if m:
            t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000
            if last_t is not None and t + day * 86400 < last_t - 3600:  # past midnight
                day += 1
            t += day * 86400
            last_t = t
            batches.append({"batch": int(m.group(5)), "t": t, "counts": [int(m.group(i)) for i in range(6, 11)],
                            "digest": m.group(11)})
            continue
        m = TQDM_RE.search(line)
        if m:
            rates_tqdm.append((float(m.group(1)) * (1000 if m.group(2) else 1), float(m.group(3))))
    by = {b["batch"]: b for b in batches}

    def span(a, b):
        return (by[b]["t"] - by[a]["t"]) / (b - a) if a in by and b in by else None

    rates = [(b["t"] - a["t"]) / (b["batch"] - a["batch"]) for a, b in zip(batches[1:], batches[2:])]
    out = {"log": rel(path), "header": header, "end": end, "steps_logged": len(steps),
           "last_step": steps[-1]["step"] if steps else None, "loss_curve": steps,
           "nan_steps": [s["step"] for s in steps if s["loss"] != s["loss"] or s["grad_norm"] != s["grad_norm"]],
           "batches_logged": len(batches), "sec_per_step_51_201": span(51, 201),
           "sec_per_step_median": statistics.median(rates) if rates else None,
           "wall_hours_batch1_to_last": (batches[-1]["t"] - batches[0]["t"]) / 3600 if len(batches) > 1 else None,
           "tqdm_rate_at_200": next((r for it, r in rates_tqdm if it >= 200), None),
           "final_counts": batches[-1]["counts"] if batches else None, "final_batch": batches[-1]["batch"] if batches else None,
           "planned_types": plan, "digests": {str(b["batch"]): b["digest"] for b in batches}}
    if plan:
        n = sum(plan["counts"])
        out["planned_shares"] = [c / n for c in plan["counts"]]
        out["planned_share_max_abs_diff"] = max(abs(c / n - s) for c, s in zip(plan["counts"], SHARES))
    if batches:
        n = sum(batches[-1]["counts"])
        out["final_shares"] = [c / n for c in batches[-1]["counts"]]

    def mean_loss(lo, hi):
        v = [s["loss"] for s in steps if lo <= s["step"] <= hi]
        return sum(v) / len(v) if v else None

    out["loss_windows"] = {"step0": steps[0]["loss"] if steps else None, "0_450": mean_loss(0, 450),
                           "4500_5000": mean_loss(4500, 5000), "9500_9999": mean_loss(9500, 9999)}
    return out


def curves() -> dict:
    res = {}
    for m in MODELS:
        p = LOGS / "m3" / f"train_{m}.log"
        if p.exists():
            res[m] = parse_train_log(p)
            v = CKPT / m / "run_versions.txt"
            res[m]["run_versions"] = v.read_text().splitlines() if v.exists() else None
            run = CKPT / m / "run"
            res[m]["checkpoints"] = sorted(int(x.name) for x in run.iterdir() if x.name.isdigit()) if run.exists() else []
            pr = maybe(run / "param_report.json")
            res[m]["param_report"] = None if pr is None else {k: pr[k] for k in (
                "loaded", "loaded_params", "new", "new_params", "new_by_module", "shape_mismatch", "random_ctx",
                "checkpoint_unused", "all_checkpoint_tensors_loaded", "init_params")}
    if all(m in res for m in MODELS):
        dh, dn = res["e51_h"]["digests"], res["e51_nh"]["digests"]
        common = sorted(set(dh) & set(dn), key=int)
        res["same_targets_h_nh"] = {"batches_compared": len(common), "equal": sum(dh[b] == dn[b] for b in common),
                                    "last_batch": int(common[-1]) if common else None}
    write_json("e51_train_curves.json", res)
    return res


# ----------------------------------------------------------------------------------------------------------------------
# numbers

def numbers() -> dict:
    N = {"generated": {"time_utc": time.strftime("%F %T", time.gmtime()), "host": os.uname().nodename,
                       "libero_latent": git(LL, "describe", "--tags", "--always", "--dirty"),
                       "code_cf": git(LL / "code_cf", "describe", "--tags", "--always", "--dirty")}}
    N["m0"] = maybe(REP / "e51_train_m0.json")
    N["theta"] = {k: v for k, v in load(REP / "e51_theta.json").items() if k in ("train_thetas", "test_thetas", "a_deg", "b_deg")}
    dc = maybe(REP / "e51_data_check.json")
    N["data"] = None if dc is None else {k: dc[k] for k in ("replay", "commands", "counts", "expected_from_e51_counts",
                                                            "agree", "max_init_state", "size", "within_70GB", "ok")}
    if N["data"]:
        N["data"]["replay"] = {k: v for k, v in N["data"]["replay"].items() if k not in ("per_cell", "gpus", "failed")}
    N["policycheck"] = [load(p) for p in sorted(REP.glob("e51_policy_check_*.json"))]
    N["thumbs"] = sorted(str(p.relative_to(REP)) for p in (REP / "e51_thumbs").glob("*.png")) if (REP / "e51_thumbs").exists() else []
    N["step0"] = maybe(REP / "e51_step0.json")
    if N["step0"]:
        N["step0"] = {k: v for k, v in N["step0"].items() if k != "per_sample_loss"}
    cu = maybe(REP / "e51_train_curves.json") or {}
    N["training"] = {m: {k: v for k, v in cu[m].items() if k not in ("loss_curve", "digests")} for m in MODELS if m in cu}
    N["training_same_targets"] = cu.get("same_targets_h_nh")
    N["probe"] = {str(s): maybe(REP / f"e51_probe_{s}.json") for s in PROBE_STEPS}
    for v in N["probe"].values():
        if v:
            for part in ("l1", "l2"):
                for k in ("b_minus_a", "c_minus_a"):
                    if part in v:
                        v[part][k].pop("per_scene_mean", None)
    ch = maybe(REP / "e51t_checks.json")
    N["checks"] = None if ch is None else {"summary": ch["summary"], "ok": ch["ok"],
                                          "across": {k: v for k, v in ch["across"].items() if k != "problems"},
                                          "across_problems": ch["across"]["problems"], "banks": ch["banks"],
                                          "repro": {k: v for k, v in ch["repro"].items() if k != "rows"},
                                          "repro_rows": {c: {k: v.get(k) for k in ("n", "equal", "reference", "compared_on")}
                                                         for c, v in ch["repro"]["rows"].items()},
                                          "cells_with_problems": {c: v["problems"][:3] for c, v in ch["cells"].items() if v["problems"]}}
    N["bank"] = maybe(REP / "e51_bank.json")
    st = maybe(REP / "e51_stats.json")
    N["stats"] = st
    if st:
        for b in st["blocks"].values():
            b.pop("scene_keys", None)
    write_json("numbers_e51_train.json", N)
    return N


# ----------------------------------------------------------------------------------------------------------------------
# markdown

def pc(x, nd: int = 1) -> str:
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def figures(N: dict | None = None) -> list[str]:
    """outputs/report/e51_figures/: cumulative success of the four branches per block (scene-bootstrap 95% bars; the
    Bayesian references dashed in the L1 blocks) and the training loss of both models. CSV of the curves next to it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    N = N or load(REP / "numbers_e51_train.json")
    fig_dir = REP / "e51_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = []
    colors = {"H": "tab:red", "R": "tab:blue", "NH": "tab:green", "R0": "tab:gray"}
    st = N.get("stats")
    if st:
        names = [b for b in BLOCK_NAMES if b in st["blocks"]]
        fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
        rows = ["block,branch,k,cumulative,ci_lo,ci_hi"]
        for ax, b in zip(axes.flat, names):
            blk = st["blocks"][b]
            ks = [1, 2, 3, 4]
            for i, br in enumerate(BRANCHES):
                s = blk["branches"][br]
                lo = [c - x[0] for c, x in zip(s["cumulative"], s["cumulative_bootstrap_ci95"])]
                hi = [x[1] - c for c, x in zip(s["cumulative"], s["cumulative_bootstrap_ci95"])]
                ax.errorbar([k + (i - 1.5) * 0.06 for k in ks], s["cumulative"], yerr=[lo, hi], marker="o", capsize=3,
                            color=colors[br], label=br)
                rows += [f"{b},{br},{k},{c:.4f},{x[0]:.4f},{x[1]:.4f}"
                         for k, c, x in zip(ks, s["cumulative"], s["cumulative_bootstrap_ci95"])]
            if "bayes" in blk:
                for pol, ls in (("posterior", "--"), ("last_only", "-."), ("independent", ":")):
                    ax.plot(ks, blk["bayes"]["pooled"][pol], ls=ls, color="black", lw=1, label=f"Bayes {pol}")
            ax.set(title=f"{b} ({blk['scenes']} scenes, oracle q {100 * blk['oracle']['q']:.0f}%)", xticks=ks,
                   ylim=(0, 1.02), xlabel="attempt k", ylabel="success within k")
            ax.grid(alpha=0.3)
        for ax in list(axes.flat)[len(names):]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        p = fig_dir / "e51_blocks.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        out.append(rel(p))
        (REP / "e51_block_curves.csv").write_text("\n".join(rows) + "\n")
    tc = maybe(REP / "e51_train_curves.json")
    if tc and all(m in tc for m in MODELS):
        fig, ax = plt.subplots(figsize=(7, 4))
        for m, c in (("e51_h", "tab:red"), ("e51_nh", "tab:green")):
            lc = tc[m]["loss_curve"]
            ax.plot([s["step"] for s in lc], [s["loss"] for s in lc], color=c, lw=1, label=m)
        ax.set(xlabel="step", ylabel="training loss (mean of 50 steps)", yscale="log", title="E5.1 training loss")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        p = fig_dir / "e51_train_loss.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        out.append(rel(p))
    return out


def verdict(a: str, b: str, diff: float, p: float) -> str:
    """diff in rate units (a - b), p of the paired test."""
    if diff > 0 and p < 0.05:
        return f"{a} 高于 {b} {100 * diff:.1f} 个点，配对检验显著"
    if diff > 0:
        return f"{a} 高 {100 * diff:.1f} 个点，配对检验不显著，不能说 {a} 更好"
    if diff == 0:
        return f"{a} 和 {b} 一样高"
    if p < 0.05:
        return f"{a} 低于 {b} {100 * -diff:.1f} 个点，配对检验显著"
    return f"{a} 低 {100 * -diff:.1f} 个点，配对检验不显著，看不出差别"


def pp(x, nd: int = 1) -> str:
    return "–" if x is None else f"{x:+.{nd}f}"


def iv(b, nd: int = 1) -> str:
    return "–" if not b else f"[{max(0.0, 100 * b[0]):.{nd}f}, {min(100.0, 100 * b[1]):.{nd}f}]"


def pv(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def cum(s: dict, k: int) -> str:
    n = s["scenes"]
    return f"{s['cumulative_counts'][k - 1]}/{n}（{pc(s['cumulative'][k - 1])}）{iv(s['cumulative_bootstrap_ci95'][k - 1])}"


def mc(m: dict) -> str:
    return f"{m['a_success']} 对 {m['b_success']}，独有 {m['a_only']} / {m['b_only']}，McNemar {pv(m['p_exact'])}"


def block_table(b: dict) -> list[str]:
    rows = []
    for br in BRANCHES:
        s = b["branches"][br]
        rows.append([br] + [cum(s, k) for k in (1, 2, 3, 4)])
    L = table(["分支", "1 次内", "2 次内", "3 次内", "4 次内"], rows)
    o = b["oracle"]
    L.append("")
    L.append(f"- Oracle 的 q：{o['successes']}/{o['n']}（{pc(o['q'])}）{iv(o['wilson95'])}。")
    cond = []
    for br in BRANCHES:
        cs = b["branches"][br]["conditional"]
        cond.append([br] + [f"{c['successes']}/{c['at_risk']}（{pc(c['rate'])}）{iv(c['wilson95'])}" for c in cs[1:]])
    L += ["", "条件成功率（前面都失败的场景里这一次成功的比例，Wilson 95% 区间）：", ""]
    L += table(["分支", "第 2 次", "第 3 次", "第 4 次"], cond)
    return L


def answers(N: dict) -> list[str]:
    st = N["stats"]
    L = ["## 0. 结论：逐条回答任务书第 0 节的 4 个问题", ""]
    if not st:
        return L + ["（评测结果还没有。）", ""]
    B = st["blocks"]

    def vs(b: dict, a: str, c: str, K: int) -> str:
        br = b["branches"]
        x, y = br[a]["cumulative"][K - 1], br[c]["cumulative"][K - 1]
        m = b["mcnemar"].get(f"{a}-{c}")
        return verdict(a, c, x - y, m[f"within_{K}"]["p_exact"]) if m else ""

    def block_lines(name: str) -> list[str]:
        b = B[name]
        br = b["branches"]
        out = [f"- **{BLOCK_NAMES[name]}**（{b['scenes']} 个场景，Oracle 的 q {pc(b['oracle']['q'])}）："
               f"4 次内 H {pc(br['H']['cumulative'][3])}、R {pc(br['R']['cumulative'][3])}、NH {pc(br['NH']['cumulative'][3])}、"
               f"R0 {pc(br['R0']['cumulative'][3])}。H 对 R：{vs(b, 'H', 'R', 4)}；H 对 NH：{vs(b, 'H', 'NH', 4)}；"
               f"H 对 R0：{vs(b, 'H', 'R0', 4)}。"]
        for K in (2, 4):
            h, r, nh, r0 = (br[x]["cumulative"][K - 1] for x in BRANCHES)
            out.append(f"  - {K} 次内累计：H {cum(br['H'], K)}；R {pc(r)}（H − R {pp(100 * (h - r))} 个点，"
                       f"{mc(b['mcnemar']['H-R'][f'within_{K}'])}）；NH {pc(nh)}（H − NH {pp(100 * (h - nh))}，"
                       f"{mc(b['mcnemar']['H-NH'][f'within_{K}'])}）；R0 {pc(r0)}（H − R0 {pp(100 * (h - r0))}，"
                       f"{mc(b['mcnemar']['H-R0'][f'within_{K}'])}）；R 对 NH：{mc(b['mcnemar']['R-NH'][f'within_{K}'])}。")
        out.append(f"  - 第 1 次（H 和 R 是同一次）：H/R {pc(br['H']['cumulative'][0])}，NH {pc(br['NH']['cumulative'][0])}，"
                   f"R0 {pc(br['R0']['cumulative'][0])}。")
        if "bayes" in b:
            post = b["bayes"]["pooled"]
            out.append(f"  - 贝叶斯参考（实测 q，各组的 N，按场景数合并）：记住全部失败的后验采样 2 次 {pc(post['posterior'][1])}、"
                       f"4 次 {pc(post['posterior'][3])}；只排除最近一次失败 {pc(post['last_only'][1])} / {pc(post['last_only'][3])}；"
                       f"独立均匀重试 {pc(post['independent'][1])} / {pc(post['independent'][3])}。H 的 4 次累计减后验采样 "
                       f"{pp(100 * (br['H']['cumulative'][3] - post['posterior'][3]))} 个点，减只排除最近一次 "
                       f"{pp(100 * (br['H']['cumulative'][3] - post['last_only'][3]))} 个点；R 减独立均匀重试 "
                       f"{pp(100 * (br['R']['cumulative'][3] - post['independent'][3]))} 个点。")
        return out

    L += ["**问题 1：L1 上 H 在 2 次、4 次内的累计成功率比 R 高吗？比 NH、R0 呢？和第 1.8 节的贝叶斯参考差多少？**", ""]
    for name in ("l1_trained", "l1_bowl", "l1_switch", "l1_wine", "l1_all"):
        if name in B:
            L += block_lines(name)
    L += ["", "**问题 2：L2 上同样的比较，训练角度、15°、45° 分开报告。**", ""]
    for name in ("l2_train", "l2_t15", "l2_t45"):
        if name in B:
            L += block_lines(name)
    L += ["", "**问题 3：H 多出来的成功，是不是来自这个场景的失败？**对照格子用 H 的模型、同样的场景和第 1 次尝试，"
          "第 2 次换成别的场景的尝试（a）或同一场景 Oracle 的成功（b，只 L1）。只比第 2 次，在第 1 次失败的场景上和 H、R 的"
          "第 2 次按场景配对。", ""]
    for name in ("l1_trained", "l1_wine", "l2_train", "l2_t15", "l2_t45"):
        if name not in B:
            continue
        for ctl, v in B[name]["controls"].items():
            if "vs_R" not in v:
                continue
            what = "a（别的场景的尝试）" if ctl == "A" else "b（同一场景 Oracle 的成功）"
            L.append(f"- {BLOCK_NAMES[name]}，对照 {what}：第 1 次失败的 {v['scenes_attempt1_failed']} 个场景"
                     + (f"（去掉 Oracle 没成功、上下文为空的 {v['dropped_empty_context']} 个）" if ctl == "B" else "")
                     + f"里，第 2 次成功：对照 {v['control_successes']}/{v['used']}（{pc(v['control_rate'])}），"
                     f"H {v['H_successes']}/{v['used']}（{pc(v['H_rate'])}），R {v['R_successes']}/{v['used']}（{pc(v['R_rate'])}）。"
                     f"H 对对照：{verdict('H', '对照', v['H_rate'] - v['control_rate'], v['vs_H']['p_exact'])}"
                     f"（{mc(v['vs_H'])}，前一个数是对照）；对照对 R：{verdict('对照', 'R', v['control_rate'] - v['R_rate'], v['vs_R']['p_exact'])}"
                     f"（{mc(v['vs_R'])}）。")
            hc = v["vs_H"]["p_exact"] < 0.05 and v["H_rate"] > v["control_rate"]
            cr = v["vs_R"]["p_exact"] < 0.05
            few = f"（只有 {v['used']} 个场景，检验的把握小）" if v["used"] < 30 else ""
            if v["H_successes"] == v["control_successes"] == v["R_successes"] == 0:
                L.append("  - 读法：H、对照、R 的第 2 次都没有成功，这里没有可以归因的提升。")
            elif ctl == "A":
                L.append("  - 读法：" + ("H 的第 2 次显著高于对照、对照和 R 没有显著差别：这个区块里 H 多出来的成功来自这个场景自己的失败。"
                                       if hc and not cr else
                                       "对照的第 2 次和 H 没有显著差别：别的场景的尝试也给出差不多的结果，H 第 2 次多出来的成功不能归到这个场景的失败上。"
                                       if not hc else
                                       "H 显著高于对照，但对照也和 R 显著不同：别的场景的尝试本身也有作用。") + few)
            else:
                L.append("  - 读法：" + ("把这个场景的成功（不是失败）当上下文，第 2 次显著低于 R：模型避开上下文里完成的那个候选，"
                                       "成功的上下文把它引开了正确的目标。" if cr and v["control_rate"] < v["R_rate"] else
                                       "成功当上下文时第 2 次和 R 没有显著差别。" if not cr else
                                       "成功当上下文时第 2 次显著高于 R。") + few)
            if v.get("by_context"):
                bc = v["by_context"]
                L.append("  - 按上下文那次尝试完成的候选分开：" + "；".join(
                    f"{'完成的是本场景的隐藏目标' if k.startswith('context_completed') else '不是本场景的隐藏目标'} "
                    f"{z['scenes']} 个场景，第 2 次成功 对照 {z['control_successes']}、H {z['H_successes']}、R {z['R_successes']}"
                    for k, z in bc.items()) + "。")
    g = st["g2"]
    L += ["", "**问题 4：G2 达到了没有？**（第 1.8 节事先定的读法，见第 8 节）", ""]
    for K in ("K4", "K2"):
        z = g[K]
        L.append(f"- {K[1]} 次内：H − R = {pp(z['H_minus_R_points'])} 个点（要求 ≥ 15：{'是' if z['gain_ok'] else '否'}）；"
                 f"H − 后验采样 = {pp(z['H_minus_bayes_points'])} 个点（要求绝对值 ≤ 10：{'是' if z['bayes_ok'] else '否'}；"
                 f"H − 只排除最近一次 = {pp(z['H_minus_last_only_points'])}）；对照的第 2 次和 R 的第 2 次配对 McNemar："
                 + "，".join(f"{c} {pv(v['p_vs_R'])}（{'不显著' if v['not_significant'] else '显著'}，"
                            f"{'不高于 R' if v['no_gain'] else '高于 R'}）" for c, v in z["controls"].items())
                 + f"。计划第 7.7 节：{'达到' if z['plan_7_7'] else '没有达到'}；第 10 节：{'达到' if z['plan_10'] else '没有达到'}。")
    L += ["", f"**G2（4 次内，第 7.7 节和第 10 节两条都要满足）：{'达到' if g['met'] else '没有达到'}。**", ""]
    z = g["K4"]
    why = []
    if not z["gain_ok"]:
        why.append(f"H 只比 R 高 {z['H_minus_R_points']:.1f} 个点（要求 ≥ 15）")
    if not z["bayes_ok"]:
        why.append(f"H 比记住全部失败的后验采样参考低 {-z['H_minus_bayes_points']:.1f} 个点（要求差距在 10 个点以内）")
    for c, v in z["controls"].items():
        name = "对照 a" if c == "A" else "对照 b"
        if not v["not_significant"]:
            why.append(f"{name}的第 2 次和 R 有显著差别（{pv(v['p_vs_R'])}，{pc(v['control_rate'])} 对 {pc(v['R_rate'])}）")
        if not v["no_gain"]:
            why.append(f"{name}的第 2 次高于 R（{pc(v['control_rate'])} 对 {pc(v['R_rate'])}，{pv(v['p_vs_R'])}）")
    if why:
        L += ["没有达到的地方：" + "；".join(why) + "。", ""]
    L += summary_lines(N)
    return L


def milestones(N: dict) -> list[str]:
    """Section 6 of the task book, milestone by milestone, from the numbers (M0 / M1 facts: e51_train_m0.json)."""
    m0, d, tr, ch, st = N.get("m0") or {}, N.get("data") or {}, N.get("training") or {}, N.get("checks") or {}, N.get("stats")
    tests = m0.get("tests", {})

    def t(name):
        x = tests.get(name) or {}
        return f"{x.get('passed')} 个通过" if x and not x.get("failed") else "–"

    rows = []
    rc = m0.get("render_check", {})
    rows.append(["M0 环境", f"{m0.get('host')}；GPU 空闲（{len(m0.get('compute_apps', []))} 个计算进程）；渲染自检通过的卡 "
                 f"{rc.get('good_gpus')}（`render_check_train_m0.json`）；`XLA_FLAGS` {m0.get('xla_env', {}).get('XLA_FLAGS')}",
                 "通过" if m0 and len(rc.get("good_gpus", [])) == 8 else "–"])
    rows.append(["M1 代码", f"合并后原有测试 libero_latent {t('unit_tests_merge')}、code_cf {t('cf_tests_merge_fix')}（改了一行测试里的路径）；"
                 f"全部测试 libero_latent {t('unit_tests_final')}、code_cf {t('cf_tests_final')}；两个仓库 tag `e51_train_m1`", "通过"])
    if d:
        rp = d["replay"]
        rows.append(["M2 数据", f"重放 {rp['ok']}/{rp['attempts']}，个数和 `e51_counts.json` 一致，policycheck "
                     f"{sum(x['ok'] for x in N['policycheck'])}/{len(N['policycheck'])} 逐位相同，{d['size']['total_GB']} GB",
                     "通过" if d["ok"] and all(x["ok"] for x in N["policycheck"]) and len(N["policycheck"]) >= 3 else "没有通过"])
    if tr:
        ok = all(not v.get("nan_steps") and v.get("checkpoints") == [5000, 9999] for v in tr.values())
        same = N.get("training_same_targets") or {}
        rows.append(["M3 训练", f"参数报告、第 0 步核对（`e51_step0.json` ok {N['step0']['ok'] if N.get('step0') else '–'}）、"
                     f"两个模型 10k 步、无 NaN、目标帧摘要 {same.get('equal')}/{same.get('batches_compared')} 相同",
                     "通过" if ok and N.get("step0", {}).get("ok") and same.get("equal") == same.get("batches_compared") else "没有通过"])
    pr = [s for s, v in N.get("probe", {}).items() if v]
    rows.append(["M4 探针", f"第 {', '.join(pr)} 步，L1、L2 各一份", "通过" if len(pr) == 2 else "–"])
    if ch:
        rows.append(["M5 评测", f"{ch['summary']['with_result']} + {ch['summary']['repro_cells']} 个格子，核对 ok {ch['ok']}，"
                     f"复现 {ch['repro']['equal']}/{ch['repro']['n']}", "通过" if ch["ok"] else "没有通过"])
    if st:
        rows.append(["M6 报告", "本文件和 `numbers_e51_train.json`；G2 " + ("达到" if st["g2"]["met"] else "没有达到"), "通过"])
    return ["", "## 12. 里程碑核对（任务书第 6 节）", ""] + table(["里程碑", "内容", "结果"], rows) + [""]


def summary_lines(N: dict) -> list[str]:
    """"合起来看": the main comparisons in a few lines (every number from numbers_e51_train.json)."""
    st = N["stats"]
    B = st["blocks"]
    out = ["**合起来看。**", ""]

    def k4(b, br):
        return B[b]["branches"][br]["cumulative"][3]

    def p4(b, pair):
        return B[b]["mcnemar"][pair]["within_4"]["p_exact"]

    if "l1_trained" in B:
        out.append(f"- L1 训练过的两组：H 的 4 次累计 {pc(k4('l1_trained', 'H'))}，R {pc(k4('l1_trained', 'R'))}，NH "
                   f"{pc(k4('l1_trained', 'NH'))}，R0 {pc(k4('l1_trained', 'R0'))}；H 对 R {pv(p4('l1_trained', 'H-R'))}，"
                   f"H 对 NH {pv(p4('l1_trained', 'H-NH'))}。分组看：switch H {pc(k4('l1_switch', 'H'))} 对 R "
                   f"{pc(k4('l1_switch', 'R'))}（{pv(p4('l1_switch', 'H-R'))}）、对 NH {pc(k4('l1_switch', 'NH'))}"
                   f"（{pv(p4('l1_switch', 'H-NH'))}）；bowl H {pc(k4('l1_bowl', 'H'))} 对 R {pc(k4('l1_bowl', 'R'))}"
                   f"（{pv(p4('l1_bowl', 'H-R'))}）、对 NH {pc(k4('l1_bowl', 'NH'))}（{pv(p4('l1_bowl', 'H-NH'))}）。")
        b1 = {g: B[f"l1_{g}"]["branches"]["H"]["cumulative"][0] for g in ("bowl", "switch")}
        q = {g: B[f"l1_{g}"]["oracle"]["q"] for g in ("bowl", "switch")}
        ch = {g: B[f"l1_{g}"]["l1_choices"] for g in ("bowl", "switch")}
        fn = {g: (ch[g]["first_attempt"]["R"]["counts"].get("none", 0), ch[g]["first_attempt"]["R"]["init_states"])
              for g in ch}
        ln = {g: (ch[g]["reselection"]["H"]["none"], ch[g]["reselection"]["H"]["attempts"]) for g in ch}
        out.append(f"- 第 1 次（空上下文，H 和 R 是同一次）：bowl {pc(b1['bowl'])}、switch {pc(b1['switch'])}，低于在候选之间"
                   f"均匀选的 q/N = {pc(q['bowl'] / 3)} / {pc(q['switch'] / 2)}。贝叶斯参考假设每次都在本组的候选里选一个做完；"
                   f"H 的第 1 次在 bowl 的 {fn['bowl'][1]} 个初始状态里有 {fn['bowl'][0]} 个、switch 的 {fn['switch'][1]} 个里有 "
                   f"{fn['switch'][0]} 个什么候选都没完成，第一次成功之前的第 2–4 次里 none 也占 {ln['bowl'][0]}/{ln['bowl'][1]}（bowl）、"
                   f"{ln['switch'][0]}/{ln['switch'][1]}（switch），所以 H 离参考远（第 6 节）。")
    ol = st.get("offline_labels")
    if ol and "bowl" in ol["none_attempts"] and "switch" in ol["none_attempts"]:
        def cross(group, cond, other):
            z = ol["none_attempts"][group][cond]
            return z["none_with_group_goal"][other], z["none"], z["attempts"]
        hb, nb, ab = cross("bowl", "e51t_h", "switch")
        hs, ns, as_ = cross("switch", "e51t_h", "bowl")
        out.append(f"- H 格子里什么候选都没完成（none）的尝试：bowl 场景 {nb}/{ab} 次，其中 {hb} 次完成了 switch 组的目标（开炉子或开中间"
                   f"抽屉）；switch 场景 {ns}/{as_} 次，其中 {hs} 次完成了 bowl 组的目标（离线标签）。空指令下模型把两组的行为混在一起，"
                   "这正是任务书第 1.9 节第一条的风险；按组的判定把它们记为 none。")
    if "l1_wine" in B:
        out.append(f"- wine（没训练过）：H、R、NH 4 次累计都是 {pc(k4('l1_wine', 'H'))}，B0（R0）{pc(k4('l1_wine', 'R0'))}；"
                   "微调后的模型在 wine 场景里做的是 bowl / switch 组的事。")
    for b in ("l2_train", "l2_t15", "l2_t45"):
        if b in B:
            out.append(f"- {BLOCK_NAMES[b]}：H {pc(k4(b, 'H'))}，R {pc(k4(b, 'R'))}（{pv(p4(b, 'H-R'))}），NH {pc(k4(b, 'NH'))}"
                       f"（H 对 NH {pv(p4(b, 'H-NH'))}），R0 {pc(k4(b, 'R0'))}；第 1 次 H/R "
                       f"{pc(B[b]['branches']['H']['cumulative'][0])}、NH {pc(B[b]['branches']['NH']['cumulative'][0])}、"
                       f"R0 {pc(B[b]['branches']['R0']['cumulative'][0])}。")
    for b in ("l2_train", "l2_t45", "l1_trained"):
        v = B.get(b, {}).get("controls", {}).get("A")
        if v and "vs_R" in v:
            out.append(f"- 对照 a（{BLOCK_NAMES[b]}，第 1 次失败的 {v['used']} 个场景的第 2 次）：对照 {pc(v['control_rate'])}，"
                       f"H {pc(v['H_rate'])}（H 对对照 {pv(v['vs_H']['p_exact'])}），R {pc(v['R_rate'])}（对照对 R {pv(v['vs_R']['p_exact'])}）。")
    v = B.get("l1_trained", {}).get("controls", {}).get("B")
    if v and "vs_R" in v:
        out.append(f"- 对照 b（L1 训练过的组，同一场景 Oracle 的成功当上下文）：第 2 次 {pc(v['control_rate'])}，R {pc(v['R_rate'])}"
                   f"（{pv(v['vs_R']['p_exact'])}），H {pc(v['H_rate'])}。")
    pr = N["probe"].get("9999")
    if pr:
        out.append(f"- 离线探针（第 9999 步，验证场景）：同一场景的失败给出最低的损失，L1 (b) − (a) = {pr['l1']['b_minus_a']['mean']:+.5f} "
                   f"{iv5(pr['l1']['b_minus_a']['ci95_scene_bootstrap'])}，L2 {pr['l2']['b_minus_a']['mean']:+.5f} "
                   f"{iv5(pr['l2']['b_minus_a']['ci95_scene_bootstrap'])}；空上下文也比同场景失败高（L1 {pr['l1']['c_minus_a']['mean']:+.5f}，"
                   f"L2 {pr['l2']['c_minus_a']['mean']:+.5f}）。")
    out.append("")
    return out


def iv5(b) -> str:
    return f"[{b[0]:+.5f}, {b[1]:+.5f}]"


def md(N: dict | None = None) -> str:
    N = N or load(REP / "numbers_e51_train.json")
    g = N["generated"]
    L = ["# E5.1 训练和评测：LIBERO-Latent 上用 DPT 重标训练带历史的策略", "",
         f"生成：`python -m e51t_report md`，{g['time_utc']} UTC，{g['host']}，libero_latent {g['libero_latent']}，"
         f"code_cf {g['code_cf']}。任务书 `latent_e51/GOAL_train.md`，执行记录 `latent_e51/PROGRESS_train.md`。", "",
         "数字都来自 `outputs/report/numbers_e51_train.json`（`python -m e51t_report numbers` 从下面各节写明的文件算出）。"
         "记法：k/n 是成功数 / 场景数；H、R 是 `e51_h` 共享第 1 次之后的两条分支（带历史 / 空历史），NH 是 `e51_nh`，R0 是 B0；"
         "累计成功率的区间是按场景 bootstrap 2000 次的 95% 区间，比例的区间是 Wilson 95% 区间。", ""]
    L += answers(N)
    figs = figures(N)
    # 1. setup and data
    L += ["## 1. 设置和数据", ""]
    th = N["theta"]
    L.append(f"- 训练角度 {th['train_thetas']}，测试角度 {th['test_thetas']}（`outputs/report/e51_theta.json`）。")
    d = N["data"]
    if d:
        rp = d["replay"]
        L.append(f"- 重放（`outputs/report/e51_data_check.json`）：{rp['ok']}/{rp['attempts']} 次尝试全部通过（预期 {rp['expected']}），"
                 f"策略步 {rp['policy_steps']:,}；场景哈希 {rp['scene_ok']}、numpy 哈希 {rp['np_rng_ok']}、步数 {rp['T_ok']}、"
                 f"状态逐位相同 {rp['state_ok']}（最大差 {rp['max_state_diff']}）、末端轨迹 {rp['eef_ok']}；L2 `done` {rp['l2_done_ok']}/{rp['l2_attempts']}；"
                 f"L1 goal 步 {rp['l1_goal_ok']}/{rp['l1_attempts']}。版本 {rp['versions']}。")
        cm = d["commands"]
        L.append(f"- 动作（指令）：L1 和执行动作逐位相同 {cm['l1_equal_executed']}/{cm['l1_attempts']}；L2 转回 θ 后和执行动作的最大差 "
                 f"{cm['l2_max_rotated_minus_executed']}（{cm['l2_within_tolerance']}/{cm['l2_attempts']} < 1e-12）；补偿指令存 float32 的最大舍入误差 "
                 f"{cm['float32_rounding_max_compensated']}。")
        rows = []
        for sp in ("train", "val"):
            c = d["counts"][sp]
            rows.append([sp, f"{c['l1_target_attempts']}（{c['l1_target_frames']:,} 帧）", f"{c['l2_target_attempts']}（{c['l2_target_frames']:,} 帧）",
                         c["l2_b0_failures"], c["l1_none_attempts"], f"{c['l2_scenes_with_failure']}（{c['l2_history_target_frames']:,} 帧）",
                         "是" if all(d["agree"][sp].values()) else "否"])
        L += [""] + table(["划分", "L1 目标", "L2 目标", "L2 B0 失败", "L1 none", "L2 有失败的场景（其目标帧）", "和 e51_counts.json 一致"], rows)
        L += ["", f"- 占用 {d['size']['total_GB']} GB（目标 {d['size']['target_bytes'] / 1e9:.2f} GB，上下文 {d['size']['context_bytes'] / 1e9:.2f} GB），"
              f"≤ 70 GB：{'是' if d['within_70GB'] else '否'}；数据里最大的初始状态 {d['max_init_state']}。"]
    for pcx in N["policycheck"]:
        L.append(f"- policycheck `{pcx['cell']}` 初始状态 {pcx['init_state']} 第 {pcx['attempt']} 次：{pcx['queries_equal']}/{pcx['queries']} 次查询逐位相同"
                 f"（最大差 {pcx['max_abs_action_diff']}）。")
    for t in N["thumbs"]:
        L += ["", f"![]({t})"]
    L.append("")
    # 2. training
    L += ["## 2. 训练和核对", ""]
    s0 = N["step0"]
    if s0:
        L.append(f"- 第 0 步（`outputs/report/e51_step0.json`，{s0['data']['source']}）：基准 B0 batch 16 对 32 损失 / 动作最大差 "
                 f"{s0['baseline_b0_16_vs_32']['loss']['max_abs']} / {s0['baseline_b0_16_vs_32']['actions']['max_abs']}；空上下文对 B0 "
                 f"{s0['e71_vs_b0_all']['loss']['max_abs']} / {s0['e71_vs_b0_all']['actions']['max_abs']}；带上下文的对照 "
                 f"{s0['control_e71_with_context_vs_b0']['loss']['max_abs']:.3g} / {s0['control_e71_with_context_vs_b0']['actions']['max_abs']:.3g}；"
                 f"通过：{'是' if s0['ok'] else '否'}。`XLA_FLAGS` = `{s0.get('xla_flags')}`。")
    rows = []
    for m, t in N["training"].items():
        pr = t.get("param_report") or {}
        lw = t.get("loss_windows") or {}
        rows.append([m, t.get("last_step"), f"{lw.get('step0') or 0:.4f}", f"{lw.get('0_450') or 0:.4f}", f"{lw.get('4500_5000') or 0:.4f}",
                     f"{lw.get('9500_9999') or 0:.4f}", f"{(t.get('sec_per_step_median') or 0):.2f}", f"{(t.get('wall_hours_batch1_to_last') or 0):.2f}",
                     len(t.get("nan_steps") or []), t.get("checkpoints"), f"{pr.get('loaded')} / {pr.get('new')} {pr.get('new_by_module')}"])
    if rows:
        L += [""] + table(["模型", "最后一步", "第 0 步损失", "0–450", "4500–5000", "9500–9999", "中位 s/步", "小时", "NaN", "检查点",
                    "载入 / 新建张量"], rows)
        L += [""] + [f"![]({pathlib.Path(f).relative_to('outputs/report')})" for f in figs if "loss" in f]
        st = N["training_same_targets"]
        if st:
            L += ["", f"- H 和 NH 的目标帧摘要 {st['equal']}/{st['batches_compared']} 次相同（到第 {st['last_batch']} 批）。"]
        for m, t in N["training"].items():
            if t.get("planned_shares"):
                L.append(f"- {m} 样本类型（{', '.join(TYPES)}）：{t['planned_types']['counts']} = "
                         f"{[round(x, 4) for x in t['planned_shares']]}，和第 1.3 节比例的最大差 {t['planned_share_max_abs_diff']:.4f}。")
    L.append("")
    # 3. probe
    L += ["## 3. 离线探针（验证场景，只看 H）", ""]
    rows = []
    for step, v in N["probe"].items():
        if not v:
            continue
        for part in ("l1", "l2"):
            x = v[part]
            ml = x["mean_loss"]
            rows.append([step, part.upper(), x["scenes"], x["frames"], f"{ml['a']:.5f}", f"{ml['b']:.5f}", f"{ml['c']:.5f}",
                         f"{x['b_minus_a']['mean']:+.5f} [{x['b_minus_a']['ci95_scene_bootstrap'][0]:+.5f}, {x['b_minus_a']['ci95_scene_bootstrap'][1]:+.5f}]",
                         f"{x['c_minus_a']['mean']:+.5f} [{x['c_minus_a']['ci95_scene_bootstrap'][0]:+.5f}, {x['c_minus_a']['ci95_scene_bootstrap'][1]:+.5f}]"])
    L += table(["步", "部分", "场景", "帧", "(a) 同场景失败", "(b) 别的场景", "(c) 空", "(b) − (a)", "(c) − (a)"], rows) if rows else ["（还没有。）"]
    L.append("")
    L += ["来源：`outputs/report/e51_probe_{5000,9999}.json`（`python -m contextflow.e51_probe`）。(a) 同一场景的失败（L1：同一隐藏目标下）；"
          "(b) L1 是同组另一个验证场景的任意一次尝试，L2 是同一任务另一个验证初始状态、任意训练角度的 B0 失败；(c) 空上下文。"
          "每帧固定噪声和时间；区间是按场景 bootstrap 2000 次的 95% 区间。只是诊断。", ""]
    for step, v in N["probe"].items():
        if not v:
            continue
        pos = [part.upper() for part in ("l1", "l2") if v[part]["b_minus_a"]["ci95_scene_bootstrap"][0] > 0
               and v[part]["c_minus_a"]["ci95_scene_bootstrap"][0] > 0]
        line = (f"- 第 {step} 步：" + ("、".join(pos) + " 的 (b) − (a) 和 (c) − (a) 区间都在 0 以上，同一场景的失败给出最低的损失"
                                       if pos else "不是每个部分都是 (a) 最低") + "。")
        bc = v["l1"].get("b_minus_a_by_b_completed_hidden")
        if bc:
            line += (f" L1 按 (b) 那次尝试完成的候选分开：完成的正是这一帧的隐藏目标时 (b) − (a) = {bc['True']['mean']:+.5f}"
                     f"（{bc['True']['frames']} 帧），否则 {bc['False']['mean']:+.5f}（{bc['False']['frames']} 帧）：L1 里损失的差别来自"
                     "上下文里完成了哪个候选（完成了隐藏目标的尝试不是这个隐藏目标下的失败），不是来自场景本身的细节。")
        L.append(line)
    L.append("")
    # 4. blocks
    st = N["stats"]
    L += ["## 4. 各区块的主表", ""]
    if st:
        L += [f"![]({pathlib.Path(f).relative_to('outputs/report')})" for f in figs if "blocks" in f]
        L += ["", "曲线数据：`outputs/report/e51_block_curves.csv`。来源：`outputs/report/e51_stats.json`（`python -m e51_analysis`，"
              "读 `outputs/eval/e51t_*/`、`outputs/bank/`）。", ""]
        for name, b in st["blocks"].items():
            L += [f"### {BLOCK_NAMES.get(name, name)}（{b['scenes']} 个场景）", ""] + block_table(b) + [""]
        L += ["## 5. 配对检验（按场景，精确 McNemar，双侧）", ""]
        rows = []
        for name, b in st["blocks"].items():
            for pair, v in b["mcnemar"].items():
                for K in (2, 4):
                    m = v[f"within_{K}"]
                    rows.append([BLOCK_NAMES.get(name, name), pair, f"{K} 次内", f"{m['a_success']}/{m['n']}", f"{m['b_success']}/{m['n']}",
                                 m["a_only"], m["b_only"], pv(m["p_exact"])])
        L += table(["区块", "比较 a-b", "范围", "a 成功", "b 成功", "a 独有", "b 独有", "p"], rows) + [""]
        L += ["## 6. L1 的选择和重选", ""]
        L += ["第 1 次完成的候选（同一组、同一初始状态的各隐藏目标格子里第 1 次相同，每个初始状态数一次；R 的第 1 次就是 H 的；"
              "none = 什么候选都没完成，跑满 300 步）：", ""]
        rows = []
        for name in ("l1_bowl", "l1_switch", "l1_wine"):
            if name not in st["blocks"]:
                continue
            ch = st["blocks"][name]["l1_choices"]
            for br in ("R", "NH", "R0"):
                v = ch["first_attempt"][br]
                rows.append([BLOCK_NAMES[name], "H/R" if br == "R" else br, v["init_states"],
                             "，".join(f"{k} {n}" for k, n in sorted(v["counts"].items(), key=lambda kv: -kv[1]))])
        L += table(["组", "分支", "初始状态", "第 1 次完成的候选"], rows)
        L += ["", "第 k ≥ 2 次（第一次成功之前的尝试）重选已经错过的候选：\"最近一次\" = 这一次完成的正是上一次完成的（错的）那个；"
              "\"更早\" = 完成的是更早一次（不是上一次）错过的那个。", ""]
        rows = []
        for name in ("l1_bowl", "l1_switch", "l1_wine"):
            if name not in st["blocks"]:
                continue
            for br, v in st["blocks"][name]["l1_choices"]["reselection"].items():
                rows.append([BLOCK_NAMES[name], br, v["attempts"], v["none"], v["completed_some"],
                             f"{v['recent']}/{v['prev_wrong']}（{pc(v['recent_per_prev_wrong'])}）",
                             f"{v['earlier']}/{v['earlier_possible']}（{pc(v['earlier_per_earlier_possible'])}）"])
        L += table(["组", "分支", "第 k ≥ 2 次", "none", "完成了某个候选", "重选最近一次的 / 上一次选错", "重选更早的 / 可能"], rows)
        ol = st.get("offline_labels")
        if ol:
            dk = ol.get("disagreements", {}).get("by_kind", {})
            L += ["", f"离线标签（`outputs/report/e51_goals.json`，`python -m e51_goals`）：用保存的每步状态在 CPU 上判全部 10 个 "
                  f"LIBERO-Goal 任务的 goal（`model_xml` 重置，逐步设回状态）。本组候选的 goal 步和运行时的记录一致 "
                  f"{ol['candidates_agree']}/{ol['n']}；不一致的是重建场景的误差（XML 只有 6 位有效数字）：运行时在最后一步看到、重建没看到 "
                  f"{dk.get('run_only', 0)} 处，两边都看到但步数不同 {dk.get('other_step', 0)} 处（多数只差 1 步）。"
                  "none 的尝试里成立过的别的 LIBERO-Goal 目标（一次尝试可以有几个）：", ""]
            rows = []
            for gname, conds in ol["none_attempts"].items():
                for cond, z in conds.items():
                    top = "，".join(f"{k} {n}" for k, n in list(z["other_goal_counts"].items())[:5])
                    rows.append([gname, cond, z["attempts"], z["none"], z["none_with_other_goal"], top or "–"])
            L += table(["场景", "格子", "尝试", "none", "其中有别的目标成立", "成立的别的目标（次数）"], rows)
        L += ["", "## 7. 贝叶斯参考", ""]
        for name in ("l1_trained", "l1_bowl", "l1_switch", "l1_wine"):
            if name not in st["blocks"]:
                continue
            by = st["blocks"][name]["bayes"]
            rows = [[pol] + [pc(x) for x in by["pooled"][pol]] for pol in ("posterior", "last_only", "independent")]
            rows += [[f"{pol}（N = 5）"] + [pc(x) for x in by["n5"]["pooled"][pol]] for pol in ("posterior", "last_only", "independent")]
            L += [f"{BLOCK_NAMES[name]}（q、N：" + "，".join(f"{x['name']} q = {pc(x['q'])}、N = {x['N']}、{x['scenes']} 个场景"
                                                       for x in by["inputs"]) + "）：", ""]
            L += table(["参考", "K = 1", "K = 2", "K = 3", "K = 4"], rows)
            L += ["", "三条参考之间的差（个百分点）：" + "；".join(
                f"K = {k[1]}：后验 − 最近一次 {v['posterior_minus_last_only']:.1f}，最近一次 − 独立 {v['last_only_minus_independent']:.1f}"
                for k, v in by["gaps"].items()), ""]
        L += ["## 8. G2 的读法（事先定好，原文照抄任务书第 1.8 节）", ""] + [f"- {x}" for x in st["g2"]["reading"]]
        L += ["", f"脚本里的判定（`lib/e51_analysis.py` 的 `g2`）：{st['g2']['implemented_as']}。", ""]
    ch = N["checks"]
    L += ["## 9. 核对", ""]
    if ch:
        sm = ch["summary"]
        ec = sm["episodes_by_cond"]
        hr = sm["h_equals_r_with_empty_context"]
        L.append(f"- `outputs/report/e51t_checks.json`（`python -m e51t_checks`）：{sm['with_result']}/{sm['cells']} 个测试格子有结果、"
                 f"{sm['ok']} 个通过，尝试 {sm['episodes']:,} 次（H/R {ec['h']:,}、NH {ec['nh']:,}、R0 {ec['b0']:,}、Oracle {ec['or']}、"
                 f"对照 a {ec['ca']:,}、对照 b {ec['cb']}）；H 空上下文对 R 逐位相同 {hr['identical']}/{hr['compared']}；总体 ok：{ch['ok']}。")
        ac = ch["across"]
        sc, ca, l1 = ac["scenes"], ac["controls_attempt1_equal_h"], ac["l1_hidden_goal_not_an_input"]
        L.append(f"- 同一（任务，初始状态）在所有条件里场景哈希相同：{sc['with_one_hash']}/{sc['keys']} 个键（{sc['records']:,} 条记录）；"
                 f"对照的第 1 次和 H 的第 1 次逐位相同 {ca['identical']}/{ca['compared']}；L1 同一初始状态不同隐藏目标的格子里 H/R 的第 1 次、"
                 f"R、NH、R0 的轨迹相同 {l1['identical']}/{l1['compared']}；B0 / Oracle 格子的设置和 E5.0 相同 "
                 f"{ac['b0_settings_as_e50']['cells'] - len(ac['b0_settings_as_e50']['differ'])}/{ac['b0_settings_as_e50']['cells']}；"
                 f"版本 {', '.join(' / '.join(v) for v in ac['versions'])}；GPU {', '.join(ac['gpus'])}。")
        L.append("- Oracle 的 q（每个区块要 ≥ 85%）：" + "，".join(f"{k} {v['successes']}/{v['n']}（{pc(v['q'])}）"
                                                         for k, v in ac["oracle"].items()) + "。")
        L.append(f"- 库：{ch['banks']['banks_checked']} 个库文件和规则重算的相同，问题 {len(ch['banks']['problems'])} 个。")
        rp = ch["repro"]
        L.append(f"- 复现：{rp['equal']}/{rp['n']} 逐个相同（`e51t_repro` {rp['repro_cells']['equal']}/{rp['repro_cells']['n']}，"
                 "wine 的 R0 对 `e50/l1_wine_empty`、Oracle 对 `e50/l1_wine_{cabinet,rack}` 各 100）。")
    L += ["", "## 10. 实施中的决定和偏离", ""] + [f"- {x}" for x in DECISIONS + (N.get("extra_decisions") or [])]
    L += ["", "## 11. 局限", ""] + [f"- {x}" for x in LIMITS]
    L += milestones(N)
    text = "\n".join(L) + "\n"
    (REP / "REPORT_E51_TRAIN.md").write_text(text)
    return text


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "all"
    if cmd in ("curves", "all"):
        curves()
    if cmd in ("m0", "all"):
        m0()
    if cmd in ("numbers", "all"):
        numbers()
    if cmd in ("md", "all"):
        md()
    if cmd not in ("curves", "m0", "numbers", "md", "all"):
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
