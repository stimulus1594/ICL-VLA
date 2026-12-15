"""E7.1 report (GOAL_e71.md section 6, M6): numbers_e71.json and REPORT_E71.md from the result files.

  python -m e71_report m0        M0 facts from logs/e71/m0 -> outputs/report/e71_m0.json
  python -m e71_report curves    training logs -> outputs/report/e71_train_curves.json
  python -m e71_report numbers   every number of the report -> outputs/report/numbers_e71.json (+ e71_branch_curves.csv)
  python -m e71_report figures   outputs/report/e71_figures/*.png (from numbers_e71.json)
  python -m e71_report md        outputs/report/REPORT_E71.md (from numbers_e71.json only)
  python -m e71_report all       m0, curves, numbers, figures, md

Sources (under outputs/; m0 and curves copy what they need from logs/ into outputs/report/):
  M0  report/render_check_e71.json, e71_m0.json
  M2  report/e71_data_check.json, e71_xml_reset_check.json, e71_policy_check_*.json, e71_thumbs/
  M3  checkpoints/e71_{h,nh}/run/param_report.json, run_versions.txt, report/e71_step0.json, e71_step0_libero4.json,
      e71_train_curves.json
  M4  report/e71_probe_5000.json, e71_probe_9999.json
  M5  report/e71_repro.json, e71_checks.json
  M6  report/e71_stats.json, e71_subtasks.json (lib/e71_analysis.py); E0.4 reference: eval/e04/k4/libero_90/task_XX.json
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import socket
import statistics
import subprocess
import sys
import time

import cells as C
import retry_stats as R

LL = C.LL
REP = LL / "outputs/report"
FIG = REP / "e71_figures"
LOGS = LL / "logs/e71"
CKPT = LL / "outputs/checkpoints"
MODELS = ("e71_h", "e71_nh")
BRANCHES = ("H", "R", "NH", "R0")
PROBE_STEPS = (5000, 9999)

STEP_RE = re.compile(r"^Step (\d+): grad_norm=([-\w.]+), loss=([-\w.]+), param_norm=([-\w.]+)")
BATCH_RE = re.compile(r"^(\d\d):(\d\d):(\d\d)\.(\d\d\d) \[I\] e71 batch (\d+): sample types \(history, e04, libero4\) "
                      r"\[(\d+), (\d+), (\d+)\] = \[[^\]]*\], target digest ([0-9a-f]+)")
TQDM_RE = re.compile(r"Progress on: ([\d.]+)(k?)it/10\.0kit rate:([\d.]+)s/it")
PLAN_RE = re.compile(r"e71 sample types over all (\d+) indices \(history, e04, libero4\): \[(\d+), (\d+), (\d+)\]")


def load(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def maybe(path) -> dict | None:
    p = pathlib.Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def rel(path) -> str:
    return str(pathlib.Path(path).resolve().relative_to(LL))


def write_json(name: str, obj) -> pathlib.Path:
    REP.mkdir(parents=True, exist_ok=True)
    p = REP / name
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def git(path, *args) -> str:
    r = subprocess.run(["/usr/bin/git", "-C", str(path), *args], capture_output=True, text=True)
    return r.stdout.strip()


# ----------------------------------------------------------------------------------------------------------------------
# M0 facts (the logs are copied into outputs/report/e71_m0.json)

def _results(paths) -> list[list[int] | None]:
    out = []
    for p in paths:
        lines = [x for x in pathlib.Path(p).read_text(errors="replace").splitlines() if x.startswith("RESULT ")]
        r = json.loads(lines[-1][7:]) if lines else None
        out.append(None if r is None else [r["top_sum"], r["wrist_sum"]])
    return out


def test_summary(path: pathlib.Path) -> dict:
    """First line (host, versions) and the pytest summary line of a test log."""
    lines = path.read_text(errors="replace").splitlines()
    summ = next((x for x in reversed(lines) if re.search(r"\d+ passed", x)), None)
    m = re.search(r"(\d+) passed", summ or "")
    fp32 = [list(x) for x in re.findall(r"empty context vs B0 \(fp32\): loss max \|diff\| (\S+), actions max \|diff\| (\S+)",
                                         "\n".join(lines))]
    return {"log": rel(path), "header": lines[0] if lines else None, "summary": summ,
            "passed": int(m.group(1)) if m else None, "failed": "failed" in (summ or "") or "error" in (summ or ""),
            "fp32_empty_context": fp32}


def m0() -> dict:
    d = LOGS / "m0"
    ref = [17989059, 18617173]
    first = load(REP / "render_check_e71.json")
    rec = {str(k): _results(sorted((d / "recheck_1055").glob(f"egl_multi_{k}_*.txt"))) for k in range(8)}
    single = _results([d / "recheck_1055/single_cuda6_egl6.txt"])[0]
    retries = _results(sorted(d.glob("egl_retry_6_*.txt")))
    compute = {}
    for line in (d / "egl_map/gpu_compute_all8.txt").read_text().splitlines():
        if line.startswith("RESULT "):
            parts = line.split(" ", 4)
            compute[parts[1]] = json.loads(parts[4])
    egl = json.loads((d / "egl_map/egl_map.json").read_text())
    gq = (d / "gpu_query.csv").read_text().splitlines()[1:]
    out = {
        "host": (d / "hostname.txt").read_text().split()[0],
        "gpu_query_0930": [x.strip() for x in gq],
        "compute_apps_0930": (d / "compute_apps.csv").read_text().splitlines()[1:],
        "render_reference": ref,
        "render_check_0931": {k: [[r.get("top_sum"), r.get("wrist_sum")] for r in v] for k, v in first["gpus"].items()},
        "render_check_0931_good": first["good_gpus"],
        "render_recheck_1055": rec,
        "render_recheck_1055_good": [int(k) for k, v in rec.items() if all(x == ref for x in v)],
        "egl6_single_process": {"1055": single, "0933": retries},
        "egl_index_to_nvidia_smi": {str(m["egl_index"]): m["nvidia_smi_index"] for m in egl["map"][:8]},
        "egl_map": egl["map"][:8],
        "cuda_compute_check_all8": compute,
        "cuda_compute_identical": len({json.dumps(v, sort_keys=True) for v in compute.values()}) == 1 and len(compute) == 8,
        "versions_at_m0": {"libero_latent": git(LL, "rev-parse", "--short", "6ee1aef"),
                           "code_cf": git(LL / "code_cf", "describe", "--tags", "808064f")},
        "m1_tests": {name: test_summary(LOGS / "m1" / f) for name, f in
                     (("libero_latent", "unit_tests_e71_m1.log"), ("code_cf", "cf_tests_e71_m1.log"))},
        "xla_env": {k: os.environ.get(k) for k in ("XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE")},
        "sources": ["logs/e71/m0/", "outputs/report/render_check_e71.json"],
    }
    write_json("e71_m0.json", out)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# training logs

def parse_train_log(path: pathlib.Path) -> dict:
    """Loss curve (every log_interval steps), the logged data-loader batches with their times, the sample-type counts
    and the running digest of the target ids (equal for H and NH when they draw the same targets), tqdm's rate."""
    steps, batches, rates_tqdm, day, last_t, header, end, plan = [], [], [], 0, None, None, None, None
    for line in path.read_text(errors="replace").splitlines():
        m = PLAN_RE.search(line)
        if m and plan is None:
            plan = {"indices": int(m.group(1)), "counts": [int(m.group(i)) for i in (2, 3, 4)]}
        if header is None and " train e71_" in line:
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
            batches.append({"batch": int(m.group(5)), "t": t, "counts": [int(m.group(i)) for i in (6, 7, 8)],
                            "digest": m.group(9)})
            continue
        m = TQDM_RE.search(line)
        if m:
            it = float(m.group(1)) * (1000 if m.group(2) else 1)
            rates_tqdm.append((it, float(m.group(3))))
    by = {b["batch"]: b for b in batches}

    def span(a, b):  # seconds per step between the fetches of batches a and b (batch n is fetched after step n-2 ran)
        return (by[b]["t"] - by[a]["t"]) / (b - a) if a in by and b in by else None

    rates = [(b["t"] - a["t"]) / (b["batch"] - a["batch"]) for a, b in zip(batches[1:], batches[2:])]
    out = {"log": rel(path), "header": header, "end": end, "steps_logged": len(steps),
           "last_step": steps[-1]["step"] if steps else None, "loss_curve": steps,
           "nan_steps": [s["step"] for s in steps if s["loss"] != s["loss"] or s["grad_norm"] != s["grad_norm"]],
           "batches_logged": len(batches),
           "sec_per_step_51_201": span(51, 201),
           "sec_per_step_median": statistics.median(rates) if rates else None,
           "wall_hours_batch1_to_last": (batches[-1]["t"] - batches[0]["t"]) / 3600 if len(batches) > 1 else None,
           "tqdm_rate_at_200": next((r for it, r in rates_tqdm if it >= 200), None),
           "final_counts": batches[-1]["counts"] if batches else None, "final_batch": batches[-1]["batch"] if batches else None,
           "planned_types": plan,
           "digests": {str(b["batch"]): b["digest"] for b in batches}}
    if batches:
        n = sum(batches[-1]["counts"])
        out["final_shares"] = [c / n for c in batches[-1]["counts"]]
    return out


def curves() -> dict:
    res = {}
    for m in MODELS:
        p = LOGS / "m3" / f"train_{m}.log"
        if p.exists():
            res[m] = parse_train_log(p)
            v = CKPT / m / "run_versions.txt"
            res[m]["run_versions"] = v.read_text().splitlines() if v.exists() else None
            res[m]["checkpoints"] = sorted(int(x.name) for x in (CKPT / m / "run").iterdir() if x.name.isdigit()) \
                if (CKPT / m / "run").exists() else []
    if all(m in res for m in MODELS):
        dh, dn = res["e71_h"]["digests"], res["e71_nh"]["digests"]
        common = sorted(set(dh) & set(dn), key=int)
        res["same_targets_h_nh"] = {"batches_compared": len(common), "equal": sum(dh[b] == dn[b] for b in common),
                                    "last_batch": int(common[-1]) if common else None,
                                    "note": "running sha1 over the target ids of every batch so far, logged every 50 batches"}
    write_json("e71_train_curves.json", res)
    return res


# ----------------------------------------------------------------------------------------------------------------------
# numbers

def e04_reference() -> dict:
    """B0's E0.4 attempts on the same 10 tasks, init states 0-29 (the data E7.1 was trained on): retry statistics."""
    rows = []
    for t in C.selection():
        rows += R.load_result(LL / f"outputs/eval/e04/k4/libero_90/task_{t:02d}.json")["rows"]
    s = R.summarize(rows)
    return {"source": "outputs/eval/e04/k4/libero_90/task_XX.json (10 tasks, init states 0-29, K = 4)",
            **{k: s[k] for k in ("scenes", "per_attempt", "per_attempt_rate", "cumulative", "cumulative_counts",
                                 "cumulative_bootstrap_ci95", "conditional", "scene_classes")}}


def e04_repeat_reference() -> dict | None:
    """Repeated failures of B0's E0.4 attempts (init states 0-29, the training and validation scenes), with the same
    labels and rule as the four branches (outputs/report/e71_subtasks_e04.json, python -m e71_analysis label --cells e04)."""
    lab = maybe(REP / "e71_subtasks_e04.json")
    if not lab:
        return None
    pairs = same = pairs_m = same_m = 0
    for c in lab["cells"]:
        stop = {(r["init_state"], r["attempt"]): r["stop"] for r in c["failures"]}
        multi = len(c["sequence"]["sequence"]) > 1
        d = load(LL / c["result"])
        for tr in d["trials"]:
            att = tr["attempts"]
            for x, y in zip(att[:-1], att[1:]):
                if not x["success"] and not y["success"]:
                    sm = stop[(tr["init_state"], x["attempt"])] == stop[(tr["init_state"], y["attempt"])]
                    pairs += 1
                    same += sm
                    pairs_m += multi
                    same_m += sm and multi
    return {"source": "outputs/report/e71_subtasks_e04.json + outputs/eval/e04/k4/libero_90/task_XX.json",
            "pairs": pairs, "same": same, "share": same / pairs if pairs else None, "wilson95": R.wilson(same, pairs),
            "pairs_multi_subtask_tasks": pairs_m, "same_multi_subtask_tasks": same_m,
            "share_multi_subtask_tasks": same_m / pairs_m if pairs_m else None}


def compare(stats: dict, a: str, b: str) -> dict:
    """a against b: cumulative within 4 and within 2, attempt 1, McNemar (if the pair was tested)."""
    A, B = stats["branches"][a], stats["branches"][b]
    out = {"a": a, "b": b,
           "cum4": [A["cumulative"][3], B["cumulative"][3]], "cum4_diff": A["cumulative"][3] - B["cumulative"][3],
           "cum2": [A["cumulative"][1], B["cumulative"][1]], "cum2_diff": A["cumulative"][1] - B["cumulative"][1],
           "first": [A["per_attempt_rate"][0], B["per_attempt_rate"][0]],
           "mean_rate": [A["mean_p"], B["mean_p"]]}
    key = f"{a}-{b}" if f"{a}-{b}" in stats["mcnemar"] else None
    if key:
        out["mcnemar"] = stats["mcnemar"][key]
    return out


def numbers() -> dict:
    N: dict = {"generated": {"time_utc": time.strftime("%F %T", time.gmtime()), "host": socket.gethostname(),
                             "libero_latent": git(LL, "describe", "--tags", "--always", "--dirty"),
                             "code_cf": git(LL / "code_cf", "describe", "--tags", "--always", "--dirty"),
                             "by": "python -m e71_report numbers"}}
    N["m0"] = maybe(REP / "e71_m0.json")
    # M2
    dc = load(REP / "e71_data_check.json")
    N["data"] = {"source": "outputs/report/e71_data_check.json", "ok": dc["ok"],
                 "replay": {k: dc["replay"][k] for k in ("attempts", "ok", "scene_ok", "state_ok", "eef_ok", "done_ok",
                                                         "np_rng_ok", "T_ok", "max_state_diff", "tolerance", "rendered",
                                                         "gpus", "no_render_on_gpu_6", "colour_fix_same_as_e04",
                                                         "versions", "hosts")},
                 "seconds_per_task": {t: v["seconds"] for t, v in dc["replay"]["per_task"].items()},
                 "e04_counts": dc["e04_counts"], "data_counts": dc["data_counts"], "agree_with_e04": dc["agree_with_e04"],
                 "by_split": dc["by_split"], "size": dc["size"], "within_40GB": dc["within_40GB"]}
    N["xml_reset_check"] = maybe(REP / "e71_xml_reset_check.json")
    N["policy_check"] = {p.name: load(p) for p in sorted(REP.glob("e71_policy_check_*.json"))}
    N["thumbs"] = [rel(p) for p in sorted((REP / "e71_thumbs").glob("*.png"))]
    # M3
    N["param_report"] = {}
    for m in MODELS:
        r = maybe(CKPT / m / "run/param_report.json")
        if r:
            N["param_report"][m] = {"source": f"outputs/checkpoints/{m}/run/param_report.json",
                                    **{k: r[k] for k in ("model_tensors", "checkpoint_tensors", "loaded", "loaded_params",
                                                         "new", "new_params", "new_by_module", "shape_mismatch",
                                                         "random_ctx", "checkpoint_unused", "all_checkpoint_tensors_loaded",
                                                         "init_params")}}
    N["step0"] = {}
    for name in ("e71_step0.json", "e71_step0_libero4.json"):
        r = maybe(REP / name)
        if r:
            N["step0"][name] = {k: r[k] for k in ("data", "n", "code_cf", "gpu", "loss_b0_mean", "loss_e71_mean",
                                                  "baseline_b0_16_vs_32", "e71_vs_b0_all", "control_e71_with_context_vs_b0",
                                                  "criterion", "ok")}
    tc = maybe(REP / "e71_train_curves.json") or {}
    N["train"] = {"source": "outputs/report/e71_train_curves.json", "same_targets_h_nh": tc.get("same_targets_h_nh")}
    for m in MODELS:
        if m in tc:
            v = tc[m]
            lc = v["loss_curve"]

            def mean_loss(lo, hi):
                xs = [s["loss"] for s in lc if lo <= s["step"] <= hi]
                return sum(xs) / len(xs) if xs else None

            N["train"][m] = {k: v[k] for k in ("header", "end", "last_step", "nan_steps", "sec_per_step_51_201",
                                               "sec_per_step_median", "wall_hours_batch1_to_last", "tqdm_rate_at_200",
                                               "final_counts", "final_batch", "final_shares", "planned_types",
                                               "run_versions", "checkpoints")}
            N["train"][m].update({"loss_step0": lc[0]["loss"] if lc else None,
                                  "loss_mean_0_450": mean_loss(0, 450), "loss_mean_4500_5000": mean_loss(4500, 5000),
                                  "loss_mean_9500_9999": mean_loss(9500, 9999),
                                  "loss_last": lc[-1]["loss"] if lc else None})
    # M4
    N["probe"] = {}
    for s in PROBE_STEPS:
        r = maybe(REP / f"e71_probe_{s}.json")
        if r:
            N["probe"][str(s)] = {"source": f"outputs/report/e71_probe_{s}.json",
                                  **{k: r[k] for k in ("checkpoint", "val_scenes", "mixed_val_scenes", "frames",
                                                       "frames_without_b", "mean_loss", "b_minus_a", "c_minus_a")},
                                  "scenes_used": len(r["scenes_used"])}
    # M5
    rp = maybe(REP / "e71_repro.json")
    N["repro"] = None if rp is None else {k: rp[k] for k in ("cell", "result", "reference", "libero_latent_version",
                                                             "model_code_version", "gpu", "rows", "equal", "n", "problems", "ok")}
    ck = maybe(REP / "e71_checks.json")
    if ck:
        N["checks"] = {"source": "outputs/report/e71_checks.json", "ok": ck["ok"], "summary": ck["summary"],
                       "across": ck["across"],
                       "problems": {c: v["problems"] for c, v in ck["cells"].items() if v["problems"]},
                       "versions": sorted({(v.get("libero_latent_version"), v.get("model_code_version"))
                                           for v in ck["cells"].values() if v["exists"]}),
                       "egl_devices": sorted({(v.get("gpu") or {}).get("MUJOCO_EGL_DEVICE_ID")
                                              for v in ck["cells"].values() if v["exists"]} - {None})}
    # M6
    st = maybe(REP / "e71_stats.json")
    N["e04_reference"] = e04_reference()
    N["e04_repeat_reference"] = e04_repeat_reference()
    if st:
        N["branches"] = {}
        for br in BRANCHES:
            s = st["branches"][br]
            N["branches"][br] = {k: s[k] for k in ("source", "scenes", "attempts", "per_attempt", "per_attempt_rate",
                                                   "cumulative", "cumulative_counts", "cumulative_bootstrap_ci95",
                                                   "conditional", "scene_classes", "mean_p", "successes_per_scene_hist")}
        N["mcnemar"] = st["mcnemar"]
        N["by_task"] = st["by_task"]
        N["h_attempts_after_a_success"] = st["h_attempts_after_a_success"]
        N["h_context_used"] = st["h_context_used"]
        N["repeat_failures"] = st.get("repeat_failures")
        N["single_subtask_tasks"] = st.get("single_subtask_tasks")
        N["sequences"] = st.get("sequences")
        cmp = {f"{a}-{b}": compare(st, a, b) for a, b in (("H", "R"), ("H", "NH"), ("NH", "R0"), ("H", "R0"), ("R", "NH"))}
        N["compare"] = cmp
        hr = cmp["H-R"]
        N["g4"] = {"rule": "ICML2027_PLAN.md 7.9: H's cumulative within 4 above R's, paired test p < 0.05, and above NH's",
                   "h_above_r": hr["cum4_diff"] > 0, "p_h_r_within_4": hr["mcnemar"]["within_4"]["p_exact"],
                   "h_above_nh": cmp["H-NH"]["cum4_diff"] > 0}
        N["g4"]["met"] = N["g4"]["h_above_r"] and N["g4"]["p_h_r_within_4"] < 0.05 and N["g4"]["h_above_nh"]
        rf = N["repeat_failures"]
        if rf:
            d = rf["differences"]["H-R"]["all"]
            N["q4"] = {"h_share": rf["H"]["share"], "r_share": rf["R"]["share"], "h_minus_r": d["diff"],
                       "h_minus_r_ci95": d["ci95_scene_bootstrap"],
                       "h_lower_than_r": d["diff"] is not None and d["diff"] < 0,
                       "h_lower_than_r_interval_below_0": bool(d["ci95_scene_bootstrap"] and d["ci95_scene_bootstrap"][1] < 0),
                       "h_share_multi": rf["H"]["share_multi_subtask_tasks"], "r_share_multi": rf["R"]["share_multi_subtask_tasks"],
                       "h_minus_r_multi": rf["differences"]["H-R"]["multi_subtask_tasks"]}
        write_branch_csv(N)
    write_json("numbers_e71.json", N)
    return N


def write_branch_csv(N: dict) -> None:
    lines = ["branch,k,per_attempt,per_attempt_rate,cumulative,cum_ci_lo,cum_ci_hi,cond_successes,cond_at_risk,cond_rate"]
    for br in BRANCHES:
        s = N["branches"][br]
        for k in range(s["attempts"]):
            c = s["conditional"][k]
            lo, hi = s["cumulative_bootstrap_ci95"][k]
            rate = "" if c["rate"] is None else f"{c['rate']:.4f}"
            lines.append(f"{br},{k + 1},{s['per_attempt'][k]},{s['per_attempt_rate'][k]:.4f},{s['cumulative'][k]:.4f},"
                         f"{lo:.4f},{hi:.4f},{c['successes']},{c['at_risk']},{rate}")
    (REP / "e71_branch_curves.csv").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------------------------------
# figures

def figures(N: dict | None = None) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    N = N or load(REP / "numbers_e71.json")
    FIG.mkdir(parents=True, exist_ok=True)
    out = []
    colors = {"H": "tab:red", "R": "tab:blue", "NH": "tab:green", "R0": "tab:gray"}
    if "branches" in N:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        ks = [1, 2, 3, 4]
        for i, br in enumerate(BRANCHES):
            s = N["branches"][br]
            lo = [c - b[0] for c, b in zip(s["cumulative"], s["cumulative_bootstrap_ci95"])]
            hi = [b[1] - c for c, b in zip(s["cumulative"], s["cumulative_bootstrap_ci95"])]
            x = [k + (i - 1.5) * 0.06 for k in ks]
            axes[0].errorbar(x, s["cumulative"], yerr=[lo, hi], marker="o", capsize=3, color=colors[br], label=br)
            axes[1].plot(ks, s["per_attempt_rate"], marker="o", color=colors[br], label=br)
        ref = N["e04_reference"]
        axes[0].plot(ks, ref["cumulative"], ls="--", color="black", label="E0.4 B0 (init 0-29: training + validation scenes)")
        axes[0].set(xlabel="attempt k", ylabel="success within k", title="cumulative (scene bootstrap 95%)", xticks=ks)
        axes[1].set(xlabel="attempt k", ylabel="success at attempt k", title="per attempt (H: also after a success)",
                    xticks=ks)
        for ax in axes:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        p = FIG / "e71_branches.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        out.append(rel(p))
    tc = maybe(REP / "e71_train_curves.json")
    if tc and all(m in tc for m in MODELS):
        fig, ax = plt.subplots(figsize=(7, 4))
        for m, c in (("e71_h", "tab:red"), ("e71_nh", "tab:green")):
            lc = tc[m]["loss_curve"]
            ax.plot([s["step"] for s in lc], [s["loss"] for s in lc], color=c, lw=1, label=m)
        ax.set(xlabel="step", ylabel="training loss (mean of 50 steps)", yscale="log", title="E7.1 training loss")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        p = FIG / "e71_train_loss.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        out.append(rel(p))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# REPORT_E71.md

def pc(x, nd: int = 1) -> str:
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def pp(x, nd: int = 1) -> str:
    """difference of two rates in percentage points, with its sign"""
    return "–" if x is None else f"{100 * x:+.{nd}f} 个百分点"


def iv(b, nd: int = 1) -> str:
    return "" if not b else f"[{100 * b[0]:.{nd}f}, {100 * b[1]:.{nd}f}]"


def pv(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def verdict(a: str, b: str, diff: float, p: float) -> str:
    if diff > 0 and p < 0.05:
        return f"{a} 高于 {b}，配对检验显著"
    if diff > 0:
        return f"{a} 只高 {100 * diff:.1f} 个百分点，配对检验不显著，不能说 {a} 更好"
    if diff == 0:
        return f"{a} 和 {b} 一样高，看不出差别"
    if p < 0.05:
        return f"{a} 低于 {b}，配对检验显著"
    return f"{a} 低 {100 * -diff:.1f} 个百分点，配对检验不显著，看不出差别"


def mc_line(m: dict) -> str:
    return (f"{m['a_success']} 对 {m['b_success']} 个场景成功，只有前者成功的 {m['a_only']} 个、只有后者成功的 "
            f"{m['b_only']} 个，McNemar 精确检验 {pv(m['p_exact'])}")


def cum_cell(s: dict, k: int) -> str:
    n = s["scenes"]
    return f"{s['cumulative_counts'][k]}/{n}（{pc(s['cumulative'][k])}）{iv(s['cumulative_bootstrap_ci95'][k])}"


def answers(N: dict) -> list[str]:
    if "branches" not in N:
        return ["评测还没有完成。", ""]
    B, cmp = N["branches"], N["compare"]
    n = B["H"]["scenes"]
    L = [f"四个分支都是同样的 {n} 个测试场景（10 个任务 × 初始状态 30–49），每个场景 4 次。区间：累计成功率是按场景重抽样的 "
         "bootstrap 95% 区间，比例是 Wilson 95% 区间。配对检验以场景为单位（第 6 节）。", ""]
    # Q1
    c = cmp["H-R"]
    m4, m2 = c["mcnemar"]["within_4"], c["mcnemar"]["within_2"]
    L += ["**问题 1：带历史的 H 比同一个模型独立重试的 R 好吗？** "
          + verdict("H", "R", c["cum4_diff"], m4["p_exact"]) + "。", "",
          f"- 4 次内累计：H {cum_cell(B['H'], 3)}，R {cum_cell(B['R'], 3)}，差 {pp(c['cum4_diff'])}；{mc_line(m4)}。",
          f"- 2 次内累计：H {pc(c['cum2'][0])}，R {pc(c['cum2'][1])}，差 {pp(c['cum2_diff'])}；{mc_line(m2)}。",
          "- 第 1 次尝试两条是同一次，所以差别全部来自第 2–4 次。第 2 次起 H 的条件成功率 "
          + "、".join(f"{x['successes']}/{x['at_risk']}" for x in B["H"]["conditional"][1:]) + "，R "
          + "、".join(f"{x['successes']}/{x['at_risk']}" for x in B["R"]["conditional"][1:]) + "（第 5.1 节）。", ""]
    # Q2
    c = cmp["H-NH"]
    m4, m2 = c["mcnemar"]["within_4"], c["mcnemar"]["within_2"]
    L += ["**问题 2：H 比\"同样的数据、训练时不给历史\"的 NH 好吗？** " + verdict("H", "NH", c["cum4_diff"], m4["p_exact"]) + "。", "",
          f"- 4 次内累计：H {pc(c['cum4'][0])}，NH {cum_cell(B['NH'], 3)}，差 {pp(c['cum4_diff'])}；{mc_line(m4)}。",
          f"- 2 次内累计：H {pc(c['cum2'][0])}，NH {pc(c['cum2'][1])}，差 {pp(c['cum2_diff'])}；{mc_line(m2)}。",
          f"- 第 1 次尝试（两个模型都没有历史）：H {pc(c['first'][0])}，NH {pc(c['first'][1])}。"]
    c2 = cmp["R-NH"]
    L += [f"- 都不给历史时，用历史训练的模型（R）和 NH 比：4 次内 {pc(c2['cum4'][0])} 对 {pc(c2['cum4'][1])}，"
          f"{mc_line(c2['mcnemar']['within_4'])}。"]
    if not (c["cum4_diff"] > 0 and m4["p_exact"] < 0.05):
        L += ["- 这是任务书第 0 节说的 H ≈ NH 的情况：H 比 B0 好的部分，NH 用同样的数据、不给历史也得到了，不能归到\"读了历史\"上。"]
    L += [""]
    # Q3
    c = cmp["NH-R0"]
    m4, m2 = c["mcnemar"]["within_4"], c["mcnemar"]["within_2"]
    L += [f"**问题 3：NH 比 B0 独立重试（R0）好多少？** 第 1 次尝试 NH {pc(c['first'][0])}、R0 {pc(c['first'][1])}，"
          f"差 {pp(c['first'][0] - c['first'][1])}；4 次内累计 NH {pc(c['cum4'][0])}、R0 {cum_cell(B['R0'], 3)}，"
          f"差 {pp(c['cum4_diff'])}（{verdict('NH', 'R0', c['cum4_diff'], m4['p_exact'])}）。", "",
          f"- 4 次内：{mc_line(m4)}。", f"- 2 次内：{mc_line(m2)}。",
          f"- 4 次的平均单次成功率：NH {pc(c['mean_rate'][0])}，R0 {pc(c['mean_rate'][1])}。"]
    c = cmp["H-R0"]
    L += [f"- H 对 R0：4 次内 {pc(c['cum4'][0])} 对 {pc(c['cum4'][1])}，{mc_line(c['mcnemar']['within_4'])}。", ""]
    # Q4
    rf = N.get("repeat_failures")
    if rf:
        h, r, q = rf["H"], rf["R"], N["q4"]
        if q["h_lower_than_r_interval_below_0"]:
            word = "低，差别的区间在 0 以下"
        elif q["h_lower_than_r"]:
            word = "点估计低一些，但差别的区间包含 0，看不出差别"
        else:
            word = "不低"
        dm = q["h_minus_r_multi"]
        L += [f"**问题 4：H 在同一个子任务上重复失败的比例比 R 低吗？** {word}。相邻两次都失败时停在同一子任务的比例："
              f"H {h['same']}/{h['pairs']}（{pc(h['share'])}），R {r['same']}/{r['pairs']}（{pc(r['share'])}），H − R = "
              f"{pp(q['h_minus_r'])} {iv(q['h_minus_r_ci95'])}（按场景重抽样）；NH {pc(rf['NH']['share'])}，R0 {pc(rf['R0']['share'])}（第 7 节）。", "",
              f"- 去掉只有一个子任务的任务（{', '.join(map(str, N['single_subtask_tasks']))}，那里比例按定义是 1）："
              f"H {h['same_multi_subtask_tasks']}/{h['pairs_multi_subtask_tasks']}（{pc(h['share_multi_subtask_tasks'])}），"
              f"R {r['same_multi_subtask_tasks']}/{r['pairs_multi_subtask_tasks']}（{pc(r['share_multi_subtask_tasks'])}），"
              f"H − R = {pp(dm['diff'])} {iv(dm['ci95_scene_bootstrap'])}。",
              "- 抓取判定有已知误差（第 7 节），四个分支用同一套规则。", ""]
    g = N["g4"]
    L += [f"**G4 标准（计划第 7.9 节）：{'达到' if g['met'] else '没有达到'}。** H 的 4 次内累计"
          f"{'高于' if g['h_above_r'] else '不高于'} R（配对检验 {pv(g['p_h_r_within_4'])}，要求 < 0.05），"
          f"{'高于' if g['h_above_nh'] else '不高于'} NH。", ""]
    h_r, h_nh, nh_r0 = cmp["H-R"], cmp["H-NH"], cmp["NH-R0"]
    L += ["**合起来看。** " + (
        f"用 B0 自己在训练场景上的成功尝试微调，测试场景上 4 次内累计从 R0 的 {pc(nh_r0['cum4'][1])} 升到 NH 的 {pc(nh_r0['cum4'][0])}"
        f"（{pv(nh_r0['mcnemar']['within_4']['p_exact'])}），第 1 次从 {pc(nh_r0['first'][1])} 升到 {pc(nh_r0['first'][0])}。"
        f"在这之上给模型看同一场景的前一次失败，没有再提高：H {pc(h_r['cum4'][0])}，同一模型空历史的 R {pc(h_r['cum4'][1])}，"
        f"NH {pc(h_nh['cum4'][1])}。"), ""]
    pr = N["probe"].get("9999")
    if pr:
        ba, ca = pr["b_minus_a"], pr["c_minus_a"]

        def sign(x):
            lo, hi = x["ci95_scene_bootstrap"]
            return "大于 0" if lo > 0 else ("小于 0" if hi < 0 else "包含 0")

        L += [f"**离线探针（第 4 节，H 第 10k 步）**：(b) − (a) = {ba['mean']:+.5f} {iv_raw(ba['ci95_scene_bootstrap'])}，区间{sign(ba)}；"
              f"(c) − (a) = {ca['mean']:+.5f} {iv_raw(ca['ci95_scene_bootstrap'])}，区间{sign(ca)}。"
              + ("同一场景的失败给出的损失比别的场景的失败低，说明模型用到了这个场景特有的信息。" if sign(ba) == "大于 0" else
                 "同一场景的失败和别的场景的失败给出的损失没有可靠差别，看不出模型用到了这个场景特有的信息。")
              + ("有失败当上下文比空上下文损失低。" if sign(ca) == "大于 0" else
                 ("空上下文的损失反而更低。" if sign(ca) == "小于 0" else "有没有上下文损失没有可靠差别。")), ""]
    return L


def iv_raw(b, nd: int = 5) -> str:
    return "" if not b else f"[{b[0]:+.{nd}f}, {b[1]:+.{nd}f}]"


def branch_table(N: dict) -> list[str]:
    rows = []
    for br in BRANCHES:
        s = N["branches"][br]
        n = s["scenes"]
        rows.append([br, *[f"{v}/{n}（{pc(v / n)}）" for v in s["per_attempt"]]])
    out = ["逐次成功率（第 k 次成功的场景数 / 场景数）：", ""] + table(["分支", "第 1 次", "第 2 次", "第 3 次", "第 4 次"], rows)
    rows = [[br, *[cum_cell(N["branches"][br], k) for k in range(4)]] for br in BRANCHES]
    ref = N["e04_reference"]
    rows.append(["参考：E0.4 的 B0，初始状态 0–29（E7.1 的训练和验证场景）",
                 *[f"{c}/{ref['scenes']}（{pc(c / ref['scenes'])}）" for c in ref["cumulative_counts"]]])
    out += ["k 次内累计成功率（方括号是 bootstrap 95% 区间）：", ""] + table(["分支", "1 次内", "2 次内", "3 次内", "4 次内"], rows)
    rows = []
    for br in BRANCHES:
        s = N["branches"][br]
        rows.append([br, *[f"{c['successes']}/{c['at_risk']}（{pc(c['rate'])}）{iv(c['wilson95'])}" if c["at_risk"] else "–"
                           for c in s["conditional"][1:]]])
    out += ["条件成功率（前面都失败的场景里，这一次成功的比例；Wilson 95% 区间）：", ""] + \
        table(["分支", "第 2 次", "第 3 次", "第 4 次"], rows)
    rows = [[br, *[N["branches"][br]["scene_classes"][k] for k in ("always_fail", "mixed", "always_success")]]
            for br in BRANCHES]
    out += ["场景分类（4 次都失败 / 时成时败 / 4 次都成功）：", ""] + table(["分支", "总失败", "时成时败", "总成功"], rows)
    return out


def md(N: dict | None = None) -> str:
    N = N or load(REP / "numbers_e71.json")
    g = N["generated"]
    D = N["data"]
    L = ["# E7.1 第一版：用 B0 自己的失败训练带历史的策略", "",
         f"生成：`python -m e71_report md`，{g['time_utc']} UTC，{g['host']}，libero_latent {g['libero_latent']}，"
         f"code_cf {g['code_cf']}。任务书 `GOAL_e71.md`，执行记录 `PROGRESS.md` 的 E7.1 一节。", "",
         "数字都来自 `outputs/report/numbers_e71.json`（`python -m e71_report numbers` 从下面的文件算出），每一节写了它的来源文件。"
         "记法：k/n 是成功次数 / 次数；H、R 是 `e71_h` 共享第 1 次尝试后的两条分支（带历史 / 空历史），NH 是 `e71_nh`，"
         "R0 是 B0；四个分支都在同样的测试场景上、每个场景 4 次。", "",
         "## 0. 结论：逐条回答任务书第 0 节的 4 个问题", ""]
    L += answers(N)
    # 1. setup
    bs = D["by_split"]
    L += ["## 1. 设置", "",
          f"- 任务：E0.4 选出的 10 个 LIBERO-90 任务 {', '.join(map(str, C.selection()))}（`outputs/report/e04_selection.json`）。"
          "留出任务 S1、S2、O1、O2 和 `outputs/eval_scene_bug/` 里的作废结果都没有用。",
          f"- 划分：训练 = 初始状态 0–26（{bs['train']['scenes']} 个场景），验证 = 27–29（{bs['val']['scenes']} 个，只给离线探针用），"
          "测试 = 30–49（200 个，E0.4 没跑过，训练和探针都没用）。",
          "- 模型：B0 的结构加三个上下文压缩器（`ContextFlowConfig(use_demo=True, ctx_init=\"pretrained\", "
          "action_expert_variant=\"gemma_300m\", freeze_siglip=False)`），从 B0 第 29999 步初始化。H 和 NH 的结构、初始化、配方、"
          "数据、采样顺序全部相同，只有上下文不同：H 的历史样本带同一场景的一次失败，NH 永远是空上下文。",
          "- 配方：batch 32，10k 步，cosine 学习率（warmup 500，2.5e-5 → 2.5e-6），AdamW 其余同 B0，seed 42，不用 EMA，"
          "`--fsdp_devices 4`；H 用 GPU 0–3，NH 用 4–7。评测用第 10k 步（目录 9999）。",
          "- 训练样本：50% 历史样本（训练集时成时败场景的成功尝试的帧；H 的上下文是同一场景里均匀抽的一次失败），20% E0.4 无历史样本"
          "（训练集任何一次成功），30% libero4 的 36 个训练任务（B0 的训练数据）。样本 i 由（seed，i）确定，H 和 NH 每一步的目标帧和噪声相同。",
          "- 上下文：ContextFlow 原来的示范格式，两个相机各 8 帧，状态、动作各重采样成 128 步，用 B0 的归一化统计量。训练和推理调用同一个函数 "
          "`contextflow.history.attempt_context`。",
          "- 评测：每个场景 4 次，`--save_states 1`。`e71/h`：`--branches 1`，第 1 次共享，之后 H 分支的第 k 次以最近一次失败为上下文，"
          "R 分支永远空上下文，两条用同一组种子；`e71/nh`、`e71/b0`：`--attempts 4 --history none`。种子、场景、颜色修正和 E0.4 相同。", ""]
    # 2. data
    rp = D["replay"]
    L += ["## 2. 数据（M2，`outputs/report/e71_data_check.json`）", "",
          "**重建场景。** 任务书的做法（用 npz 里的 `model_xml` 重置）不能逐位重现："
          + (lambda x: f"任务 6 初始状态 0 第 1 次，场景哈希不同，家具位置差 {x['body_pos_max_abs_diff_m']:.1e} m，第一个策略步的状态差 "
             f"{x['model_xml']['state_diff_first_policy_step']:.1e}，整次最大差 {x['model_xml']['state_diff_max']:.2f}"
             )(N["xml_reset_check"]) + "（`e71_xml_reset_check.json`；XML 只有 6 位有效数字）。所以改用和运行器完全相同的 reset："
          "全局 numpy 状态设成 npz 里存的值，LIBERO 的 `object_property_initializers` 截到评测时那次 reset 的长度，再 `env.reset()`、"
          "`set_init_state`，然后 10 步空动作和存下的执行动作。同一任务的初始状态按 0–29、每个 4 次的顺序在一个环境里重放。", "",
          f"**重放核对：{rp['ok']}/{rp['attempts']} 次尝试全部通过。** 场景哈希 {rp['scene_ok']}/{rp['attempts']} 和结果文件相同；"
          f"每个策略步之前和最后的仿真状态和 `aK_states` 的最大差 {rp['max_state_diff']}（要求 < {rp['tolerance']}）；"
          f"末端轨迹 {rp['eef_ok']}/{rp['attempts']} 和 `eef_path` 相同；`done` 只在成功的最后一步出现 {rp['done_ok']}/{rp['attempts']}。"
          f"颜色修正和 E0.4 相同：{'是' if rp['colour_fix_same_as_e04'] else '否'}。渲染用的 GPU（自检时的编号）："
          f"{', '.join(sorted(set(rp['gpus'].values())))}，没有 6：{'是' if rp['no_render_on_gpu_6'] else '否'}。版本 {', '.join(rp['versions'])}。", ""]
    pcs = N["policy_check"]
    L += ["**画面就是 B0 当时看到的。** 把重放出的画面和状态在每个查询步交给 B0（策略 key 设成那次尝试的种子），和 npz 里存的策略动作比："]
    for name, r in pcs.items():
        L.append(f"- 任务 {r['task']} 初始状态 {r['init_state']} 第 {r['attempt']} 次：{r['queries_equal']}/{r['queries']} 次查询的动作逐位相同"
                 f"（最大差 {r['max_abs_action_diff']}），`{name}`。")
    L += ["", "**个数（和 E0.4 结果文件重新数的一致："
          + ("全部一致" if all(D["agree_with_e04"].values()) else f"不一致 {D['agree_with_e04']}") + "）。**", ""]
    e = D["e04_counts"]
    rows = []
    for s in ("train", "val"):
        v = bs[s]
        rows.append([s, v["scenes"], f"{v['classes']['always_fail']} / {v['classes']['mixed']} / {v['classes']['always_success']}",
                     v["targets"], f"{v['target_frames']:,}", v["targets_in_mixed"], v["contexts"], v["contexts_in_mixed"]])
    dcn = D["data_counts"]
    rows.append(["合计", dcn["scenes"], f"{dcn['classes']['always_fail']} / {dcn['classes']['mixed']} / {dcn['classes']['always_success']}",
                 dcn["successes"], f"{dcn['success_frames']:,}", dcn["mixed_successes"], dcn["failures"], dcn["mixed_failures"]])
    L += table(["划分", "场景", "总失败 / 时成时败 / 总成功", "成功（目标轨迹）", "目标帧", "其中时成时败场景", "失败（上下文）",
                "其中时成时败场景"], rows)
    L += [f"- 目标轨迹的帧数是执行的策略步数。成功那次 E0.4 记的 `steps` 是最后一步的下标，所以帧数 = steps + 1，合计 "
          f"{e['success_steps']:,} = E0.4 记录的 steps 之和 {e['success_steps'] - e['successes']:,} 加上 {e['successes']} 次成功"
          "（任务书按 steps 之和估计）。",
          f"- 占用 {D['size']['total_GB']} GB（目标轨迹 {D['size']['target_bytes'] / 1e9:.2f} GB，失败尝试 "
          f"{D['size']['context_bytes'] / 1e9:.2f} GB），在 40 GB 以内。",
          "- 失败尝试存按 `uniform_indices(T, 8)` 取的 8 帧和整条的状态、执行动作，下标写在 `meta.json`。", "",
          "缩略图（每张上排俯视、下排腕部，取第 0、1/4、1/2、3/4 和最后一帧；看过，画面正常）：", ""]
    L += [f"![]({(LL / p).relative_to(REP)})" for p in N["thumbs"]] + [""]
    # 3. training
    L += ["## 3. 训练和核对（M3）", ""]
    pr = N["param_report"]
    for m, r in pr.items():
        L.append(f"- 参数报告 `{r['source']}`：从 B0 载入 {r['loaded']} 个张量（{r['loaded_params']:,} 个值），B0 检查点里没用上的张量 "
                 f"{len(r['checkpoint_unused'])} 个，形状不符 {len(r['shape_mismatch'])} 个；新建 {r['new']} 个（{r['new_params']:,} 个值），"
                 f"只在 {', '.join(f'`{k}` {v}' for k, v in sorted(r['new_by_module'].items()))}。")
    L.append("")
    s0 = N["step0"]
    rows = []
    for name, r in s0.items():
        rows.append([f"`{name}`", r["n"], f"{r['baseline_b0_16_vs_32']['loss']['max_abs']:.3g} / {r['baseline_b0_16_vs_32']['actions']['max_abs']:.3g}",
                     f"{r['e71_vs_b0_all']['loss']['max_abs']:.3g} / {r['e71_vs_b0_all']['actions']['max_abs']:.3g}",
                     f"{r['control_e71_with_context_vs_b0']['loss']['max_abs']:.3g} / {r['control_e71_with_context_vs_b0']['actions']['max_abs']:.3g}",
                     "通过" if r["ok"] else "不通过"])
    L += ["**第 0 步：空上下文时等于 B0。** 同一批输入、同样的噪声和时间、不做图像增强，比较损失（每个样本每一步）和采样出的动作块的最大差。"
          "基准是 B0 自己把前 16 个样本放在 batch 16 和 batch 32 里算的差。本机平台设了 "
          f"`XLA_FLAGS={((N.get('m0') or {}).get('xla_env') or {}).get('XLA_FLAGS')}`，算子不做自动调优，基准是 0，新模型和 B0 也逐位相同。对照一栏给一个真实上下文，说明比的确实是两个不同的计算。CPU 上的 fp32 debug 配置"
          "单元测试要求差 < 1e-5（`test_empty_context_equals_b0_fp32`），实测"
          + "；".join(f"损失 {x[0]}、动作 {x[1]}" for x in ((N.get("m0") or {}).get("m1_tests") or {}).get("code_cf", {}).get("fp32_empty_context", []))
          + "（`e71_m0.json` 的 `m1_tests`）。", ""]
    L += table(["数据", "样本", "基准：B0 batch 16 对 32（损失 / 动作）", "新模型空上下文对 B0", "对照：带上下文对 B0", "结论"], rows)
    T = N["train"]
    rows = []
    for m in MODELS:
        if m in T:
            v = T[m]
            rows.append([m, v["last_step"], f"{v['loss_step0']:.4f}", f"{v['loss_mean_0_450']:.4f}",
                         f"{v['loss_mean_4500_5000']:.4f}" if v["loss_mean_4500_5000"] else "–",
                         f"{v['loss_mean_9500_9999']:.4f}" if v["loss_mean_9500_9999"] else "–",
                         f"{v['sec_per_step_51_201']:.2f}" if v["sec_per_step_51_201"] else "–",
                         f"{v['sec_per_step_median']:.2f}" if v["sec_per_step_median"] else "–",
                         f"{v['wall_hours_batch1_to_last']:.2f}" if v["wall_hours_batch1_to_last"] else "–",
                         len(v["nan_steps"]), ", ".join(map(str, v["checkpoints"]))])
    L += ["**训练**（`outputs/report/e71_train_curves.json`，从 `logs/e71/m3/train_e71_*.log` 抽出）：", ""]
    L += table(["模型", "最后一步", "第 0 步损失", "第 0–450 步平均", "第 4500–5000 步", "第 9500–9999 步", "第 51–201 步 s/步",
                "中位 s/步", "小时", "NaN 次数", "检查点"], rows)
    if "e71_h" in T and T["e71_h"].get("planned_types"):
        v = T["e71_h"]
        pt = v["planned_types"]
        shares = " / ".join(f"{c / pt['indices']:.4f}" for c in pt["counts"])
        L.append(f"- 样本类别：10k 步 × 32 正好是数据集的 {pt['indices']:,} 个样本序号，每个序号用一次（打乱顺序，最后一步之后取出的那批不用），"
                 f"所以训练用到的三类样本数就是历史 / E0.4 / libero4 = {' / '.join(f'{c:,}' for c in pt['counts'])} = "
                 f"{shares}（日志开头）。训练中按批累计的计数到第 "
                 f"{v['final_batch']} 批是 {' / '.join(f'{c:,}' for c in v['final_counts'])} = "
                 f"{' / '.join(f'{x:.4f}' for x in v['final_shares'])}。")
    st = T.get("same_targets_h_nh")
    if st:
        L.append(f"- H 和 NH 的目标帧序列相同：日志里每 50 批记一次截至当时所有目标帧编号的摘要，{st['equal']}/{st['batches_compared']} 次相同"
                 f"（到第 {st['last_batch']} 批）。")
    L += ["- 第 0 步 H 的损失比 NH 高：H 一半样本带上下文，压缩器是随机初始化的，上下文 token 开始时是噪声；空上下文时两者相同（上面的核对）。"
          "梯度按 AdamW 的设置裁到范数 1。", "- 速度参照（任务书第 3 节）：4 卡约 2.5–3 s/步。", ""]
    if (FIG / "e71_train_loss.png").exists():
        L += ["![](e71_figures/e71_train_loss.png)", ""]
    # 4. probe
    L += ["## 4. 离线探针（M4，只看 H）", "",
          "验证集时成时败场景（初始状态 27–29）的成功尝试的每一帧，固定噪声和时间，算三种上下文下的流匹配损失：(a) 同一场景的失败；"
          "(b) 同一任务另一个验证场景的失败；(c) 空上下文。区间是按场景重抽样 2000 次的 bootstrap 95% 区间。这只是诊断。", ""]
    rows = []
    for s in PROBE_STEPS:
        r = N["probe"].get(str(s))
        if r:
            rows.append([s, r["scenes_used"], f"{r['frames']:,}", f"{r['mean_loss']['a']:.5f}", f"{r['mean_loss']['b']:.5f}",
                         f"{r['mean_loss']['c']:.5f}", f"{r['b_minus_a']['mean']:+.5f} {iv_raw(r['b_minus_a']['ci95_scene_bootstrap'])}",
                         f"{r['c_minus_a']['mean']:+.5f} {iv_raw(r['c_minus_a']['ci95_scene_bootstrap'])}"])
    L += table(["步", "场景", "帧", "(a) 同场景失败", "(b) 别的场景的失败", "(c) 空", "(b) − (a)", "(c) − (a)"], rows) if rows else ["还没有结果。", ""]
    if len(N["probe"]) == 2:
        p5, p9 = N["probe"]["5000"], N["probe"]["9999"]

        def has0(x):
            lo, hi = x["ci95_scene_bootstrap"]
            return lo <= 0 <= hi

        if has0(p5["b_minus_a"]) and has0(p9["b_minus_a"]):
            L.append("- 两个检查点上 (b) − (a) 的区间都包含 0：同一场景的失败和同任务别的场景的失败，模型给出的损失没有可靠差别，"
                     "看不出用到了场景特有的信息。")
        else:
            L.append(f"- (b) − (a)：第 5000 步 {p5['b_minus_a']['mean']:+.5f}，第 9999 步 {p9['b_minus_a']['mean']:+.5f}（区间见上表）。")
        below = all(x["c_minus_a"]["ci95_scene_bootstrap"][1] < 0 for x in (p5, p9))
        grow = abs(p9["c_minus_a"]["mean"]) > abs(p5["c_minus_a"]["mean"])
        L.append(f"- (c) − (a)：第 5000 步 {p5['c_minus_a']['mean']:+.5f}，第 9999 步 {p9['c_minus_a']['mean']:+.5f}。"
                 + ("两个区间都在 0 以下：给一个失败当上下文，验证场景上的损失比空上下文高" + ("，训练越久差得越多。" if grow else "。")
                    + "这和评测里 H 不比 R 好（第 5、6 节）的方向一致。" if below else ""))
        L.append(f"- 三种上下文的损失从第 5000 步到第 9999 步都变了：(a) {p5['mean_loss']['a']:.5f} → {p9['mean_loss']['a']:.5f}，"
                 f"(c) {p5['mean_loss']['c']:.5f} → {p9['mean_loss']['c']:.5f}"
                 + ("，后一半训练在验证场景上的损失升高了。" if p9["mean_loss"]["c"] > p5["mean_loss"]["c"] else "。")
                 + "评测按事先定的用第 9999 步，没有因此换检查点。")
        L.append("")
    # 5. evaluation
    L += ["## 5. 评测（M5）", ""]
    rp = N.get("repro")
    if rp:
        L += [f"**开跑前的复现**（`outputs/report/e71_repro.json`）：用新版本的代码（libero_latent {rp['libero_latent_version']}，code_cf "
              f"{rp['model_code_version']}）重跑 E0.4 任务 6 初始状态 0–4 的第 1 次尝试，成败、步数、查询次数、场景、第一次合夹爪、末端轨迹"
              f"和 E0.4 逐个相同 {rp['equal']}/{rp['n']}。", ""]
    ck = N.get("checks")
    if ck:
        a = ck["across"]
        L += [f"**核对**（`outputs/report/e71_checks.json`，`python -m e71_checks cells`）：{ck['summary']['with_result']}/{ck['summary']['cells']} "
              f"个格子有结果，{ck['summary']['ok']} 个通过，跨格子的问题 {len(a['problems'])} 个，共 {ck['summary']['episodes']:,} 次尝试"
              f"（{', '.join(f'{k} {v:,}' for k, v in ck['summary']['episodes_by_cond'].items())}）。",
              "- 每个格子：初始状态 30–49、K = 4、env seed 7、replan 5、等待 10 步、最多 400 步、各条件的配置和检查点、"
              "`--demo history` / `--branches 1` / `--history none`、颜色修正、给策略的指令、版本不带 dirty；每个初始状态所有尝试场景哈希相同，"
              "种子按运行器的规则（H、R 的第 2–4 次相同），上下文记录（第 1 次和 R 为空，H 是链上最近一次失败，NH 永远为空，B0 没有）。",
              f"- 三个条件同一（任务、初始状态）的场景哈希相同：{sum(a['same_scene_in_three_cells'].values())}/{len(a['same_scene_in_three_cells'])} 个任务。",
              f"- H 在上下文为空时（前面各次都成功）和 R 的同一次逐位相同：{a['h_equals_r_with_empty_context']['identical']}/"
              f"{a['h_equals_r_with_empty_context']['compared']} 次。这说明 R 分支没有沿用 H 分支留下的缓存。",
              f"- B0 格子的检查点、配置、seed、replan、等待步数、最多步数、颜色修正、指令和 E0.4 相同；版本 {', '.join(' / '.join(v) for v in ck['versions'])}；"
              f"渲染设备（自检编号）{', '.join(ck['egl_devices'])}。", ""]
    if "branches" in N:
        L += ["### 5.1 四个分支", ""]
        L += branch_table(N)
        L += [f"- H 的第 2–4 次里有 {N['h_attempts_after_a_success']} 次是在这个场景已经成功以后跑的（上下文仍是最近一次失败，没有失败就是空）。"
              "逐次成功率把它们也算进去；累计和条件成功率只看第一次成功之前的尝试。",
              f"- H 第 2–4 次用的上下文是第几次尝试：{json.dumps(N['h_context_used'], ensure_ascii=False)}（None 表示前面没有失败、上下文为空）。", ""]
        if (FIG / "e71_branches.png").exists():
            L += ["![](e71_figures/e71_branches.png)", "", "曲线数据：`outputs/report/e71_branch_curves.csv`。", ""]
        rows = []
        for t in C.selection():
            bt = N["by_task"][str(t)]
            rows.append([t, *[f"{bt[br]['within_4']}/{bt[br]['scenes']}（{'-'.join(map(str, bt[br]['per_attempt']))}）" for br in BRANCHES]])
        L += ["### 5.2 各任务", "", "4 次内成功的场景数 / 场景数（括号里是第 1–4 次各自成功的场景数）：", ""]
        L += table(["任务", *BRANCHES], rows)
        # 6. paired tests
        L += ["## 6. 配对检验", "", "以场景为单位的精确 McNemar 检验（双侧）。a 独有 = 只有前一个分支在这 K 次内成功的场景数。", ""]
        rows = []
        for key, v in N["mcnemar"].items():
            for k in ("within_4", "within_2"):
                m = v[k]
                rows.append([key, k.replace("within_", "") + " 次内", f"{m['a_success']}/{m['n']}", f"{m['b_success']}/{m['n']}",
                             m["a_only"], m["b_only"], pv(m["p_exact"])])
        L += table(["比较 a-b", "范围", "a 成功", "b 成功", "a 独有", "b 独有", "p"], rows)
        # 7. repeated failures
        rf = N.get("repeat_failures")
        if rf:
            L += ["## 7. 同一子任务上重复失败", "",
                  "每次失败用 embodied_icl 的 StepLabeler（只读导入）在保存的状态上标出停在哪个子任务：用 `model_xml` 重置（和给示范打标签的方式相同），"
                  "逐步设回状态。子任务序列取 `embodied_icl/outputs/subtasks/libero_raw/libero_90/<任务>.json` 里示范最常见的序列；"
                  "\"停在\"第一个没完成的子任务（抓取 = 有一段抓住 X 的区间，放置等目标谓词 = 某一步成立）。"
                  "对相邻两次都失败的尝试，算两次停在同一子任务的比例。H 的每一对里，后一次的上下文就是前一次。", ""]
            rows = []
            for br in BRANCHES:
                v = rf[br]
                rows.append([br, v["pairs"], v["same"], f"{pc(v['share'])} {iv(v['wilson95'])}", v["pairs_multi_subtask_tasks"],
                             v["same_multi_subtask_tasks"], f"{pc(v['share_multi_subtask_tasks'])} {iv(v['wilson95_multi_subtask_tasks'])}",
                             json.dumps(v["stop_histogram"])])
            L += table(["分支", "相邻两次都失败", "停在同一子任务", "比例", "多子任务的任务：对数", "同一", "比例", "停在第几个子任务（全部失败）"], rows)
            rows = [[k, f"{pp(v['all']['diff'])} {iv(v['all']['ci95_scene_bootstrap'])}",
                     f"{pp(v['multi_subtask_tasks']['diff'])} {iv(v['multi_subtask_tasks']['ci95_scene_bootstrap'])}"]
                    for k, v in rf["differences"].items()]
            L += ["两个分支比例之差（按场景重抽样 2000 次的 95% 区间，两个分支一起抽，同一场景的几对放在一起）：", ""]
            L += table(["a − b", "全部任务", "多子任务的任务"], rows)
            er = N.get("e04_repeat_reference")
            if er:
                L += [f"参考：B0 在 E0.4 的初始状态 0–29（训练和验证场景）上，同样的规则得到 {er['same']}/{er['pairs']}（{pc(er['share'])}），"
                      f"多子任务的任务 {er['same_multi_subtask_tasks']}/{er['pairs_multi_subtask_tasks']}（{pc(er['share_multi_subtask_tasks'])}）。", ""]
            seq = N.get("sequences") or {}
            L += ["子任务序列：" + "；".join(f"{t} {' → '.join(v['sequence'])}" for t, v in seq.items()) + "。", "",
                  "抓取判定的已知误差（`reports/libero_subtask_labels_20261203/REPORT.md` 第 5 节）：抓取段被指垫接触断开拆开、放下后误判成抓住、"
                  "拖着走的物体漏判抓取。这些会让\"停在哪个子任务\"偶尔错一格，四个分支用的是同一套规则。", ""]
    # decisions and deviations
    m0 = N.get("m0") or {}
    emap = m0.get("egl_index_to_nvidia_smi") or {}
    singles = [x for x in [(m0.get("egl6_single_process") or {}).get("1055")] + list((m0.get("egl6_single_process") or {}).get("0933") or []) if x]
    sdiff = [x[0] - m0["render_reference"][0] for x in singles] if singles else [0]
    L += ["## 8. 实施中的决定和偏离", "",
          f"- 机器：在 {m0.get('host')} 上做，不是任务书写的 qkjhj（qkjhj 已释放，用户 12-03 决定）。",
          f"- 渲染自检：每卡同时 4 个进程时，GPU {', '.join(map(str, m0.get('render_check_0931_good', [])))} 的帧都等于参考值（09:31 和 10:55 两次），"
          "GPU 6 不通过（全黑或近黑；单独一个进程画面正常，但俯视图的像素和比参考值多 "
          f"{min(sdiff):,}–{max(sdiff):,}，`e71_m0.json`）。用户决定 GPU 6 不做任何渲染，数据重放、`policycheck`、`e71_repro` 和评测只用 0–5、7，训练照第 3 节。",
          "- 编号：robosuite 渲染时用 EGL 设备列表里的第 `CUDA_VISIBLE_DEVICES` 个设备，本机 EGL 列表和 nvidia-smi / CUDA 的编号不同（EGL 0–7 依次是 "
          + "、".join(f"{emap.get(str(k))}" for k in range(8)) + "）。所以自检里不通过的 GPU 6 是 EGL 设备 6，物理上是 CUDA 的 GPU 0。"
          "渲染一律按自检的写法（`CUDA_VISIBLE_DEVICES=k MUJOCO_EGL_DEVICE_ID=k`，k ∈ {0–5, 7}），那个设备从来没用来渲染。"
          f"CUDA 计算检查在 8 张卡上结果逐位相同（{'是' if m0.get('cuda_compute_identical') else '否'}），所以训练用的 CUDA 0 也没问题。",
          f"- 重建场景：任务书的 `model_xml` 做法不能逐位重现（第 2 节），改用运行器的 reset，{D['replay']['state_ok']}/{D['replay']['attempts']} "
          f"次尝试的状态最大差 {D['replay']['max_state_diff']}，不需要退路（`regenerate_obs_from_state`）。",
          "- 代码：E7.1 的配置放在新文件 `contextflow/e71_config.py`，`contextflow/config.py` 没有改（原有测试要求它和 ce84a63 逐字相同）。"
          "`train.py` 只在 E7.1 的配置下选新数据集、写参数报告，其余配置的行为不变（原有测试照样通过）。",
          "- 测试环境：共享 home 下的 JAX 持久编译缓存会让 CPU 测试算出 NaN 并崩溃，测试和训练都改用 `$LL/.cache` 下单独的空缓存。",
          "- 没有看测试结果调参；设计、配方、检查点（第 10k 步）都在评测之前定好。", ""]
    # 9. limits
    L += ["## 9. 局限", "",
          f"- 总失败的场景（训练集 {bs['train']['classes']['always_fail']} 个）没有成功可配，这一版没用它们的目标；训练时上下文只来自目标所在的场景，"
          "所以它们的失败也没有用到。给它们造目标要靠仿真纠正，留到下一版。",
          "- 上下文只放一次失败（最近一次），没有用更早的尝试，也没有放成功的尝试。",
          "- 只有 10 个任务，200 个测试场景；每个任务的 20 个测试场景和训练场景是同一任务的不同初始状态，不是新任务。",
          "- 子任务标签有已知误差（第 7 节）；只有一个子任务的任务里重复失败的比例按定义是 1。",
          "- 单元测试和核对都是对这一版设计的；配方、检查点都在看测试结果之前定好，没有按测试结果调参。", ""]
    # 10. milestones
    L += ["## 10. 里程碑核对", ""]
    idle = sum(1 for x in m0.get("gpu_query_0930", []) if x.split(",")[2].strip() == "3 MiB" and x.split(",")[3].strip() == "0 %")
    rows = [["M0 环境", f"{m0.get('host')}；09:30 {idle}/{len(m0.get('gpu_query_0930', []))} 张卡空闲、没有计算进程；渲染自检 GPU "
                       f"{', '.join(map(str, m0.get('render_check_0931_good', [])))} 通过、6 不通过，用户决定 6 不做渲染（`e71_m0.json`）", "通过"],
            ["M1 代码", f"`$LL` {(m0.get('m1_tests') or {}).get('libero_latent', {}).get('passed')} 个测试、`code_cf` "
                       f"{(m0.get('m1_tests') or {}).get('code_cf', {}).get('passed')} 个测试通过（`e71_m0.json` 的 `m1_tests`）；tag `e71_m1`（两个仓库）", "通过"],
            ["M2 数据", f"重放 {D['replay']['ok']}/{D['replay']['attempts']}，个数和 E0.4 一致，{D['size']['total_GB']} GB", "通过" if D["ok"] else "不通过"],
            ["M3 训练", "参数报告、第 0 步核对、两个模型 10k 步" + ("" if all(T.get(m, {}).get("last_step") == 9950 for m in MODELS) else "（未完成）"),
             "通过" if all(T.get(m, {}).get("checkpoints") == [5000, 9999] for m in MODELS) and all(r["ok"] for r in s0.values()) else "未完成"],
            ["M4 探针", f"第 {', '.join(N['probe'])} 步", "通过" if len(N["probe"]) == 2 else "未完成"],
            ["M5 评测", "30 个格子、核对、复现", "通过" if (ck or {}).get("ok") and (rp or {}).get("ok") else "未完成"],
            ["M6 报告", "本文件和 `numbers_e71.json`", "通过" if "branches" in N else "未完成"]]
    L += table(["里程碑", "内容", "结果"], rows)
    L += ["## 11. 文件", "",
          "- 数据：`data/e71/`（`index.json`、`task_XX/init_YY/aK/`），核对 `outputs/report/e71_data_check.json`；检查点 `outputs/checkpoints/e71_{h,nh}/run/{5000,9999}`。",
          "- 评测结果：`outputs/eval/e71/{h,nh,b0}/libero_90/task_XX.json` 和 `task_XX_states/`；复现 `outputs/eval/e71_repro/k1/libero_90/task_06.json`。",
          "- 代码：`$LL/lib/e71_*.py`、`multi_attempt.py`、`cells.py`、`retry_stats.py`；`code_cf` 分支 `e71` 的 `contextflow/e71_config.py`、"
          "`e71_data.py`、`history.py`、`e71_step0.py`、`e71_probe.py`、`param_report.py`。", ""]
    text = "\n".join(L)
    (REP / "REPORT_E71.md").write_text(text)
    return text


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "all"
    if cmd in ("m0", "all"):
        m0()
    if cmd in ("curves", "all"):
        r = curves()
        for m in MODELS:
            if m in r:
                v = r[m]
                print(m, v["last_step"], v["sec_per_step_51_201"], v["sec_per_step_median"], v.get("final_shares"),
                      "nan", v["nan_steps"][:3], flush=True)
        print(r.get("same_targets_h_nh"))
    if cmd in ("numbers", "all"):
        numbers()
    if cmd in ("figures", "all"):
        print(figures())
    if cmd in ("md", "all"):
        md()
        print(REP / "REPORT_E71.md")
    if cmd not in ("m0", "curves", "numbers", "figures", "md", "all"):
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
