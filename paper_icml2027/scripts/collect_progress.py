"""Collect additional verified progress from existing reports and raw evaluations."""

from __future__ import annotations

import hashlib
import json
import pathlib

from collect_e1_index import paired, pfmt, wilson


ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
GENERATED = ROOT / "generated"
VALUES = {}
SOURCES = {}


def load(relative_path):
    path = WORKSPACE / relative_path
    SOURCES[relative_path] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def put(key, value, tex, source):
    VALUES[key] = {"value": value, "tex": tex, "source": source}


def original_ici():
    relative = "ici_vla/outputs/report/numbers.json"
    report = load(relative)
    trials_by_condition = {}
    rows = []
    labels = {
        "R1": "R1: no context, training tasks",
        "R2": "R2: retrieval, no action masking",
        "R3": "R3: retrieval + action masking",
        "R1（留出）": "R1: no context, held-out tasks",
        "R3-L0": "R3, training library only",
        "R3-L1": "R3, + one support demonstration",
        "R3-L_all": "R3, + all task demonstrations",
    }
    for condition_name, label in labels.items():
        condition = report["conditions"][condition_name]
        outcomes = {}
        for task_name, record in condition["tasks"].items():
            path = record["file"].replace("$IV/", "ici_vla/")
            evaluation = load(path)
            for trial in evaluation["trials"]:
                key = (task_name, trial["init_state"])
                if key in outcomes:
                    raise ValueError(f"Duplicate ICI trial: {condition_name}, {key}")
                outcomes[key] = bool(trial["success"])
        count, total = sum(outcomes.values()), len(outcomes)
        if not condition["complete"] or (count, total) != (condition["success"], condition["trials"]):
            raise ValueError(f"ICI report differs from raw trials: {condition_name}")
        trials_by_condition[condition_name] = outcomes
        lower, upper = wilson(count, total)
        rows.append(f"{label} & {count}/{total} & {100 * count / total:.1f} "
                    f"[{100 * lower:.1f}, {100 * upper:.1f}]" + r" \\")
        suffix = condition_name.replace("R1（留出）", "R1_held").replace("-", "_")
        put(f"progress.ici.{suffix}.k", count, str(count), f"{relative}: conditions.{condition_name}; raw trials checked")
        put(f"progress.ici.{suffix}.n", total, str(total), f"{relative}: conditions.{condition_name}; raw trials checked")
        put(f"progress.ici.{suffix}.rate", count / total, f"{100 * count / total:.1f}",
            f"{relative}: conditions.{condition_name}; raw trials checked")
    suite_rates = {}
    for task_name, initial_state in trials_by_condition["R3"]:
        suite = task_name.split("/")[0]
        suite_rates.setdefault(suite, []).append(trials_by_condition["R3"][(task_name, initial_state)])
    mean = sum(sum(outcomes) / len(outcomes) for outcomes in suite_rates.values()) / len(suite_rates)
    if abs(mean * 100 - report["train"]["R3"]["mean"]) > 1e-8:
        raise ValueError("ICI suite average differs from raw trials")
    put("progress.ici.R3.suite_mean", mean, f"{100 * mean:.1f}", f"{relative}: train.R3; raw trials checked")
    comparison = paired(trials_by_condition["R3-L1"], trials_by_condition["R1（留出）"])
    put("progress.ici.L1_vs_R1.p", comparison["p"], pfmt(comparison["p"]), f"{relative}; exact raw paired test")
    (GENERATED / "tab_ici_progress.tex").write_text("\n".join(rows) + "\n")


def stage_checks():
    relative = "pi05_stage_retrieval/outputs/m1/stage_checks.json"
    checks = load(relative)
    for key, field in (("all", "stage_agreement_recorded_vs_replay"),
                       ("boundary", "stage_agreement_near_transitions")):
        put(f"progress.stage.agreement.{key}", checks[field], f"{100 * checks[field]:.1f}", f"{relative}: {field}")
    relative = "pi05_stage_retrieval/outputs/report/figs_method.json"
    retrieval = load(relative)["probe"]
    for method in ("K", "R"):
        value = retrieval[method]["same_task_top1"]
        put(f"progress.stage.same_task.{method}", value, f"{100 * value:.1f}", f"{relative}: probe.{method}.same_task_top1")
    rows = []
    for model in ("b", "g", "r", "k"):
        for seed in (42, 43):
            counts = {}
            for task, task_id in (("O1", 7), ("O2", 5)):
                library = "L0" if model == "b" else "L1"
                path = (f"pi05_stage_retrieval/outputs/eval/psr_{model}_s{seed}_{library}/"
                        f"swap/libero_object/task_{task_id:02d}.json")
                evaluation = load(path)
                outcomes = [trial["success"] for trial in evaluation["trials"]]
                if len(outcomes) != 50:
                    raise ValueError(f"Incomplete stage swap cell: {path}")
                counts[task] = sum(outcomes)
                put(f"progress.stage.swap.{model}.{seed}.{task}", counts[task], str(counts[task]), path)
            rows.append(f"{model.upper()} & {seed} & {counts['O1']}/50 & {counts['O2']}/50" + r" \\")
    (GENERATED / "tab_stage_swap_progress.tex").write_text("\n".join(rows) + "\n")


def main():
    original_ici()
    stage_checks()
    lines = ["% generated by scripts/collect_progress.py; raw trials and existing reports only"]
    lines.extend(r"\expandafter\def\csname res@" + key + r"\endcsname{" + VALUES[key]["tex"] + "}"
                 for key in sorted(VALUES))
    (GENERATED / "macros_progress.tex").write_text("\n".join(lines) + "\n")
    (GENERATED / "results_progress.json").write_text(
        json.dumps({"values": VALUES, "sources_sha256": SOURCES}, indent=2, ensure_ascii=False) + "\n")
    print(f"Verified {len(SOURCES)} sources; wrote {len(VALUES)} progress values and two tables.")


if __name__ == "__main__":
    main()
