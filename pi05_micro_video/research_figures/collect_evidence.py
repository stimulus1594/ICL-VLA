"""Read-only evidence collection for the four Chinese research figures."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PSR = ROOT / "pi05_stage_retrieval"
HELD = {
    "S1": ("libero_spatial", 3, 1278),
    "S2": ("libero_spatial", 8, 1280),
    "O1": ("libero_object", 7, 814),
    "O2": ("libero_object", 5, 821),
}
PERTURBS = ("none", "shift5", "shift10", "swap")


def collect():
    sources = {}
    checks = []
    trials = []

    def read(path):
        data = path.read_bytes()
        key = str(path.relative_to(ROOT))
        sources[key] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        return json.loads(data)

    def require(condition, label):
        if not condition:
            raise ValueError(label)
        checks.append(label)

    plan = read(PSR / "outputs/frozen_plan.json")
    trained = read(PSR / "outputs/m3/training_check.json")
    require(trained["ok"] is True, "existing training check is true")
    require(trained["steps"] == plan["train"]["steps"] == 20000, "training step count matches frozen plan")
    require(plan["train"]["evaluated_step"] == 19999 and plan["train"]["seeds"] == [42, 43], "checkpoint and seeds match frozen plan")
    require(all(v is True for v in trained["identical_id_streams_seed42"].values()), "training query streams match within seed42")
    require(all(v is True for v in trained["identical_id_streams_seed43"].values()), "training query streams match within seed43")
    main = {}
    norms, adapters, versions = set(), set(), set()
    for model in "BGRK":
        library = "L0" if model == "B" else "L1"
        for seed in (42, 43):
            cell = f"psr_{model.lower()}_s{seed}_{library}"
            exp = "run" if seed == 42 else "s43"
            for perturb in PERTURBS:
                task_rows = {}
                for task, (suite, tid, support_ep) in HELD.items():
                    if perturb == "swap" and task.startswith("S"):
                        continue
                    path = PSR / "outputs/eval" / cell / perturb / suite / f"task_{tid:02d}.json"
                    raw = read(path)
                    lay = read(path.with_suffix(".layout.json"))
                    args, demo = raw["args"], raw["demo"]
                    ids = [x["init_state"] for x in raw["trials"]]
                    successes = sum(x["success"] for x in raw["trials"])
                    tag = f"{model}/{seed}/{perturb}/{task}"
                    require(len(ids) == 50 and sorted(ids) == list(range(50)), tag + ": exact init IDs 0..49")
                    require(all(isinstance(x["success"], bool) for x in raw["trials"]), tag + ": boolean outcomes")
                    require(raw["num_trials"] == 50 and raw["num_success"] == successes, tag + ": root counts match trials")
                    require(raw["suite"] == suite and raw["task_id"] == tid, tag + ": task metadata")
                    require(args["seed"] == 7 and args["replan_steps"] == 5, tag + ": eval seed and replanning")
                    require(args["layout_eval"] == "layout_m1" and args["perturb"] == perturb, tag + ": perturbation protocol")
                    require(args["config"] == f"psr_{model.lower()}", tag + ": model configuration")
                    checkpoint = Path(args["checkpoint"])
                    require(checkpoint.name == "19999" and checkpoint.parent.name == exp, tag + ": final checkpoint and seed run")
                    require(demo["model"] == model and demo["library"] == library, tag + ": demonstration condition")
                    require(demo["stage_filter"] is True and demo["num_flow_steps"] == 10, tag + ": stage filter and flow steps")
                    require("oracle_stage" in demo["stage_source"], tag + ": simulator-assisted stage condition")
                    if model != "B":
                        require(demo["allowed_episodes_of_task"] == [support_ep], tag + ": correct single support episode")
                    if model == "G":
                        require(demo["g_episode"] == support_ep, tag + ": fixed global support episode")
                    require(sorted(x["init_state"] for x in lay["trials"]) == list(range(50)), tag + ": layout IDs match")
                    require(lay["layout_eval"] == "layout_m1" and lay["perturb"] == perturb, tag + ": layout metadata")
                    if perturb != "none":
                        require(all(x.get("condition_met") is True for x in lay["trials"]), tag + ": perturbation constraints met in every trial")
                    norms.add(demo["norm_stats_sha256"])
                    adapters.add(demo["adapter_version"])
                    versions.add(raw["code_version"])
                    task_rows[task] = {"success": successes, "n": 50, "pct": 100 * successes / 50,
                                       "source": str(path.relative_to(ROOT))}
                    for tr in raw["trials"]:
                        trials.append({"experiment": "stage_retrieval", "model": model, "train_seed": seed,
                                       "perturb": perturb, "task": task, "init_state": tr["init_state"],
                                       "success": int(tr["success"]), "source": str(path.relative_to(ROOT))})
                k, n = sum(x["success"] for x in task_rows.values()), sum(x["n"] for x in task_rows.values())
                main[f"{model}_s{seed}_{perturb}"] = {"success": k, "n": n, "pct": 100 * k / n, "tasks": task_rows}
    require(len(norms) == len(adapters) == len(versions) == 1, "all primary cells share normalization, adapter and code version")
    require(len(trials) == 5600, "primary evaluation has exactly 5600 distinct planned trials")
    require(len({(x["model"], x["train_seed"], x["perturb"], x["task"], x["init_state"]) for x in trials}) == len(trials),
            "primary evaluation has no duplicate trial keys")

    history = {}
    history_roots = {
        "correct": ROOT / "layout_test/outputs/eval/cf_a2/none",
        "replace_actions": ROOT / "ctx_index/outputs/eval/cf_a2_dact/none",
        "replace_images": ROOT / "ctx_index/outputs/eval/cf_a2_dimg/none",
    }
    history_checkpoints = set()
    expected_parts = {"correct": {"images": "task", "state": "task", "actions": "task"},
                      "replace_actions": {"images": "task", "state": "task", "actions": "mismatch"},
                      "replace_images": {"images": "mismatch", "state": "task", "actions": "task"}}
    for condition, base in history_roots.items():
        count = 0
        ts = {}
        for task, (suite, tid, _) in HELD.items():
            p = base / suite / f"task_{tid:02d}.json"
            r = read(p)
            ids = [x["init_state"] for x in r["trials"]]
            tag = f"ctx_index/{condition}/{task}"
            require(len(ids) == 50 and sorted(ids) == list(range(50)), tag + ": exact init IDs")
            require(r["args"]["layout_eval"] == "layout_m1" and r["args"]["seed"] == 7, tag + ": matching rendering and eval seed")
            require(r["args"]["replan_steps"] == 5, tag + ": replanning")
            require(r["args"]["config"] == "cf_a2", tag + ": CFstar configuration")
            require(r["demo"]["parts"] == expected_parts[condition], tag + ": actual demonstration intervention metadata")
            require(r["args"]["demo_images"] == expected_parts[condition]["images"]
                    and r["args"]["demo_state"] == expected_parts[condition]["state"]
                    and r["args"]["demo_actions"] == expected_parts[condition]["actions"], tag + ": intervention arguments")
            history_checkpoints.add(r["args"]["checkpoint"])
            k = sum(x["success"] for x in r["trials"])
            require(r["num_success"] == k and r["num_trials"] == 50, tag + ": root counts match trials")
            count += k
            ts[task] = {"success": k, "n": 50, "source": str(p.relative_to(ROOT))}
        history[condition] = {"success": count, "n": 200, "pct": count / 2, "tasks": ts}
    require(len(history_checkpoints) == 1 and Path(next(iter(history_checkpoints))).name == "19999",
            "historical interventions use the same final model checkpoint")

    items = read(PSR / "data/library/entries.json")
    training_entries = [x for x in items["entries"] if x["held_key"] is None]
    require(len(training_entries) == items["meta"]["num_library"], "library count matches entry metadata")
    micro_artifacts = sorted(str(p.relative_to(ROOT)) for role in ("vfmwb", "gdmxb", "report")
                             for p in (ROOT / "pi05_micro_video" / role).rglob("*.json"))
    micro_evals = sorted(str(p.relative_to(ROOT)) for role in ("vfmwb", "gdmxb")
                        for p in (ROOT / "pi05_micro_video" / role / "outputs").rglob("task_*.json"))
    for relative in ("pi05_micro_video/GOAL.md", "pi05_stage_retrieval/GOAL.md",
                     "ctx_index/outputs/report/REPORT.md",
                     "pi05_stage_retrieval/code/psr/rank.py", "pi05_stage_retrieval/code/psr/policy.py",
                     "pi05_stage_retrieval/code/psr/train_data.py", "pi05_stage_retrieval/code/contextflow/model.py"):
        data = (ROOT / relative).read_bytes()
        sources[relative] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    evidence = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "read-only raw primary stage-retrieval evaluation plus a separate historical image/action intervention",
        "main": main, "historical_cfstar_intervention_seed42": history,
        "primary_protocol": {"train_seeds": [42, 43], "eval_seed": 7, "tasks": list(HELD),
                             "steps": 20000, "checkpoint": 19999, "replan_steps": 5, "flow_steps": 10,
                             "stage": "oracle_stage (simulator assisted)", "library": "B=L0, G/R/K=L1",
                             "code_version": sorted(versions), "normalization_hash": sorted(norms),
                             "adapter_version": sorted(adapters)},
        "library": {"total_entries": len(items["entries"]), "training_entries": len(training_entries)},
        "micro_video": {"status": "evaluation artifacts found" if micro_evals else "no evaluation artifacts found",
                        "artifact_paths": micro_artifacts, "eval_files": micro_evals,
                        "interpretation": "absence of local artifacts is not a remote process-status claim"},
        "differences_K_minus_G_pp": {
            f"s{s}_{p}": main[f"K_s{s}_{p}"]["pct"] - main[f"G_s{s}_{p}"]["pct"]
            for s in (42, 43) for p in PERTURBS},
        "source_files": sources,
    }
    for filename, contents in (("numbers.json", evidence),
                               ("checks.json", {"ok": True, "checks_count": len(checks), "checks": checks}),
                               ("source_manifest.json", {"generated_utc": evidence["generated_utc"], "files": sources})):
        (OUT / filename).write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n")
    with (OUT / "primary_trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)
    print(json.dumps({"checks": len(checks), "source_files": len(sources),
                      "main": {k: f"{v['success']}/{v['n']}" for k, v in main.items()},
                      "history": {k: f"{v['success']}/{v['n']}" for k, v in history.items()},
                      "library": evidence["library"], "micro_video": evidence["micro_video"]}, ensure_ascii=False))
    return evidence


if __name__ == "__main__":
    collect()
