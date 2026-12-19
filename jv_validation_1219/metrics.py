"""Score frozen task plans. No model imports; only de-identified summaries are published."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import plan
import score
from frozen import ROLES, cases, identifier
from protocol import atomic, read, require


def rate(k, n):
    return k / n if n else None


def audit(role, rows):
    expected = {identifier(c): c for c in cases(role)}
    require(
        len(expected) == len(rows) and {identifier(r) for r in rows} == set(expected),
        "duplicate or missing scene",
    )
    for r in rows:
        p = expected[identifier(r)]
        require(all(r.get(k) == v for k, v in p.items()), "plan drift")
        require(score.valid_sha(r["support_sha"]), "support hash")
        if r.get("eligible", True) is False:
            require(
                role == "index" and r["ordinal"] == 2 and r.get("why") == "no_verified_grasp",
                "invalid exclusion",
            )
            continue
        require(score.valid_sha(r["scene_sha"]), "scene hash")
        if role == "index":
            require(score.valid_sha(r["prefix_sha"]), "missing legal start")
        else:
            require(score.valid_sha(r["first_sha"]), "first actions")
        if role.startswith("retry"):
            require(
                type(r["first_success"]) is bool and r["first_success"] == r["initial"]["success"],
                "false first",
            )
            fields = [] if r["first_success"] else r["retries"]
            labels = r["arms"]
            require(set(fields) == set(labels), "retry coverage")
        else:
            fields = r["conditions"]
            labels = r
        require(set(fields) == set(r["detail"]), "unpaired")
        for k in fields:
            require(type(labels[k]) is bool and labels[k] == r["detail"][k]["success"], "non-boolean outcome")
        require(
            len({(v["scene_sha"], v["observation_sha"], v["noise_sha"]) for v in r["detail"].values()}) <= 1,
            "not paired",
        )
    return rows


def video_metrics(rows):
    auto = [r["detail"]["correct"]["auto"] for r in rows]

    def total(x):
        return sum(r[x] for r in auto)

    n = total("n")
    return {
        "n": len(rows),
        "success": {k: sum(r[k] for r in rows) for k in ("correct", "wrong", "blank")},
        "correct_vs_wrong": score.paired(rows, "correct", "wrong"),
        "correct_vs_blank": score.paired(rows, "correct", "blank"),
        "auto": {
            "queries": n,
            "correct": total("correct"),
            "time_correct": total("clock"),
            "accuracy": rate(total("correct"), n),
            "time_accuracy": rate(total("clock"), n),
            "early_rate": rate(total("premature"), n),
            "two_stages": total("count_ok"),
            "boundary_f1_at10": rate(
                2 * total("boundary_tp"), total("boundary_pred") + total("boundary_ref")
            ),
            "grasp_query_iou": rate(total("intersection_0"), total("union_0")),
            "place_query_iou": rate(total("intersection_1"), total("union_1")),
            "mean_local_ablation_first5_mae": rate(
                sum(x["detail"]["correct"]["local_mae"] for x in rows), len(rows)
            ),
        },
        "tasks": {
            t: {k: sum(r[k] for r in rows if r["task"] == t) for k in ("correct", "wrong", "blank")}
            for t in plan.HELD
        },
    }


def index_metrics(rows):
    eligible = [r for r in rows if r["eligible"]]

    def table(group):
        return {
            k: {
                "denominator": len(group),
                "reached": sum(r["detail"][k]["reached"] for r in group),
                "stopped_success": sum(r[k] for r in group),
                "environment_success": sum(r["detail"][k]["task_success"] for r in group),
                "first_status": dict(Counter(r["detail"][k]["first_status"] for r in group)),
                "end_status": dict(Counter(r["detail"][k]["status"] for r in group)),
            }
            for k in ("requested", "name", "wrong_ordinal")
        }

    return {
        "planned": len(rows),
        "missing_prefix": len(rows) - len(eligible),
        "valid": len(eligible),
        "by_ordinal": {str(i): table([r for r in eligible if r["ordinal"] == i]) for i in (1, 2)},
        "invalid_request_probe_pass": sum(r["detail"]["requested"]["invalid_probe"] for r in eligible),
        "changed_action": sum(
            r["detail"]["requested"]["first_sha"] != r["detail"]["wrong_ordinal"]["first_sha"]
            for r in eligible
            if r["detail"]["requested"]["steps"] and r["detail"]["wrong_ordinal"]["steps"]
        ),
        "both_executed": sum(
            bool(r["detail"]["requested"]["steps"] and r["detail"]["wrong_ordinal"]["steps"])
            for r in eligible
        ),
        "ordinal_vs_wrong": score.paired(eligible, "requested", "wrong_ordinal") if eligible else None,
    }


def retry_metrics(rows):
    result = {}
    for group, tasks in (("held", plan.HELD), ("seen", plan.SEEN)):
        for angle in (0, 18, 42):
            cells = [r for r in rows if r["task"] in tasks and abs(r["angle"]) == angle]
            missed = [dict(r, **r["arms"]) for r in cells if not r["first_success"]]
            blocks = [dict(r, **r["arms"]) for r in cells]
            result[f"{group}_{angle}"] = {
                "n": len(cells),
                "first_success": len(cells) - len(missed),
                "failures": len(missed),
                "retries": {k: sum(r[k] for r in missed) for k in ("history", "reset", "mismatch")},
                "history_vs_reset": score.paired(missed, "history", "reset", blocks),
                "history_vs_mismatch": score.paired(missed, "history", "mismatch", blocks),
            }
    return result


def summarize(role, rows):
    fn = {"video": video_metrics, "index": index_metrics}.get(role, retry_metrics)
    return {src: fn([r for r in rows if r["source"] == src]) for src in plan.SOURCES}


def merge(paths):
    parts = {}
    pinned = set()
    checks = []
    for folder in paths:
        d = read(folder / "done.json")
        require(d["cold_load"] and d["no_leakage"] and len(d["checks"]) == 8, "missing input audits")
        checks.append(d)
        role = d["role"]
        require(role in ROLES and role not in parts and d["training"] is False, "wrong role")
        pinned.add(
            tuple(
                d[k]
                for k in (
                    "model",
                    "trained_at",
                    "code",
                    "inputs_sha",
                    "normalizer",
                    "contract",
                    "supports_sha",
                )
            )
        )
        parts[role] = audit(role, [r for rank in range(8) for r in read(folder / f"part{rank}.json")])
    require(len(pinned) == 1 and set(parts) == set(ROLES), "missing or mismatched reports")
    require(next(iter(pinned))[-2] == plan.fingerprint(), "wrong plan")
    model = next(iter(pinned))[0]
    b, c = parts["video"], parts["index"]
    d = [r for i in range(3) for r in parts[f"retry{i}"]]
    baseline = {score.key(r): r for r in b}
    pairs = [(r, baseline[score.key(r)]) for r in d if score.key(r) in baseline]
    require(len(pairs) == 120 and len(d) == 1500, "overlap coverage")
    match = {
        key: sum(x[a] == y[bkey] for x, y in pairs)
        for key, a, bkey in (
            ("support", "support_sha", "support_sha"),
            ("scene", "scene_sha", "scene_sha"),
            ("first", "first_sha", "first_sha"),
            ("outcome", "first_success", "correct"),
        )
    }
    unavailable = sum(not r["eligible"] for r in c)
    report = {
        "model": model,
        "overlap": match,
        "overlap_n": 120,
        "missing_prefix": unavailable,
        "video": summarize("video", b),
        "index": summarize("index", c),
        "retry": summarize("retry", d),
    }
    if unavailable or min(match.values()) != 120:
        report["joint_score"] = "blocked: incomplete starts or cross-host replay mismatch; retain all rows"
        return report
    with tempfile.TemporaryDirectory() as temp:
        folders = [Path(temp) / r for r in "BCD"]
        for p, rows, letter in zip(folders, (b, c, d), "BCD"):
            atomic(
                p / "meta.json",
                {
                    "role": letter,
                    "contract": plan.fingerprint(),
                    "model": model,
                    "no_leakage": all(d["no_leakage"] for d in checks),
                    "cold_load": all(d["cold_load"] for d in checks),
                },
            )
            (p / "primary.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
        (folders[1] / "auto.jsonl").write_text(
            "".join(json.dumps(dict(r, **r["detail"]["correct"]["auto"]), allow_nan=False) + "\n" for r in b)
        )
        report["joint_score"] = score.combine(*folders, model)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs=5)
    print(json.dumps(merge(p.parse_args().folders), allow_nan=False, indent=2))
