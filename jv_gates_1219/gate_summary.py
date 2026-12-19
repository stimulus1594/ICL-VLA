"""Recount anonymous per-case reports. Paired contrasts use physical target attainment."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from statistics import median

import score
from design import MODEL, MODES, REQUESTS, check_pairing, key, schedule, verify_a
from protocol import ROOT, atomic, read, require


def destination():
    batch = os.environ["FLEET_RUN"]
    require(batch.startswith("jvg19-") and all(x.isalnum() or x == "-" for x in batch), "batch name")
    return ROOT / "reports" / "jv_gates_1219" / batch


def publish_rank(report, private, rank, rows):
    atomic(report / f"part{rank}.json", rows)
    # Each replan has at most one score pair. Bound the concatenated CSV size.
    for lo in range(0, len(rows), 10):
        records = []
        for i in range(lo, min(lo + 10, len(rows))):
            if not rows[i]["eligible"]:
                continue
            lines = (private / f"cell{i:03d}" / "queries.csv").read_text().splitlines()
            require(len(lines) > 1, "missing query records")
            records.extend(lines if not records else lines[1:])
        if records:
            temp = report / f".q{rank}_{lo}.tmp"
            temp.write_text("\n".join(records) + "\n")
            require(temp.stat().st_size < 5 * 1024 * 1024, "large chunk")
            temp.replace(report / f"probabilities_{rank}_{lo:03d}.csv")


def audit(rows):
    expected = {key(r): r for r in schedule()}
    require(
        len(rows) == len(expected) == 320 and {key(r) for r in rows} == set(expected),
        "duplicate or missing cases",
    )
    demos = {}
    prefixes = {}
    for r in rows:
        require(all(r[k] == v for k, v in expected[key(r)].items()), "plan changed")
        if not r["eligible"]:
            require(r["ordinal"] == 2 and r["reason"] == "missing_verified_grasp", "invalid exclusion")
            continue
        k = r["split"], r["source"], r["task"], r["support_rank"]
        require(demos.setdefault(k, r["support_sha"]) == r["support_sha"], "video drift")
        pk = r["split"], r["task"], r["init"], r["ordinal"]
        require(prefixes.setdefault(pk, r["prefix_sha"]) == r["prefix_sha"], "prefix drift")
        check_pairing(r["arms"])
        if r["split"] == "held":
            require(verify_a(r, r) == r["baseline_audit"], "old control recheck")
        for arms in r["arms"].values():
            for mode, x in arms.items():
                require(type(x["reached"]) is bool and x["history_n"] == 0, "outcome or history")
                require(x["steps"] >= 0 and x["reached"] == (x["reached_step"] is not None), "reach mismatch")
                if x["slot"] == -2:
                    require(x["steps"] == 0 and x["status"] == "INVALID", "invalid executed")
                if mode == "C" and r["ordinal"] == 1:
                    require(x["strict_stop"] is None, "C cannot verify self-stop")
                else:
                    require(x["strict_stop"] == x["success"], "stop count")
    return rows


def arm_table(items):
    scores = [v["initial_ready"] for v in items if v["initial_ready"] is not None]
    done = [v["initial_done"] for v in items if v["initial_done"] is not None]
    strict = [v["strict_stop"] for v in items if v["strict_stop"] is not None]
    acted = [v["steps"] for v in items if v["steps"] > 0]
    return {
        "n": len(items),
        "started": len(acted),
        "reached": sum(v["reached"] for v in items),
        "strict_success": sum(strict) if strict else None,
        "strict_n": len(strict),
        "environment_success": sum(v["task_success"] for v in items),
        "median_executed_steps": median(acted) if acted else None,
        "median_ready": median(scores) if scores else None,
        "median_done": median(done) if done else None,
        "first": dict(Counter(v["first_status"] for v in items)),
        "end": dict(Counter(v["status"] for v in items)),
    }


def contrast(rows, req, left, right):
    # score.paired computes a scene-block sign test. Report ordinary two-sided
    # exact p descriptively here; these are diagnostics, not the ten main tests.
    if not rows:
        return None
    v = [
        {
            "task": r["task"],
            "init": r["init"],
            "l": r["arms"][req][left]["reached"],
            "r": r["arms"][req][right]["reached"],
        }
        for r in rows
    ]
    x = score.paired(v, "l", "r")
    return {
        "n": len(v),
        "wins": x["only_left"],
        "losses": x["only_right"],
        "delta_pp": x["delta_pp"],
        "p_raw": x["p"],
    }


def calibration(rows):
    # Development only. Compare the score for a physically ready request with
    # the opposite request at identical starts; do not fit on the held tasks.
    a = []
    for row in rows:
        for req in ("requested", "wrong_ordinal"):
            q = row["arms"][req]["A"]
            if q["initial_ready"] is None:
                continue
            a.append((req == "requested", q["initial_ready"], q["initial_done"]))

    def rates(cut):
        return {
            "ready_n": sum(y for y, _, _ in a),
            "other_n": sum(not y for y, _, _ in a),
            "ready_pass": sum(y and v >= cut and z < 0.7 for y, v, z in a),
            "other_pass": sum(not y and v >= cut and z < 0.7 for y, v, z in a),
        }

    return {str(cut): rates(cut) for cut in (0.3, 0.4, 0.5, 0.6, 0.7)}


def summarize(rows):
    body = {}
    for split in ("dev", "held"):
        section = [r for r in rows if r["split"] == split]
        valid = [r for r in section if r["eligible"]]
        result = {
            "planned": len(section),
            "eligible": len(valid),
            "missing_prefix": len(section) - len(valid),
            "executed_branches": 9 * len(valid),
            "by_group": {},
        }
        if split == "held":
            result["A_exact_vs_previous"] = {
                req: sum(all(r["baseline_audit"][req].values()) for r in valid) for req in REQUESTS
            }
        for src in ("human", "robot"):
            for slot in (1, 2):
                group = [r for r in valid if r["source"] == src and r["ordinal"] == slot]
                block = {
                    req: {
                        "by_gate": {m: arm_table([r["arms"][req][m] for r in group]) for m in MODES},
                        "reach_B_minus_A": contrast(group, req, "B", "A"),
                        "reach_C_minus_B": contrast(group, req, "C", "B"),
                        "reach_C_minus_A": contrast(group, req, "C", "A"),
                    }
                    for req in REQUESTS
                }
                if split == "dev":
                    block["threshold_diagnostic_only"] = calibration(group)
                result["by_group"][src + "_" + str(slot)] = block
        body[split] = result
    return body


def recount(directory):
    stamp = read(directory / "identity.json")
    require(stamp["model"] == MODEL and stamp["training"] is False, "wrong policy")
    rows = [row for rank in range(stamp["devices"]) for row in read(directory / f"part{rank}.json")]
    return summarize(audit(rows))


if __name__ == "__main__":
    import sys

    print(json.dumps(recount(Path(sys.argv[1])), ensure_ascii=False, indent=2, allow_nan=False))
