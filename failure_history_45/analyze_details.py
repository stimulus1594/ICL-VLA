"""Audit completed paired data and export the mechanism/archive diagnostics (no GPU use)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from summary import ARMS, TASKS, angle, digest, paired, save_csv, save_json, verify_rows

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def main(out):
    launch = read(out / "launch.json")
    state = read(out / "status.json")
    require(state["phase"] == "complete", "launcher has not completed")
    source = read(HERE / "SOURCE.json")
    for item in source["files"]:
        path = HERE.parent / item["path"]
        require(hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], str(path))
    require(len(launch["jobs"]) == 8, "eight jobs required")
    require(len({j["cuda"] for j in launch["jobs"]}) == 8, "eight distinct inference GPUs required")
    for i, job in enumerate(launch["jobs"]):
        lines = (out / "logs" / f"render_{i}.log").read_text().splitlines()
        probes = [json.loads(line) for line in lines if line.startswith('{"cuda":')]
        require(bool(probes), f"missing render probe {i}")
        p = probes[-1]
        require((p["cuda"], p["egl"]) == (job["cuda"], job["egl"]), f"probe map {i}")
        require((p["frame"]["top_sum"], p["frame"]["wrist_sum"]) == (17989059, 18617173), f"render {i}")
    rows, directions, archives, fit_errors, direction_pairs = [], [], [], [], []
    seen = set()
    by_task = {}
    first_success = 0
    refs = read(HERE / "reference.json")
    primary = {}
    for key, (suite, tid) in TASKS.items():
        d = read(out / f"{key}.json")
        verify_rows(d)
        primary[key] = d
        require(d["checkpoint"].endswith("/e51_h/run/9999"), "wrong checkpoint")
        old_path = Path(launch["ll"]) / f"outputs/eval/e51t_h/l2_t45/{suite}/task_{tid:02d}.json"
        old = {r["init_state"]: r for r in read(old_path)["trials"]}
        for r in d["trials"]:
            ident = key, r["init"]
            require(ident not in seen, "duplicate primary query")
            seen.add(ident)
            first, arms = r["first"], r["arms"]
            first_success += int(first["success"])
            prior = old[r["init"]]
            previous = {"first": prior["attempts"][0], "own": prior["branches"]["history"][0],
                        "empty": prior["branches"]["no_history"][0]}
            for arm, rec in {"first": first, **{k: arms[k] for k in ("own", "empty") if arms}}.items():
                ref = previous[arm]
                distances = [math.dist(a, b) for a, b in zip(rec["eef_path"], ref["eef_path"])]
                require(digest(ref) == refs[f"{key}_{r['init']}"][arm], "archive reference changed")
                archives.append(dict(task=key, init=r["init"], component=arm,
                    digest_match=digest(rec) == digest(ref), old_success=ref["success"],
                    new_success=rec["success"], old_steps=ref["steps"], new_steps=rec["steps"],
                    scene_match=rec["scene"] == ref["scene"], seed_match=rec["policy_seed"] == ref["policy_seed"],
                    old_path_length=len(ref["eef_path"]), new_path_length=len(rec["eef_path"]),
                    max_common_path_l2=max(distances, default=0)))
            if not arms:
                continue
            suite_code = {"libero_spatial": 1, "libero_object": 2, "libero_goal": 3}[suite]
            seed = 10000000 * suite_code + 100000 * tid + 100 * r["init"] + 2
            require(all(a["policy_seed"] == seed for a in arms.values()), "wrong retry seed")
            require(sorted(r["order"]) == sorted(ARMS), "branch order incomplete")
            require(r["commands_sha256"] and r["same_state_sha256"] != r["opposite_state_sha256"], "unverified replay")
            theta = first["l2"]["theta_deg"]
            a = math.radians(-r["theta_est"])
            c, s = math.cos(a), math.sin(a)
            residual = max(max(abs(c*x-s*y-u), abs(s*x+c*y-v))
                for (x,y),(u,v) in zip(arms["empty"]["first5_cmd_xy"], arms["fit"]["first5_cmd_xy"]))
            require(residual < 1e-8, "fit and empty do not share the same first policy commands")
            fit_errors.append(residual)
            rows.append(dict(task=key, init=r["init"], theta=theta, **{k: int(arms[k]["success"]) for k in ARMS}))
            direction_pairs.append(dict(task=key, init=r["init"], theta=theta,
                same_vs_opposite_correction_deg=angle(arms["opposite"]["first5_cmd_xy"],
                                                       arms["same"]["first5_cmd_xy"], theta)))
            for arm, rec in arms.items():
                xy = rec["first5_cmd_xy"]
                sx, sy = sum(p[0] for p in xy), sum(p[1] for p in xy)
                turn = angle(arms["empty"]["first5_cmd_xy"], xy, theta)
                directions.append(dict(task=key, init=r["init"], theta=theta, arm=arm,
                    sum_x=sx, sum_y=sy, norm=math.hypot(sx, sy), near_zero=math.hypot(sx, sy) < 1e-6,
                    signed_correction_deg=turn, estimate_deg=r["theta_est"],
                    estimate_error_deg=abs((r["theta_est"] - theta + 180) % 360 - 180),
                    estimate_fallback=r["estimate_fallback"]))
        rr = [r for r in rows if r["task"] == key]
        by_task[key] = dict(first_success=sum(r["first"]["success"] for r in d["trials"]),
                           failures=len(rr), successes={k: sum(r[k] for r in rr) for k in ARMS})
    require(seen == {(k, i) for k in TASKS for i in range(35, 50)}, "primary set != 6 x 15")
    counts = {arm: sum(len(r["arms"]) > 0 for d in primary.values() for r in d["trials"]) for arm in ARMS}
    require(all(n == len(rows) for n in counts.values()), "unpaired counts")
    replica = read(out / "replica_check.json")
    require(replica["ok"] and not replica["counts_in_main"] and len(replica["checks"]) == 4, "replica check failed")
    from h20 import fingerprint
    replica_policies, replica_replays = 0, 0
    for key in ("goal07", "spatial04"):
        d = read(out / "replicas" / f"{key}.json")
        verify_rows(d, replica=True)
        require(d["cuda"] != primary[key]["cuda"], "replica on same GPU")
        for a, b in zip(primary[key]["trials"][:2], d["trials"]):
            require(a["init"] == b["init"] and fingerprint(a) == fingerprint(b), "replica fingerprint mismatch")
            replica_policies += 1 + len(b["arms"])
            replica_replays += 2 * bool(b["arms"])
    metric = read(out / "metrics.json")
    require(metric["queries"] == 90 and metric["first_failures"] == len(rows), "metric denominator")
    require(metric["main_pair"] == paired(rows, "same", "opposite"), "primary paired statistic")
    for name, count in [("checks.csv", 90), ("queries.csv", len(rows)), ("pairs.csv", 42)]:
        require(len(list(csv.DictReader((out / name).open()))) == count, f"row count {name}")
    mechanism = {}
    for arm in ARMS:
        dd = [d for d in directions if d["arm"] == arm]
        valid = [d["signed_correction_deg"] for d in dd if d["signed_correction_deg"] is not None]
        mechanism[arm] = dict(near_zero=sum(d["near_zero"] for d in dd), eligible=len(valid),
            compensating=sum(v > 0 for v in valid), opposite=sum(v < 0 for v in valid),
            zero_turn=sum(v == 0 for v in valid), median_deg=statistics.median(valid) if valid else None)
    estimates = [d for d in directions if d["arm"] == "fit"]
    direct = [r["same_vs_opposite_correction_deg"] for r in direction_pairs
              if r["same_vs_opposite_correction_deg"] is not None]
    parity = {}
    for theta in (-45, 45):
        rr = [r for r in rows if r["theta"] == theta]
        parity[str(theta)] = dict(failures=len(rr), successes={k: sum(r[k] for r in rr) for k in ARMS},
                                 main_pair=paired(rr, "same", "opposite"))
    diag = dict(verified=True, queries=len(seen), first_success=first_success, first_failures=len(rows),
        branch_counts=counts, primary_policy_executions=90 + 5 * len(rows), primary_replays=2 * len(rows),
        replica_queries=4, replica_policy_executions=replica_policies, replica_replays=replica_replays,
        replica_exact=True, by_task=by_task, mechanism=mechanism,
        parity_descriptive=parity,
        estimate_error_median_deg=statistics.median(d["estimate_error_deg"] for d in estimates),
        estimate_error_mean_deg=statistics.mean(d["estimate_error_deg"] for d in estimates),
        estimate_fallbacks=sum(d["estimate_fallback"] for d in estimates),
        fit_rotation_max_abs_error=max(fit_errors),
        supplementary_direction_contrast=dict(eligible=len(direct), positive=sum(v > 0 for v in direct),
            median_deg=statistics.median(direct), min_deg=min(direct), max_deg=max(direct)),
        descriptive_fit_overlap=dict(own_success=sum(r["own"] for r in rows),
            own_and_fit=sum(r["own"] and r["fit"] for r in rows),
            own_only_vs_empty=sum(r["own"] and not r["empty"] for r in rows),
            fit_among_own_only=sum(r["own"] and not r["empty"] and r["fit"] for r in rows),
            fit_without_own=sum(r["fit"] and not r["own"] for r in rows)),
        archive_component_matches={k: sum(a["digest_match"] for a in archives if a["component"] == k)
                                   for k in ("first", "own", "empty")},
        archive_differences=[a for a in archives if not a["digest_match"]])
    save_csv(out / "mechanism.csv", directions)
    save_csv(out / "archive_comparison.csv", archives)
    save_csv(out / "direction_pairs.csv", direction_pairs)
    save_json(out / "diagnostics.json", diag)
    print(json.dumps(diag, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out.resolve())
