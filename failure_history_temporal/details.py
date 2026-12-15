"""Supplement the completed experiment with sampling, mechanism and figure-source audits."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

from analyze import cluster_interval, collect
from protocol import ANGLES, HERE, MASKS, PRIMARY, TASKS, load, require, save_csv, save_json
from summary import angle, paired


def audit(out):
    require(load(out / "status.json")["stage"] == "complete", "experiment is incomplete")
    for item in load(HERE / "SOURCE.json")["files"]:
        f = HERE.parent / item["path"]
        require(hashlib.sha256(f.read_bytes()).hexdigest() == item["sha256"], str(f))
    result, samples, directions, rows = {}, [], [], {}
    signatures = []
    manifest = load(out/"launch.json")
    ll = Path(manifest["ll"])
    code_names = ["lib/multi_attempt.py", "lib/latent.py", "code_cf/contextflow/history.py",
        "code_cf/contextflow/policy.py", "code_cf/libero_icl/common.py",
        "code_cf/contextflow/model.py", "code_cf/contextflow/data.py"]
    expected_code = {name:hashlib.sha256((ll/name).read_bytes()).hexdigest() for name in code_names}
    for phase in ("val", "test"):
        data, signature = collect(out, phase)
        signatures.append(signature)
        rr, query_ids, close_count, replay_count = [], set(), 0, 0
        events = {"B4_contains_close": 0, "B4_intersects_B2": 0, "B4_equals_B2": 0}
        for (key, theta), d in data.items():
            require(d["code"] == expected_code, "actual evaluator source hash mismatch")
            require(d["checkpoint"] == str(ll/"outputs/checkpoints/e51_h/run/9999"), "actual checkpoint mismatch")
            require(d["host"] == manifest["host"], "host mismatch")
            for r in d["trials"]:
                ident = (key, theta, r["init"])
                require(ident not in query_ids, "duplicate query")
                query_ids.add(ident)
                first, arms = r["first"], r["arms"]
                rr.append(dict(task=key, theta=theta, init=r["init"], first=first["success"],
                               **{k: int(v["success"]) for k, v in arms.items()}))
                if not arms:
                    continue
                require(set(r["source_sha256"]) == {"actions", "state", "top", "wrist"}, "source tensors")
                require(all(len(s) == 64 for s in r["source_sha256"].values()), "source hash")
                c = (first["first_close"] or {}).get("step")
                close_count += c is not None
                replay_count += len(arms)
                if phase == "val":
                    for i, (mask, n) in enumerate(MASKS.items(), 1):
                        a, m = arms[f"A{i}"]["window"], arms[mask]["window"]
                        require(a["indices"] == m["indices"] and a["camera"] == m["camera"], "mask contrast")
                        require(m["vector"] == list(range(n)) and len(m["valid_slots"]) == n, "mask alignment")
                else:
                    require(not (set(arms) & set(MASKS)), "validation mask leaked into test")
                    events["B4_contains_close"] += c in arms["B4"]["window"]["indices"]
                    if "B2" in arms:
                        b2, b4 = (arms[k]["window"]["indices"] for k in ("B2", "B4"))
                        events["B4_intersects_B2"] += bool(set(b2) & set(b4))
                        events["B4_equals_B2"] += b2 == b4
                for arm, a in arms.items():
                    w = a["window"]
                    v, cam, ids = w["vector"], w["camera"], w["indices"]
                    samples.append(dict(phase=phase, task=key, theta_abs=theta, init=r["init"], arm=arm,
                        first_steps=first["steps"], first_close=c, source_n=len(ids),
                        source_span=ids[-1]-ids[0]+1 if ids else 0,
                        camera_n=len(cam), vector_n=len(v), unique_vectors=len(set(v)),
                        repeated_vectors=len(v)-len(set(v)),
                        event_available=c is not None, event_in_source=c in ids,
                        event_in_camera=c in cam, event_in_vector=c in v))
                    xy = a["first5_cmd_xy"]
                    x, y = sum(t[0] for t in xy), sum(t[1] for t in xy)
                    directions.append(dict(phase=phase, task=key, theta_abs=theta, init=r["init"], arm=arm,
                        sum_x=x, sum_y=y, norm=math.hypot(x,y), near_zero=math.hypot(x,y)<1e-6,
                        turn5=angle(arms["empty"]["first5_cmd_xy"], xy, first["l2"]["theta_deg"])))
        expected = {(key, theta, i) for key in TASKS for theta in (ANGLES if phase=="val" else (45,))
                    for i in (range(30,35) if phase=="val" else range(35,50))}
        require(query_ids == expected, "incorrect sample boundary")
        failures = sum(not r["first"] for r in rr)
        require(replay_count == 10*failures + (close_count if phase=="test" else 0), "retry count")
        metrics = load(out / phase / "metrics.json")
        require((metrics["queries"], metrics["failures"], metrics["retries"]) == (90, failures, replay_count), "metrics count")
        for a in metrics["arms"]:
            pool = [r for r in rr if a["arm"] in r]
            require((a["n"], a["success"]) == (len(pool), sum(r[a["arm"]] for r in pool)), "arm numerator")
        result[phase] = dict(queries=90, unique_task_initials=len({(r["task"],r["init"]) for r in rr}),
            first_success=90-failures, failures=failures, retries=replay_count,
            policy_executions=90+replay_count, close_available=close_count,
            near_zero={k:sum(x["near_zero"] for x in directions if x["phase"]==phase and x["arm"]==k)
                       for k in sorted({x["arm"] for x in directions if x["phase"]==phase})}, **events)
        rows[phase] = rr
    require(signatures[0] == signatures[1], "source changed across phases")
    require(all(r["ok"] for r in load(out / "replicas.json")), "replica mismatch")
    primary = []
    test_metrics = load(out / "test/metrics.json")
    for key in [*TASKS, "all"]:
        for a, b in PRIMARY:
            pool = [r for r in rows["test"] if (key=="all" or r["task"]==key) and a in r and b in r]
            z = dict(task=key, **paired(pool,a,b), success_A=sum(r[a] for r in pool), success_B=sum(r[b] for r in pool))
            if key=="all":
                official = next(v for v in test_metrics["pairs"] if (v["A"],v["B"])==(a,b))
                for field in ("n","A_wins","B_wins","delta_pp","p_exact_nominal"):
                    require(z[field] == official[field], "primary count mismatch")
                z.update(lo=official["lo"],hi=official["hi"],holm=official["holm"])
            else:
                z["lo"],z["hi"] = cluster_interval(pool,a,b)
            primary.append(z)
    validation = []
    for theta in (*ANGLES, "all"):
        pool = [r for r in rows["val"] if theta=="all" or r["theta"]==theta]
        for i, mask in enumerate(MASKS, 1):
            a = f"A{i}"
            eligible = [r for r in pool if a in r and mask in r]
            lo,hi = cluster_interval(pool,mask,a)
            validation.append(dict(theta_abs=theta, mask=mask, original=a, n=len(eligible),
                success_mask=sum(r[mask] for r in eligible), success_original=sum(r[a] for r in eligible),
                delta_pp=100*sum(r[mask]-r[a] for r in eligible)/len(eligible) if eligible else None, lo=lo,hi=hi))
    result.update(verified=True, source_commit=load(HERE/"SOURCE.json")["commit"],
                  primary=primary, validation_contrasts=validation,
                  archive_mismatch=test_metrics["archive_mismatch"], replicas=load(out/"replicas.json"))
    save_csv(out/"sampling_audit.csv", samples)
    save_csv(out/"mechanism_audit.csv", directions)
    save_json(out/"diagnostics.json", result)
    print("Verified val/test counts, sampling, masks, paired comparisons and cross-device replicas.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    audit(p.parse_args().out.resolve())
