"""Paired held-layout evaluation. Scoring has privileged geometry. The actor has RGB and proprioception."""

from __future__ import annotations

import dual
import fixtures
import numpy as np
import object_plan as p
import object_score as scoring
from protocol import array_hash, atomic, read, require

FAMILIES = {"single": ("singleA", "singleB"), "oracle": ("oracleA", "oracleB"), "dual": p.COMPOSITE}
HORIZON = 125


def diagnostic(out, truth, code):
    if out is None:
        return None
    index = dual.OBJECTS.index(p.expected(code))
    xyz = np.array(out["predicted_xyz"])
    probs = np.array(out["class_probs"])
    require(
        probs.shape == (2,) and np.isclose(probs.sum(), 1.0) and xyz.shape == (3,) and np.isfinite(xyz).all(),
        "invalid score",
    )
    distances = np.linalg.norm(xyz[:2] - truth[:, :2], axis=1)
    return {
        "id_correct": bool(np.argmax(probs) == index),
        "closer": bool(distances[index] < distances[1 - index]),
        "error_cm": 100 * float(distances[index]),
        "near": bool(distances[index] <= 0.03),
        "predicted": int(np.argmax(probs)),
        "confidence": float(probs.max()),
        "span": out["span"],
        "peak_patch": out["peak_patch"],
        "base_proposal": out["base_proposal"],
    }


def sample(c, bank, model, folder, variant, emit):
    fx = fixtures.certify(c)
    videos = p.videos(bank, c)
    stamp = {"case": c, "fixture": fx, "videos": {k: array_hash(v) for k, v in videos.items()}}
    path = folder / "manifest.json"
    if path.exists():
        require(read(path) == stamp, "different evaluation data")
    else:
        atomic(path, stamp)
    record = dict(stamp, rows={})
    if not fx["eligible"]:
        return record
    truth = {}
    for pos in p.LAYOUTS:
        g = fixtures.geometry(c, pos)
        require(g["state"] == fx[pos]["state"], "pose drift")
        truth[pos] = np.array([g["poses"][k] for k in dual.OBJECTS])
    model.use_adapter = variant == "adapted"
    for layout, mode, code in p.schedule(c):
        name = p.branch(layout, mode, code)
        sub = folder / layout
        sub.mkdir(exist_ok=True)
        saved = sub / (variant + "_" + name + ".json")
        if saved.exists():
            value = read(saved)
        else:
            clip, req = p.request(mode, code)
            model.auto_mode = mode == "auto"
            value = dual.run_one(
                model,
                c,
                videos[clip],
                req,
                mode,
                fx[layout],
                saved.with_suffix(".npz"),
                initial_edit=fixtures.edit(layout),
                score_bypassed_head=True,
                max_steps=HORIZON,
                step_callback=model.clock,
            )
            if variant == "adapted":
                require((model.debug is not None) == p.valid(value), "missing query")
                value["grounding"] = diagnostic(model.debug, truth[layout], code)
            atomic(saved, value)
        record["rows"][name] = value
        emit(value["steps"])
    p.validate(record)
    return record


def compare(a, b):
    for key in ("case", "videos", "fixture"):
        require(a[key] == b[key], "unpaired " + key)
    for k, z in a["rows"].items():
        x = b["rows"][k]
        for field in ("support", "scene", "view", "noise", "slot", "predicted", "verbs", "initial_logits"):
            require(x[field] == z[field], "changed " + field)
        if p.valid(x):
            require(x["grounding"]["base_proposal"] == z["proposal"], "frozen action changed")


def assess(a, b):
    require(len(a) == len(b), "missing controls")
    for x, y in zip(a, b):
        compare(x, y)
    output = {"base": scoring.summary(a), "adapted": scoring.summary(b), "diagnostics": {}}
    for m in p.MODES:
        for family, codes in FAMILIES.items():
            if m == "auto" and family == "dual":
                continue
            scores = {}
            for layout in p.LAYOUTS:
                names = [p.branch(layout, m, k) for k in codes]
                rec = [
                    (x["rows"][name], y["rows"][name], k)
                    for x, y in zip(a, b)
                    if x["fixture"]["eligible"]
                    for name, k in zip(names, codes)
                ]
                diag = [v["grounding"] for u, v, k in rec if v["grounding"] is not None]
                unique = {}
                for _, trial, code in rec:
                    d = trial["grounding"]
                    if d is None:
                        continue
                    key = (trial["support"], trial["slot"])
                    label = (p.expected(code), d["predicted"], d["id_correct"])
                    require(
                        unique.setdefault(key, label) == label,
                        "object recognition changed with the execution scene",
                    )
                scores[layout] = {
                    "n": len(rec),
                    "valid": len(diag),
                    "id_hits": sum(d["id_correct"] for d in diag),
                    "distinct_video_requests": len(unique),
                    "distinct_id_hits": sum(t[2] for t in unique.values()),
                    "near_3cm": sum(d["near"] for d in diag),
                    "closer": sum(d["closer"] for d in diag),
                    "median_cm": float(np.median([d["error_cm"] for d in diag])) if diag else None,
                    "new_only": sum(p.hit(v, k) and not p.hit(u, k) for u, v, k in rec),
                    "base_only": sum(p.hit(u, k) and not p.hit(v, k) for u, v, k in rec),
                    "base_changed": sum(v["proposal"] != u["proposal"] for u, v, k in rec),
                }
            for tag, rs in [("base", a), ("adapted", b)]:
                valid = scoring.results(rs)
                scores[tag + "_all_targets_both_layouts"] = sum(
                    all(p.hit(r["rows"][p.branch(z, m, k)], k) for z in p.LAYOUTS for k in codes)
                    for r in valid
                )
            output["diagnostics"][m + "_" + family] = scores
    return output


def groups(path):
    stamp = read(path / "identity.json")
    source, task = stamp["source"], stamp["task"]
    assigned = p.cases(source, task)
    cohorts = []
    for variant in ("baseline", "adapted"):
        rows = []
        for rank in range(8):
            chunk = read(path / f"{variant}{rank}.json")
            require([r["case"] for r in chunk] == assigned[rank::8], "unplanned or missing case")
            rows.extend(chunk)
        cohorts.append(rows)
    return cohorts


def collect(paths):
    batches = {}
    stamps = set()
    for path in paths:
        d = read(path / "done.json")
        tag = (d["source"], d["task"])
        require(
            tag not in batches and d["verified_after"] and d["model"] == p.MODEL and d["head_sha"] == p.HEAD,
            "invalid batch",
        )
        stamps.add((d["code"], d["adapter_sha"]))
        batches[tag] = groups(path)
        require(assess(*batches[tag]) == d["summary"], "score mismatch")
    require(
        set(batches) == {(s, t) for s in p.SOURCES for t in p.TASKS} and len(stamps) == 1,
        "incomplete experiment",
    )
    return {s: assess(*[[r for t in p.TASKS for r in batches[s, t][j]] for j in (0, 1)]) for s in p.SOURCES}


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    print(json.dumps(collect(list(map(Path, sys.argv[1:]))), indent=2, allow_nan=False))
