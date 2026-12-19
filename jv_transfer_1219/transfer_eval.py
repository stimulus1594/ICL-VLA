"""Paired 2x2 comparisons and genuinely out-of-category action diagnostics."""

from __future__ import annotations

import dual
import numpy as np
import object_plan as op
import splits
from protocol import array_hash, atomic, read, require

POSITIONS = ("native", "swapped")
FAMILIES = {"single": ("singleA", "singleB"), "oracle": ("oracleA", "oracleB"), "dual": op.COMPOSITE}


def target(kind, code):
    return splits.NAMES[kind][int(op.expected(code) == dual.OBJECTS[1])]


def hit(row, kind, code):
    return op.valid(row) and row["first_object"] == target(kind, code)


def measure(info, xyz, kind, code):
    if info is None:
        return None
    correct = int(op.expected(code) == dual.OBJECTS[1])
    prediction = int(np.argmax(info["class_probs"]))
    dist = np.linalg.norm(xyz[:, :2] - np.asarray(info["predicted_xyz"])[:2], axis=1)
    # For novel objects the old binary vocabulary cannot be relabelled as the new objects.
    return {
        "id_correct": (prediction == correct) if kind == "known" else None,
        "old_class": prediction,
        "closer": bool(dist[correct] < dist[1 - correct]),
        "error_cm": float(dist[correct] * 100),
        "span": info["span"],
        "base_proposal": info["base_proposal"],
    }


def run_case(c, model, folder, variants, forbidden, emit):
    fx, truth = splits.certify(c)
    pair = splits.rgb_pair(c["source"], c["support_rank"], c["kind"])
    videos = op.clips(*pair)
    hashes = {k: array_hash(v) for k, v in videos.items()}
    require(not (set(hashes.values()) & forbidden), "training clip in evaluation")
    meta = {"case": c, "fixture": fx, "videos": hashes}
    path = folder / "manifest.json"
    if path.exists():
        require(read(path) == meta, "changed fixtures")
    else:
        atomic(path, meta)
    rows = {}
    if fx["eligible"]:
        for v in variants:
            model.select(v)
            rows[v] = {}
            for pos, mode, code in op.schedule(c):
                if (mode, code) not in set(splits.codes(v)):
                    continue
                name = op.branch(pos, mode, code)
                loc = folder / pos
                loc.mkdir(exist_ok=True)
                saved = loc / (v + "_" + name + ".json")
                if saved.exists():
                    row = read(saved)
                else:
                    clip, q = op.request(mode, code)
                    model.auto_mode = mode == "auto"
                    row = dual.run_one(
                        model,
                        c,
                        videos[clip],
                        q,
                        mode,
                        fx[pos],
                        saved.with_suffix(".npz"),
                        initial_edit=splits.edit(c, pos),
                        score_bypassed_head=True,
                        max_steps=splits.WINDOW,
                        step_callback=model.clock,
                    )
                    require((model.debug is not None) == op.valid(row), "missing prediction")
                    row["grounding"] = measure(model.debug, truth[pos], c["kind"], code)
                    atomic(saved, row)
                rows[v][name] = row
                emit(row["steps"])
    result = dict(meta, rows=rows)
    audit(result, variants)
    return result


def audit(r, variants=splits.MODES):
    if not r["fixture"]["eligible"]:
        require(not r["rows"], "ineligible")
        return
    rows = r["rows"]
    kind = r["case"]["kind"]
    require(
        set(rows) == set(variants)
        and r["fixture"]["clean"]
        and all(r["fixture"][pos][k] for pos in POSITIONS for k in ("a", "b")),
        "invalid case",
    )
    require(len(set(r["videos"].values())) == 6, "clip count")
    for v in variants:
        require(
            set(rows[v]) == {op.branch(pos, m, k) for m, k in splits.codes(v) for pos in POSITIONS},
            "coverage",
        )
        for pos in POSITIONS:
            for m, k in splits.codes(v):
                name = op.branch(pos, m, k)
                b = rows["baseline"][name]
                x = rows[v][name]
                video, q = op.request(m, k)
                require(
                    x["support"] == r["videos"][video] and 0 <= x["steps"] <= splits.WINDOW,
                    "clip or duration",
                )
                require(
                    all(
                        b[z] == x[z]
                        for z in ("support", "view", "scene", "noise", "slot", "verbs", "predicted")
                    ),
                    "different controls",
                )
                if op.valid(x):
                    g = x["grounding"]
                    require(
                        x["slot"] == (-1 if q is None else q - 1)
                        and g["base_proposal"] == b["grounding"]["base_proposal"],
                        "base drift",
                    )
                    require((g["id_correct"] is None) == (kind == "extra"), "out-of-category labels")
                else:
                    require(x["steps"] == 0, "invalid action")
                if v in ("gate", "combined"):
                    before = rows["baseline" if v == "gate" else "aligned"][name]
                    require(
                        before["proposal"] == x["proposal"] and before["grounding"] == x["grounding"],
                        "gate changed action",
                    )
                elif v == "aligned":
                    require(b["initial_logits"] == x["initial_logits"], "alignment changed frozen status")
    for field in ("view", "scene"):
        starts = [
            {x[field] for k, x in rows["baseline"].items() if k.startswith(pos + "_")} for pos in POSITIONS
        ]
        require(all(len(s) == 1 for s in starts) and not starts[0] & starts[1], "layout mismatch")
    require(len({x["noise"] for x in rows["baseline"].values()}) == 1, "unpaired noise")


def metrics(records, kind, variant, mode, keys):
    def get(r, pos, k, v=variant):
        return r["rows"][v][op.branch(pos, mode, k)]

    out = {}
    for pos in POSITIONS:
        pairs = [(k, get(r, pos, k), get(r, pos, k, "baseline")) for r in records for k in keys]
        seen = {}
        diag = []
        for k, x, b in pairs:
            if x["grounding"] is None:
                continue
            g = x["grounding"]
            diag.append(g)
            key = (x["support"], x["slot"])
            require(seen.setdefault(key, g["old_class"]) == g["old_class"], "unstable identity")
        unique = {
            (x["support"], x["slot"]): x["grounding"]["id_correct"]
            for k, x, b in pairs
            if x["grounding"] is not None
        }

        def correct_all(r, pos=pos):
            return all(hit(get(r, pos, k), kind, k) for k in keys)

        out[pos] = {
            "n": len(pairs),
            "hits": sum(hit(x, kind, k) for k, x, b in pairs),
            "lifted": sum(hit(x, kind, k) and x["lift_step"] is not None for k, x, b in pairs),
            "strict": sum(hit(x, kind, k) and x["stopped"] for k, x, b in pairs)
            if mode == "learned"
            else None,
            "starts": sum(x["steps"] > 0 for k, x, b in pairs),
            "no_grasp": sum(x["first_object"] is None for k, x, b in pairs),
            "done_before_grasp": sum(
                x["status"] == "DONE" and x["first_object"] is None for k, x, b in pairs
            ),
            "invalid": sum(not op.valid(x) for k, x, b in pairs),
            "all_requests": sum(map(correct_all, records)),
            "new_only": sum(hit(x, kind, k) and not hit(b, kind, k) for k, x, b in pairs),
            "base_only": sum(hit(b, kind, k) and not hit(x, kind, k) for k, x, b in pairs),
            "distinct_queries": len(unique),
            "id_correct": sum(unique.values()) if kind == "known" else None,
            "closer": sum(g["closer"] for g in diag),
            "median_cm": float(np.median([g["error_cm"] for g in diag])) if diag else None,
            "by_target": {
                obj: {
                    "n": sum(target(kind, k) == obj for k, x, b in pairs),
                    "hits": sum(hit(x, kind, k) and target(kind, k) == obj for k, x, b in pairs),
                }
                for obj in splits.NAMES[kind]
            },
        }
    paired = [(k, get(r, "native", k), get(r, "swapped", k)) for r in records for k in keys]
    out["paired"] = {
        "n": len(paired),
        "target": sum(hit(a, kind, k) and hit(b, kind, k) for k, a, b in paired),
        "old_site": sum(
            hit(a, kind, k) and b["first_object"] in splits.NAMES[kind] and not hit(b, kind, k)
            for k, a, b in paired
        ),
        "same_wrong": sum(
            a["first_object"] == b["first_object"]
            and a["first_object"] in splits.NAMES[kind]
            and not hit(a, kind, k)
            for k, a, b in paired
        ),
        "all_cases": len(records),
        "all_success": sum(
            all(hit(get(r, pos, k), kind, k) for pos in POSITIONS for k in keys) for r in records
        ),
    }
    return out


def summarize(records):
    require(records, "no records")
    unique = set()
    for r in records:
        audit(r)
        c = r["case"]
        key = (*op.key(c), c["kind"], c["shift"])
        require(key not in unique, "duplicate")
        unique.add(key)
    summary = {}
    for src in splits.SOURCES:
        for kind in splits.NAMES:
            group = [r for r in records if r["case"]["source"] == src and r["case"]["kind"] == kind]
            if not group:
                continue
            ok = [r for r in group if r["fixture"]["eligible"]]
            require(ok, "no eligible positions")
            stats = {}
            for v in splits.MODES:
                for m in ("auto", "learned", "free"):
                    for fam, ks in FAMILIES.items():
                        if (m, ks[0]) in set(splits.codes(v)):
                            stats[f"{v}_{m}_{fam}"] = metrics(ok, kind, v, m, ks)
            summary[src + "_" + kind] = {"cases": len(group), "eligible": len(ok), "results": stats}
    return summary


def recount(path, role):
    expected = list(splits.scenes(role))
    rows = []
    for rank in range(8):
        part = read(path / f"part{rank}.json")
        require([r["case"] for r in part] == expected[rank::8], "missing cases")
        rows.extend(part)
    return summarize(rows)


def verify_reports(paths):
    reports = {}
    stamps = set()
    for path in paths:
        done = read(path / "done.json")
        role = done["role"]
        require(role in ("human", "robot", "stress") and role not in reports, "role")
        hashes = done["hashes"]
        require(done["verified_after"] and set(hashes) == {"gate", "align"}, "unfinished")
        require(recount(path, role) == done["summary"], "recount")
        stamps.add(
            (
                done["code"],
                done["model"],
                done["adapter"],
                done["prior_status"],
                hashes["gate"],
                hashes["align"],
            )
        )
        reports[role] = done["summary"]
    require(len(stamps) == 1 and set(reports) == {"human", "robot", "stress"}, "incomplete or mixed releases")
    return reports


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    print(json.dumps(verify_reports([Path(f) for f in sys.argv[1:]]), ensure_ascii=False, indent=2))
