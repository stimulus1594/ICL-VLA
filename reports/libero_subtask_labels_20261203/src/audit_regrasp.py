"""Audit the "grasp X" boundaries that follow an earlier, released hold of the same object.

The labeler ends "grasp X" at the start of the last grasp run before the placement. When the object was held
earlier in the same subtask, released, and a grasp run starts again, that later run is either a real second grasp
(both finger pads on the object) or the lifted-object fallback firing while the open or empty gripper is near an
object that rests on a raised surface (plate, rack, drawer). This script re-reads the re-run signals of those demos
and tells the two apart by the finger-pad contact at the boundary.

  python src/audit_regrasp.py specs      # writes cache/audit_specs.txt (demos to re-run)
  source embodied_icl/env.sh && MUJOCO_GL=osmesa $PY src/rerun_signals.py --tag audit --only_extra \
      --extra_file cache/audit_specs.txt
  python src/audit_regrasp.py classify   # writes cache/regrasp_audit.json
"""

from __future__ import annotations

import collections
import json
import sys

import numpy as np

import common as C

LONG = 20  # steps (1 s): an earlier run at least this long was a real hold


def candidates() -> list[dict]:
    g = json.loads((C.CACHE / "gripper_check.json").read_text())
    rows = [dict(zip(g["row_fields"], r)) for r in g["rows"]]
    out = []
    for r in rows:
        d = C.label(r["suite"], r["task"])["demos"][r["demo"]]
        s = d["subtasks"][r["k"]]
        obj = s["name"].split()[1]
        e = r["end_fixed"]
        earlier = [x for x in d["grasps"].get(obj, []) if s["start"] <= x[0] < e]
        if earlier:
            out.append({**{k: r[k] for k in ("suite", "task", "demo", "k", "end", "end_fixed", "cat")}, "obj": obj,
                        "start": s["start"], "earlier": earlier, "longest": max(x[1] - x[0] for x in earlier)})
    return out


def main():
    mode = sys.argv[1]
    cands = candidates()
    if mode == "specs":
        demos = sorted({f"{c['suite']}/{c['task']}/{c['demo']}" for c in cands})
        (C.CACHE / "audit_specs.txt").write_text("\n".join(demos) + "\n")
        print(len(cands), "grasp subtasks in", len(demos), "demos")
        return
    rows = []
    for c in cands:
        z = np.load(C.CACHE / "signals_audit" / f"{c['suite']}__{c['task']}__{c['demo']}.npz")
        m = json.loads(str(z["meta"]))
        j = m["moved"].index(c["obj"])
        e = c["end_fixed"]
        pad = z["pad"][:, j]
        closed = z["actions"][:, 6] > 0
        prev_end = max(x[1] for x in c["earlier"])
        released = not closed[prev_end: e + 1].all()
        if not pad.any():
            cls = "object_never_reports_pad_contact"
        elif pad[e: e + 3].any():
            cls = "real_second_grasp"
        else:
            cls = "fallback_rule_after_release"
        rows.append({**c, "pad_at_boundary": bool(pad[e: e + 3].any()), "cmd_closed_at_boundary": bool(closed[e]),
                     "lifted_at_boundary": bool(z["lifted"][e, j]), "dist_at_boundary_cm": round(float(z["dist"][e, j]) * 100, 1),
                     "released_between": released, "class": cls,
                     "steps_to_place_done": int(m["subtasks"][c["k"] + 1]["end"] - e) if c["k"] + 1 < len(m["subtasks"]) else None})
    by = collections.Counter((r["class"], "long" if r["longest"] >= LONG else "short") for r in rows)
    false = [r for r in rows if r["class"] == "fallback_rule_after_release"]
    # the clear errors: the gripper command is open at the boundary, so nothing can be held there
    open_false = [r for r in rows if r["class"] != "real_second_grasp" and not r["cmd_closed_at_boundary"]]
    out = {"rule": __doc__.split("\n\n")[1].replace("\n", " "), "long_steps": LONG, "subtasks": len(rows),
           "demos": len({(r["task"], r["demo"]) for r in rows}),
           "by_class_and_earlier_length": {f"{a}/{b}": n for (a, b), n in sorted(by.items())},
           "by_class": dict(collections.Counter(r["class"] for r in rows)),
           "open_at_boundary": {"subtasks": len(open_false),
                                "demos": sorted({(r["suite"], r["task"], r["demo"]) for r in open_false}),
                                "earlier_hold_steps": [r["longest"] for r in open_false],
                                "label_late_by_steps": [r["end_fixed"] - max(r["earlier"], key=lambda x: x[1] - x[0])[0]
                                                        for r in open_false]},
           "fallback_after_release": {"subtasks": len(false), "demos": len({(r["task"], r["demo"]) for r in false}),
                                      "tasks": len({r["task"] for r in false}),
                                      "boundary_shift_steps": [r["end_fixed"] - max(x[1] for x in r["earlier"]) for r in false],
                                      "cmd_closed_at_boundary": sum(r["cmd_closed_at_boundary"] for r in false),
                                      "steps_to_place_done_median": float(np.median([r["steps_to_place_done"] for r in false
                                                                                     if r["steps_to_place_done"] is not None]))
                                      if false else None},
           "rows": rows}
    (C.CACHE / "regrasp_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
