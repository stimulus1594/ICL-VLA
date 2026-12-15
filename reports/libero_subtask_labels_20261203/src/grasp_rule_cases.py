"""Sort the grasp boundaries that fail the contact-free carry check of grasp_rule_check.py and are not already in a
known issue list, using the recorded signals (cache/grasp_full). Each category is decided by a test on the signals;
the tests were written after looking at every case, and the script asserts that each case falls in exactly one.

  adjustment regrasp      the boundary is a real second grasp (both pads touch), but while the gripper stays closed after
                          it the object moves < 3 cm with the hand; the transport happened during an earlier hold, so
                          "grasp X" contains the transport
  false grasp after release   no pad contact at the boundary, the object was released earlier and does not move
                          while the gripper is closed: the lifted-object fallback fired on a resting object
  failed first attempt    the run used by the label starts at a first close that never gets both pads on the object;
                          the gripper reopens before the pads touch and the pads touch only after it closes again;
                          the fallback kept the flag on across the release (the object was tipped up > 2 cm)
  quick regrip            the pads touch at the boundary, the gripper reopens for a few steps and closes again,
                          then the object is carried: the boundary at the first contact is fine

  PYTHONDONTWRITEBYTECODE=1 $PY src/grasp_rule_cases.py   -> cache/grasp_rule_cases.json
"""

from __future__ import annotations

import json

import numpy as np

import common as C
import grasp_rule_check as G


def timeline(cmd: np.ndarray) -> list[list]:
    return [[t, "close" if cmd[t] else "open"] for t in range(1, len(cmd)) if cmd[t] != cmd[t - 1]]


def main():
    chk = json.loads((C.CACHE / "grasp_rule_check.json").read_text())
    audit = {(r["task"], r["demo"], r["k"]): r["class"] for r in json.loads((C.CACHE / "regrasp_audit.json").read_text())["rows"]}
    cases = [e for e in chk["carry_examples"]["object does not move while the gripper is closed"] if e["known_issue"] == "none"]
    assert len(cases) < 60, "carry_examples is capped at 60 per category"
    out = []
    for e in cases:
        meta, demos = G.load_task(e["suite"], e["task"])
        d = demos[e["demo"]]
        subs = C.label(e["suite"], e["task"])["demos"][e["demo"]]["subtasks"]
        k = [s["name"] for s in subs].index(e["subtask"])
        o = e["subtask"].split()[1]
        j = meta["moved"].index(o)
        b = e["end"]
        place = next(x for x in subs[k + 1:] if x["source"] == "goal" and x["name"].split()[1] == o)
        end = min(place["end"], len(d["cmd"]) - 1)
        pad, cmd = d["pad"][:, j], d["cmd"]
        moved_after = float(np.linalg.norm(d["obj"][b:end + 1, j] - d["obj"][b, j], axis=1).max())
        first_open = next((t for t in range(b, end + 1) if not cmd[t]), None)
        first_pad = next((t for t in range(b, end + 1) if pad[t]), None)
        reclose = None if first_open is None else next((t for t in range(first_open, len(cmd)) if cmd[t]), None)
        a = audit.get((e["task"], e["demo"], k))
        tests = {  # every case here already failed the carry check with "object does not move while the gripper is closed"
            "adjustment regrasp": a == "real_second_grasp",
            "false grasp after release": a == "fallback_rule_after_release" and not pad[b],
            "failed first attempt": a is None and first_open is not None and (first_pad is None or first_pad > first_open)
                                    and reclose is not None and not pad[b:first_open].any(),
            "quick regrip": a is None and bool(pad[b]) and first_open is not None and reclose is not None
                            and reclose - first_open <= 5,
        }
        hit = [n for n, v in tests.items() if v]
        assert len(hit) == 1, (e, tests)
        out.append({**e, "category": hit[0], "place_done": int(place["end"]), "moved_after_cm": round(100 * moved_after, 1),
                    "gripper_commands": timeline(cmd), "pad_runs": G.runs_of(pad)[:8],
                    "first_pad_after_boundary": first_pad, "first_open_after_boundary": first_open, "reclose": reclose})
    counts = {}
    for r in out:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    (C.CACHE / "grasp_rule_cases.json").write_text(json.dumps({"rule": __doc__.split("\n\n")[1], "counts": counts,
                                                               "cases": out}, indent=1))
    print(counts)
    for r in out:
        print(f"{r['category']:26s} {r['suite']:14s} {r['task'][:58]:58s} {r['demo']:8s} {r['subtask'][:28]:28s} "
              f"boundary {r['end']} place {r['place_done']} moved {r['moved_after_cm']} cm  cmd {r['gripper_commands']}")


if __name__ == "__main__":
    main()
