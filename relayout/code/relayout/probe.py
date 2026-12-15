"""Scene-versus-demonstration probe: a training task's scene with the demonstration of another training task whose
target also stands in that scene, no instruction (eval_cell.sh DEMO_FROM, outputs/eval_probe/from<k>). Per cell: which
object the robot grasps first and which objects it lifts, sorted into the demonstrated task's target (the policy reads
the demonstration), the scene's own target (it reads the task from the scene), the object standing where the
demonstrated target stood in its own scene (it replays the demonstrated motion), or another object.

  python -m relayout.probe --models cf_a2_np,rl_dec_np,rl_app8_np [--out $RL/outputs/report/probe.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re

RL = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/relayout")
# probe name -> (scene task, demonstration task), LIBERO-Object task ids
PROBES = {"from8": (9, 8), "from1": (4, 1)}


def object_task(tid: int) -> tuple[str, tuple[float, float]]:
    """(target object name, centre of its region in the task's own scene) of LIBERO-Object task tid (bddl)."""
    from libero.libero import benchmark, get_libero_path

    t = benchmark.get_benchmark_dict()["libero_object"]().get_task(tid)
    txt = (pathlib.Path(get_libero_path("bddl_files")) / t.problem_folder / t.bddl_file).read_text()
    m = re.search(r"\(target_object_region\s*\(:target floor\)\s*\(:ranges \(\s*\(([-\d.\se]+)\)", txt)
    x0, y0, x1, y1 = map(float, m.group(1).split())
    tgt = re.search(r"\(:obj_of_interest\s*(\w+)", txt).group(1)
    return tgt, ((x0 + x1) / 2, (y0 + y1) / 2)


def cell(model: str, probe: str) -> dict | None:
    scene_tid, demo_tid = PROBES[probe]
    f = RL / "outputs" / "eval_probe" / probe / model / "none" / "libero_object" / f"task_{scene_tid:02d}.layout.json"
    if not f.exists():
        return None
    L = json.loads(f.read_text())
    scene_tgt = L["spec"]["target"]
    demo_tgt, demo_spot = object_task(demo_tid)
    first, lifted, kinds = collections.Counter(), collections.Counter(), collections.Counter()
    for t in L["trials"]:
        pos = t["pos_before"]
        at_spot = min((n for n in pos if not n.startswith("basket")),
                      key=lambda n: (pos[n][0] - demo_spot[0]) ** 2 + (pos[n][1] - demo_spot[1]) ** 2)
        g = (t["first_close"] or {}).get("nearest_object_now")
        first[g] += 1
        for o in t.get("lifted") or []:
            lifted[o] += 1
        if g is None:
            kinds["no grasp"] += 1
        elif g == demo_tgt:
            kinds["demonstrated target"] += 1
        elif g == scene_tgt:
            kinds["scene's target"] += 1
        elif g == at_spot:
            kinds["object at the demonstrated spot"] += 1
        else:
            kinds["other"] += 1
    return {"model": model, "probe": probe, "scene_task": scene_tid, "demo_task": demo_tid, "scene_target": scene_tgt,
            "demo_target": demo_tgt, "n": len(L["trials"]), "first_grasp": dict(first.most_common()),
            "lifted": dict(lifted.most_common()), "kinds": dict(kinds)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=None, help="comma-separated; default: every model with probe cells")
    p.add_argument("--probes", default=",".join(PROBES))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.models is None:
        a.models = ",".join(sorted({d.name for pr in PROBES for d in (RL / "outputs" / "eval_probe" / pr).glob("*") if d.is_dir()}))
    rows = []
    for probe in a.probes.split(","):
        for m in a.models.split(","):
            c = cell(m, probe)
            if c is None:
                continue
            rows.append(c)
            k = c["kinds"]
            dt, st, sp = k.get("demonstrated target", 0), k.get("scene's target", 0), k.get("object at the demonstrated spot", 0)
            print(f"{probe} (scene {c['scene_target']}, demo {c['demo_target']}) {m:22s} n={c['n']}: "
                  f"demo target {dt}, scene target {st}, demo spot {sp}, other {k.get('other', 0)}, "
                  f"none {k.get('no grasp', 0)}; lifted {c['lifted']}")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
