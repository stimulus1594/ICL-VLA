"""Print the unseen-task success (none / swap, %) of the toy time-course runs at each evaluation (logs/toy/tc_*.log)."""
import glob
import json
import os

for f in sorted(glob.glob("/high_perf_store3/users/fuhu/zero-wam/relayout/logs/toy/tc_*.log")):
    evs = [json.loads(line) for line in open(f) if line.startswith('{"step"')]
    cells = []
    for d in evs:
        cells.append(f"{d['step'] // 1000}k:{100 * d['held_tasks/none']['success']:.0f}/{100 * d['held_tasks/swap']['success']:.0f}")
    print(os.path.basename(f)[:-4], " ".join(cells))
