"""Build the figures of icl-exploration.md and the numbers quoted in its text.

  source /high_perf_store3/users/fuhu/zero-wam/icl/env.sh openpi
  cd /high_perf_store3/users/fuhu/zero-wam/outputs/icl_exploration_20261126
  python make_figures.py               # all figures -> figures/*.png, numbers -> numbers.json
  python make_figures.py fig02 fig10   # only these (numbers.json gets the numbers of the figures that ran)

Read-only inputs are listed in common.py. Runs on CPU (the probe example builds two small retrieval buffers).
"""

from __future__ import annotations

import json
import sys

import common
import figs_diagrams
import figs_images
import figs_probe
import figs_results
import figs_timeline

FIGS = {}
for mod in (figs_diagrams, figs_results, figs_probe, figs_images, figs_timeline):
    for name in dir(mod):
        if name.startswith("fig") and name[3:5].isdigit():
            FIGS[name] = getattr(mod, name)


def main():
    want = sys.argv[1:]
    for name in sorted(FIGS):
        if not want or any(name.startswith(w) for w in want):
            FIGS[name]()
    path = common.OUT / "numbers.json"
    old = json.loads(path.read_text()) if path.exists() and want else {}
    old.update(common.NUM)
    path.write_text(json.dumps(old, indent=1, ensure_ascii=False, default=str))
    print("wrote", path)


if __name__ == "__main__":
    main()
