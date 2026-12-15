"""Write outputs/loss/queries.json (the query frames and demo choices shared by every model; nec.queries).

  source necessity/env_demo_swap_m1.sh; python necessity/scripts/build_queries.py
"""

from __future__ import annotations

import collections
import json
import pathlib
import socket
import subprocess
import time

from nec import queries as Q


def main() -> None:
    out = Q.build()
    sha = subprocess.run(["git", "-C", "/high_perf_store3/users/fuhu/zero-wam/necessity", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    out = {"created_utc": time.strftime("%F %T", time.gmtime()), "host": socket.gethostname(), "necessity_commit": sha,
           **out}
    p = pathlib.Path(Q.QUERIES_JSON)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    c = collections.Counter((q["split"], q["name"]) for q in out["queries"])
    print(f"wrote {p}: {out['counts']}")
    print("per split / held-out task:", dict(c))
    sc = collections.Counter(g["demos"]["swap_scene"]["scene"] for g in out["groups"] if "swap_scene" in g["demos"])
    print("swap_scene groups per scene:", dict(sc), "scene groups:", out["scene_groups"])


if __name__ == "__main__":
    main()
