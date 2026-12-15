"""Check evaluation result files (GOAL.md 5): trial count, init states, seed, replan steps, colour fix, layout_eval,
model checkpoint, library and planner, re-retrieval threshold, code version; writes a JSON report.

  python3 scripts/check_cells.py --cells outputs/cells/m4.json --out outputs/report/cells_check_m4.json
      [--expect_iv <git describe of client and server, exactly>] [--checkpoint r3=<dir> ...] [--threshold r3=<value> ...]
  python3 scripts/check_cells.py --vla0 --out outputs/report/cells_check_vla0.json

Colour fix: layout_eval's per-task texture colourspace histogram must show the "linear" textures of
eicl.cf_colorspace_eval (b0h, the reference: libero_spatial 2 auto / 14 linear, libero_object 2 / 12).
"""

from __future__ import annotations

import argparse
import json
import pathlib

IV = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ici_vla")
COLORSPACE = {"libero_spatial": {"auto": 2, "linear": 14}, "libero_object": {"auto": 2, "linear": 12}}


def check(c: dict, ckpts: dict, expect_iv: str | None, thresholds: dict | None = None) -> dict:
    f = pathlib.Path(c["out_dir"]) / f"task_{int(c['task_id']):02d}.json"
    lay = f.with_suffix("").with_suffix(".layout.json") if False else f.parent / f"task_{int(c['task_id']):02d}.layout.json"
    out = {"cell": {k: c[k] for k in ("model", "library", "planner", "suite", "task_id")}, "file": str(f), "errors": []}
    if not f.exists():
        out["errors"].append("missing result")
        return out
    r = json.load(open(f))
    a = r["args"]
    e = out["errors"]
    if r["num_trials"] != c["num_trials"]:
        e.append(f"num_trials {r['num_trials']}")
    want = list(range(c["init_offset"], c["init_offset"] + c["num_trials"]))
    if [t["init_state"] for t in r["trials"]] != want:
        e.append("init states")
    if a.get("seed") != 7:
        e.append(f"seed {a.get('seed')}")
    if a.get("replan_steps") != c["replan_steps"]:
        e.append(f"replan {a.get('replan_steps')}")
    if a.get("perturb") != "none" or a.get("layout_eval") != "layout_m1":
        e.append(f"layout {a.get('perturb')} {a.get('layout_eval')}")
    if a.get("render") != "colorspace_linear":
        e.append(f"render {a.get('render')}")
    if (a.get("model"), a.get("library"), a.get("planner")) != (c["model"], c["library"], c["planner"]):
        e.append(f"cell {a.get('model')} {a.get('library')} {a.get('planner')}")
    if a.get("instruction") != "true" or a.get("instruction_prompt") != r["prompt"]:
        e.append("instruction")
    srv = a.get("server") or {}
    ck = ckpts.get(c["model"])
    if ck is not None:
        got = (srv.get("checkpoints") or {}).get(c["model"]) or srv.get("checkpoint")
        if got != ck:
            e.append(f"checkpoint {got}")
    thr = (thresholds or {}).get(c["model"])
    if thr is not None:
        got = (srv.get("thresholds") or {}).get(c["model"])
        if got is None or abs(float(got) - thr) > 1e-9:
            e.append(f"threshold {got}")
    if expect_iv and a.get("iv_version") != expect_iv:  # exactly the tag: a clean tree at the tagged commit
        e.append(f"iv_version {a.get('iv_version')}")
    if expect_iv and srv.get("iv_version") != expect_iv:
        e.append(f"server iv_version {srv.get('iv_version')}")
    if str(a.get("iv_version", "")).endswith("-dirty"):
        e.append("client code dirty")
    if lay.exists():
        L = json.load(open(lay))
        if L.get("num_trials") != c["num_trials"]:
            e.append("layout trials")
        cs = L.get("texture_colorspace")
        if c["suite"] in COLORSPACE and cs != COLORSPACE[c["suite"]]:
            e.append(f"colourspace {cs}")
        if not cs or cs.get("linear", 0) == 0:
            e.append(f"no linear textures {cs}")
        out["texture_colorspace"] = cs
    else:
        e.append("missing layout")
    out.update(success=r["num_success"], trials=r["num_trials"], iv_version=a.get("iv_version"),
               server_iv_version=srv.get("iv_version"), pb_code=a.get("pb_code_version"))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default=None)
    p.add_argument("--vla0", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--expect_iv", default=None)
    p.add_argument("--checkpoint", action="append", default=[])
    p.add_argument("--threshold", action="append", default=[], help="model=value: the server's re-retrieval threshold")
    a = p.parse_args()
    if a.vla0:
        cells = [{"model": "vla0", "library": "none", "planner": "none", "suite": s, "task_id": t, "init_offset": 0,
                  "num_trials": 10, "replan_steps": 8, "out_dir": str(IV / "outputs/eval/vla0/none/none" / s)}
                 for s, t in (("libero_spatial", 6), ("libero_spatial", 4), ("libero_object", 9), ("libero_object", 4))]
        ckpts = {"vla0": str(IV / "models/vla0-libero/model_last")}
    else:
        cells = json.load(open(a.cells))
        ckpts = dict(x.split("=", 1) for x in a.checkpoint)
    thresholds = {k: float(v) for k, v in (x.split("=", 1) for x in a.threshold)}
    res = [check(c, ckpts, a.expect_iv, thresholds) for c in cells]
    ok = [r for r in res if not r["errors"]]
    rep = {"cells": len(res), "ok": len(ok), "failed": [r for r in res if r["errors"]],
           "success": sum(r.get("success", 0) for r in ok), "trials": sum(r.get("trials", 0) for r in ok),
           "results": res}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    print(f"{len(ok)}/{len(res)} cells pass; {rep['success']}/{rep['trials']} successes in the passing cells")
    for r in rep["failed"][:10]:
        print("  FAIL", r["cell"], r["errors"])


if __name__ == "__main__":
    main()
