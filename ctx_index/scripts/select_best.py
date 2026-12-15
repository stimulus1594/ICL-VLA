"""Section 4.2's choice of the best index (fixed before any evaluation): among K, L, GL (seed 42: ci_k, ci_l, ci_gl; a
model that was not trained (section 4.3 cuts) is left out), the largest number of successes on the held-out tasks
S1 S2 O1 O2 unperturbed + shifted 10 cm (400 trials); ties: more successes shifted 10 cm; then the first of K, L, GL.

  python scripts/select_best.py --out outputs/report/best.json
"""

import argparse
import json
import pathlib
import time

CI = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ctx_index")
HELD = [("libero_spatial", 3), ("libero_spatial", 8), ("libero_object", 7), ("libero_object", 5)]
ORDER = [("K", "ci_k"), ("L", "ci_l"), ("GL", "ci_gl")]


def successes(model: str, perturb: str):
    n, files = 0, []
    for suite, tid in HELD:
        f = CI / "outputs" / "eval" / model / perturb / suite / f"task_{tid:02d}.json"
        if not f.exists() or not f.with_suffix("").with_suffix(".layout.json").exists():
            return None, files
        r = json.loads(f.read_text())
        assert r["num_trials"] == 50 and [t["init_state"] for t in r["trials"]] == list(range(50)), f
        n += r["num_success"]
        files.append(str(f))
    return n, files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    cands = []
    for rank, (index, model) in enumerate(ORDER):
        none, f1 = successes(model, "none")
        s10, f2 = successes(model, "shift10")
        if none is None or s10 is None:
            continue
        cands.append({"index": index, "model": model, "none": none, "shift10": s10, "sum": none + s10, "order": rank,
                      "files": f1 + f2})
    assert cands, "no candidate has its held-out none and shift10 results"
    best = max(cands, key=lambda c: (c["sum"], c["shift10"], -c["order"]))
    res = {"rule": "max held-out none + shift10 successes (400 trials); ties: shift10; then K, L, GL order",
           "candidates": cands, "best": {k: best[k] for k in ("index", "model", "none", "shift10", "sum")},
           "time_utc": time.strftime("%F %T", time.gmtime())}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
