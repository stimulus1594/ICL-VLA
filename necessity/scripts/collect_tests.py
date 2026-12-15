"""Copy the result of the M1 unit tests (final round logs/m1/unit_tests_final_*.log, and its rerun with test names after
M2, logs/m1/unit_tests_verbose_*.log) into
outputs/report/m1_unit_tests.json: pytest's summary line per log, the runs tested, and the relative differences
between the vmapped loss and compute_loss called on its own (same key, and the next key as negative control).

  python necessity/scripts/collect_tests.py   (no jax)
"""

from __future__ import annotations

import glob
import json
import pathlib
import re
import statistics

NE = "/high_perf_store3/users/fuhu/zero-wam/necessity"


def main() -> None:
    out = {"doc": __doc__, "logs": {}}
    diffs = {"final": [], "verbose": []}
    for f in sorted(glob.glob(f"{NE}/logs/m1/unit_tests_final_*.log")) + sorted(glob.glob(f"{NE}/logs/m1/unit_tests_verbose_*.log")):
        text = pathlib.Path(f).read_text(errors="replace")
        rnd = "final" if "_final_" in f else "verbose"
        diffs[rnd] += [(float(a), float(b)) for a, b in re.findall(r"relative difference ([0-9.e+-]+);.*?\(([0-9.e+-]+)\)", text)]
        summ = [ln.strip() for ln in text.splitlines() if re.search(r"\d+ passed", ln)]
        counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|error)", summ[-1])} if summ else {}
        runs = sorted(set(re.findall(r"test_\w+\[(?:train-|held-)?(\w+?_s4\d)\]", text)))
        res = re.findall(r"(test_\w+\[[\w-]+\]) (PASSED|FAILED|SKIPPED)", text)
        out["logs"][pathlib.Path(f).name] = {"summary": summ[-1] if summ else None, "counts": counts, "runs": runs,
                                             "tests": {a: b for a, b in res}}
    for rnd in ("final", "verbose"):
        out[f"total_{rnd}"] = {k: sum(v["counts"].get(k, 0) for n, v in out["logs"].items() if f"_{rnd}_" in n)
                               for k in ("passed", "failed", "skipped", "error")}
    tot = out["total_final"]
    out["runs_tested"] = sorted({r for v in out["logs"].values() for r in v["runs"]})
    same = [a for a, _ in diffs["final"]]
    other = [b for _, b in diffs["final"]]
    out["vmap_vs_direct"] = {"round": "final", "n": len(same), "same_key_max": max(same),
                             "same_key_median": statistics.median(same), "other_key_min": min(other),
                             "other_key_max": max(other), "other_key_mean": statistics.mean(other),
                             "rerun_identical": sorted(diffs["final"]) == sorted(diffs["verbose"])}
    p = pathlib.Path(NE, "outputs/report/m1_unit_tests.json")
    p.write_text(json.dumps(out, indent=1))
    print(f"wrote {p}: final {out['total_final']}, verbose rerun {out['total_verbose']}, runs named in the rerun: "
          f"{len(out['runs_tested'])}, vmap vs direct {out['vmap_vs_direct']}")


if __name__ == "__main__":
    main()
