"""M3 model manifest (GOAL.md M3, M5): every trained run's evaluated (final) and midpoint checkpoints with the sha256 of
every file of their params/ tree (and its total), config, seed, steps, data / code hashes of the frozen plan.
-> outputs/m3/model_manifest.json.   python scripts/model_manifest.py"""
import hashlib
import json
import os
import time

PSR = "/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval"


def tree_sha(d):
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs)
    h = hashlib.sha256()
    per = {}
    size = 0
    for p in files:
        hh = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                hh.update(b)
        rel = os.path.relpath(p, d)
        per[rel] = hh.hexdigest()
        h.update(rel.encode() + hh.digest())
        size += os.path.getsize(p)
    return h.hexdigest(), per, size


def main():
    fp = json.load(open(f"{PSR}/outputs/frozen_plan.json"))
    S = fp["train"]["steps"]
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "frozen_plan_code": fp["code"], "steps": S, "runs": {}}
    for m in "bgrk":
        for seed, exp in ((42, "run"), (43, "s43")):
            base = f"{PSR}/outputs/checkpoints/psr_{m}/{exp}"
            r = {"config": f"psr_{m}", "seed": seed, "exp": exp, "checkpoints": {}}
            for step in (S // 2, S - 1):
                d = f"{base}/{step}/params"
                if not os.path.isdir(d):
                    r["checkpoints"][str(step)] = None
                    continue
                total, per, size = tree_sha(d)
                r["checkpoints"][str(step)] = {"params_tree_sha256": total, "files": len(per), "bytes": size,
                                               "evaluated": step == S - 1}
            out["runs"][f"psr_{m}_{exp}"] = r
            print(f"psr_{m}_{exp}", {k: (v or {}).get("params_tree_sha256", "missing")[:16] for k, v in r["checkpoints"].items()}, flush=True)
    os.makedirs(f"{PSR}/outputs/m3", exist_ok=True)
    json.dump(out, open(f"{PSR}/outputs/m3/model_manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
