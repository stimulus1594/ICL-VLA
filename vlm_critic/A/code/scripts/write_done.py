"""Write vlm_critic/A/DONE_STAGE1.json (tag vc_a_m1) or DONE_DATA.json (tag vc_a_m2), GOAL.md 4.5.

  python scripts/write_done.py stage1 --tag vc_a_m1 --decisions outputs/m1/decisions.json
  python scripts/write_done.py data --tag vc_a_m2 --decisions outputs/m1/decisions.json
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import socket
import subprocess
import time

from vc import paths as P


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def git(*args) -> str:
    return subprocess.run(["git", "-C", f"{P.VA}/code", *args], capture_output=True, text=True).stdout.strip()


def query_files(sets) -> dict:
    out = {}
    for p in sorted(glob.glob(f"{P.QUERIES}/*.jsonl")):
        name = os.path.basename(p)
        if not any(name.startswith(s + "_") for s in sets):
            continue
        n, eps, pos = 0, set(), 0
        with open(p) as f:
            for line in f:
                q = json.loads(line)
                n += 1
                eps.add(q["episode"])
                pos += int(q.get("label", 0))
        out[name] = {"path": p, "sha256": sha256(p), "queries": n, "episodes": len(eps), "positives": pos}
    return out


def episode_counts() -> dict:
    c = collections.defaultdict(lambda: collections.Counter())
    lines = 0
    with open(P.EPISODES) as f:
        for line in f:
            e = json.loads(line)
            lines += 1
            key = f"{e['source']}/{e['role']}"
            c[key]["episodes"] += 1
            c[key]["success"] += int(bool(e["success"]))
            c[key]["failure"] += int(not e["success"])
    return {"lines": lines, "by_source_role": {k: dict(v) for k, v in sorted(c.items())}}


def set_counts(sets) -> dict:
    """Per set and role, from the done query files: episodes, successes (last-frame label 1), failures."""
    out = {}
    for s in sets:
        for role in ("val", "test_seen", "test_unseen"):
            p = f"{P.QUERIES}/{s}_{role}_done.jsonl"
            if not os.path.exists(p):
                continue
            last = {}
            with open(p) as f:
                for line in f:
                    q = json.loads(line)
                    if q["is_last"]:
                        last[q["episode"]] = q["label"]
            out[f"{s}/{role}"] = {"episodes": len(last), "success": sum(last.values()),
                                  "failure": len(last) - sum(last.values())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["stage1", "data"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--decisions", default=f"{P.OUTPUTS}/m1/decisions.json")
    ap.add_argument("--extra", nargs="*", default=[], help="extra json files merged under 'checks'")
    args = ap.parse_args()
    commit = git("rev-list", "-n", "1", args.tag)
    if not commit:
        raise SystemExit(f"no tag {args.tag}")
    sets = ("demo_gx", "branch") if args.stage == "stage1" else ("demo_gx", "branch", "rollout")
    out = {"stage": args.stage, "host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()),
           "tag": args.tag, "commit": commit, "code_repo": f"{P.VA}/code",
           "episodes": {"path": P.EPISODES, "sha256": sha256(P.EPISODES), **episode_counts()},
           "prompts": {"path": f"{P.VA}/code/vc/prompts.py", "sha256": sha256(f"{P.VA}/code/vc/prompts.py"),
                       "sha256_at_tag": hashlib.sha256(subprocess.run(
                           ["git", "-C", f"{P.VA}/code", "show", f"{args.tag}:vc/prompts.py"], capture_output=True
                       ).stdout).hexdigest()},
           "queries": query_files(sets), "set_counts": set_counts(sets), "frame_cache": {"dir": P.FRAMES,
                                                       "episodes": len(glob.glob(f"{P.FRAMES}/**/*.npz", recursive=True))}}
    if os.path.exists(args.decisions):
        out["decisions"] = json.load(open(args.decisions))
    checks = {}
    for p in args.extra:
        checks[os.path.basename(p)] = json.load(open(p))
    if checks:
        out["checks"] = checks
    path = f"{P.VA}/{'DONE_STAGE1' if args.stage == 'stage1' else 'DONE_DATA'}.json"
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)
    print(json.dumps({k: v for k, v in out.items() if k not in ("queries",)}, indent=1)[:3000])
    print({k: (v["queries"], v["sha256"][:12]) for k, v in out["queries"].items()})


if __name__ == "__main__":
    main()
