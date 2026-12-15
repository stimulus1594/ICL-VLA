"""The openpi merged tree (cappro GOAL.md 3.2) and the CapPro release hashes (GOAL.md 2).

  manifest  every file of third_party/openpi/src/openpi with its origin: "upstream" (icl/openpi @ 215abfb, unchanged),
            "cappro (replaces upstream)" or "cappro (new)", each checked byte for byte against its source;
            writes $CP/outputs/report/merged_tree_manifest.json and prints a markdown table.
  sha       sha256 of every file of the CapPro release ($CP/code_official/cappro, all files, .git excluded) and of the
            copies in the merged tree; writes $CP/outputs/report/cappro_release_sha256.json (M0).
  verify    recompute and compare with that json (M6); exit code 1 on any difference.

  source $CP/env.sh; cd $CP/code
  python -m contextflow.cappro_tree manifest
  python -m contextflow.cappro_tree sha
  python -m contextflow.cappro_tree verify --out $CP/outputs/report/cappro_release_sha256_m6.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
CP = pathlib.Path(os.environ.get("CP_ROOT", str(ZW / "cappro")))
UPSTREAM = ZW / "icl" / "openpi"
RELEASE = CP / "code_official" / "cappro"
TREE = CP / "code" / "third_party" / "openpi"
REPORT = CP / "outputs" / "report"
SHA_JSON = REPORT / "cappro_release_sha256.json"


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _files(root: pathlib.Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts)


def _git_head(repo: pathlib.Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def manifest(args) -> int:
    up, cp, tree = UPSTREAM / "src" / "openpi", RELEASE / "src" / "openpi", TREE / "src" / "openpi"
    up_files, cp_files, tree_files = set(_files(up)), set(_files(cp)), _files(tree)
    rows, problems = [], []
    for rel in tree_files:
        if rel in cp_files:
            origin, src = ("cappro (replaces upstream)" if rel in up_files else "cappro (new)"), cp / rel
        elif rel in up_files:
            origin, src = "upstream", up / rel
        else:
            origin, src = "unknown", None
        h = sha256(tree / rel)
        same = src is not None and sha256(src) == h
        if not same:
            problems.append(f"{rel}: {origin}, differs from its source")
        rows.append({"file": rel, "origin": origin, "sha256": h, "identical_to_source": same})
    missing = sorted((up_files | cp_files) - set(tree_files))
    problems += [f"{rel}: missing from the merged tree" for rel in missing]
    assets = {}
    for rel in _files(TREE / "assets"):
        h = sha256(TREE / "assets" / rel)
        assets[rel] = {"sha256": h, "identical_to_release": h == sha256(RELEASE / "assets" / rel)}
        if not assets[rel]["identical_to_release"]:
            problems.append(f"assets/{rel}: differs from the release")
    out = {
        "host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()),
        "upstream": str(UPSTREAM), "upstream_commit": _git_head(UPSTREAM),
        "release": str(RELEASE), "release_commit": _git_head(RELEASE.parent),
        "tree": str(TREE), "files": rows, "assets": assets, "problems": problems,
        "counts": {o: sum(r["origin"] == o for r in rows) for o in sorted({r["origin"] for r in rows})},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "merged_tree_manifest.json").write_text(json.dumps(out, indent=1))
    print(f"merged tree {TREE}: {len(rows)} files {out['counts']}; upstream {out['upstream_commit'][:7]}, "
          f"release {out['release_commit'][:7]}; {len(problems)} problems {problems}")
    print("| file | origin |\n| --- | --- |")
    for r in rows:
        if r["origin"] != "upstream" or args.all:
            print(f"| `{r['file']}` | {r['origin']} |")
    return 1 if problems else 0


def _hashes() -> dict:
    rel_files = _files(RELEASE)
    release = {rel: sha256(RELEASE / rel) for rel in rel_files}
    tree = {}
    for rel in rel_files:
        if rel.startswith("src/openpi/"):
            tree[rel] = sha256(TREE / rel)
        elif rel.startswith("assets/"):
            tree[rel] = sha256(TREE / rel)
    return {"release": release, "merged_tree_copies": tree}


def sha(args) -> int:
    h = _hashes()
    bad = [k for k, v in h["merged_tree_copies"].items() if v != h["release"][k]]
    out = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()),
           "release_dir": str(RELEASE), "release_commit": _git_head(RELEASE.parent), "num_files": len(h["release"]),
           **h, "copies_differing_from_release": bad}
    path = pathlib.Path(args.out) if args.out else SHA_JSON
    if path == SHA_JSON and path.exists() and not args.force:
        print(f"{path} exists (the M0 record); use verify, or --force to overwrite")
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"{len(h['release'])} release files hashed, {len(h['merged_tree_copies'])} merged-tree copies, "
          f"{len(bad)} copies differ from the release: {bad}; written {path}")
    for k, v in h["release"].items():
        print(f"{v}  {k}")
    return 1 if bad else 0


def verify(args) -> int:
    rec = json.loads(SHA_JSON.read_text())
    h = _hashes()
    diff = {part: sorted(k for k in set(rec[part]) | set(h[part]) if rec[part].get(k) != h[part].get(k))
            for part in ("release", "merged_tree_copies")}
    out = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()), "record": str(SHA_JSON),
           "record_time_utc": rec["time_utc"], "release_commit": _git_head(RELEASE.parent),
           "num_release_files": len(h["release"]), "num_merged_tree_copies": len(h["merged_tree_copies"]),
           "differences": diff, "identical": not any(diff.values())}
    print(json.dumps(out, indent=1))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
    return 0 if out["identical"] else 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["manifest", "sha", "verify"])
    p.add_argument("--out", default=None)
    p.add_argument("--all", action="store_true", help="manifest: list the upstream files too")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    sys.exit({"manifest": manifest, "sha": sha, "verify": verify}[args.cmd](args))


if __name__ == "__main__":
    main()
