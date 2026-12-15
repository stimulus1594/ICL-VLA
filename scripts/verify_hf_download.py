#!/usr/bin/env python3
"""Verify a local HF download against the repo's file list.

LFS files are checked by sha256, regular files by git blob sha1.

Usage:
  python scripts/verify_hf_download.py REPO_ID LOCAL_DIR [--repo-type model|dataset]
      [--revision REV] [--include PREFIX ...] [--exclude PREFIX ...] [--workers N]
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")


def list_files(repo_id, repo_type, revision, prefix=""):
    """Files under ``prefix`` (a directory or a single file path)."""
    kind = "datasets" if repo_type == "dataset" else "models"
    prefix = prefix.strip("/")

    def fetch(path, recursive):
        url = f"{ENDPOINT}/api/{kind}/{repo_id}/tree/{revision}/{path}"
        url += "?recursive=true" if recursive else ""
        out = []
        while url:
            with urllib.request.urlopen(url, timeout=120) as resp:
                out += [e for e in json.load(resp) if e.get("type") == "file"]
                link = resp.headers.get("Link", "")
                url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
        return out

    try:
        return fetch(prefix, recursive=True)
    except urllib.error.HTTPError as err:
        if err.code != 404 or not prefix:
            raise
    # ``prefix`` is a file: list its parent directory and keep the exact match.
    parent = prefix.rsplit("/", 1)[0] if "/" in prefix else ""
    return [e for e in fetch(parent, recursive=False) if e["path"] == prefix]


def digest(path, entry):
    lfs = entry.get("lfs")
    if lfs:
        h = hashlib.sha256()
        expected = lfs["oid"]
    else:
        h = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
        expected = entry["oid"]
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == expected


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo_id")
    p.add_argument("local_dir", type=Path)
    p.add_argument("--repo-type", default="model")
    p.add_argument("--revision", default="main")
    p.add_argument("--include", nargs="*", default=[""])
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()

    entries = {}
    for prefix in a.include:
        for e in list_files(a.repo_id, a.repo_type, a.revision, prefix):
            if not any(e["path"].startswith(x) for x in a.exclude):
                entries[e["path"]] = e

    missing, size_bad, jobs = [], [], []
    for rel, e in sorted(entries.items()):
        path = a.local_dir / rel
        if not path.is_file():
            missing.append(rel)
        elif path.stat().st_size != e.get("size"):
            size_bad.append(rel)
        else:
            jobs.append((path, e))

    bad = []
    with cf.ThreadPoolExecutor(a.workers) as pool:
        for (path, e), ok in zip(jobs, pool.map(lambda j: digest(*j), jobs)):
            if not ok:
                bad.append(str(path.relative_to(a.local_dir)))

    total = sum(e.get("size", 0) for e in entries.values())
    print(f"{a.repo_id}@{a.revision[:10]}: {len(entries)} files, {total / 1e9:.2f} GB")
    print(f"  hash OK: {len(jobs) - len(bad)}  missing: {len(missing)}  "
          f"size mismatch: {len(size_bad)}  hash mismatch: {len(bad)}")
    for name, items in (("missing", missing), ("size", size_bad), ("hash", bad)):
        for rel in items[:10]:
            print(f"  [{name}] {rel}")
    sys.exit(0 if not (missing or size_bad or bad) else 1)


if __name__ == "__main__":
    main()
