"""Check a local model directory against the hf-mirror metadata of its pinned revision (GOAL.md section 2).

For every file the mirror lists (except .gitattributes and files left out with --include of dl_hf.py): the size, the
LFS sha256 (large files) or the git blob sha1 (small files; the mirror's "blobId" is git's object id,
sha1("blob <size>\\0" + content)). Writes <dir>/SHA256SUMS (sha256 of every file) and <dir>/VERIFY.json.

  python scripts/verify_model.py <local_dir> <hub_meta.json> [--source <where the files came from>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time


def digests(path: str) -> tuple[str, str]:
    size = os.path.getsize(path)
    h256, h1 = hashlib.sha256(), hashlib.sha1(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1 << 24), b""):
            h256.update(buf)
            h1.update(buf)
    return h256.hexdigest(), h1.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("local_dir")
    ap.add_argument("hub_meta")
    ap.add_argument("--source", default="hf-mirror (scripts/dl_hf.py)")
    args = ap.parse_args()
    meta = json.load(open(args.hub_meta))
    out = {"repo": meta.get("id") or meta.get("modelId"), "revision": meta.get("sha"), "source": args.source,
           "files": {}, "missing": [], "bad": [], "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for s in meta["siblings"]:
        fn = s["rfilename"]
        if fn == ".gitattributes":
            continue
        path = os.path.join(args.local_dir, fn)
        if not os.path.exists(path):
            out["missing"].append(fn)
            continue
        size = os.path.getsize(path)
        sha256, blob = digests(path)
        lfs = (s.get("lfs") or {}).get("sha256")
        ok = size == s.get("size") and (sha256 == lfs if lfs else blob == s.get("blobId"))
        out["files"][fn] = {"size": size, "sha256": sha256, "git_blob_sha1": blob, "hub_lfs_sha256": lfs,
                            "hub_blob_id": s.get("blobId"), "hub_size": s.get("size"), "ok": ok}
        if not ok:
            out["bad"].append(fn)
    with open(os.path.join(args.local_dir, "SHA256SUMS"), "w") as f:
        for fn in sorted(out["files"]):
            f.write(f"{out['files'][fn]['sha256']}  {fn}\n")
    with open(os.path.join(args.local_dir, "VERIFY.json"), "w") as f:
        json.dump(out, f, indent=1)
    n_ok = sum(v["ok"] for v in out["files"].values())
    print(f"{out['repo']}@{out['revision']}: {n_ok}/{len(out['files'])} files match the mirror; "
          f"bad {out['bad']}; missing {len(out['missing'])} (first: {out['missing'][:5]})")
    sys.exit(0 if not out["bad"] else 1)


if __name__ == "__main__":
    main()
