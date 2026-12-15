"""Download one run of the official ContextFlow checkpoint from the README's Google Drive folder, file by file.

    python dl_checkpoint.py ContextFlow/ContextFlow_run1/19999

Uses the folder listing in logs/drive_listing.json (gdown.download_folder(..., skip_download=True)), so only the files
of the requested run are fetched. Writes checkpoints/<run>/... and checkpoints/MANIFEST_<runname>.txt
(relative path, size in bytes, sha256). Files that already exist with a non-zero size are kept (resumable).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time

import gdown

CO = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official")


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main(run: str) -> None:
    rows = [r for r in json.loads((CO / "logs/drive_listing.json").read_text()) if r["path"].startswith(run + "/")]
    assert rows, f"no files under {run} in the listing"
    print(f"{len(rows)} files under {run}", flush=True)
    for r in rows:
        out = CO / "checkpoints" / r["path"]
        if out.exists() and out.stat().st_size > 0:
            print("exists", r["path"], out.stat().st_size, flush=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            t0 = time.time()
            got = gdown.download(id=r["id"], output=str(out), quiet=True, resume=True)
            if got and out.exists() and out.stat().st_size > 0:
                print(f"ok {r['path']} {out.stat().st_size} B {time.time() - t0:.0f}s", flush=True)
                break
            print(f"retry {attempt + 1} {r['path']}", flush=True)
            time.sleep(30 * (attempt + 1))
        else:
            sys.exit(f"failed: {r['path']}")
    lines, total = [], 0
    for r in sorted(rows, key=lambda x: x["path"]):
        p = CO / "checkpoints" / r["path"]
        size = p.stat().st_size
        total += size
        lines.append(f"{r['path']}\t{size}\t{sha256(p)}")
    name = run.strip("/").split("/")[1]
    (CO / "checkpoints" / f"MANIFEST_{name}.txt").write_text("\n".join(lines) + f"\n# total {total} bytes\n")
    print(f"manifest written, total {total / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
