"""Parallel, resumable download of official ContextFlow checkpoint runs from the README's Google Drive folder.

    python dl_parallel.py --workers 6 ContextFlow/ContextFlow_run1/19999 [more runs ...]

Files come from logs/drive_listing.json (gdown.download_folder(..., skip_download=True)). Each file is fetched with
gdown.download(resume=True), so an interrupted transfer continues from its .part file. Runs are processed in the given
order; after a run is complete, checkpoints/MANIFEST_<run>.txt lists relative path, size in bytes and sha256.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import pathlib
import time

import gdown

CO = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official")


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(r: dict) -> tuple[str, int, float]:
    out = CO / "checkpoints" / r["path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    attempt = 0
    while True:  # the proxy drops connections for minutes at a time: keep retrying, the .part file is kept
        if out.exists() and out.stat().st_size > 0:
            return r["path"], out.stat().st_size, time.time() - t0
        try:
            gdown.download(id=r["id"], output=str(out), quiet=True, resume=True)
        except Exception as e:  # noqa: BLE001
            attempt += 1
            print(f"error {r['path']} attempt {attempt}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            time.sleep(min(300, 30 * attempt))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    listing = json.loads((CO / "logs/drive_listing.json").read_text())
    for run in args.runs:
        rows = [r for r in listing if r["path"].startswith(run + "/")]
        rows.sort(key=lambda r: r["path"])
        print(f"{time.strftime('%F %T', time.gmtime())} {run}: {len(rows)} files", flush=True)
        with cf.ThreadPoolExecutor(args.workers) as ex:
            for path, size, sec in ex.map(fetch, rows):
                print(f"{time.strftime('%F %T', time.gmtime())} ok {path} {size} B {sec:.0f}s", flush=True)
        lines, total = [], 0
        for r in rows:
            p = CO / "checkpoints" / r["path"]
            total += p.stat().st_size
            lines.append(f"{r['path']}\t{p.stat().st_size}\t{sha256(p)}")
        name = run.strip("/").split("/")[1]
        (CO / "checkpoints" / f"MANIFEST_{name}.txt").write_text("\n".join(lines) + f"\n# total {total} bytes\n")
        print(f"{time.strftime('%F %T', time.gmtime())} {run} complete, {total / 1e9:.2f} GB, manifest written", flush=True)


if __name__ == "__main__":
    main()
