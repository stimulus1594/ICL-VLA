"""Parallel ranged download of one model repository from hf-mirror (GOAL.md 2: HF_ENDPOINT=https://hf-mirror.com, no
token). hf-mirror throttles single connections to about 1 MB/s, so every file is fetched in 32 MB ranges by many threads
and written at its offset; large (LFS) files are checked against the sha256 the mirror reports (X-Linked-ETag).

  python scripts/dl_hf.py <repo> <revision> <local_dir> [--workers 32]
Writes <local_dir>/<file> and <local_dir>.sha256 (sha256sum format, every file).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time

import requests

MIRROR = "https://hf-mirror.com"
CHUNK = 32 * 1024 * 1024


def _retry(fn, what: str, tries: int = 20):
    """The mirror answers 429 (too many requests) in bursts: wait and try again."""
    for k in range(tries):
        try:
            r = fn()
            if r.status_code == 429 or r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}")
            return r
        except Exception as e:  # noqa: BLE001
            print(f"  {what}: {e}; retry in {min(300, 30 * (k + 1))} s", flush=True)
            time.sleep(min(300, 30 * (k + 1)))
    raise RuntimeError(f"giving up: {what}")


def api_files(repo: str, revision: str) -> list[str]:
    r = _retry(lambda: requests.get(f"{MIRROR}/api/models/{repo}/revision/{revision}", timeout=60), f"api {repo}")
    r.raise_for_status()
    return [s["rfilename"] for s in r.json()["siblings"]]


def api_sha(repo: str, revision: str) -> str:
    r = _retry(lambda: requests.get(f"{MIRROR}/api/models/{repo}/revision/{revision}", timeout=60), f"api {repo}")
    return r.json().get("sha")


def head(url: str) -> tuple[int, str | None]:
    r = _retry(lambda: requests.head(url, allow_redirects=False, timeout=60), f"head {url.rsplit('/', 1)[-1]}")
    if r.status_code in (301, 302, 307, 308):
        size = int(r.headers.get("x-linked-size") or 0)
        etag = (r.headers.get("x-linked-etag") or "").strip('"') or None
        if size:
            return size, etag
        loc = r.headers["location"]
        r = _retry(lambda: requests.head(loc, allow_redirects=True, timeout=60), "head redirect")
    r.raise_for_status()
    return int(r.headers["content-length"]), None


def fetch_range(url: str, path: str, a: int, b: int, progress: dict, lock: threading.Lock) -> None:
    for attempt in range(12):
        try:
            t_start = time.time()
            with requests.get(url, headers={"Range": f"bytes={a}-{b}"}, stream=True, timeout=(30, 60),
                              allow_redirects=True) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                pos = a
                fd = os.open(path, os.O_WRONLY)
                try:
                    for buf in r.iter_content(1 << 20):
                        os.pwrite(fd, buf, pos)
                        pos += len(buf)
                        with lock:
                            progress["bytes"] += len(buf)
                        if time.time() - t_start > 900:  # a trickling connection: start the range again
                            raise RuntimeError(f"range too slow ({(pos - a) / 1e6:.1f} MB in 900 s)")
                finally:
                    os.close(fd)
                if pos != b + 1:
                    raise RuntimeError(f"short read {pos - a} of {b - a + 1}")
                return
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1} {os.path.basename(path)} [{a}-{b}]: {e}", flush=True)
            time.sleep(5 * min(attempt + 1, 4))
    raise RuntimeError(f"failed: {path} [{a}-{b}]")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1 << 24), b""):
            h.update(buf)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("revision")
    ap.add_argument("local_dir")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    files = api_files(args.repo, args.revision)
    commit = api_sha(args.repo, args.revision)
    os.makedirs(args.local_dir, exist_ok=True)
    jobs, metas = [], {}
    lock = threading.Lock()
    progress = {"bytes": 0}
    t0 = time.time()
    for fn in files:
        url = f"{MIRROR}/{args.repo}/resolve/{args.revision}/{fn}"
        size, etag = head(url)
        path = os.path.join(args.local_dir, fn)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        done_marker = path + ".ok"
        metas[fn] = {"size": size, "etag": etag, "path": path}
        if os.path.exists(done_marker) and os.path.exists(path) and os.path.getsize(path) == size:
            continue
        with open(path + ".part", "wb") as f:
            f.truncate(size)
        for a in range(0, max(size, 1), CHUNK):
            jobs.append((url, path + ".part", a, min(size, a + CHUNK) - 1))
    total = sum(b - a + 1 for _, _, a, b in jobs)
    print(f"{args.repo}@{args.revision}: {len(files)} files, {total / 1e9:.2f} GB to fetch in {len(jobs)} ranges", flush=True)
    stop = threading.Event()

    def report():
        while not stop.wait(60):
            dt = time.time() - t0
            print(f"  {progress['bytes'] / 1e9:.2f} / {total / 1e9:.2f} GB, {progress['bytes'] / 1e6 / dt:.1f} MB/s", flush=True)

    threading.Thread(target=report, daemon=True).start()
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch_range, *j, progress, lock) for j in jobs if j[3] >= j[2]]
        for f in cf.as_completed(futs):
            f.result()
    stop.set()
    bad = []
    for fn, m in metas.items():
        p = m["path"]
        if os.path.exists(p + ".part"):
            os.replace(p + ".part", p)
        digest = sha256(p)
        m["sha256"] = digest
        if m["etag"] and len(m["etag"]) == 64 and m["etag"] != digest:
            bad.append(fn)
        else:
            open(p + ".ok", "w").write(digest + "\n")
    with open(args.local_dir.rstrip("/") + ".sha256", "w") as f:
        for fn in sorted(metas):
            f.write(f"{metas[fn]['sha256']}  ./{fn}\n")
    with open(args.local_dir.rstrip("/") + ".download.json", "w") as f:
        json.dump({"repo": args.repo, "revision": args.revision, "commit": commit, "mirror": MIRROR, "files": metas,
                   "seconds": round(time.time() - t0, 1), "bad": bad}, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s, {total / 1e6 / max(1, time.time() - t0):.1f} MB/s; sha mismatch: {bad}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
