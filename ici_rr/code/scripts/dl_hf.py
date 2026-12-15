"""Parallel ranged download of one model repository from hf-mirror at a pinned revision (GOAL.md section 2).

The SSH tunnel behind HTTPS_PROXY gives each connection only ~0.1-0.2 MB/s, so large files are fetched in 32 MB
ranges by many threads and written at their offsets into <file>.part. Finished ranges are logged in
<file>.part.done so an interrupted run resumes. A partial file left by a sequential downloader (curl -C -) is
reused: its complete leading ranges count as done. Every LFS file is checked against the sha256 the mirror
reports; sha256 of every file goes to <dir>/SHA256SUMS. No token is used.

  python dl_hf.py <repo> <revision> <local_dir> [--workers 64] [--include PREFIX ...]

ici_vla changes (copied from vlm_critic/B/code/scripts/dl_hf.py): --include keeps only the files whose path equals or
starts with one of the given prefixes (ankgoyal/vla0-libero: config.yaml, dataset_stats.pkl, model_last/); the files
left out are listed in DOWNLOAD.json under "skipped".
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
import urllib.request

MIRROR = "https://hf-mirror.com"
CHUNK = 32 * 1024 * 1024
# ici_vla: hf-mirror's Cloudflare front answers urllib's default User-Agent (Python-urllib) with 403 on
# /api/resolve-cache (the redirect target of small, non-LFS files); curl's User-Agent is accepted.
UA = {"User-Agent": "curl/7.68.0"}
_opener = urllib.request.build_opener()
_opener.addheaders = [("User-Agent", UA["User-Agent"])]
urllib.request.install_opener(_opener)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def resolve(url: str) -> str:
    """Final download URL (the mirror answers LFS files with a 302 to a signed CDN URL)."""
    opener = urllib.request.build_opener(NoRedirect)
    opener.addheaders = [("User-Agent", UA["User-Agent"])]
    try:
        with opener.open(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            return url
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            loc = e.headers["location"]
            return loc if loc.startswith("http") else MIRROR + loc
        raise


def fetch_range(url_box: dict, src: str, path: str, a: int, b: int, prog: dict, lock: threading.Lock) -> int:
    for attempt in range(12):
        try:
            req = urllib.request.Request(url_box["url"], headers={"Range": f"bytes={a}-{b}", **UA})
            pos = a
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status}")
                fd = os.open(path, os.O_WRONLY)
                try:
                    while True:
                        buf = r.read(1 << 20)
                        if not buf:
                            break
                        os.pwrite(fd, buf, pos)
                        pos += len(buf)
                        with lock:
                            prog["bytes"] += len(buf)
                finally:
                    os.close(fd)
            if pos != b + 1:
                raise RuntimeError(f"short read {pos - a} of {b - a + 1}")
            return a
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1} {os.path.basename(path)} [{a}-{b}]: {str(e)[:160]}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
            if attempt % 3 == 2:  # signed URL may have expired
                try:
                    url_box["url"] = resolve(src)
                except Exception:  # noqa: BLE001
                    pass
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
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--include", nargs="*", default=None)
    args = ap.parse_args()
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    out = args.local_dir.rstrip("/")
    os.makedirs(out, exist_ok=True)
    meta = get_json(f"{MIRROR}/api/models/{args.repo}/revision/{args.revision}?blobs=true")
    json.dump(meta, open(os.path.join(out, ".hub_meta.json"), "w"), indent=1)
    files = {s["rfilename"]: {"size": s.get("size"), "sha256": (s.get("lfs") or {}).get("sha256")}
             for s in meta["siblings"] if s["rfilename"] != ".gitattributes"}
    skipped = []
    if args.include:
        keep = {fn: m for fn, m in files.items() if any(fn == p or fn.startswith(p) for p in args.include)}
        skipped = sorted(set(files) - set(keep))
        files = keep
    lock = threading.Lock()
    prog = {"bytes": 0}
    jobs = []
    t0 = time.time()
    for fn, m in sorted(files.items()):
        path = os.path.join(out, fn)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        size = m["size"]
        if os.path.exists(path) and not os.path.exists(path + ".part") and os.path.getsize(path) == size \
                and (not m["sha256"] or os.path.exists(path + ".ok")):
            continue
        src = f"{MIRROR}/{args.repo}/resolve/{args.revision}/{fn}"
        part, done_log = path + ".part", path + ".part.done"
        done = set()
        if not os.path.exists(part):
            if os.path.exists(path):  # partial sequential download: keep its complete leading ranges
                have = os.path.getsize(path)
                os.replace(path, part)
                with open(done_log, "w") as f:
                    for a in range(0, (min(have, size) // CHUNK) * CHUNK, CHUNK):
                        f.write(f"{a}\n")
            else:
                open(part, "wb").close()
            with open(part, "r+b") as f:
                f.truncate(size)
        if os.path.exists(done_log):
            done = {int(x) for x in open(done_log).read().split()}
        box = {"url": resolve(src) if size > CHUNK else src}
        for a in range(0, max(size, 1), CHUNK):
            if a not in done and size > 0:
                jobs.append((box, src, part, a, min(size, a + CHUNK) - 1, done_log))
    total = sum(b - a + 1 for _, _, _, a, b, _ in jobs)
    print(f"{args.repo}@{args.revision}: {len(files)} files, {total / 1e9:.2f} GB to fetch in {len(jobs)} ranges",
          flush=True)
    stop = threading.Event()

    def report() -> None:
        while not stop.wait(60):
            dt = time.time() - t0
            print(f"  {time.strftime('%H:%M:%S', time.gmtime())} {prog['bytes'] / 1e9:.2f} / {total / 1e9:.2f} GB,"
                  f" {prog['bytes'] / 1e6 / dt:.2f} MB/s", flush=True)

    threading.Thread(target=report, daemon=True).start()
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch_range, box, src, part, a, b, prog, lock): done_log
                for box, src, part, a, b, done_log in jobs}
        for f in cf.as_completed(futs):
            a = f.result()
            with lock, open(futs[f], "a") as g:
                g.write(f"{a}\n")
    stop.set()
    bad = []
    for fn, m in sorted(files.items()):
        path = os.path.join(out, fn)
        if os.path.exists(path + ".part"):
            os.replace(path + ".part", path)
            if os.path.exists(path + ".part.done"):
                os.remove(path + ".part.done")
        got = os.path.getsize(path)
        digest = sha256(path)
        if got != m["size"] or (m["sha256"] and digest != m["sha256"]):
            bad.append(fn)
        elif m["sha256"]:
            open(path + ".ok", "w").write(digest + "\n")
        m["sha256_local"] = digest
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for fn in sorted(files):
            f.write(f"{files[fn]['sha256_local']}  {fn}\n")
    with open(os.path.join(out, "DOWNLOAD.json"), "w") as f:
        json.dump({"repo": args.repo, "revision": args.revision, "mirror": MIRROR, "files": files,
                   "seconds": round(time.time() - t0, 1), "bad": bad,
                   "include": args.include, "skipped": skipped,
                   "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s; size/sha mismatch: {bad}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
