"""Watch the files that matching processes have open (GOAL.md section 2: no process opens a file of the old shared
directory). Polls /proc/<pid>/maps (mapped files: shared libraries, memory-mapped arrays) and /proc/<pid>/fd (open
file descriptors, with the write flag from /proc/<pid>/fdinfo) of every process whose command line matches --pattern,
until --duration seconds have passed or (with --until_gone) no matching process has been seen for --grace seconds after
at least one was seen. Writes the union of the paths, per process, to --out (JSON) and prints the hits under the
forbidden prefixes.

  python scripts/proc_watch.py --pattern 'contextflow.render_check' --out logs/m0/proc_render.json --until_gone
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import time

FORBIDDEN = ("/high_perf_store3/users/fuhu/shared", "/high_perf_store3/users/fuhu/.cache/huggingface/lerobot")
CI = "/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval"  # copied from ctx_index/scripts/proc_watch.py, root changed


def cmdline(pid: str) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return ""


def parents() -> dict[str, str]:
    """pid -> parent pid of every process."""
    out = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/stat") as f:
                out[pid] = f.read().rsplit(")", 1)[1].split()[1]
        except (OSError, IndexError):
            pass
    return out


def files_of(pid: str) -> tuple[set[str], set[str], set[str]]:
    mapped, opened, written = set(), set(), set()
    try:
        with open(f"/proc/{pid}/maps") as f:
            for line in f:
                parts = line.split(None, 5)
                if len(parts) == 6 and parts[5].startswith("/"):
                    mapped.add(parts[5].strip().replace(" (deleted)", ""))
    except OSError:
        pass
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                target = os.readlink(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            if not target.startswith("/"):
                continue
            opened.add(target)
            try:
                with open(f"/proc/{pid}/fdinfo/{fd}") as f:
                    flags = next((int(l.split()[1], 8) for l in f if l.startswith("flags:")), 0)
                if flags & (os.O_WRONLY | os.O_RDWR):
                    written.add(target)
            except (OSError, StopIteration, ValueError):
                pass
    except OSError:
        pass
    return mapped, opened, written


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pattern", required=True, help="regular expression on the command line")
    p.add_argument("--out", required=True)
    p.add_argument("--duration", type=float, default=3600.0)
    p.add_argument("--interval", type=float, default=0.5)
    p.add_argument("--until_gone", action="store_true")
    p.add_argument("--grace", type=float, default=20.0)
    p.add_argument("--children", action="store_true", help="also every descendant of a matching process (data workers)")
    args = p.parse_args()
    pat = re.compile(args.pattern)
    me = str(os.getpid())
    procs: dict[str, dict] = {}
    t0 = time.time()
    last_seen = None
    while time.time() - t0 < args.duration:
        seen = False
        pids = [p for p in os.listdir("/proc") if p.isdigit() and p != me]
        match = {p for p in pids if (lambda cl: cl and "proc_watch.py" not in cl and pat.search(cl))(cmdline(p))}
        if args.children:
            par = parents()
            for p in pids:
                q, hops = par.get(p), 0
                while q and q not in ("0", "1") and hops < 50:
                    if q in match:
                        match.add(p)
                        break
                    q, hops = par.get(q), hops + 1
        for pid in sorted(match):
            cl = cmdline(pid)
            if not cl:
                continue
            seen = True
            m, o, w = files_of(pid)
            r = procs.setdefault(pid, {"cmdline": cl[:500], "mapped": set(), "opened": set(), "written": set(),
                                       "first_seen": time.time() - t0})
            r["mapped"] |= m
            r["opened"] |= o
            r["written"] |= w
            r["last_seen"] = time.time() - t0
        if seen:
            last_seen = time.time()
        elif args.until_gone and last_seen is not None and time.time() - last_seen > args.grace:
            break
        time.sleep(args.interval)
    all_paths = set().union(*[r["mapped"] | r["opened"] for r in procs.values()]) if procs else set()
    hits = sorted(x for x in all_paths if x.startswith(FORBIDDEN))
    written = set().union(*[r["written"] for r in procs.values()]) if procs else set()
    written_outside = sorted(x for x in written if not x.startswith(CI) and not x.startswith(("/dev/", "/proc/")))
    res = {"host": socket.gethostname(), "pattern": args.pattern, "seconds": round(time.time() - t0, 1),
           "num_processes": len(procs), "forbidden_prefixes": list(FORBIDDEN), "forbidden_hits": hits,
           "written_outside_psr": written_outside, "num_paths": len(all_paths),
           "processes": {pid: {k: (sorted(v) if isinstance(v, set) else v) for k, v in r.items()}
                         for pid, r in procs.items()}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{len(procs)} processes, {len(all_paths)} paths, forbidden hits: {hits}, "
          f"written outside PSR: {written_outside}", flush=True)


if __name__ == "__main__":
    main()
