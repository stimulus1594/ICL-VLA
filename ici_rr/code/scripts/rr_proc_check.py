"""ici_rr /proc check (ici_rr/GOAL.md 6): every process of one group's run, collected by the session id of
run_queue.py (its clients) and the process group of every server it started (vLLM's renamed EngineCore children
included), plus all their descendants. Per process: the paths of /proc/<pid>/fd (with the open flags of
/proc/<pid>/fdinfo/<fd>) and of /proc/<pid>/maps (with the permissions). Violations:
  - any path under the old shared dir or under ~/.cache/huggingface/lerobot;
  - a path under $IV0 opened for writing (flags & 3 is 1 or 2), or mapped rw-s.
Paths under ~/.cache (any) and $IV0 paths opened read-only are counted, not violations.

  python3 scripts/rr_proc_check.py --queue_pid <pid> [--samples 6 --interval 10] [--out <json>]
  python3 scripts/rr_proc_check.py --selftest        # dry run on a fake process tree (planted violations)
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

RC = "/high_perf_store3/users/fuhu/zero-wam/ici_rr/code"
IV0 = "/high_perf_store3/users/fuhu/zero-wam/ici_vla"
OLD = "/high_perf_store3/users/fuhu/shared"
LEROBOT = "/high_perf_store3/users/fuhu/.cache/huggingface/lerobot"
HOMECACHE = "/high_perf_store3/users/fuhu/.cache"


def stat_of(pid: int) -> tuple[int, int, int] | None:
    """(ppid, pgid, sid)"""
    try:
        s = open(f"/proc/{pid}/stat").read()
    except OSError:
        return None
    f = s[s.rfind(")") + 2:].split()
    return int(f[1]), int(f[2]), int(f[3])


def all_procs() -> dict[int, tuple[int, int, int]]:
    out = {}
    for x in os.listdir("/proc"):
        if x.isdigit():
            st = stat_of(int(x))
            if st:
                out[int(x)] = st
    return out


def collect(queue_pid: int) -> dict[int, str]:
    """pid -> how it was found."""
    procs = all_procs()
    if queue_pid not in procs:
        raise SystemExit(f"run_queue pid {queue_pid} is not running")
    sid = procs[queue_pid][2]
    found = {p: "session of run_queue" for p, (_, _, s) in procs.items() if s == sid}
    leaders = [p for p, (pp, pg, _) in procs.items() if pp == queue_pid and pg == p]
    for p, (_, pg, _) in procs.items():
        if pg in leaders and p not in found:
            found[p] = f"process group {pg} (server)"
    changed = True
    while changed:  # descendants that left the session / group
        changed = False
        for p, (pp, _, _) in procs.items():
            if pp in found and p not in found:
                found[p] = f"descendant of {pp}"
                changed = True
    found.pop(os.getpid(), None)
    return found


def under(path: str, root: str) -> bool:
    return path == root or path.startswith(root + "/")


def scan(pid: int, iv0: str, old: str, lerobot: str) -> dict:
    rec = {"cmd": "", "fds": 0, "maps": 0, "iv0_read_only": set(), "violations": [], "home_cache": set()}
    try:
        rec["cmd"] = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")[:120]
        rec["comm"] = open(f"/proc/{pid}/comm").read().strip()
    except OSError:
        return rec
    try:
        fds = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        fds = []
    for fd in fds:
        try:
            path = os.readlink(f"/proc/{pid}/fd/{fd}")
            flags = next(int(line.split()[1], 8) for line in open(f"/proc/{pid}/fdinfo/{fd}")
                         if line.startswith("flags:"))
        except (OSError, StopIteration):
            continue
        if not path.startswith("/"):
            continue
        rec["fds"] += 1
        acc = flags & 3
        if under(path, old) or under(path, lerobot):
            rec["violations"].append({"kind": "old dir / lerobot cache (fd)", "path": path, "flags": oct(flags)})
        if under(path, HOMECACHE):
            rec["home_cache"].add(path)
        if under(path, iv0):
            if acc in (1, 2):
                rec["violations"].append({"kind": "write-mode fd under $IV0", "path": path, "flags": oct(flags)})
            else:
                rec["iv0_read_only"].add(path)
    try:
        maps = open(f"/proc/{pid}/maps").read().splitlines()
    except OSError:
        maps = []
    for line in maps:
        parts = line.split(None, 5)
        if len(parts) < 6 or not parts[5].startswith("/"):
            continue
        perms, path = parts[1], parts[5].replace(" (deleted)", "")
        rec["maps"] += 1
        if under(path, old) or under(path, lerobot):
            rec["violations"].append({"kind": "old dir / lerobot cache (map)", "path": path, "perms": perms})
        if under(path, HOMECACHE):
            rec["home_cache"].add(path)
        if under(path, iv0):
            if perms.startswith("rw") and perms[3] == "s":
                rec["violations"].append({"kind": "rw-s map under $IV0", "path": path, "perms": perms})
            else:
                rec["iv0_read_only"].add(path)
    return rec


def check(queue_pid: int, samples: int, interval: float, iv0: str = IV0, old: str = OLD,
          lerobot: str = LEROBOT) -> dict:
    per = {}
    t0 = time.strftime("%F %T", time.gmtime())
    for i in range(samples):
        found = collect(queue_pid)
        for p, how in found.items():
            r = scan(p, iv0, old, lerobot)
            a = per.setdefault(p, {"how": how, "cmd": r["cmd"], "comm": r.get("comm", ""), "samples": 0,
                                   "max_fds": 0, "max_maps": 0, "iv0_read_only": set(), "violations": [],
                                   "home_cache": set()})
            a["samples"] += 1
            a["max_fds"] = max(a["max_fds"], r["fds"])
            a["max_maps"] = max(a["max_maps"], r["maps"])
            a["iv0_read_only"] |= r["iv0_read_only"]
            a["home_cache"] |= r["home_cache"]
            for v in r["violations"]:
                if v not in a["violations"]:
                    a["violations"].append(v)
        if i + 1 < samples:
            time.sleep(interval)
    procs = []
    for p, a in sorted(per.items()):
        procs.append({"pid": p, "how": a["how"], "comm": a["comm"], "cmd": a["cmd"], "samples": a["samples"],
                      "max_fds": a["max_fds"], "max_maps": a["max_maps"],
                      "n_iv0_read_only_paths": len(a["iv0_read_only"]),
                      "iv0_read_only_examples": sorted(a["iv0_read_only"])[:5],
                      "n_home_cache_paths": len(a["home_cache"]), "violations": a["violations"]})
    nv = sum(len(p["violations"]) for p in procs)
    return {"time_utc_start": t0, "time_utc_end": time.strftime("%F %T", time.gmtime()), "queue_pid": queue_pid,
            "samples": samples, "interval_s": interval, "prefixes": {"iv0": iv0, "old": old, "lerobot": lerobot},
            "n_processes": len(procs),
            "n_engine_core": sum(1 for p in procs if "EngineCore" in p["comm"] or "EngineCore" in p["cmd"]),
            "n_violations": nv, "n_home_cache_paths": sum(p["n_home_cache_paths"] for p in procs),
            "ok": nv == 0, "processes": procs}


FAKE_CHILD = r'''
import mmap, os, sys, time, subprocess
role, d = sys.argv[1], sys.argv[2]
keep = []
if role == "queue":
    keep.append(open(os.path.join(d, "iv0", "ro.txt")))                      # read only: fine
    keep.append(open(sys.argv[3]))                                           # a real $IV0 file, read only: fine
    s = subprocess.Popen([sys.executable, __file__, "server", d], start_new_session=True)
    c = subprocess.Popen([sys.executable, __file__, "client", d])
    time.sleep(60)
elif role == "server":
    keep.append(open(os.path.join(d, "iv0", "w.txt"), "w"))                  # violation: write
    f = open(os.path.join(d, "iv0", "m.bin"), "r+b"); keep.append(f)         # violation: read-write fd
    keep.append(mmap.mmap(f.fileno(), 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE))  # violation: rw-s
    subprocess.Popen([sys.executable, __file__, "engine", d])                # same process group
    time.sleep(60)
elif role == "engine":
    keep.append(open(os.path.join(d, "old", "x.txt")))                       # violation: old dir
    time.sleep(60)
else:  # client
    keep.append(open(os.path.join(d, "out.txt"), "w"))                       # write outside $IV0: fine
    f = open(os.path.join(d, "iv0", "m2.bin"), "rb"); keep.append(f)
    keep.append(mmap.mmap(f.fileno(), 4096, mmap.MAP_SHARED, mmap.PROT_READ))  # r--s: fine
    time.sleep(60)
'''


def selftest(out: str | None) -> dict:
    d = pathlib.Path(RC) / ".cache" / "tmp" / "proc_selftest"
    (d / "iv0").mkdir(parents=True, exist_ok=True)
    (d / "old").mkdir(parents=True, exist_ok=True)
    for n in ("ro.txt", "w.txt"):
        (d / "iv0" / n).write_text("x\n")
    (d / "old" / "x.txt").write_text("x\n")
    for n in ("m.bin", "m2.bin"):
        (d / "iv0" / n).write_bytes(b"\0" * 4096)
    script = d / "fake_tree.py"
    script.write_text(FAKE_CHILD)
    real_ro = str(pathlib.Path(RC) / "data" / "stats.json")  # resolves to $IV0/data/stats.json
    q = subprocess.Popen([sys.executable, str(script), "queue", str(d), real_ro], start_new_session=True)
    time.sleep(8)
    planted = check(q.pid, 2, 2.0, iv0=str(d / "iv0"), old=str(d / "old"), lerobot=LEROBOT)
    real = check(q.pid, 1, 0.0)
    for pr in planted["processes"]:  # the fake queue's group and the fake server's group
        try:
            os.killpg(all_procs().get(pr["pid"], (0, pr["pid"], 0))[1], 15)
        except OSError:
            pass
    kinds = sorted(v["kind"] for p in planted["processes"] for v in p["violations"])
    expect = sorted(["write-mode fd under $IV0", "write-mode fd under $IV0", "rw-s map under $IV0",
                     "old dir / lerobot cache (fd)"])
    res = {"planted_check": planted, "real_prefix_check": real, "found_kinds": kinds, "expected_kinds": expect,
           "n_processes_found": planted["n_processes"],
           "real_iv0_read_only_seen": any(real_ro.replace(RC + "/data", IV0 + "/data") in x
                                          for p in real["processes"] for x in p["iv0_read_only_examples"]),
           "pass": kinds == expect and planted["n_processes"] == 4 and real["ok"]}
    if out:
        json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("planted_check", "real_prefix_check")}, indent=1))
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--queue_pid", type=int)
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--interval", type=float, default=10.0)
    p.add_argument("--out", default=None)
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        r = selftest(a.out)
        sys.exit(0 if r["pass"] else 1)
    r = check(a.queue_pid, a.samples, a.interval)
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "processes"}, indent=1))
    for pr in r["processes"]:
        print(f"  pid {pr['pid']} [{pr['how']}] {pr['comm']}: fds {pr['max_fds']}, maps {pr['max_maps']}, "
              f"$IV0 read-only paths {pr['n_iv0_read_only_paths']}, ~/.cache paths {pr['n_home_cache_paths']}, "
              f"violations {len(pr['violations'])}")
    sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
