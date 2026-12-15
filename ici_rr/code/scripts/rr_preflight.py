"""ici_rr preflight before one group's run_queue.py (ici_rr/GOAL.md 3.3). Checks:
  1. ports 8400-8407: no socket of /proc/net/tcp{,6} on them is listening or connected;
  2. the 8 GPUs: every compute process nvidia-smi lists belongs to the container's keep-alive (the process group of
     keep_gpu_alive_8gpu.py); no VLLM::EngineCore, iv.server, iv.eval_main or run_queue.py process is alive;
  3. the tag is new: neither logs/<tag>/ nor logs/<tag>.log exists;
  4. none of the group's out_dirs holds a task_XX.json yet.
Prints a JSON record (also written to --out); exit 1 if a check fails.

  python3 scripts/rr_preflight.py --group b0 --tag rr_b0 --out outputs/m1/preflight_rr_b0.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

RC = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ici_rr/code")
PORTS = range(8400, 8408)
TCP_STATES = {"01": "ESTABLISHED", "06": "TIME_WAIT", "0A": "LISTEN", "08": "CLOSE_WAIT"}


def port_sockets() -> list[dict]:
    out = []
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = open(f).read().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            lp = int(parts[1].rsplit(":", 1)[1], 16)
            rp = int(parts[2].rsplit(":", 1)[1], 16)
            if lp in PORTS or rp in PORTS:
                out.append({"table": f, "local_port": lp, "remote_port": rp,
                            "state": TCP_STATES.get(parts[3], parts[3])})
    return out


def procs() -> dict[int, dict]:
    res = {}
    for x in os.listdir("/proc"):
        if not x.isdigit():
            continue
        try:
            s = open(f"/proc/{x}/stat").read()
            cmd = open(f"/proc/{x}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
            comm = open(f"/proc/{x}/comm").read().strip()
        except OSError:
            continue
        f = s[s.rfind(")") + 2:].split()
        res[int(x)] = {"pgid": int(f[2]), "sid": int(f[3]), "cmd": cmd, "comm": comm}
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    rec = {"time_utc": time.strftime("%F %T", time.gmtime()), "host": os.uname().nodename, "group": a.group,
           "tag": a.tag, "checks": {}}
    # 1. ports
    socks = port_sockets()
    rec["port_sockets"] = socks
    rec["checks"]["ports 8400-8407 free"] = not any(s["state"] in ("LISTEN", "ESTABLISHED") for s in socks)
    # 2. GPUs
    pr = procs()
    keep = {v["pgid"] for v in pr.values() if "keep_gpu_alive_8gpu.py" in v["cmd"]}
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,gpu_bus_id,used_memory",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    apps = []
    for line in q.strip().splitlines():
        pid, name, bus, mem = [x.strip() for x in line.split(",")]
        info = pr.get(int(pid))
        apps.append({"pid": int(pid), "name": name, "bus": bus, "mib": mem,
                     "keep_alive": bool(info and info["pgid"] in keep)})
    g = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True).stdout
    rec["gpus"] = [dict(zip(("index", "memory_used_mib", "util_pct"), [x.strip() for x in line.split(",")]))
                   for line in g.strip().splitlines()]
    rec["compute_apps"] = apps
    rec["keep_alive_pgids"] = sorted(keep)
    rec["checks"]["8 GPUs"] = len(rec["gpus"]) == 8
    rec["checks"]["no compute process but the keep-alive"] = all(x["keep_alive"] for x in apps)
    stale = [{"pid": k, "comm": v["comm"], "cmd": v["cmd"][:120]} for k, v in pr.items()
             if k != os.getpid() and ("EngineCore" in v["comm"] or "EngineCore" in v["cmd"] or "iv.server" in v["cmd"]
                                      or "iv.eval_main" in v["cmd"] or "scripts/run_queue.py" in v["cmd"])]
    rec["stale_processes"] = stale
    rec["checks"]["no vLLM / iv / run_queue process alive"] = not stale
    # 3. tag
    rec["checks"]["new tag"] = not (RC / "logs" / a.tag).exists() and not (RC / "logs" / f"{a.tag}.log").exists()
    # 4. out_dirs
    cells = json.load(open(RC / "outputs" / "cells" / f"{a.group}.json"))
    done = [str(pathlib.Path(c["out_dir"]) / f"task_{int(c['task_id']):02d}.json") for c in cells
            if (pathlib.Path(c["out_dir"]) / f"task_{int(c['task_id']):02d}.json").exists()]
    rec["existing_results"] = done
    rec["checks"]["no result of the group yet"] = not done
    rec["ok"] = all(rec["checks"].values())
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(rec, open(a.out, "w"), indent=1)
    print(json.dumps(rec, indent=1))
    sys.exit(0 if rec["ok"] else 1)


if __name__ == "__main__":
    main()
