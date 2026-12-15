"""Run evaluation cells (scripts/eval_cell.sh) from a queue file, at most --per_gpu processes per GPU, only on the GPUs
that passed the M0 render check (logs/m0/egl_good_gpus.txt).

The queue file holds one cell id per line (lib/cells.py); it is re-read every --poll seconds, so cells can be added or
moved forward while the driver runs. The next cell to start is the first line that has no result file, is not running
and has not used up its --tries. A cell whose process exited without a result gets its stale claim removed and is
started again later (at most --tries times in all). The driver ends when the file contains a line "#end" and every cell
above it has a result or no tries left. One driver at a time: logs/driver.lock holds the pid.

  setsid nohup python -m driver --queue logs/queue.txt >> logs/driver.log 2>&1 < /dev/null &
"""

from __future__ import annotations

import argparse
import os
import pathlib
import socket
import subprocess
import sys
import time

import cells as C

LL = C.LL


def ts() -> str:
    return time.strftime("%F %T", time.gmtime())


def log(msg: str) -> None:
    print(f"{ts()} {msg}", flush=True)


def read_queue(path: pathlib.Path) -> tuple[list[str], bool]:
    out, end = [], False
    for line in path.read_text().splitlines():
        line = line.strip()
        if line == "#end":
            end = True
            break
        if line and not line.startswith("#") and line not in out:
            out.append(line)
    return out, end


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--queue", required=True)
    p.add_argument("--per_gpu", type=int, default=3)
    p.add_argument("--gpus", default=None, help="default: logs/m0/egl_good_gpus.txt")
    p.add_argument("--tries", type=int, default=3)
    p.add_argument("--poll", type=float, default=15.0)
    p.add_argument("--log_dir", default=str(LL / "logs/eval"))
    a = p.parse_args(argv)
    queue = pathlib.Path(a.queue)
    lock = LL / "logs/driver.lock"
    if lock.exists():
        pid = int(lock.read_text().split()[0])
        if pid_alive(pid):
            sys.exit(f"another driver runs (pid {pid}, {lock})")
    lock.write_text(f"{os.getpid()} {socket.gethostname()} {ts()}\n")
    gpus = (a.gpus or (LL / "logs/m0/egl_good_gpus.txt").read_text()).split()
    slots = {(g, s): None for s in range(a.per_gpu) for g in gpus}
    tries: dict[str, int] = {}
    running: dict[str, subprocess.Popen] = {}
    log(f"driver start: queue {queue}, GPUs {gpus}, {a.per_gpu} per GPU, {a.tries} tries, "
        f"libero_latent {C_version()}")
    try:
        while True:
            cells, end = read_queue(queue)
            # reap finished processes
            for key, pr in list(slots.items()):
                if pr is not None and pr[1].poll() is not None:
                    cell, proc = pr
                    ok = C.result_path(cell).exists()
                    log(f"{cell} exited {proc.returncode} on GPU {key[0]} slot {key[1]}: "
                        f"{'result written' if ok else 'NO RESULT'}")
                    slots[key] = None
                    running.pop(cell, None)
            todo = [c for c in cells if not C.result_path(c).exists() and c not in running
                    and tries.get(c, 0) < a.tries]
            free = [k for k, v in sorted(slots.items(), key=lambda kv: (kv[0][1], kv[0][0])) if v is None]
            while todo and free:
                cell, key = todo.pop(0), free.pop(0)
                claim = C.result_path(cell).with_suffix(".claim")
                claim.unlink(missing_ok=True)  # no process of this driver runs the cell
                tries[cell] = tries.get(cell, 0) + 1
                proc = subprocess.Popen(["bash", str(LL / "scripts/eval_cell.sh"), cell, key[0], a.log_dir],
                                        stdin=subprocess.DEVNULL)
                slots[key] = (cell, proc)
                running[cell] = proc
                log(f"{cell} -> GPU {key[0]} slot {key[1]} (pid {proc.pid}, try {tries[cell]})")
                time.sleep(2)
            if end and not running and not todo:
                missing = [c for c in cells if not C.result_path(c).exists()]
                log(f"driver end: {len(cells) - len(missing)}/{len(cells)} cells have results"
                    + (f"; without result after {a.tries} tries: {missing}" if missing else ""))
                break
            time.sleep(a.poll)
    finally:
        if lock.exists() and lock.read_text().split()[0] == str(os.getpid()):
            lock.unlink()


def C_version() -> str:
    import multi_attempt as M

    return M.VERSION


if __name__ == "__main__":
    main()
