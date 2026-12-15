"""Evaluation queue (GOAL.md 5): one policy server per GPU (iv.server, all the policies the cells need), up to
--slots evaluation clients (iv.eval_main) per GPU, cells taken in the given order as slots free up; a cell whose
task_XX.json already exists is skipped; a failed cell is retried at most 2 times. Run with setsid nohup.

  python3 scripts/run_queue.py --cells <cells.json> --gpus 0,1,2,3,4,5,6,7 --slots 3 --tag m4
      --policy r1=<ckpt> --policy r2=<ckpt> --policy r3=<ckpt> --encoder <dir> --threshold <t>
      [--model_threshold r2=<t2> --model_threshold r3=<t3>]

cells.json: a list of {model, library, planner, suite, task_id, init_offset, num_trials, replan_steps, out_dir}.
Status: logs/<tag>/queue_status.json (every cell: state, attempts, GPU, seconds).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time

IV = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ici_rr/code")
MAX_ATTEMPTS = 3  # the first run and at most 2 reruns


def stop_group(pr: subprocess.Popen) -> None:
    """SIGTERM the server's whole process group (its vLLM EngineCore children too), then SIGKILL after 60 s."""
    import os
    import signal

    try:
        os.killpg(pr.pid, signal.SIGTERM)
        pr.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(pr.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    time.sleep(5)
    try:
        os.killpg(pr.pid, signal.SIGKILL)  # leftovers of the group (orphaned engine cores keep the group id)
    except ProcessLookupError:
        pass


def result_path(c: dict) -> pathlib.Path:
    return pathlib.Path(c["out_dir"]) / f"task_{int(c['task_id']):02d}.json"


def start_server(gpu: int, port: int, a, log: pathlib.Path) -> subprocess.Popen:
    cmd = ["bash", "-c",
           f"source {IV}/env.sh; export CUDA_VISIBLE_DEVICES={gpu}; cd {IV}; exec {IV}/envs/vlm/bin/python -m "
           f"iv.server --port {port} " + " ".join(f"--policy {p}" for p in a.policy)
           + (f" --encoder {a.encoder}" if a.encoder else "") + f" --threshold {a.threshold}"
           + "".join(f" --model_threshold {t}" for t in a.model_threshold)
           + f" --policy_util {a.policy_util} --planner_util {a.planner_util} --max_num_seqs {a.max_num_seqs}"]
    return subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True)


def start_client(c: dict, gpu: int, port: int, log: pathlib.Path) -> subprocess.Popen:
    args = (f"--perturb none --instruction true --render colorspace_linear --port {port} --model {c['model']} "
            f"--library {c['library']} --planner {c['planner']} --suite {c['suite']} --task_ids {c['task_id']} "
            f"--exclude '' --num_trials {c['num_trials']} --init_offset {c['init_offset']} --seed 7 "
            f"--replan_steps {c['replan_steps']} --out_dir {c['out_dir']}")
    cmd = ["bash", "-c", f"source {IV}/env_client.sh; export CUDA_VISIBLE_DEVICES={gpu} MUJOCO_EGL_DEVICE_ID={gpu}; "
                         f"cd {IV}; exec python -m iv.eval_main {args}"]
    return subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cells", required=True)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--slots", type=int, default=3)
    p.add_argument("--tag", required=True)
    p.add_argument("--policy", action="append", default=[])
    p.add_argument("--encoder", default=None)
    p.add_argument("--threshold", type=float, default=0.65)
    p.add_argument("--model_threshold", action="append", default=[], help="name=value (iv.server)")
    p.add_argument("--policy_util", type=float, default=0.14)
    p.add_argument("--planner_util", type=float, default=0.24)
    p.add_argument("--max_num_seqs", type=int, default=4)
    p.add_argument("--base_port", type=int, default=8300)
    a = p.parse_args()
    cells = json.load(open(a.cells))
    gpus = [int(g) for g in a.gpus.split(",")]
    logd = IV / "logs" / a.tag
    (logd / "cells").mkdir(parents=True, exist_ok=True)
    status = {i: {"cell": c, "state": "done" if result_path(c).exists() else "pending", "attempts": 0}
              for i, c in enumerate(cells)}
    servers = {}
    for g in gpus:
        log = logd / f"server_gpu{g}.log"
        servers[g] = (start_server(g, a.base_port + g, a, log), log)
    for g, (pr, log) in servers.items():
        for _ in range(720):
            if "[iv.wsserver] serving on" in open(log).read():
                break
            if pr.poll() is not None:
                raise SystemExit(f"server on GPU {g} exited ({pr.returncode}); see {log}")
            time.sleep(5)
        else:
            raise SystemExit(f"server on GPU {g} not ready after 1 h; see {log}")
    print(f"[queue] {len(servers)} servers ready; {sum(s['state'] == 'pending' for s in status.values())} cells to run",
          flush=True)
    running: dict[int, tuple] = {}  # cell index -> (proc, gpu, t0)

    def save():
        json.dump({str(k): v for k, v in status.items()}, open(logd / "queue_status.json", "w"), indent=1)

    while True:
        for i, (pr, g, t0) in list(running.items()):
            if pr.poll() is None:
                continue
            del running[i]
            st = status[i]
            st["seconds"] = round(time.time() - t0, 1)
            st["returncode"] = pr.returncode
            if result_path(st["cell"]).exists():
                st["state"] = "done"
            else:
                st["state"] = "failed" if st["attempts"] >= MAX_ATTEMPTS else "pending"
                claim = result_path(st["cell"]).with_suffix(".claim")
                if claim.exists():
                    claim.unlink()
            print(f"[queue] cell {i} {st['cell']['model']} {st['cell']['library']} {st['cell']['planner']} "
                  f"{st['cell']['suite']} {st['cell']['task_id']}: {st['state']} (rc {pr.returncode}, "
                  f"{st['seconds']} s, attempt {st['attempts']})", flush=True)
            save()
        busy = {g: sum(1 for (_, gg, _) in running.values() if gg == g) for g in gpus}
        for i, st in status.items():
            if st["state"] != "pending" or i in running:
                continue
            free = [g for g in gpus if busy[g] < a.slots]
            if not free:
                break
            g = min(free, key=lambda x: busy[x])
            if servers[g][0].poll() is not None:
                raise SystemExit(f"server on GPU {g} died; see {servers[g][1]}")
            st["attempts"] += 1
            st["gpu"] = g
            log = logd / "cells" / f"{i:04d}_{st['cell']['model']}_{st['cell']['library']}_{st['cell']['planner']}_" \
                                   f"{st['cell']['suite']}_{st['cell']['task_id']}.log"
            running[i] = (start_client(st["cell"], g, a.base_port + g, log), g, time.time())
            busy[g] += 1
            st["state"] = "running"
            save()
        if not running and not any(s["state"] == "pending" for s in status.values()):
            break
        time.sleep(5)
    save()
    for g, (pr, _) in servers.items():
        stop_group(pr)
    n = {k: sum(1 for s in status.values() if s["state"] == k) for k in ("done", "failed")}
    print(f"[queue] finished: {n}", flush=True)


if __name__ == "__main__":
    main()
