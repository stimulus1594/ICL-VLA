"""M2 driver: runs scripts/run_loss.py for every (run, step) of nec.registry on the given GPUs, one job per GPU at a
time; first the short CF / B0 jobs (so that the analysis can be checked on real files early), then the rest longest
first; a failed job is restarted once (run_loss resumes from its partial file). Status in
logs/m2/driver_status.json, one log per job in logs/m2/<run>_<step>.log. Does not import jax.

  setsid nohup python necessity/scripts/m2_driver.py --gpus 0,1,2,3,4,5,6,7 >> necessity/logs/m2/driver.log 2>&1 < /dev/null &
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, "/high_perf_store3/users/fuhu/zero-wam/necessity/lib")
from nec.registry import NE, RUNS  # noqa: E402

# relative cost per checkpoint: query-key rows x (instruction settings) x (context expert: Gemma 2B ~2.2x MLP-4096)
COST = {"cf_a": 2.2, "cf_b": 2.2, "cf_a2": 1.0, "cf_a2_demo_siglip": 1.1, "cf_a2_full": 1.0, "b0": 0.7,
        "vid_a": 2.0, "vid_a_ds": 2.2, "vid_a_robot": 2.0, "vid_b": 4.4, "vid_b_ds": 4.6, "vid_b_robot": 4.4}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--runs", default=",".join(RUNS))
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--poll", type=float, default=30.0)
    args = p.parse_args()
    logdir = pathlib.Path(NE, "logs/m2")
    logdir.mkdir(parents=True, exist_ok=True)
    jobs = [(k, s) for k in args.runs.split(",") for s in RUNS[k].steps]
    first = {"b0", "cf_a2", "cf_a2_demo_siglip", "cf_a2_full"}
    jobs.sort(key=lambda j: (RUNS[j[0]].config not in first, -COST[RUNS[j[0]].config], j[1]))
    pending = [j for j in jobs if not pathlib.Path(RUNS[j[0]].loss_file(j[1])).exists()]
    status = {f"{k}_{s}": {"state": "done (existing)"} for k, s in jobs if (k, s) not in pending}
    free = [int(g) for g in args.gpus.split(",")]
    running: dict[int, tuple] = {}
    attempts: dict[tuple, int] = {}

    def save():
        pathlib.Path(logdir, "driver_status.json").write_text(json.dumps(
            {"time_utc": time.strftime("%F %T", time.gmtime()), "pending": [f"{k}_{s}" for k, s in pending],
             "running": {str(g): f"{k}_{s}" for g, (k, s, _, _) in running.items()}, "jobs": status}, indent=1))

    print(f"{time.strftime('%F %T', time.gmtime())} {len(pending)} jobs on GPUs {free}", flush=True)
    while pending or running:
        for g, (k, s, proc, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del running[g]
            free.append(g)
            name = f"{k}_{s}"
            ok = rc == 0 and pathlib.Path(RUNS[k].loss_file(s)).exists()
            status[name].update(state="done" if ok else f"exit {rc}", minutes=round((time.time() - t0) / 60, 1),
                                end_utc=time.strftime("%F %T", time.gmtime()))
            print(f"{time.strftime('%F %T', time.gmtime())} {name} on GPU {g}: {status[name]['state']} "
                  f"after {status[name]['minutes']} min", flush=True)
            if not ok and attempts[(k, s)] < 2 and rc != 2:  # exit 2: a start-of-job check failed, do not retry
                pending.insert(0, (k, s))
        while pending and free:
            k, s = pending.pop(0)
            g = free.pop(0)
            r = RUNS[k]
            attempts[(k, s)] = attempts.get((k, s), 0) + 1
            log = logdir / f"{k}_{s}.log"
            cmd = (f"source {r.env} && cd {NE} && CUDA_VISIBLE_DEVICES={g} exec python scripts/run_loss.py "
                   f"--run {k} --steps {s} --batch {args.batch}")
            with open(log, "a") as f:
                f.write(f"\n### {time.strftime('%F %T', time.gmtime())} attempt {attempts[(k, s)]} GPU {g}: {cmd}\n")
                f.flush()
                proc = subprocess.Popen(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            running[g] = (k, s, proc, time.time())
            status[f"{k}_{s}"] = {"state": "running", "gpu": g, "attempt": attempts[(k, s)],
                                  "start_utc": time.strftime("%F %T", time.gmtime()), "log": str(log)}
            print(f"{time.strftime('%F %T', time.gmtime())} start {k}_{s} on GPU {g} (attempt {attempts[(k, s)]})",
                  flush=True)
        save()
        time.sleep(args.poll)
    save()
    print(f"{time.strftime('%F %T', time.gmtime())} all jobs finished: "
          f"{sum(v['state'].startswith('done') for v in status.values())}/{len(status)} done", flush=True)


if __name__ == "__main__":
    main()
