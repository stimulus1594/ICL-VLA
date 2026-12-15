"""Throughput and memory of server + client pairs (GOAL.md 5, 8 M1). One GPU: one iv.server with the M4 layout
(three policy engines, the planner and the RD-Encoder), then 1, 2 and 3 concurrent evaluation clients.

  python3 scripts/throughput.py --gpu 0 --policy_ckpt <4B dir> --encoder <dir> --out outputs/m1/throughput.json

The policies are the untrained Qwen3-VL-4B-Instruct (r1 = r2 = r3 = the base checkpoint), so the server is started
with --min_new_tokens 684 (the mean target length, data/text_lengths.json) to generate as many tokens as a trained
policy would; its actions are meaningless and every trial runs to the suite's step limit (220 for libero_spatial),
i.e. the worst case of 9 queries per trial. Clients run the R3 cell (train library, VLM planner) on libero_spatial
tasks 0-2 (2 trials each). Records the server's memory before the clients, the GPU memory every 5 s while they run,
and the per-query timings the server reports (generation, planner, retrieval, total) and the clients' seconds per
trial.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import time

IV = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ici_vla")


def gpu_mem(gpu: int) -> int:
    r = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return int(r.stdout.strip())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--policy_ckpt", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clients", default="1,2,3")
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--port", type=int, default=8390)
    a = p.parse_args()
    logd = IV / "logs" / "m1" / "throughput"
    logd.mkdir(parents=True, exist_ok=True)
    g = a.gpu
    base_mem = gpu_mem(g)
    pol = " ".join(f"--policy {n}={a.policy_ckpt}" for n in ("r1", "r2", "r3"))
    srv_log = logd / "server.log"
    srv = subprocess.Popen(["bash", "-c", f"source {IV}/env.sh; export CUDA_VISIBLE_DEVICES={g}; cd {IV}; exec "
                                          f"{IV}/envs/vlm/bin/python -m iv.server --port {a.port} {pol} --encoder "
                                          f"{a.encoder} --threshold 0.65 --min_new_tokens 684"],
                           stdout=open(srv_log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while "[iv.wsserver] serving on" not in open(srv_log).read():
        if srv.poll() is not None:
            raise SystemExit(f"server exited; see {srv_log}")
        time.sleep(5)
    res = {"gpu": g, "server_start_seconds": round(time.time() - t0, 1), "gpu_mem_before_mib": base_mem,
           "server_mem_mib": gpu_mem(g), "runs": {}}
    print(f"server ready in {res['server_start_seconds']} s, {res['server_mem_mib']} MiB", flush=True)
    for n in [int(x) for x in a.clients.split(",")]:
        out_root = IV / ".cache" / "tmp" / "throughput" / f"n{n}"
        procs = []
        t1 = time.time()
        for i in range(n):
            od = out_root / f"c{i}"
            args = (f"--perturb none --instruction true --render colorspace_linear --port {a.port} --model r3 "
                    f"--library train --planner vlm --suite libero_spatial --task_ids {i} --exclude '' "
                    f"--num_trials {a.trials} --init_offset 0 --seed 7 --replan_steps 25 --out_dir {od} --video 0")
            procs.append(subprocess.Popen(
                ["bash", "-c", f"source {IV}/env_client.sh; export CUDA_VISIBLE_DEVICES={g} MUJOCO_EGL_DEVICE_ID={g};"
                               f" cd {IV}; exec python -m iv.eval_main {args}"],
                stdout=open(logd / f"client_n{n}_{i}.log", "w"), stderr=subprocess.STDOUT))
        mem = []
        while any(pr.poll() is None for pr in procs):
            mem.append(gpu_mem(g))
            time.sleep(5)
        wall = time.time() - t1
        q, trials = [], []
        for i in range(n):
            f = out_root / f"c{i}" / f"task_{i:02d}.json"
            r = json.load(open(f))
            for tr in r["trials"]:
                trials.append({"seconds": tr["seconds"], "steps": tr["steps"], "queries": tr["num_inferences"]})
                for x in tr["retrieval"] or []:
                    q.append({k: x.get(k) for k in ("gen_seconds", "plan_seconds", "retrieve_seconds", "total_seconds",
                                                     "n_tokens", "prompt_tokens", "retrieved_now")})
        mean = lambda k: sum(x[k] for x in q) / len(q)  # noqa: E731
        res["runs"][str(n)] = {"clients": n, "wall_seconds": round(wall, 1), "trials": trials, "n_queries": len(q),
                               "query_gen_mean": mean("gen_seconds"), "query_plan_mean": mean("plan_seconds"),
                               "query_retrieve_mean": mean("retrieve_seconds"),
                               "query_total_mean": mean("total_seconds"),
                               "tokens_mean": mean("n_tokens"), "prompt_tokens_mean": mean("prompt_tokens"),
                               "trial_seconds_mean": sum(t["seconds"] for t in trials) / len(trials),
                               "gpu_mem_max_mib": max(mem) if mem else None}
        print(f"{n} clients: {json.dumps(res['runs'][str(n)])[:400]}", flush=True)
    import os
    import signal

    os.killpg(srv.pid, signal.SIGTERM)
    time.sleep(30)
    try:
        os.killpg(srv.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
