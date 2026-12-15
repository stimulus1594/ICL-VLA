"""Robometer-4B (robometer/Robometer-4B, arXiv:2603.02115) on done queries, data-parallel over GPUs; run in the
envs/robometer environment (Python 3.10, torch 2.8.0+cu128, the robometer package 352d160 from envs/src/robometer).

  VC_VENV=robometer source env_vlm.sh; python scripts/run_robometer.py --queries demo_gx_val_done ... --gpus 0,...,7

Input of one done query: its top frames (vc.frames, up to 8, time order) as one trajectory, the task instruction;
Robometer's own progress prompt and collator (robometer.utils.setup_utils.setup_batch_collator, is_eval=True), the
progress head and success head (robometer.evals.eval_server.compute_batch_outputs, discrete progress with 10 bins as in
its config). score = success probability of the last frame; progress = progress of the last frame (for rho, written as
the method zs_robometer@progress). The checkpoint's config.yaml names base_model_id Qwen/Qwen3-VL-4B-Instruct; a local
copy of the config points it at models/Qwen3-VL-4B-Instruct (models/Robometer-4B-local, weights symlinked).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

VA = "/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A"
SRC = f"{VA}/models/Robometer-4B"
LOCAL = f"{VA}/models/Robometer-4B-local"
BASE = f"{VA}/models/Qwen3-VL-4B-Instruct"
BATCH = 16


def prepare_local(use_unsloth: bool) -> str:
    import yaml

    os.makedirs(LOCAL, exist_ok=True)
    for fn in os.listdir(SRC):
        if fn.endswith(".ok") or fn == "config.yaml":
            continue
        dst = f"{LOCAL}/{fn}"
        if not os.path.lexists(dst):
            os.symlink(f"{SRC}/{fn}", dst)
    cfg = yaml.safe_load(open(f"{SRC}/config.yaml"))
    cfg["model"]["base_model_id"] = BASE
    cfg["model"]["use_unsloth"] = use_unsloth
    with open(f"{LOCAL}/config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)
    return LOCAL


def worker(args) -> None:
    import torch

    # 8 workers share the CPUs (frame conversion and the processor run there); torch's default of one intra-op thread
    # per core in every worker oversubscribed the 180 cores (load ~300) and cut the per-GPU rate from ~9.8 to ~2.5 q/s
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    sys.path.insert(0, f"{VA}/envs/src/robometer")
    from robometer.data.dataset_types import ProgressSample, Trajectory
    from robometer.evals.eval_server import compute_batch_outputs
    from robometer.utils.save import load_model_from_hf
    from robometer.utils.setup_utils import setup_batch_collator

    from vc import paths as P
    from vc import sources as S

    dev = torch.device("cuda")
    exp_config, tokenizer, processor, model = load_model_from_hf(model_path=LOCAL, device=dev)
    model.eval()
    collator = setup_batch_collator(processor, tokenizer, exp_config, is_eval=True)
    is_discrete = getattr(exp_config.loss, "progress_loss_type", "l2").lower() == "discrete"
    num_bins = getattr(exp_config.loss, "progress_discrete_bins", None) or exp_config.model.progress_discrete_bins
    outd = f"{P.PREDICTIONS}/zs_robometer" if not args.tag else f"{P.PREDICTIONS}/_runs/zs_robometer_{args.tag}"
    for name in args.queries:
        with open(f"{P.QUERIES}/{name}.jsonl") as f:
            qs = [json.loads(line) for line in f]
        if args.limit:
            qs = qs[::max(1, len(qs) // args.limit)][:args.limit]
        import zlib

        qs = [q for q in qs if zlib.crc32(q["episode"].encode()) % args.nshard == args.shard]
        path = f"{outd}/{name}.shard{args.shard:02d}.jsonl"
        done = set()
        if os.path.exists(path):
            done = {json.loads(l)["qid"] for l in open(path) if l.strip()}
        todo = [q for q in qs if q["qid"] not in done]
        # RBM stacks the per-frame head outputs of a batch (rbm.py _apply_heads_to_hidden_states), so one batch only
        # holds trajectories with the same number of frames (a single frame is repeated to two, below)
        by_len: dict[int, list] = {}
        for q in todo:
            by_len.setdefault(max(2, len(q["top"])), []).append(q)
        batches = [g[i:i + BATCH] for n in sorted(by_len) for g in [by_len[n]] for i in range(0, len(g), BATCH)]
        t0 = time.time()
        n_done = 0
        with open(path, "a") as f:
            for bi, b in enumerate(batches):
                samples = []
                for q in b:
                    fr = np.stack(S.read_frames(q["episode"], "top", q["top"]))
                    if len(fr) == 1:
                        fr = np.concatenate([fr, fr])
                    traj = Trajectory(frames=fr, frames_shape=tuple(fr.shape), task=q["instruction"], id=q["qid"],
                                      metadata={"subsequence_length": int(fr.shape[0])}, video_embeddings=None)
                    samples.append(ProgressSample(trajectory=traj, sample_type="progress"))
                batch = collator(samples)
                inp = batch["progress_inputs"]
                for k, v in inp.items():
                    if hasattr(v, "to"):
                        inp[k] = v.to(dev)
                with torch.no_grad():
                    res = compute_batch_outputs(model, tokenizer, inp, sample_type="progress",
                                                is_discrete_mode=is_discrete, num_bins=num_bins)
                prog = res.get("progress_pred", [])
                succ = (res.get("outputs_success") or {}).get("success_probs", [])
                for j, q in enumerate(b):
                    p = [float(x) for x in prog[j]] if j < len(prog) else []
                    s = [float(x) for x in succ[j]] if j < len(succ) else []
                    ok = bool(p) and bool(s)
                    f.write(json.dumps({"qid": q["qid"], "score": s[-1] if s else float("nan"),
                                        "progress": p[-1] if p else float("nan"), "progress_frames": p,
                                        "success_frames": s, "status": "ok" if ok else "no_output"}) + "\n")
                f.flush()
                n_done += len(b)
                if bi % 20 == 0 or bi + 1 == len(batches):
                    dt = time.time() - t0
                    print(f"{name}: {n_done}/{len(todo)} in {dt:.0f}s ({n_done / max(dt, 1e-6):.2f} q/s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", nargs="+", required=True)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--use_unsloth", type=int, default=0)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    args = ap.parse_args()
    if args.worker:
        worker(args)
        return
    from vc import paths as P

    prepare_local(bool(args.use_unsloth))
    outd = f"{P.PREDICTIONS}/zs_robometer" if not args.tag else f"{P.PREDICTIONS}/_runs/zs_robometer_{args.tag}"
    os.makedirs(outd, exist_ok=True)
    gpus = args.gpus.split(",")
    t0 = time.time()
    procs = []
    nthreads = str(max(1, min(16, (os.cpu_count() or 16) // len(gpus) - 2)))
    for i, g in enumerate(gpus):
        cmd = [sys.executable, __file__, "--worker", "--queries", *args.queries, "--shard", str(i), "--nshard",
               str(len(gpus))]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.tag:
            cmd += ["--tag", args.tag]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, OMP_NUM_THREADS=nthreads, MKL_NUM_THREADS=nthreads,
                   TF_NUM_INTRAOP_THREADS=nthreads, TF_NUM_INTEROP_THREADS="2")
        procs.append(subprocess.Popen(cmd, env=env, stdout=open(f"{outd}/worker{i:02d}.log", "a"),
                                      stderr=subprocess.STDOUT))
    rcs = [p.wait() for p in procs]
    dt = time.time() - t0
    meta = {"method": "zs_robometer", "model_dir": SRC, "local_config": LOCAL, "base": BASE, "gpus": gpus,
            "worker_rcs": rcs, "seconds": round(dt, 1), "files": {}}
    pdir = f"{P.PREDICTIONS}/zs_robometer@progress" if not args.tag else f"{outd}@progress"
    os.makedirs(pdir, exist_ok=True)
    for name in args.queries:
        rows = {}
        for i in range(len(gpus)):
            p = f"{outd}/{name}.shard{i:02d}.jsonl"
            if os.path.exists(p):
                for line in open(p):
                    if line.strip():
                        r = json.loads(line)
                        rows[r["qid"]] = r
        with open(f"{P.QUERIES}/{name}.jsonl") as f:
            qs = [json.loads(line)["qid"] for line in f]
        with open(f"{outd}/{name}.jsonl", "w") as f, open(f"{pdir}/{name}.jsonl", "w") as g:
            for qid in qs:
                if qid in rows:
                    r = rows[qid]
                    f.write(json.dumps({"qid": qid, "score": r["score"], "status": r["status"],
                                        "progress": r["progress"]}) + "\n")
                    g.write(json.dumps({"qid": qid, "score": r["progress"], "status": r["status"]}) + "\n")
        meta["files"][name] = {"queries": len(qs), "scored": sum(1 for q in qs if q in rows)}
    with open(f"{outd}/run_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
