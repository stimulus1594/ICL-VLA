#!/usr/bin/env python3
"""NCCL connectivity and bandwidth check for multi-node Zero-WAM training.

Launch on every node with ``bash scripts/launch_multinode.sh check``. It checks that all
ranks can talk to each other, then times the two collectives FSDP runs on every training
step (bf16 all-gather of parameters, fp32 reduce-scatter of gradients) and estimates the
per-step communication time for the 10.8B-parameter Zero-WAM transformer.
"""
import os
import socket
import time

import torch
import torch.distributed as dist

PARAMS = 10.79e9  # Zero-WAM transformer parameter count
SIZE_MB = int(os.environ.get("NCCL_CHECK_MB", "512"))  # full-tensor size per collective
ITERS = int(os.environ.get("NCCL_CHECK_ITERS", "20"))
# Multi-node runs fail the check when the estimated communication per training step is
# above this many seconds (compute is ~7.7 s/step), so a slow network stops the task
# before training starts.
MAX_STEP_COMM_S = float(os.environ.get("NCCL_CHECK_MAX_STEP_COMM_S", "3"))


def timed(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    rank, world = dist.get_rank(), dist.get_world_size()

    hosts = [None] * world
    dist.all_gather_object(hosts, socket.gethostname())
    total = torch.tensor([float(rank)], device="cuda")
    dist.all_reduce(total)
    ok = total.item() == world * (world - 1) / 2

    results = {}
    for name, dtype in (("all_gather bf16", torch.bfloat16),
                        ("reduce_scatter fp32", torch.float32)):
        numel = SIZE_MB * 2**20 // dtype.itemsize // world * world
        full = torch.empty(numel, dtype=dtype, device="cuda")
        shard = torch.empty(numel // world, dtype=dtype, device="cuda")
        if dtype is torch.bfloat16:
            seconds = timed(lambda: dist.all_gather_into_tensor(full, shard), ITERS)
        else:
            seconds = timed(lambda: dist.reduce_scatter_tensor(shard, full), ITERS)
        algbw = numel * dtype.itemsize / seconds / 1e9
        results[name] = (seconds, algbw, algbw * (world - 1) / world)

    multi_node = world > int(os.environ.get("LOCAL_WORLD_SIZE", world))
    failed = torch.zeros(1, device="cuda")
    if rank == 0:
        nodes = sorted(set(hosts))
        print(f"[nccl_check] world={world}, {len(nodes)} host(s): {', '.join(nodes)}")
        print(f"[nccl_check] all_reduce correctness: {'OK' if ok else 'FAILED'}")
        for name, (seconds, algbw, busbw) in results.items():
            print(f"[nccl_check] {name:20s} {SIZE_MB} MB: {seconds * 1e3:7.1f} ms, "
                  f"algbw {algbw:6.1f} GB/s, busbw {busbw:6.1f} GB/s")
        ag_bw = results["all_gather bf16"][1]
        rs_bw = results["reduce_scatter fp32"][1]
        step_comm = 2 * PARAMS * 2 / 1e9 / ag_bw + PARAMS * 4 / 1e9 / rs_bw
        print(f"[nccl_check] estimated FSDP communication per training step: {step_comm:.1f} s "
              f"(2 bf16 all-gathers + 1 fp32 reduce-scatter of {PARAMS / 1e9:.1f}B params; "
              f"compute is about 7.7 s/step and FSDP overlaps part of it)")
        if multi_node and step_comm > MAX_STEP_COMM_S:
            print(f"[nccl_check] FAILED: {step_comm:.1f} s per step exceeds "
                  f"{MAX_STEP_COMM_S:.1f} s, cross-node bandwidth is too low; check that "
                  f"NCCL uses RDMA (override with NCCL_CHECK_MAX_STEP_COMM_S)")
            failed.fill_(1)
        elif ok:
            print("[nccl_check] PASSED")
    dist.broadcast(failed, src=0)
    dist.barrier()
    dist.destroy_process_group()
    if not ok:
        raise SystemExit("all_reduce returned a wrong result")
    if failed.item():
        raise SystemExit("cross-node bandwidth too low")


if __name__ == "__main__":
    main()
