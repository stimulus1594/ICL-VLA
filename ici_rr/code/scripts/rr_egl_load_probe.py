"""ici_rr diagnostic after the b0 blank-image failures: hold GPU memory (and optionally run matmuls) on one GPU while
render probes run on it. Environment env.sh ($RC/envs/vlm/bin/python).
  CUDA_VISIBLE_DEVICES=g python scripts/rr_egl_load_probe.py <seconds> <GiB> <busy 0|1>
"""
import sys, time, torch
sec, gib, busy = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
hold = torch.empty(int(gib * 2**30), dtype=torch.uint8, device="cuda")
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
print(f"holding {gib} GiB, busy {busy}", flush=True)
t0 = time.time()
while time.time() - t0 < sec:
    if busy:
        for _ in range(20):
            a = (a @ a).clamp_(-1, 1)
        torch.cuda.synchronize()
    else:
        time.sleep(0.5)
print("done", flush=True)
