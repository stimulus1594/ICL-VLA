"""M0 check that the CUDA 12.8 build of torch runs on this machine's driver (535): device query, bf16 matmul
throughput, a Triton kernel, torch.compile and SDPA on every visible GPU. Prints one JSON line per GPU.

  python scripts/gpu_check.py
"""

from __future__ import annotations

import json
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _add(x, y, o, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < n
    tl.store(o + i, tl.load(x + i, mask=m) + tl.load(y + i, mask=m), mask=m)


def check(dev: int) -> dict:
    torch.cuda.set_device(dev)
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        a @ a
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(20):
        a @ a
    torch.cuda.synchronize()
    tflops = 20 * 2 * 8192 ** 3 / (time.time() - t) / 1e12
    x, y = torch.randn(10000, device="cuda"), torch.randn(10000, device="cuda")
    o = torch.empty_like(x)
    _add[(10,)](x, y, o, 10000, B=1024)
    f = torch.compile(lambda z: torch.nn.functional.gelu(z) * 2 + 1)
    q = torch.randn(2, 8, 1024, 128, device="cuda", dtype=torch.bfloat16)
    s = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
    free, total = torch.cuda.mem_get_info()
    return {"gpu": dev, "name": torch.cuda.get_device_name(dev), "total_mib": total // 2 ** 20,
            "free_mib": free // 2 ** 20, "bf16_matmul_tflops": round(tflops, 1),
            "triton_ok": bool(torch.allclose(o, x + y)),
            "compile_ok": bool(torch.allclose(f(x), torch.nn.functional.gelu(x) * 2 + 1, atol=1e-5)),
            "sdpa_ok": bool(torch.isfinite(s).all())}


def main() -> None:
    print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                      "triton": triton.__version__, "devices": torch.cuda.device_count()}))
    for d in range(torch.cuda.device_count()):
        print(json.dumps(check(d)), flush=True)


if __name__ == "__main__":
    main()
