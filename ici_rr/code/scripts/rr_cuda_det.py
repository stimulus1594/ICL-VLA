"""ici_rr M0 diagnostic: is CUDA compute bitwise deterministic and identical across GPUs? Fixed-seed bf16 / fp32
matmuls and a conv, run twice per visible GPU; prints a hash of each result.
  CUDA_VISIBLE_DEVICES=g $RC/envs/vlm/bin/python $RC/scripts/rr_cuda_det.py
"""
import hashlib, json, os, torch
torch.manual_seed(0)
a = torch.randn(4096, 4096); b = torch.randn(4096, 4096); x = torch.randn(8, 64, 128, 128); w = torch.randn(64, 64, 3, 3)
out = {"gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
for rep in range(2):
    h = []
    for dt in (torch.bfloat16, torch.float32):
        c = (a.cuda().to(dt) @ b.cuda().to(dt)).float().cpu().numpy()
        h.append(hashlib.sha256(c.tobytes()).hexdigest()[:16])
    y = torch.nn.functional.conv2d(x.cuda(), w.cuda(), padding=1).cpu().numpy()
    h.append(hashlib.sha256(y.tobytes()).hexdigest()[:16])
    out[f"rep{rep}"] = h
print(json.dumps(out))
