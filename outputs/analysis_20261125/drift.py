import json, collections, torch
from pathlib import Path
from safetensors import safe_open
ZW = Path("/high_perf_store3/users/fuhu/zero-wam")
pre = ZW / "Zero-WAM/checkpoints/zero-wam-pretrain/transformer"
off = ZW / "Zero-WAM/checkpoints/zero-wam-posttrain-robotwin/transformer"
SN8 = ZW / "outputs/train_singlenode/sn8_robotwin_20261119_0933/checkpoints"
MN3 = ZW / "outputs/train_multinode/mn3_robotwin_t-20261119231713-z6vmp/checkpoints"
ckpts = [("sn8", s, SN8 / f"checkpoint_step_{s}/transformer") for s in (1000, 2000, 5000, 10000, 20000)] + \
        [("mn3", s, MN3 / f"checkpoint_step_{s}/transformer") for s in (1000, 2000, 5000, 10000, 17000)]
dev = "cuda"
idx = lambda p: json.load(open(p / "diffusion_pytorch_model.safetensors.index.json"))["weight_map"]
pre_map, off_map = idx(pre), idx(off)
def keep(k):
    if not k.startswith("blocks."): return False
    n = k.split(".", 2)[2]
    return not (n.startswith("attn2.action_to_k") or n.startswith("attn2.action_to_v") or n.startswith("attn2.action_norm_k"))
keys = [k for k in sorted(pre_map) if keep(k)]
H = {}
def get(root, mp, k):
    f = root / mp[k]
    if f not in H: H[f] = safe_open(f, "pt", device=dev)
    return H[f].get_tensor(k).float()
w2 = 0.0; o2 = 0.0
# cache official delta norm once
for k in keys:
    w0 = get(pre, pre_map, k); d = get(off, off_map, k) - w0
    w2 += float((w0 * w0).sum()); o2 += float((d * d).sum())
print(f"backbone blocks (video+action experts): official rel change {(o2 / w2) ** 0.5:.4f}")
for run, step, path in ckpts:
    mp = idx(path); d2 = dot = 0.0
    for k in keys:
        w0 = get(pre, pre_map, k); d = get(path, mp, k) - w0; do = get(off, off_map, k) - w0
        d2 += float((d * d).sum()); dot += float((d * do).sum())
    H.clear()
    print(f"{run} step {step:6d}: rel change {(d2 / w2) ** 0.5:.4f}   cos with official delta {dot / (d2 * o2) ** 0.5:.3f}", flush=True)
