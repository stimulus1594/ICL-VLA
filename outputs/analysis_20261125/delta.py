import json, sys, collections, torch
from pathlib import Path
from safetensors import safe_open
ZW = Path("/high_perf_store3/users/fuhu/zero-wam")
pre = ZW / "Zero-WAM/checkpoints/zero-wam-pretrain/transformer"
models = {
    "official": ZW / "Zero-WAM/checkpoints/zero-wam-posttrain-robotwin/transformer",
    "sn8_40k": ZW / "outputs/train_singlenode/sn8_robotwin_20261119_0933/checkpoints/checkpoint_step_40000/transformer",
    "mn3_35k": ZW / "outputs/train_multinode/mn3_robotwin_t-20261119231713-z6vmp/checkpoints/checkpoint_step_35000/transformer",
}
dev = "cuda"
def index(p):
    j = json.load(open(p / "diffusion_pytorch_model.safetensors.index.json"))
    return j["weight_map"]
pre_map = index(pre)
maps = {k: index(v) for k, v in models.items()}
def group(k):
    if k.startswith("mcp_"): return "MCP/IFP heads"
    if k.startswith("blocks."):
        n = k.split(".", 2)[2]
        if ".action_to_k" in n and n.startswith("attn2"): return None  # alias of attn2.to_k
        if ".action_to_v" in n and n.startswith("attn2"): return None
        if "action_norm_k" in n and n.startswith("attn2"): return None
        return "action expert (blocks)" if "action" in n else "video backbone (blocks)"
    return "action embed/out" if "action" in k else "video embed/out"
handles = {}
def get(root, mp, k):
    f = root / mp[k]
    if f not in handles: handles[f] = safe_open(f, "pt", device=dev)
    return handles[f].get_tensor(k).float()
acc = collections.defaultdict(lambda: collections.defaultdict(float))
keys = sorted(pre_map)
for i, k in enumerate(keys):
    g = group(k)
    if g is None: continue
    w0 = get(pre, pre_map, k)
    acc[g]["w2"] += float((w0 * w0).sum())
    deltas = {}
    for m in models:
        d = get(models[m], maps[m], k) - w0
        deltas[m] = d
        acc[g][m + ".d2"] += float((d * d).sum())
    for m in ("sn8_40k", "mn3_35k"):
        acc[g][m + ".dot_off"] += float((deltas[m] * deltas["official"]).sum())
    acc[g]["sn8.dot.mn3"] += float((deltas["sn8_40k"] * deltas["mn3_35k"]).sum())
    if i % 200 == 0: print(f"{i}/{len(keys)}", flush=True)
print("\nrelative change ||W_post - W_pre|| / ||W_pre||, and cosine between update directions")
print(f"{'group':26s} {'official':>9s} {'sn8_40k':>9s} {'mn3_35k':>9s} {'cos(sn8,off)':>13s} {'cos(mn3,off)':>13s} {'cos(sn8,mn3)':>13s}")
for g, a in acc.items():
    r = {m: (a[m + '.d2'] / a['w2']) ** 0.5 for m in models}
    c1 = a["sn8_40k.dot_off"] / (a["sn8_40k.d2"] * a["official.d2"]) ** 0.5
    c2 = a["mn3_35k.dot_off"] / (a["mn3_35k.d2"] * a["official.d2"]) ** 0.5
    c3 = a["sn8.dot.mn3"] / (a["sn8_40k.d2"] * a["mn3_35k.d2"]) ** 0.5
    print(f"{g:26s} {r['official']:9.4f} {r['sn8_40k']:9.4f} {r['mn3_35k']:9.4f} {c1:13.3f} {c2:13.3f} {c3:13.3f}")
