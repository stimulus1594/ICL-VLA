"""M1: train one image translator (gx or mh source, agent or wrist camera) on the render pairs.

Training pairs: val == False only (training tasks, training demos). Reports the mean absolute pixel difference
(0-255) on the validation pairs before (2x2 area downsample / identity) and after translation, per suite.
Writes outputs/models/translators/<source>_<cam>.pt and .json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from crit import data as D
from crit.translate import MODEL_DIR, UNet, to_tensor


def load_pairs(source: str, cam: str):
    """gx: x from pairs/gx_default, y from pairs/gx_linear (same states, joined on (demo, t)); mh: pairs/mh."""
    xs, ys, val, suite = [], [], [], []
    s_of = {t: s for s in D.SUITES for t in D.task_map()[s]}
    xdir = "gx_default" if source == "gx" else "mh"
    for p in sorted(glob.glob(f"{D.CR}/.cache/pairs/{xdir}/*.npz")):
        task = os.path.basename(p)[:-4]
        z = np.load(p)
        q = np.load(p.replace("/gx_default/", "/gx_linear/")) if source == "gx" else z
        if not (np.array_equal(z["demo"], q["demo"]) and np.array_equal(z["t"], q["t"])):
            raise ValueError(f"x / y pairs do not line up for {task}")
        xs.append(z[f"x_{cam}"])
        ys.append(q[f"y_{cam}"])
        val.append(z["val"].astype(bool))
        suite += [s_of[task]] * len(z["val"])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(val), np.asarray(suite)


@torch.no_grad()
def evaluate(model, x, y, device, bs=64):
    base, out = [], []
    for i in range(0, len(x), bs):
        xb = to_tensor(x[i:i + bs], device)
        yb = to_tensor(y[i:i + bs], device)
        b = F.avg_pool2d(xb, 2) if model.in_res == 256 else xb
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(xb).float()
        base.append(((b - yb).abs().mean((1, 2, 3)) * 255).cpu().numpy())
        out.append(((o.clamp(0, 1) - yb).abs().mean((1, 2, 3)) * 255).cpu().numpy())
    return np.concatenate(base), np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["gx", "mh"], required=True)
    ap.add_argument("--cam", choices=["agent", "wrist"], required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    x, y, val, suite = load_pairs(args.source, args.cam)
    in_res = x.shape[1]
    tr = np.where(~val)[0]
    print(f"pairs {len(x)} train {len(tr)} val {val.sum()} in_res {in_res}", flush=True)
    xt = torch.from_numpy(x[tr]).to(dev)
    yt = torch.from_numpy(y[tr]).to(dev)
    model = UNet(in_res, args.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    g = torch.Generator(device="cpu").manual_seed(0)
    t0 = time.time()
    log = []
    for step in range(args.steps):
        idx = torch.randint(0, len(tr), (args.bs,), generator=g).to(dev)
        xb = xt[idx].permute(0, 3, 1, 2).float() / 255.0
        yb = yt[idx].permute(0, 3, 1, 2).float() / 255.0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = (model(xb).float() - yb).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps - 1:
            log.append({"step": step, "l1_255": float(loss) * 255, "sec": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
    model.eval()
    vi = np.where(val)[0]
    b, o = evaluate(model, x[vi], y[vi], dev)
    res = {"source": args.source, "cam": args.cam, "n_train": int(len(tr)), "n_val": int(len(vi)), "args": vars(args),
           "val_mean_abs_diff_before": float(b.mean()), "val_mean_abs_diff_after": float(o.mean()),
           "per_suite": {}, "train_log": log}
    for s in sorted(set(suite[vi])):
        m = suite[vi] == s
        res["per_suite"][s] = {"n": int(m.sum()), "before": float(b[m].mean()), "after": float(o[m].mean())}
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "in_res": in_res, "width": args.width, "args": vars(args)},
               f"{MODEL_DIR}/{args.source}_{args.cam}.pt")
    with open(f"{MODEL_DIR}/{args.source}_{args.cam}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "train_log"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
