"""Class-independent center, offset and height estimation from a fixed RGB camera."""

from __future__ import annotations

import numpy as np
import torch
from protocol import require
from torch import nn
from torch.nn import functional as F

X0, Y0, S, STEP = 72, 64, 128, 4
SEEDS = (20041, 20042, 20043)
STEPS = 1800


def block(i, o, k=3, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, stride, padding=(k // 2) * dilation, dilation=dilation, bias=False),
        nn.GroupNorm(4, o),
        nn.SiLU(),
    )


class Centers(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(block(6, 24, 5, 2), block(24, 24), block(24, 40, 3, 2), block(40, 40))
        self.deep = nn.Sequential(block(40, 48), block(48, 48, dilation=2), block(48, 48, dilation=3))
        self.head = nn.Sequential(block(88, 48), nn.Conv2d(48, 4, 1))

    def forward(self, x):
        q = self.stem(x)
        return self.head(torch.cat([q, self.deep(q)], 1))


def crop(rgb):
    require(rgb.dtype == np.uint8 and rgb.shape[-3:] == (224, 224, 3), "scene RGB")
    return rgb[..., Y0 : Y0 + S, X0 : X0 + S, :].copy()


def canonical(z, bg, augment=False):
    d = (z.float() - bg) / 90.0
    if augment:
        shape = (len(z), 1, 1, 1)
        mono = d.mean(-1, keepdim=True)
        keep = (torch.rand(shape, device=z.device) > 0.3).float()
        d = mono + keep * (d - mono)
        d = d * (0.70 + torch.rand(shape, device=z.device) * 0.60) + 0.013 * torch.randn_like(d)
        if torch.rand(()) < 0.5:
            d = d[..., torch.randperm(3, device=z.device)]
    return torch.cat([d, d.abs()], -1).permute(0, 3, 1, 2).contiguous()


def basis(uv, h):
    u, v = (uv[..., 0] - 0.5) * 4, (uv[..., 1] - 0.5) * 4
    z = (h - 0.04) * 16
    return np.stack(
        [np.ones_like(z), u, v, z, u * v, u * u, v * v, u * z, v * z, v * v * v, u * v * v], axis=-1
    )


def calibration(uv, xyz):
    f = basis(uv.astype(float), xyz[..., 2].astype(float)).reshape(-1, 11)
    coefs = np.linalg.lstsq(f, xyz[..., :2].reshape(-1, 2), rcond=None)[0]
    require(np.isfinite(coefs).all(), "bad geometry")
    return coefs.astype("f")


def labels(uv, xyz):
    xy = (uv * 224 - [X0, Y0]) / STEP
    require(((xy > 0) & (xy < S / STEP)).all(), "outside training window")
    grid = np.arange(S // STEP) + 0.5
    d = xy[:, None, None, :, :] - np.stack(np.meshgrid(grid, grid), -1)[None, :, :, None, :]
    sq = (d * d).sum(-1)
    n = sq.argmin(-1)
    delta = np.take_along_axis(d, n[..., None, None], axis=3)[:, :, :, 0, :]
    height = xyz[np.arange(len(uv))[:, None, None], n, 2]
    return (
        np.concatenate(
            [np.exp(-sq.min(-1)[..., None] / (2 * 0.76**2)), delta, ((height - 0.04) * 25)[..., None]],
            axis=-1,
        )
        .transpose(0, 3, 1, 2)
        .astype("f")
    )


def loss(logits, y):
    h = y[:, 0]
    p = torch.sigmoid(logits[:, 0])
    loc = (((p - h) ** 2) * (1 + 7 * h)).mean() * 20.0
    w = h.square()
    smooth = F.smooth_l1_loss(logits[:, 1:], y[:, 1:], reduction="none", beta=0.25)
    err = (w * (smooth[:, 0] + smooth[:, 1] + 1.8 * smooth[:, 2])).sum() / w.sum().clamp_min(1.0)
    return loc + err


def peaks(y, coefs):
    # Keep distinct local maxima; never average the positions of two different objects.
    import cv2

    prob = 1 / (1 + np.exp(-np.clip(y[0], -30, 30)))
    ids = np.where((prob >= cv2.dilate(prob, np.ones((3, 3), "f"))) & (prob > 0.13))
    pos = list(zip(*ids))
    if not pos:
        pos = [np.unravel_index(prob.argmax(), prob.shape)]
    pts = []
    for r, c in sorted(pos, key=lambda rc: -prob[rc]):
        u = X0 + STEP * (c + 0.5 + np.clip(y[1, r, c], -1, 1))
        v = Y0 + STEP * (r + 0.5 + np.clip(y[2, r, c], -1, 1))
        if any((u - a[0]) ** 2 + (v - a[1]) ** 2 < 7.5**2 for a in pts):
            continue
        pts.append([u, v, np.clip(0.04 + y[3, r, c] / 25.0, 0.001, 0.115), prob[r, c]])
        if len(pts) >= 10:
            break
    q = np.asarray(pts, "f")
    uv = q[:, :2] / 224.0
    xy = basis(uv, q[:, 2]) @ coefs
    return {"uv": uv, "xyz": np.column_stack([xy, q[:, 2]]), "confidence": q[:, 3]}


def validate(pred, coefs, truth):
    from scipy.optimize import linear_sum_assignment

    diff = []
    total = near = guesses = 0
    for y, xyz in zip(pred, truth, strict=True):
        p = peaks(y, coefs)["xyz"]
        dist = np.linalg.norm(xyz[:, None, :2] - p[None, :, :2], axis=-1)
        a, b = linear_sum_assignment(dist)
        d = np.abs(xyz[a] - p[b])
        both = (np.linalg.norm(d[:, :2], axis=-1) < 0.02) & (d[:, 2] < 0.015)
        near += int(both.sum())
        diff.extend(d)
        total += len(xyz)
        guesses += len(p)
    delta = np.stack(diff)
    return {
        "recall": near / total,
        "precision": near / guesses,
        "xy_cm": float(np.median(np.linalg.norm(delta[:, :2], axis=1)) * 100),
        "z_cm": float(np.median(delta[:, 2]) * 100),
        "objects": total,
        "predictions": guesses,
    }


def save_params(net, bg, coefs):
    return dict(
        **{k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}, bg=bg, coefs=coefs
    )


class Detector:
    def __init__(self, p):
        self.net = Centers()
        self.net.load_state_dict({k: torch.from_numpy(p[k]) for k in self.net.state_dict()}, strict=True)
        self.net.eval()
        self.bg = torch.from_numpy(p["bg"])
        self.coefs = p["coefs"]

    @torch.inference_mode()
    def predict(self, rgb):
        top = torch.from_numpy(crop(rgb))
        return self.net(canonical(top, self.bg)).numpy()

    def __call__(self, rgb):
        return peaks(self.predict(rgb[None])[0], self.coefs)


def fit(data, device, notify, seed=SEEDS[0], steps=STEPS, batch=24):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    val = data["val"]
    rgb = crop(data["top"])
    bg = np.median(rgb[~val], axis=0).astype("f")
    coefs = calibration(data["uv"][~val], data["xyz"][~val])
    tensor = lambda a: torch.as_tensor(a, device=device)
    x = tensor(rgb[~val])
    b = tensor(bg)
    y = tensor(labels(data["uv"][~val], data["xyz"][~val]))
    xv = tensor(rgb[val])
    net = Centers().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    best = None
    weights = None
    history = []
    for i in range(1, steps + 1):
        idx = tensor(rng.integers(len(x), size=batch))
        opt.zero_grad(set_to_none=True)
        z = net(canonical(x[idx], b, True))
        v = loss(z, y[idx])
        v.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()
        if i in (1, steps) or i % 100 == 0:
            net.eval()
            with torch.inference_mode():
                pred = torch.cat([net(canonical(xx, b)) for xx in xv.split(24)]).cpu().numpy()
            stats = validate(pred, coefs, data["xyz"][val])
            score = 2 * stats["recall"] * stats["precision"] / max(stats["recall"] + stats["precision"], 1e-7)
            row = dict(step=i, loss=float(v.detach().cpu()), f1=score, **stats)
            require(np.isfinite(list(row.values())).all(), "divergence")
            history.append(row)
            if best is None or row["f1"] > best["f1"]:
                best = row
                weights = save_params(net, bg, coefs)
            notify(row)
            net.train()
    return weights, {"seed": seed, "steps": steps, "best": best, "history": history}
