"""Score one candidate at a time from cross-image similarities, without object names or pixel indices."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from protocol import require
from torch import nn
from torch.nn import functional as F

DIM = 192
FRAMES = 8
STEPS = 1700
RGB = 27
FEATURES = DIM + RGB + 3


@lru_cache(maxsize=1)
def project():
    return (np.random.default_rng(6053).standard_normal((1152, DIM)) / np.sqrt(DIM)).astype("f")


def colors(frames):
    # Local chromatic histograms retain details smaller than the backbone patch stride.
    n = len(frames)
    a = (
        frames.reshape(n, 16, 14, 16, 14, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n * 256, 196, 3).astype("f")
        / 255.0
    )
    mean = a.mean(1)
    # Index by luminance and two opponent components; adjacent pixels are pooled, not named.
    v = np.stack(
        [a.mean(-1), 0.5 + 1.9 * (a[:, :, 0] - a[:, :, 1]), 0.5 + 1.9 * (a[:, :, 1] - a[:, :, 2])], -1
    )
    ids = (v * 3).astype(np.int32).clip(0, 2) @ np.array([9, 3, 1])
    hist = np.bincount((np.arange(len(a))[:, None] * RGB + ids).ravel(), minlength=len(a) * RGB)
    return np.column_stack([np.sqrt(hist.reshape(len(a), RGB) / 196.0), mean]).astype("f").reshape(n, 256, -1)


def encode(model, frames):
    require(frames.shape[1:] == (224, 224, 3) and frames.dtype == np.uint8, "RGB")
    return compress(model.vision(frames), frames)


def compress(z, frames):
    z = z.reshape(-1, 256, 1152)
    # Identical frozen transform for the scene and the support. No optimization of the encoder.
    z = (z - z.mean(1, keepdims=True)) @ project()
    z /= np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1.0e-6)
    return np.concatenate([z, colors(frames)], -1).astype(np.float16)


def window(frames, span, refine):
    require(frames.dtype == np.uint8 and frames.shape == (16, 224, 224, 3), "video")
    lo, hi = span
    require(0 <= lo < hi <= 1, "predicted span")
    base = np.rint(np.linspace(lo * 15, hi * 15, FRAMES)).astype(int)
    if not refine or (lo == 0 and hi == 1):
        return base
    # Detect a reset *from RGB*. No fixed cut, source tag or knowledge of the number of clips.
    delta = np.abs(np.diff(frames.astype("f"), axis=0)).mean((1, 2, 3))

    def edge(v):
        borders = np.arange(1, 16)
        candidates = (borders >= 3) & (borders <= 13) & (np.abs(borders - v * 16) <= 4.8)
        if not candidates.any():
            return None
        d = delta * (1 - 0.18 * np.abs(borders - v * 16) / 4.8)
        i = int(np.where(candidates, d, -1).argmax())
        if delta[i] < max(1.0, 1.65 * float(np.median(delta))) or delta[i] < 1.15 * max(
            delta[i - 1], delta[i + 1]
        ):
            return None
        return i + 1

    a = edge(lo) if lo > 0 else None
    b = edge(hi) if hi < 1 else None
    if a is None and b is None:
        return base
    left = a if a is not None else base[0]
    right = b - 1 if b is not None else base[-1]
    if right - left < 2:
        return base
    return np.rint(np.linspace(left, right, FRAMES)).astype(int)


def similarity(scene, uv, video):
    # [B, P, F], [B, K, 2], [B, 8, P, F] -> [B, K, temporal channels, H, W].
    n, k = uv.shape[:2]
    grid = (torch.arange(16, device=scene.device, dtype=scene.dtype) + 0.5) / 16
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    dist = ((uv[:, :, None, :] - torch.stack([xx, yy], -1).reshape(1, 1, 256, 2)) * 16).square().sum(-1)
    weight = torch.softmax(-dist / (2 * 0.66**2), dim=-1)
    q = weight @ scene

    def affinity(l, r):
        a = F.normalize(q[..., l:r], dim=-1)
        b = F.normalize(video[..., l:r], dim=-1)
        return (a @ b.flatten(1, 2).transpose(1, 2)).reshape(n, k, FRAMES, 256)

    sem = affinity(0, DIM)
    chroma = affinity(DIM, DIM + RGB)
    # Candidate colors against all support patches in every frame.
    color = q[..., None, None, -3:] - video[:, None, :, :, -3:]
    rgb = torch.exp(-color.square().sum(-1) * 36.0)
    change = torch.linalg.vector_norm(video[..., -3:] - video[:, :1, ..., -3:], dim=-1)
    jump = torch.linalg.vector_norm(
        video[..., -3:] - torch.cat([video[:, :1, ..., -3:], video[:, :-1, ..., -3:]], 1), dim=-1
    )
    features = [
        sem * 4,
        (sem - sem[:, :, :1]) * 3,
        (chroma - 0.45) * 2,
        rgb,
        change[:, None].expand_as(sem) * 3,
        jump[:, None].expand_as(sem) * 3,
        (sem - sem.mean(1, keepdim=True)) * 4,
        (chroma - chroma.mean(1, keepdim=True)) * 2,
    ]
    return torch.cat(features, dim=2).reshape(n, k, 8 * FRAMES, 16, 16)


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(64, 48, 1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.GroupNorm(4, 48),
            nn.SiLU(),
            nn.Conv2d(48, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, z):
        b, k = z.shape[:2]
        votes = self.net(z.flatten(0, 1)).reshape(b, k, -1)
        return torch.logsumexp(votes, dim=-1)


def baseline(z):
    # Parameter-free alternative: foreground evidence early, then a loss of support at that location.
    t = z[:, :, :8]
    support = t[:, :, :2].mean(2)
    drop = (support - t[:, :, -2:].mean(2)).clamp_min(0)
    return ((support + 0.3 * z[:, :, 16:18].mean(2)) * drop).flatten(2).amax(-1)


class Reader:
    def __init__(self, params):
        self.net = Scorer()
        self.net.load_state_dict({k: torch.from_numpy(params[k]) for k in self.net.state_dict()}, strict=True)
        self.net.eval()

    @torch.inference_mode()
    def rank(self, features):
        return self.net(features)[0].numpy()


def fit(data, bank, device, notify, seed, steps=STEPS, batch=24):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Scorer().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0012, weight_decay=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00005)

    def tensor(z):
        return torch.as_tensor(z, device=device)

    scene = tensor(data["tokens"])
    uv = tensor(data["uv"])
    videos = tensor(bank["tokens"])
    pool = {}
    for v in (False, True):
        for dom in range(2):
            for target in np.unique(data["ids"]):
                q = np.flatnonzero((bank["val"] == v) & (bank["source"] == dom) & (bank["target"] == target))
                require(len(q) > 0, "video coverage")
                pool[v, dom, int(target)] = q

    def examples(v):
        # Each training example compares one video with all six shuffled objects from another layout.
        if v:
            a, b, d, e = np.indices((int(data["val"].sum()), 6, 2, 2)).reshape(4, -1)
            ids = np.flatnonzero(data["val"])[a]
            r = np.random.default_rng(1088)
        else:
            r = rng
            ids = r.choice(np.flatnonzero(~data["val"]), size=batch)
            b = r.integers(6, size=batch)
            d = np.arange(batch) % 2
            e = r.integers(4, size=batch)
        key = data["ids"][ids, b]
        ix = [r.choice(pool[v, int(j), int(y)]) for j, y in zip(d, key, strict=True)]
        t = np.array(
            [
                [0, 1, 3, 4, 6, 7, 9, 10],
                [0, 2, 4, 6, 9, 11, 13, 15],
                [0, 1, 2, 3, 4, 5, 6, 7],
                [0, 1, 2, 4, 5, 7, 8, 9],
            ]
        )[e]
        return tuple(tensor(x) for x in (ids, b, d, e, np.array(ix), t))

    def features(rows, training):
        idx, goal, domain, kind, support, ts = rows
        u = uv[idx]
        if training:
            u = u + 0.007 * torch.randn_like(u)
        f = similarity(scene[idx].float(), u, videos[support[:, None], ts].float())
        return f, goal, domain, kind

    valid = examples(True)
    # Fixed validation features. Only camera-level source strata enter the selection metric.
    with torch.no_grad():
        held = [features(tuple(z[i : i + 48] for z in valid), False) for i in range(0, len(valid[0]), 48)]

    def validate(step, loss):
        net.eval()
        with torch.inference_mode():
            hits = torch.cat([net(x).argmax(1) == y for x, y, _, _ in held])
            simple = torch.cat([baseline(x).argmax(1) == y for x, y, _, _ in held])
        _, _, domain, kind, _, _ = valid
        result = {
            "step": step,
            "loss": float(loss.detach().cpu()),
            "simple": float(simple.float().mean().cpu()),
        }
        for i, src in enumerate(("human", "robot")):
            for h, video in enumerate(("prefix", "full")):
                result[src + "_" + video] = float(hits[(domain == i) & (kind == h)].float().mean().cpu())
        net.train()
        return result

    best = None
    weights = None
    history = []
    for i in range(1, steps + 1):
        x, y, _, _ = features(examples(False), True)
        pred = net(x)
        loss = F.cross_entropy(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()
        if i in (1, steps) or i % 100 == 0:
            v = validate(i, loss)
            v["score"] = min(v["human_prefix"], v["robot_prefix"]) + 0.15 * (
                v["human_full"] + v["robot_full"]
            )
            require(np.isfinite(list(v.values())).all(), "reader divergence")
            history.append(v)
            if best is None or v["score"] > best["score"]:
                best = v
                weights = {k: t.detach().cpu().numpy().copy() for k, t in net.state_dict().items()}
            notify(v)
    return weights, {"seed": seed, "steps": steps, "best": best, "history": history}
