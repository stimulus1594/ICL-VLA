"""Small networks on frozen SigLIP features.

Critic:  f(o_t, a_{t:t+H}, g) = s * <phi(o_t, a), psi(g)> with L2-normalized phi, psi and a learned scale s.
  phi input: agent + wrist features (2 x 1152), optional 11-d proprio (ee pos, rotation as 6-d, gripper; masked when
             missing), action chunk H x 7 (replaced by zeros plus a 'no action' flag with probability p_drop during
             training, so that the critic can also be read out without actions).
  psi input: agent + wrist features of one goal frame.
  value head: V(o_t, a, g) in (-1, 1) from phi's trunk and psi(g)'s trunk; trained on gamma^(T-1-t) * r_T.
ProgressRegressor: same phi trunk + goal trunk -> progress in [0, 1] (baseline).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D_IMG = 2 * 1152
D_STATE = 11


def mlp(din, dh, dout, n=3, drop=0.0):
    layers = [nn.LayerNorm(din), nn.Linear(din, dh), nn.GELU()]
    for _ in range(n - 2):
        layers += [nn.LayerNorm(dh), nn.Dropout(drop), nn.Linear(dh, dh), nn.GELU()]
    layers += [nn.LayerNorm(dh), nn.Linear(dh, dout)]
    return nn.Sequential(*layers)


def state_features(state: torch.Tensor) -> torch.Tensor:
    """[b, 8] (pos 3, axis-angle 3, gripper 2) -> [b, 11] (pos, first two rotation-matrix columns, gripper). The
    axis-angle of openpi / robosuite can exceed pi and wrap, the rotation matrix is continuous."""
    pos, aa, grip = state[:, :3], state[:, 3:6], state[:, 6:8]
    ang = aa.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = aa / ang
    K = torch.zeros(state.shape[0], 3, 3, device=state.device, dtype=state.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(ang)[..., None], torch.cos(ang)[..., None]
    R = torch.eye(3, device=state.device, dtype=state.dtype)[None] + s * K + (1 - c) * (K @ K)
    return torch.cat([pos, R[:, :, 0], R[:, :, 1], grip * 10.0], dim=-1)


def action_features(chunk: torch.Tensor, kind: str) -> torch.Tensor:
    """[b, H, 7] -> flat features. 'raw': the chunk; 'stats': the chunk plus its first differences and per-dimension
    statistics (mean |difference|, standard deviation), which expose jitter and frozen dimensions directly."""
    b = chunk.shape[0]
    if kind == "raw":
        return chunk.reshape(b, -1)
    d = chunk[:, 1:] - chunk[:, :-1]
    return torch.cat([chunk.reshape(b, -1), d.reshape(b, -1), d.abs().mean(1) * 10.0, chunk.std(1) * 10.0], -1)


def action_dim(H: int, kind: str) -> int:
    return H * 7 if kind == "raw" else H * 7 + (H - 1) * 7 + 14


class Trunk(nn.Module):
    """phi's trunk: (images, state, action chunk) -> hidden."""

    def __init__(self, H: int, dh: int, use_state: bool, use_action: bool = True, drop: float = 0.0,
                 act_feats: str = "raw"):
        super().__init__()
        self.H, self.use_state, self.use_action, self.act_feats = H, use_state, use_action, act_feats
        self.img = nn.Sequential(nn.LayerNorm(D_IMG), nn.Linear(D_IMG, dh), nn.GELU())
        din = dh
        if use_state:
            self.st = nn.Sequential(nn.Linear(D_STATE + 1, 128), nn.GELU())
            din += 128
        if use_action:
            if act_feats == "raw":  # layout of the first runs (state dicts stay loadable)
                self.ac = nn.Sequential(nn.Linear(H * 7 + 1, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
            else:
                self.ac = nn.Sequential(nn.Linear(action_dim(H, act_feats) + 1, 256), nn.GELU(), nn.Dropout(drop),
                                        nn.Linear(256, 256), nn.GELU())
            din += 256
        self.body = mlp(din, dh, dh, n=3, drop=drop)

    def forward(self, img, state=None, has_state=None, chunk=None, no_action=None):
        h = [self.img(img)]
        if self.use_state:
            m = has_state.float()[:, None]
            h.append(self.st(torch.cat([state_features(state) * m, m], -1)))
        if self.use_action:
            b = img.shape[0]
            a = action_features(chunk, self.act_feats)
            na = torch.zeros(b, 1, device=img.device) if no_action is None else no_action.float()[:, None]
            h.append(self.ac(torch.cat([a * (1 - na), na], -1)))
        return self.body(torch.cat(h, -1))


class Critic(nn.Module):
    def __init__(self, H=16, d=256, dh=1024, use_state=False, value_head=True, drop=0.0, init_scale=10.0,
                 act_feats="raw"):
        super().__init__()
        self.H = H
        self.trunk = Trunk(H, dh, use_state, True, drop, act_feats)
        self.phi_out = nn.Sequential(nn.GELU(), nn.Linear(dh, d))
        self.goal = mlp(D_IMG, dh, dh, n=3, drop=drop)
        self.psi_out = nn.Sequential(nn.GELU(), nn.Linear(dh, d))
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))
        self.value_head = (nn.Sequential(nn.LayerNorm(2 * dh), nn.Linear(2 * dh, 512), nn.GELU(), nn.Linear(512, 1))
                           if value_head else None)

    def phi(self, img, state, has_state, chunk, no_action=None):
        h = self.trunk(img, state, has_state, chunk, no_action)
        return h, F.normalize(self.phi_out(h), dim=-1)

    def psi(self, g):
        hg = self.goal(g)
        return hg, F.normalize(self.psi_out(hg), dim=-1)

    def scale(self):
        return self.log_scale.clamp(max=math.log(100.0)).exp()

    def f(self, zphi, zpsi):
        """Pairwise logits [b_phi, b_psi]."""
        return self.scale() * zphi @ zpsi.T

    def f_pair(self, zphi, zpsi):
        """Elementwise logits [b]."""
        return self.scale() * (zphi * zpsi).sum(-1)

    def value(self, h, hg):
        return torch.tanh(self.value_head(torch.cat([h, hg], -1)).squeeze(-1))


class TiedCritic(nn.Module):
    """Variant with one image embedding E shared by phi and psi, initialised close to a random orthogonal projection
    of the SigLIP features (so f starts out as their cosine similarity) plus a zero-initialised residual MLP; the action
    chunk enters phi as a zero-initialised additive term: phi = normalize(E(o) + A(a)), psi = normalize(E(g))."""

    def __init__(self, H=16, d=256, dh=1024, use_state=False, value_head=True, drop=0.0, init_scale=10.0,
                 act_feats="raw"):
        super().__init__()
        self.H, self.act_feats = H, act_feats
        self.norm = nn.LayerNorm(D_IMG)
        self.proj = nn.Linear(D_IMG, d, bias=False)
        nn.init.orthogonal_(self.proj.weight)
        self.res = nn.Sequential(nn.Linear(D_IMG, dh), nn.GELU(), nn.Dropout(drop), nn.Linear(dh, d))
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)
        self.ac = nn.Sequential(nn.Linear(action_dim(H, act_feats) + 1, 256), nn.GELU(), nn.Dropout(drop),
                                nn.Linear(256, d))
        nn.init.zeros_(self.ac[-1].weight)
        nn.init.zeros_(self.ac[-1].bias)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))
        self.value_head = (nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 512), nn.GELU(), nn.Linear(512, 1))
                           if value_head else None)

    def embed(self, x):
        x = self.norm(x)
        return self.proj(x) + self.res(x)

    def phi(self, img, state, has_state, chunk, no_action=None):
        b = img.shape[0]
        na = torch.zeros(b, 1, device=img.device) if no_action is None else no_action.float()[:, None]
        a = action_features(chunk, self.act_feats)
        h = self.embed(img) + self.ac(torch.cat([a * (1 - na), na], -1)) * (1 - na)
        return h, F.normalize(h, dim=-1)

    def psi(self, g):
        h = self.embed(g)
        return h, F.normalize(h, dim=-1)

    def scale(self):
        return self.log_scale.clamp(max=math.log(100.0)).exp()

    def f(self, zphi, zpsi):
        return self.scale() * zphi @ zpsi.T

    def f_pair(self, zphi, zpsi):
        return self.scale() * (zphi * zpsi).sum(-1)

    def value(self, h, hg):
        return torch.tanh(self.value_head(torch.cat([h, hg], -1)).squeeze(-1))


class ProgressRegressor(nn.Module):
    """Baseline: supervised subtask progress from the same inputs as the critic plus the reference demo's final goal."""

    def __init__(self, H=16, dh=1024, use_state=False, drop=0.0):
        super().__init__()
        self.H = H
        self.trunk = Trunk(H, dh, use_state, True, drop)
        self.goal = mlp(D_IMG, dh, dh, n=3, drop=drop)
        self.head = nn.Sequential(nn.LayerNorm(2 * dh), nn.Linear(2 * dh, 512), nn.GELU(), nn.Linear(512, 1))

    def forward(self, img, state, has_state, chunk, no_action, g):
        h = self.trunk(img, state, has_state, chunk, no_action)
        return torch.sigmoid(self.head(torch.cat([h, self.goal(g)], -1)).squeeze(-1))
