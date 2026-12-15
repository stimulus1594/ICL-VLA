"""2D in-context imitation toy: does a demonstration-conditioned policy replay the demonstrated trajectory or ground
the demonstrated task in the current scene? (PLAN.md section 5, experiment R4)

Scene: N_OBJ objects with distinct colours (palette of N_COLORS; target colours 0..N_TRAIN-1 in training, the rest only
appear as distractors and are the held-out tasks) and a basket, at random positions. Task = colour of the object to
pick; the expert moves straight to it (speed V), closes the gripper, carries it straight to the basket and releases.
State s = (x, y, holding); action = (dx, dy, g), g = +1 close / hold, -1 open (LIBERO convention).

Training sample: layout z of the target scene, demo layout z_C, the expert path in z_C (the demonstration: L resampled
states and actions, plus its first-frame scene tokens), a state on the expert path in z (with small noise, relabelled
by the expert: DART-style), the expert action as target (MSE).
Coupling: with probability p_dec the demo layout is an independent draw (decoupled pair); otherwise z_C = z + jitter
(sigma per object, the LIBERO init-state variation analogue).

Test (closed loop, T_MAX steps): none (z = z_C + jitter), shift (the target moved by SHIFT from its demo position),
swap (target and a random distractor exchange positions). Metrics: success; first close nearer the target's old
(demo) or new position; for swap, whether the object now at the old position was picked.

  python toy_icl.py --p_dec 0.0 --seed 0 --out runs/p0.0_s0.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn

N_COLORS, N_TRAIN, N_OBJ = 12, 8, 4
BASKET = N_COLORS  # colour id of the basket token
NOTHING = N_COLORS + 1  # colour id of "nothing held" in the demo trajectory tokens
D_FEAT = 32  # colour feature size for the fixed / episodic feature modes
V = 0.06  # expert speed per step
EPS = 0.02  # expert: close / release when this close
R_GRASP = 0.06  # dynamics: a close within this radius of an object grasps it
R_BASKET = 0.08  # success: target released within this distance of the basket
L_DEMO = 24  # resampled demo length
T_MAX = 70
LO, HI = np.array([-0.8, -0.3]), np.array([0.8, 0.8])
START = np.array([0.0, -0.8])
MIN_SEP = 0.25
SHIFT = 0.3
# --task_scenes (LIBERO-Object structure): every task (target colour) has a fixed set of N_OBJ colours; each held-out
# task's scene shares N_OBJ - 1 colours with the scene of one training task (its "mate"), in which the held-out target
# is a distractor, as O1's scene shares five of six objects with the cream cheese task's. Set in main().
TASK_SCENES: dict | None = None
MATE: dict = {}
# --dec_local LO HI Q (2026-12-03, PROGRESS.md 13:30): decoupled pairs as LIBERO's re-arranged demonstrations make them:
# the demonstration's layout is the target's (jittered) except that the target sits elsewhere, moved by a distance drawn
# from U(LO, HI) in a random direction (shift), or, with probability Q, exchanged with a random distractor (swap).
# None (default): the demonstration's layout of a decoupled pair is an independent draw.
DEC_LOCAL: tuple | None = None


def build_task_scenes(seed=777):
    """Fixed scene (target first) per colour; held-out colour h gets mate m(h) = 2 (h - N_TRAIN): the mate's scene is
    [m, h, x, y], h's scene [h, m, x, z] (three shared colours, z not in the mate's scene)."""
    g = np.random.default_rng(seed)
    scenes, mate = {}, {}
    held = list(range(N_TRAIN, N_COLORS))
    for k, h in enumerate(held):
        mate[h] = (2 * k) % N_TRAIN
    for c in range(N_TRAIN):
        hs = [h for h in held if mate[h] == c]
        others = [x for x in range(N_COLORS) if x != c and x not in hs]
        rest = list(g.choice(others, N_OBJ - 1 - len(hs), replace=False))
        scenes[c] = [c] + hs + rest
    for h in held:
        m = mate[h]
        x = scenes[m][2]
        z = g.choice([y for y in range(N_COLORS) if y not in scenes[m]])
        scenes[h] = [h, m, x, int(z)]
    return {c: np.array(s) for c, s in scenes.items()}, mate


# ----------------------------------------------------------------------------------------------------------------------
# scenes and the expert

def sample_layout(rng, n):
    """n layouts: object positions (n, N_OBJ, 2), basket (n, 2), with pairwise separation >= MIN_SEP (vectorised
    rejection sampling)."""
    pts = rng.uniform(LO, HI, size=(n, N_OBJ + 1, 2))
    iu = np.triu_indices(N_OBJ + 1, 1)
    for _ in range(1000):
        d = np.linalg.norm(pts[:, :, None] - pts[:, None], axis=-1)[:, iu[0], iu[1]]
        bad = (d < MIN_SEP).any(1)
        if not bad.any():
            break
        pts[bad] = rng.uniform(LO, HI, size=(int(bad.sum()), N_OBJ + 1, 2))
    return pts[:, :N_OBJ].copy(), pts[:, N_OBJ].copy()


def sample_task(rng, n, colors_pool, scene_colors=None, shuffle_p=0.0):
    """Distinct colours per scene and the target slot (its colour from colors_pool), vectorised; scene_colors restricts
    the colours that may appear in a scene at all (default: every colour). With TASK_SCENES set, the target colour is
    drawn from colors_pool and the scene is that task's fixed set in random order, except that with probability
    shuffle_p (training only) the distractors are drawn at random as without task scenes."""
    if TASK_SCENES is not None:
        pool_ = np.asarray(list(colors_pool))
        tc = pool_[rng.integers(len(pool_), size=n)]
        cols = np.stack([TASK_SCENES[int(c)][rng.permutation(N_OBJ)] for c in tc])
        if shuffle_p > 0:
            for i in np.nonzero(rng.random(n) < shuffle_p)[0]:
                others = [x for x in range(N_COLORS) if x != tc[i]]
                cols[i] = rng.permutation(np.concatenate([[tc[i]], rng.choice(others, N_OBJ - 1, replace=False)]))
        ti = np.argmax(cols == tc[:, None], axis=1)
        return cols, ti
    if scene_colors is None:
        cols = np.argsort(rng.random((n, N_COLORS)), axis=1)[:, :N_OBJ]
    else:
        sc = np.asarray(sorted(scene_colors))
        cols = sc[np.argsort(rng.random((n, len(sc))), axis=1)[:, :N_OBJ]]
    pool = np.zeros(N_COLORS, dtype=bool)
    pool[list(colors_pool)] = True
    ok = pool[cols]
    none = ~ok.any(1)
    if none.any():  # put a pool colour into slot 0 (keeping colours distinct)
        for i in np.nonzero(none)[0]:
            cols[i, 0] = rng.choice([c for c in colors_pool if c not in cols[i]])
        ok = pool[cols]
    ti = np.argmax(np.where(ok, rng.random((n, N_OBJ)), -1.0), axis=1)
    return cols, ti


def jitter(rng, obj, bas, sigma):
    return obj + rng.normal(0, sigma, obj.shape), bas + rng.normal(0, sigma, bas.shape)


def expert_action(pos, holding, tgt, bas):
    """Vectorised expert pi*(s, z, m): pos (n,2), holding (n,), tgt / bas (n,2) -> (n,3)."""
    goal = np.where(holding[:, None] > 0.5, bas, tgt)
    d = goal - pos
    dist = np.linalg.norm(d, axis=1, keepdims=True)
    step = d / np.maximum(dist, 1e-9) * np.minimum(dist, V)
    near = dist[:, 0] < EPS
    g = np.where(holding > 0.5, np.where(near, -1.0, 1.0), np.where(near, 1.0, -1.0))
    step = np.where(near[:, None], 0.0, step)
    return np.concatenate([step, g[:, None]], axis=1)


def expert_path(tgt, bas, steps):
    """Roll the expert from START for `steps` steps (perfect execution). -> states (n, steps, 3), actions (n, steps, 3),
    release step (n,): the step whose action releases the object at the basket (the episode ends there)."""
    n = len(tgt)
    pos, hold = np.tile(START, (n, 1)), np.zeros(n)
    S, A = np.zeros((n, steps, 3)), np.zeros((n, steps, 3))
    rel = np.full(n, steps - 1)
    for t in range(steps):
        a = expert_action(pos, hold, tgt, bas)
        S[:, t, :2], S[:, t, 2], A[:, t] = pos, hold, a
        first_rel = (hold > 0.5) & (a[:, 2] < 0) & (rel == steps - 1)
        rel = np.where(first_rel, t, rel)
        pos = pos + a[:, :2]
        hold = np.where(a[:, 2] > 0, np.where(np.linalg.norm(pos - tgt, axis=1) < R_GRASP, 1.0, hold), 0.0)
    return S, A, rel


# ----------------------------------------------------------------------------------------------------------------------
# batches

def make_batch(rng, n, *, p_dec, sigma, colors_pool, noise=0.03, scene_colors=None, shuffle_p=0.0):
    cols, ti = sample_task(rng, n, colors_pool, scene_colors, shuffle_p)
    obj, bas = sample_layout(rng, n)
    dec = rng.random(n) < p_dec
    d_obj, d_bas = jitter(rng, obj, bas, sigma)
    ind_obj, ind_bas = sample_layout(rng, n)
    if DEC_LOCAL is not None:  # local decoupling: the demonstration's target elsewhere in an otherwise equal layout
        lo, hi, q = DEC_LOCAL
        ind_obj, ind_bas = d_obj.copy(), d_bas.copy()
        swap = rng.random(n) < q
        for i in range(n):
            k = int(ti[i])
            if swap[i]:
                j = int(rng.choice([x for x in range(N_OBJ) if x != k]))
                ind_obj[i, [k, j]] = ind_obj[i, [j, k]]
            else:
                r = rng.uniform(lo, hi)
                for _ in range(20):  # a direction that keeps the target in the workspace
                    a_ = rng.uniform(0, 2 * np.pi)
                    new = d_obj[i, k] + r * np.array([np.cos(a_), np.sin(a_)])
                    if (new >= LO).all() and (new <= HI).all():
                        break
                ind_obj[i, k] = np.clip(new, LO, HI)
    d_obj = np.where(dec[:, None, None], ind_obj, d_obj)
    d_bas = np.where(dec[:, None], ind_bas, d_bas)
    idx = np.arange(n)
    tgt, d_tgt = obj[idx, ti], d_obj[idx, ti]
    T = 70
    dS, dA, drel = expert_path(d_tgt, d_bas, T)
    S, _, rel = expert_path(tgt, bas, T)
    t = (rng.random(n) * (rel + 1)).astype(int)
    pos, hold = S[idx, t, :2].copy(), S[idx, t, 2].copy()
    pert = rng.random(n) < 0.5
    pos = pos + np.where(pert[:, None], rng.normal(0, noise, pos.shape), 0.0)
    act = expert_action(pos, hold, tgt, bas)
    # resample the demo to L_DEMO steps over its own length
    j = np.round(np.linspace(0, 1, L_DEMO)[None] * drel[:, None]).astype(int)
    demo_s, demo_a = dS[idx[:, None], j], dA[idx[:, None], j]
    demo_held = np.where(demo_s[..., 2] > 0.5, cols[idx, ti][:, None], NOTHING)
    return {
        "demo_s": demo_s, "demo_a": demo_a, "demo_held": demo_held, "demo_col": cols, "demo_obj": d_obj, "demo_bas": d_bas,
        "col": cols, "obj": obj, "bas": bas, "pos": pos, "hold": hold, "act": act, "instr_id": cols[idx, ti],
    }


def to_t(b, dev):
    return {k: torch.as_tensor(v, dtype=torch.long if (k.endswith("col") or k.endswith("held") or k == "instr_id") else torch.float32,
                               device=dev) for k, v in b.items()}


# ----------------------------------------------------------------------------------------------------------------------
# policy

class Policy(nn.Module):
    """features: 'learned' (an embedding per colour), 'fixed' (frozen random colour features), 'episodic' (random
    colour features drawn per episode, shared by the demonstration and the current scene: colours can only be matched,
    never memorised), 'mixed' (training: episodic for a random half of the samples, learned for the rest; evaluation:
    learned, i.e. the natural appearance; the analogue of recolouring objects consistently within a training pair)."""

    def __init__(self, d=128, layers=4, heads=4, features="learned", seed=0, mix_prob=0.5, instr="none", instr_drop=0.0,
                 shape=False, shape_jitter=0.0, shape_same=False, shape_same_target=False, shape_same_pool="all",
                 redraw="random", bank_target_train=False, bank_tint=0.0, shape_same_held_p=0.0, style_flag=0.0):
        super().__init__()
        self.features = features
        self.mix_prob = mix_prob
        self.col = nn.Embedding(N_COLORS + 2, d)  # learned mode; the basket / nothing ids in every mode
        g = torch.Generator().manual_seed(10_000 + seed)
        self.register_buffer("fixed_feat", torch.randn(N_COLORS, D_FEAT, generator=g))
        self.feat_proj = nn.Linear(D_FEAT, d)
        self.pos_mlp = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.traj = nn.Sequential(nn.Linear(7, d), nn.GELU(), nn.Linear(d, d))
        self.state = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.kind = nn.Embedding(4, d)  # 0 demo trajectory, 1 demo scene, 2 current scene, 3 state
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        # optional parts (created last, so that runs without them are unchanged)
        self.instr, self.instr_drop, self.shape, self.shape_jitter = instr, instr_drop, shape, shape_jitter
        self.shape_same = shape_same or shape_same_target
        self.shape_same_target = shape_same_target  # the shared shape is the target's (LIBERO v4: the target's mesh)
        self.shape_same_pool = shape_same_pool  # "all": any colour id's shape; "train": a training target's shape
        # re-drawn looks (fixmix): "random" = fresh random features; "bank" = the natural look of another object (a random
        # permutation of the colour ids per pair, like LIBERO's texture bank), optionally never a held-out look on the
        # target (bank_target_train, like gen_same / gen_mate) and with tint noise (bank_tint)
        self.redraw, self.bank_target_train, self.bank_tint = redraw, bank_target_train, bank_tint
        # shape_same_held_p > 0: the shared shape is a held-out object's with this probability, else a training target's
        self.shape_same_held_p = shape_same_held_p
        if instr != "none":  # instruction: a fixed random "word vector" per colour (frozen language encoder), learned projection
            self.register_buffer("word", torch.cat([torch.randn(N_COLORS, D_FEAT, generator=g), torch.zeros(1, D_FEAT)]))
            self.word_proj = nn.Linear(D_FEAT, d)
            self.instr_kind = nn.Parameter(torch.zeros(d))
        if shape:  # a fixed random "shape" feature per colour id, never re-drawn (appearance re-drawing keeps shapes)
            self.register_buffer("shape_feat", torch.randn(N_COLORS, D_FEAT, generator=g))
            self.shape_proj = nn.Linear(D_FEAT, d)
        # style_flag > 0 (fixmix): every re-drawn look carries a common offset, style_flag times a fixed random direction,
        # so that re-drawn pairs can be told apart from natural ones, as LIBERO's re-textured groups can be told apart from
        # natural scenes (PROGRESS.md 2026-12-04 13:00); its own generator leaves runs without it unchanged
        self.style_flag = style_flag
        if style_flag > 0:
            self.register_buffer("style_vec", torch.randn(D_FEAT, generator=torch.Generator().manual_seed(20_000 + seed)))

    def colour(self, ids, feat):
        """ids (n, k) -> (n, k, d); basket / nothing always use the learned embedding."""
        if self.features == "learned" or (self.features == "mixed" and feat is None):
            return self.col(ids)
        if self.features == "fixmix":  # fixed features ("natural look"), per-sample episodic ones where _mix (training)
            special = ids >= N_COLORS
            safe = ids.clamp(max=N_COLORS - 1)
            f = self.fixed_feat[safe]
            if feat is not None:
                fe = torch.gather(feat, 1, safe[..., None].expand(-1, -1, D_FEAT))
                if self.style_flag > 0:
                    fe = fe + self.style_flag * self.style_vec
                f = torch.where(self._mix[:, None, None], fe, f)
            return torch.where(special[..., None], self.col(ids), self.feat_proj(f))
        special = ids >= N_COLORS
        safe = ids.clamp(max=N_COLORS - 1)
        if self.features == "fixed":
            f = self.fixed_feat[safe]
        else:
            f = torch.gather(feat, 1, safe[..., None].expand(-1, -1, D_FEAT))
        out = torch.where(special[..., None], self.col(ids), self.feat_proj(f))
        if self.features == "mixed":  # per sample: episodic features where mix_mask, learned embedding elsewhere
            out = torch.where(self._mix[:, None, None], out, self.col(ids))
        return out

    def look(self, ids, feat):
        """colour (appearance) token plus, with shape=True, the fixed shape feature of the object id (with shape_jitter > 0,
        the re-drawn pairs of fixmix get base shape + shape_jitter * N(0, 1), one draw per object and sample, shared by
        the pair's demonstration and scene: a partly randomised shape, like LIBERO's scaled meshes)."""
        out = self.colour(ids, feat)
        if self.shape:
            special = ids >= N_COLORS
            safe = ids.clamp(max=N_COLORS - 1)
            f = self.shape_feat[safe]
            if self.shape_jitter > 0 and self.training and self.features == "fixmix":
                noise = torch.gather(self._shape_noise, 1, safe[..., None].expand(-1, -1, D_FEAT))
                f = torch.where(self._mix[:, None, None], f + self.shape_jitter * noise, f)
            if self.shape_same and self.training and self.features == "fixmix":  # one shape for every object of the pair
                same = self.shape_feat[self._same_id][:, None, :].expand_as(f)
                f = torch.where(self._mix[:, None, None], same, f)
            sh = self.shape_proj(f)
            out = out + torch.where(special[..., None], torch.zeros_like(sh), sh)
        return out

    def scene_tokens(self, col, obj, bas, feat):
        n = col.shape[0]
        cols = torch.cat([col, torch.full((n, 1), BASKET, device=col.device, dtype=torch.long)], 1)
        pos = torch.cat([obj, bas[:, None]], 1)
        return self.look(cols, feat) + self.pos_mlp(pos)

    def forward(self, b):
        n = b["pos"].shape[0]
        dev = b["pos"].device
        feat = None
        if self.features == "episodic":  # one random feature per colour and episode (same in demo and current scene)
            feat = b["feat"] if "feat" in b else torch.randn(n, N_COLORS, D_FEAT, device=dev)
        if self.features in ("mixed", "fixmix") and self.training:
            feat = torch.randn(n, N_COLORS, D_FEAT, device=dev)
            self._mix = torch.rand(n, device=dev) < self.mix_prob
            if self.shape and self.shape_jitter > 0:
                self._shape_noise = torch.randn(n, N_COLORS, D_FEAT, device=dev)
            if self.shape and self.shape_same:
                self._same_id = torch.randint(0, N_COLORS if self.shape_same_pool == "all" else N_TRAIN, (n,), device=dev)
                if self.shape_same_target:
                    self._same_id = b["instr_id"].clamp(max=N_COLORS - 1)
                if self.shape_same_held_p > 0:
                    held = torch.rand(n, device=dev) < self.shape_same_held_p
                    self._same_id = torch.where(held, torch.randint(N_TRAIN, N_COLORS, (n,), device=dev),
                                                torch.randint(0, N_TRAIN, (n,), device=dev))
            if self.features == "fixmix" and self.redraw == "bank":
                perm = torch.argsort(torch.rand(n, N_COLORS, device=dev), dim=1)  # perm[i, c]: look worn by object id c
                if self.bank_target_train:  # the target's look is a training target's: swap it with one if needed
                    r = torch.arange(n, device=dev)
                    t = b["instr_id"].clamp(max=N_COLORS - 1)
                    k = torch.randint(0, N_TRAIN, (n,), device=dev)
                    j = (perm == k[:, None]).float().argmax(1)
                    bad = perm[r, t] >= N_TRAIN
                    pt, pj = perm[r, t].clone(), perm[r, j].clone()
                    perm[r[bad], t[bad]] = pj[bad]
                    perm[r[bad], j[bad]] = pt[bad]
                feat = self.fixed_feat[perm]
                if self.bank_tint > 0:
                    feat = feat + self.bank_tint * torch.randn(n, N_COLORS, D_FEAT, device=dev)
        tt = torch.linspace(0, 1, L_DEMO, device=dev)[None, :, None].expand(n, -1, -1)
        traj = self.traj(torch.cat([b["demo_s"], b["demo_a"], tt], -1)) + self.look(b["demo_held"], feat) + self.kind.weight[0]
        dsc = self.scene_tokens(b["demo_col"], b["demo_obj"], b["demo_bas"], feat) + self.kind.weight[1]
        csc = self.scene_tokens(b["col"], b["obj"], b["bas"], feat) + self.kind.weight[2]
        st = self.state(torch.cat([b["pos"], b["hold"][:, None]], -1))[:, None] + self.kind.weight[3]
        toks = [traj, dsc, csc]
        if self.instr != "none":
            iid = b["instr_id"].clone()  # target colour id, or N_COLORS = empty instruction
            if self.training:
                if self.instr == "natural" and self.features in ("mixed", "fixmix"):
                    iid = torch.where(self._mix, torch.full_like(iid, N_COLORS), iid)  # re-drawn pairs: empty
                if self.instr_drop > 0:
                    iid = torch.where(torch.rand(n, device=dev) < self.instr_drop, torch.full_like(iid, N_COLORS), iid)
            toks.append(self.word_proj(self.word[iid])[:, None] + self.instr_kind)
        x = self.enc(torch.cat(toks + [st], 1))
        out = self.head(x[:, -1])
        return torch.cat([out[:, :2] * V, torch.tanh(out[:, 2:])], 1)


# ----------------------------------------------------------------------------------------------------------------------
# closed-loop evaluation

def evaluate(model, rng, n, *, condition, colors_pool, sigma, dev, with_instr=True):
    """Closed-loop rollouts. condition: none / shift / swap. with_instr: the instruction token names the target (models
    with an instruction token only; otherwise it is empty). Returns per-episode records."""
    cols, ti = sample_task(rng, n, colors_pool)
    idx = np.arange(n)
    d_obj, d_bas = sample_layout(rng, n)  # the demonstration's layout
    obj, bas = jitter(rng, d_obj, d_bas, sigma)  # test layout = demo layout + init-state jitter ...
    partner = np.full(n, -1)
    if condition == "shift":  # ... with the target moved SHIFT away (direction kept inside the workspace, away from others)
        for i in range(n):
            for _ in range(200):
                a = rng.uniform(0, 2 * math.pi)
                p = obj[i, ti[i]] + SHIFT * np.array([math.cos(a), math.sin(a)])
                others = [obj[i, j] for j in range(N_OBJ) if j != ti[i]] + [bas[i]]
                if np.all(p >= LO) and np.all(p <= HI) and all(np.linalg.norm(p - q) >= MIN_SEP for q in others):
                    obj[i, ti[i]] = p
                    break
    elif condition == "swap":
        for i in range(n):
            j = rng.choice([k for k in range(N_OBJ) if k != ti[i]])
            partner[i] = j
            obj[i, [ti[i], j]] = obj[i, [j, ti[i]]]
    d_tgt = d_obj[idx, ti]
    dS, dA, drel = expert_path(d_tgt, d_bas, 70)
    j = np.round(np.linspace(0, 1, L_DEMO)[None] * drel[:, None]).astype(int)
    demo_s = dS[idx[:, None], j]
    demo = {"demo_s": demo_s, "demo_a": dA[idx[:, None], j], "demo_col": cols, "demo_obj": d_obj, "demo_bas": d_bas,
            "demo_held": np.where(demo_s[..., 2] > 0.5, cols[idx, ti][:, None], NOTHING)}
    pos, hold = np.tile(START, (n, 1)), np.zeros(n)
    held = np.full(n, -1)  # index of the held object
    objs = obj.copy()
    first_close = np.full((n, 2), np.nan)
    first_close_obj = np.full(n, -2)  # -1: nothing grasped
    prev_g = -np.ones(n)
    done = np.zeros(n, dtype=bool)  # success ends the episode (LIBERO: done)
    feat = rng.normal(size=(n, N_COLORS, D_FEAT))  # used by the episodic feature mode only
    model.eval()
    with torch.no_grad():
        for t in range(T_MAX):
            iid = cols[idx, ti] if with_instr else np.full(n, N_COLORS)
            b = to_t({**demo, "col": cols, "obj": objs, "bas": bas, "pos": pos, "hold": hold, "feat": feat, "instr_id": iid}, dev)
            a = model(b).cpu().numpy()
            a[done] = np.array([0.0, 0.0, -1.0])
            g = a[:, 2]
            closing = (g > 0) & (prev_g <= 0) & ~done
            for i in np.nonzero(closing)[0]:
                if np.isnan(first_close[i, 0]):
                    first_close[i] = pos[i]
                if held[i] < 0:
                    dd = np.linalg.norm(objs[i] - pos[i], axis=1)
                    k = int(np.argmin(dd))
                    if dd[k] < R_GRASP:
                        held[i] = k
                    if first_close_obj[i] == -2:
                        first_close_obj[i] = k if dd[k] < R_GRASP else -1
            releasing = (g <= 0) & (held >= 0)
            done |= releasing & (held == ti) & (np.linalg.norm(objs[idx, ti] - bas, axis=1) < R_BASKET)
            held[releasing] = -1
            prev_g = g
            pos = np.clip(pos + np.clip(a[:, :2], -1.5 * V, 1.5 * V), -1.2, 1.2)
            hold = (held >= 0).astype(float)
            for i in np.nonzero(held >= 0)[0]:
                objs[i, held[i]] = pos[i]
    succ = done
    old, new = d_tgt, obj[idx, ti]
    closed = ~np.isnan(first_close[:, 0])
    d_old = np.linalg.norm(first_close - old, axis=1)
    d_new = np.linalg.norm(first_close - new, axis=1)
    rec = {
        "success": float(succ.mean()),
        "closed": float(closed.mean()),
        "nearer_old": float(((d_old < d_new) & closed).mean()) if condition != "none" else None,
        "nearer_new": float(((d_new <= d_old) & closed).mean()) if condition != "none" else None,
        "picked_target_first": float((first_close_obj == ti).mean()),
    }
    if condition == "swap":
        rec["picked_partner_first"] = float((first_close_obj == partner).mean())
        rec["partner_in_basket"] = float(((np.linalg.norm(objs[idx, partner] - bas, axis=1) < R_BASKET) & (held != partner)).mean())
    if TASK_SCENES is not None:  # first grasp at the mate's target (the task of the most similar training scene)
        tcol = cols[idx, ti]
        mate_col = np.array([MATE.get(int(c), -1) for c in tcol])
        fco = np.where(first_close_obj >= 0, cols[idx, np.clip(first_close_obj, 0, N_OBJ - 1)], -1)
        if (mate_col >= 0).any():
            rec["picked_mate_first"] = float(((fco == mate_col) & (mate_col >= 0)).mean())
    model.train()
    return rec


def evaluate_probe(model, rng, n, *, sigma, dev, same_layout=False):
    """Scene-versus-demonstration probe (--task_scenes; LIBERO: relayout.probe): the test scene is a training task c's
    scene, the demonstration is that of another training task d whose target also stands in c's scene (recorded in d's
    own scene and an independent layout), no instruction. Records whether the first grasp is d's target (the policy
    reads the demonstration), c's target (it reads the task from the scene), the object nearest the demonstrated
    target position (it replays the demonstrated motion) or another object. same_layout: the test layout is the
    demonstration's (plus sigma jitter) and the demonstrated slot holds neither d nor c, so that the demonstrated
    position is occupied by a third object (as on LIBERO-Object's fixed spots)."""
    cands = [(c, int(d)) for c in range(N_TRAIN) for d in TASK_SCENES[c] if d != c and d < N_TRAIN]
    pick = rng.integers(len(cands), size=n)
    c_col = np.array([cands[k][0] for k in pick])
    d_col = np.array([cands[k][1] for k in pick])
    idx = np.arange(n)
    cols = np.stack([TASK_SCENES[int(c)][rng.permutation(N_OBJ)] for c in c_col])
    dcols = np.stack([TASK_SCENES[int(d)][rng.permutation(N_OBJ)] for d in d_col])
    di = np.argmax(dcols == d_col[:, None], axis=1)  # demo target slot in the demo scene
    d_obj, d_bas = sample_layout(rng, n)
    if same_layout:
        obj, bas = jitter(rng, d_obj, d_bas, sigma)
        for i in range(n):  # the demonstrated slot holds neither d nor c (a third object, as in LIBERO's probe)
            if cols[i, di[i]] in (d_col[i], c_col[i]):
                j = int(rng.choice([x for x in range(N_OBJ) if cols[i, x] not in (d_col[i], c_col[i])]))
                cols[i, [di[i], j]] = cols[i, [j, di[i]]]
    else:
        obj, bas = sample_layout(rng, n)
    d_tgt = d_obj[idx, di]
    dS, dA, drel = expert_path(d_tgt, d_bas, 70)
    j = np.round(np.linspace(0, 1, L_DEMO)[None] * drel[:, None]).astype(int)
    demo_s = dS[idx[:, None], j]
    demo = {"demo_s": demo_s, "demo_a": dA[idx[:, None], j], "demo_col": dcols, "demo_obj": d_obj, "demo_bas": d_bas,
            "demo_held": np.where(demo_s[..., 2] > 0.5, d_col[:, None], NOTHING)}
    pos, hold = np.tile(START, (n, 1)), np.zeros(n)
    objs = obj.copy()
    first_obj = np.full(n, -2)
    prev_g = -np.ones(n)
    feat = rng.normal(size=(n, N_COLORS, D_FEAT))
    model.eval()
    with torch.no_grad():
        for t in range(T_MAX):
            b = to_t({**demo, "col": cols, "obj": objs, "bas": bas, "pos": pos, "hold": hold, "feat": feat,
                      "instr_id": np.full(n, N_COLORS)}, dev)
            a = model(b).cpu().numpy()
            g = a[:, 2]
            closing = (g > 0) & (prev_g <= 0) & (first_obj == -2)
            for i in np.nonzero(closing)[0]:
                dd = np.linalg.norm(objs[i] - pos[i], axis=1)
                k = int(np.argmin(dd))
                first_obj[i] = k if dd[k] < R_GRASP else -1
            prev_g = g
            pos = np.clip(pos + np.clip(a[:, :2], -1.5 * V, 1.5 * V), -1.2, 1.2)
            if (first_obj != -2).all():
                break
    model.train()
    near_demo = np.argmin(np.linalg.norm(obj - d_tgt[:, None], axis=2), axis=1)  # object at the demonstrated position
    fc = np.where(first_obj >= 0, cols[idx, np.clip(first_obj, 0, N_OBJ - 1)], -1)
    demo_t, scene_t = fc == d_col, fc == c_col
    replay = (first_obj == near_demo) & ~demo_t & ~scene_t
    return {"demo_target": float(demo_t.mean()), "scene_target": float(scene_t.mean()), "demo_position": float(replay.mean()),
            "other": float(((first_obj >= 0) & ~demo_t & ~scene_t & ~replay).mean()), "none": float((first_obj < 0).mean())}


class ReplayModel(nn.Module):
    """Observation-blind replay: action of the nearest demo state (same holding flag), from the resampled demo."""

    def forward(self, b):
        ds, da = b["demo_s"], b["demo_a"]
        s = torch.cat([b["pos"], b["hold"][:, None]], -1)
        d = ((ds[..., :2] - s[:, None, :2]) ** 2).sum(-1) + 10.0 * (ds[..., 2] - s[:, None, 2]) ** 2
        k = d.argmin(1)
        a = da[torch.arange(len(k)), k].clone()
        # resampled demo actions are per original step; move toward the next demo state instead (no skipping)
        nxt = torch.clamp(k + 1, max=ds.shape[1] - 1)
        step = ds[torch.arange(len(k)), nxt, :2] - s[:, :2]
        dist = step.norm(dim=-1, keepdim=True)
        a[:, :2] = step / dist.clamp(min=1e-9) * dist.clamp(max=V)
        return a


class OracleModel(nn.Module):
    """The expert of the current layout (needs the target colour: read from the demo scene, nearest to the demo's
    first close)."""

    def forward(self, b):
        ds, da = b["demo_s"], b["demo_a"]
        n = ds.shape[0]
        kclose = (da[..., 2] > 0).float().argmax(1)
        pclose = ds[torch.arange(n), kclose, :2]
        dd = ((b["demo_obj"] - pclose[:, None]) ** 2).sum(-1)
        tcol = b["demo_col"][torch.arange(n), dd.argmin(1)]
        cur = (b["col"] == tcol[:, None]).float().argmax(1)
        tgt = b["obj"][torch.arange(n), cur]
        a = expert_action(b["pos"].cpu().numpy(), b["hold"].cpu().numpy(), tgt.cpu().numpy(), b["bas"].cpu().numpy())
        return torch.as_tensor(a, dtype=torch.float32, device=ds.device)


def main():
    global N_COLORS, N_TRAIN, BASKET, NOTHING, TASK_SCENES, MATE, DEC_LOCAL
    p = argparse.ArgumentParser()
    p.add_argument("--p_dec", type=float, default=0.0)
    p.add_argument("--sigma", type=float, default=0.02, help="training: demo layout = target layout + this jitter (coupled pairs)")
    p.add_argument("--eval_sigma", type=float, default=0.02, help="evaluation: test layout = demo layout + this jitter")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_eval", type=int, default=1000)
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--baselines", action="store_true", help="only evaluate the replay and oracle reference policies")
    p.add_argument("--features", choices=["learned", "fixed", "episodic", "mixed", "fixmix"], default="learned")
    p.add_argument("--mix_prob", type=float, default=0.5, help="mixed features: share of training samples with episodic features")
    p.add_argument("--instr", choices=["none", "natural", "all"], default="none",
                   help="instruction token naming the target: none; natural = only in pairs that are not re-drawn (empty "
                        "in the re-drawn ones, like rl_app); all = in every pair")
    p.add_argument("--instr_drop", type=float, default=0.0, help="training: empty instruction with this probability")
    p.add_argument("--shape", action="store_true", help="objects also carry a fixed shape feature that re-drawing keeps")
    p.add_argument("--shape_same", action="store_true",
                   help="fixmix with --shape: in re-drawn pairs every object gets one (random) shape, so shape tells nothing")
    p.add_argument("--shape_same_target", action="store_true",
                   help="like --shape_same, but the shared shape is the target's (as in LIBERO's same-shape groups)")
    p.add_argument("--held_absent", action="store_true",
                   help="training scenes contain training colours only (the unseen tasks' objects are never distractors)")
    p.add_argument("--shape_same_pool", choices=["all", "train"], default="all",
                   help="--shape_same: the shared shape is any object's (all) or a training target's (train)")
    p.add_argument("--shape_jitter", type=float, default=0.0,
                   help="fixmix with --shape: re-drawn pairs perturb the shape feature by this std (0 = kept exactly)")
    p.add_argument("--shape_same_held_p", type=float, default=0.0,
                   help="--shape_same: the shared shape is a held-out object's with this probability, else a training target's")
    p.add_argument("--redraw", choices=["random", "bank"], default="random",
                   help="fixmix: re-drawn looks are fresh random features (random) or other objects' natural looks (bank)")
    p.add_argument("--bank_target_train", action="store_true",
                   help="--redraw bank: the target never wears a held-out object's look (LIBERO v4 / v5 texture rule)")
    p.add_argument("--bank_tint", type=float, default=0.0, help="--redraw bank: std of noise added to the borrowed look")
    p.add_argument("--task_scenes", action="store_true",
                   help="every task has a fixed scene; each held-out scene shares N_OBJ-1 colours with a training task's")
    p.add_argument("--probe", action="store_true", help="--task_scenes: also run the scene-versus-demonstration probe")
    p.add_argument("--scene_shuffle", type=float, default=0.0,
                   help="--task_scenes, training: random distractors instead of the task's scene with this probability")
    p.add_argument("--dec_local", type=float, nargs=3, default=None, metavar=("LO", "HI", "Q"),
                   help="decoupled pairs: the demonstration's target moved by U(LO, HI) in an otherwise equal layout, or "
                        "with probability Q exchanged with a random distractor (default: independent demonstration layout)")
    p.add_argument("--style_flag", type=float, default=0.0,
                   help="fixmix: re-drawn looks carry a common offset of this size (re-drawn pairs recognisable)")
    p.add_argument("--n_train_colors", type=int, default=N_TRAIN, help="colours that are targets in training")
    p.add_argument("--n_held_colors", type=int, default=N_COLORS - N_TRAIN, help="colours that are only distractors")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    N_TRAIN, N_COLORS = args.n_train_colors, args.n_train_colors + args.n_held_colors
    BASKET, NOTHING = N_COLORS, N_COLORS + 1
    if args.dec_local is not None:
        DEC_LOCAL = tuple(args.dec_local)
    if args.task_scenes:
        TASK_SCENES, MATE = build_task_scenes()
        print("task scenes:", {c: s.tolist() for c, s in TASK_SCENES.items()}, "mates:", MATE, flush=True)
    dev = args.device
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_cols, held_cols = list(range(N_TRAIN)), list(range(N_TRAIN, N_COLORS))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def eval_all(model, step):
        res = {}
        erng = np.random.default_rng([1234, args.seed])  # same test scenes for every checkpoint and model
        for split, pool in (("train_tasks", train_cols), ("held_tasks", held_cols)):
            for cond in ("none", "shift", "swap"):
                res[f"{split}/{cond}"] = evaluate(model, erng, args.n_eval, condition=cond, colors_pool=pool,
                                                  sigma=args.eval_sigma, dev=dev)
        if args.instr != "none":  # the same scenes again with an empty instruction
            erng = np.random.default_rng([1234, args.seed])
            for split, pool in (("train_tasks", train_cols), ("held_tasks", held_cols)):
                for cond in ("none", "shift", "swap"):
                    res[f"{split}/{cond}/no_instr"] = evaluate(model, erng, args.n_eval, condition=cond, colors_pool=pool,
                                                               sigma=args.eval_sigma, dev=dev, with_instr=False)
        if TASK_SCENES is not None and args.probe:
            res["probe"] = evaluate_probe(model, np.random.default_rng([4321, args.seed]), args.n_eval, sigma=args.eval_sigma, dev=dev)
            res["probe_sl"] = evaluate_probe(model, np.random.default_rng([4322, args.seed]), args.n_eval, sigma=args.eval_sigma, dev=dev, same_layout=True)
        return {"step": step, **res}

    if args.baselines:
        res = {name: eval_all(m.to(dev), 0) for name, m in (("replay", ReplayModel()), ("oracle", OracleModel()))}
        out.write_text(json.dumps({"args": vars(args), "baselines": res}, indent=1))
        print(json.dumps(res, indent=1))
        return
    model = Policy(features=args.features, seed=args.seed, mix_prob=args.mix_prob, instr=args.instr,
                   instr_drop=args.instr_drop, shape=args.shape, shape_jitter=args.shape_jitter,
                   shape_same=args.shape_same, shape_same_target=args.shape_same_target,
                   shape_same_pool=args.shape_same_pool, redraw=args.redraw, bank_target_train=args.bank_target_train,
                   bank_tint=args.bank_tint, shape_same_held_p=args.shape_same_held_p, style_flag=args.style_flag).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    log, evals = [], []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        b = to_t(make_batch(rng, args.batch, p_dec=args.p_dec, sigma=args.sigma, colors_pool=train_cols,
                            scene_colors=train_cols if args.held_absent else None, shuffle_p=args.scene_shuffle), dev)
        pred = model(b)
        loss = ((pred[:, :2] - b["act"][:, :2]) ** 2).sum(-1).mean() / V ** 2 + ((pred[:, 2] - b["act"][:, 2]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            log.append({"step": step, "loss": float(loss)})
            print(f"step {step} loss {float(loss):.4f} ({time.time() - t0:.0f}s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            evals.append(eval_all(model, step))
            print(json.dumps(evals[-1]), flush=True)
    out.write_text(json.dumps({"args": vars(args), "log": log, "evals": evals, "seconds": round(time.time() - t0, 1)}, indent=1))


if __name__ == "__main__":
    main()
