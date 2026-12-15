"""Training of the critic, its ablations and the learned baselines on the feature bank (GOAL.md 4.2, 4.3).

Losses of the critic (weights w_nce, w_sub, w_act, w_val; an ablation sets one to 0):
  nce  CRL InfoNCE: anchor (o_t, a_{t:t+H}) of a training trajectory (hdf5 demo, gxllll failure, minhao continuation),
       positive = frame t + Delta of the same trajectory, Delta ~ Geom(1 - gamma) truncated to the episode, negatives =
       the other anchors' positives in the batch (symmetric cross-entropy over rows and columns).
  sub  subgoal positives: for hdf5 anchors, the next subtask end frame after t, taken from another training demo of the
       same task (sub_goal='cross', the test-time situation) or the same demo ('same'), contrasted against the other
       anchors' subgoal frames; goals of the same subtask of the same task are not used as negatives. sub_anchor='segment'
       (default) uses the nce anchors, i.e. any t before the next boundary; with sub_end=True the demo's last frame is
       the next boundary of the frames after the last subtask end. sub_anchor='discounted' instead draws the anchor
       Delta ~ Geom(1 - gamma_sub) steps before a boundary.
  act  action contrast: the 6 continuations of one minhao branch point share o_t and differ only in the action chunk;
       softmax over the 6 with every successful (success_any) continuation as a positive; the goal is the final subtask
       end frame of a training demo of the same task. Groups whose 6 outcomes agree carry no signal and are skipped.
  val  success head (DGAC value target): V(o_t, a, g_final) -> gamma_v^(T-1-t) * r_T, r = +1 hdf5 demos and successful
       continuations, -1 gxllll failures and failed continuations (MSE), on the nce anchors and the minhao groups.
The action chunk of nce / sub / val anchors is dropped (zeros + flag) with probability p_drop.
method='value' trains only `val` (DGAC value baseline); method='progress' trains models.ProgressRegressor on hdf5 demos
(MSE to the subtask progress).
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from crit.bank import Bank
from crit.models import Critic, ProgressRegressor, TiedCritic


@dataclasses.dataclass
class Config:
    name: str = "critic"
    method: str = "critic"  # critic | value | progress
    H: int = 16
    gamma: float = 0.995
    gamma_v: float = 0.995
    B: int = 1024
    G: int = 128
    steps: int = 30000
    lr: float = 3e-4
    wd: float = 1e-4
    w_nce: float = 1.0
    w_sub: float = 1.0
    w_act: float = 1.0
    w_val: float = 1.0
    p_drop: float = 0.3
    use_state: bool = False
    src_w: tuple = (0.6, 0.2, 0.2)  # hdf5, gxllll, minhao anchors in a batch
    sub_goal: str = "cross"
    sub_anchor: str = "segment"  # segment | discounted
    sub_end: bool = True  # the demo's last frame is the next boundary for frames after the last subtask end
    gamma_sub: float = 0.95
    n_sub: int = 512
    act_goal: str = "cross"
    d: int = 256
    dh: int = 1024
    drop: float = 0.1
    act_feats: str = "raw"  # raw | stats (crit.models.action_features)
    neg_scope: str = "batch"  # batch: all other anchors are negatives; task: only anchors of the same task
    arch: str = "mlp"  # mlp (models.Critic) | tied (models.TiedCritic)
    seed: int = 0
    eval_every: int = 1000
    pu: bool = False  # leave the pseudo-unseen tasks (crit.data.PU_IDX) out of training (selection model)
    out_dir: str = "/high_perf_store3/users/fuhu/zero-wam/critic/outputs/models"


class Sampler:
    """Vectorized batch sampling on the GPU for one role ('train' or 'val')."""

    def __init__(self, bank: Bank, role: str, cfg: Config, gen: torch.Generator):
        self.b, self.cfg, self.g = bank, cfg, gen
        dev = bank.device
        self.pools = [torch.tensor(bank.ids(role, s, k), device=dev) for s, k in
                      (("hdf5", None), ("gxllll", None), ("minhao", "continuation"))]
        # hdf5 demos of the role per task (for cross-demo goals): table [n_tasks, max_n] padded with -1
        n_tasks = len(bank.tasks)
        lists = [[] for _ in range(n_tasks)]
        for i in bank.ids("train" if role == "train" else role, "hdf5"):
            lists[int(bank.ep_task[i])].append(i)
        # goals always come from *training* demos of the task when it has some (val / test use the training demos as
        # the goal source too, like the reference demo at test time)
        tr_lists = [[] for _ in range(n_tasks)]
        for i in bank.ids("train", "hdf5"):
            tr_lists[int(bank.ep_task[i])].append(i)
        lists = [tr if tr else own for tr, own in zip(tr_lists, lists)]
        mx = max(1, max(len(x) for x in lists))
        tab = -torch.ones(n_tasks, mx, dtype=torch.long)
        for t, x in enumerate(lists):
            tab[t, :len(x)] = torch.tensor(x, dtype=torch.long) if x else tab[t, :0]
        self.task_demos = tab.to(dev)
        self.task_n = torch.tensor([len(x) for x in lists], device=dev)
        # minhao groups with mixed outcomes
        keys = [k for k, v in bank.groups.items() if bank.eps[v[0]]["role"] == role and len(v) == 6
                and 0 < sum(bank.eps[i]["success"] for i in v) < 6]
        self.groups = torch.tensor([bank.groups[k] for k in keys], device=dev) if keys else None
        self.n_groups = len(keys)

    def _rand(self, n: int, high: int):
        return torch.randint(0, high, (n,), generator=self.g, device=self.b.device)

    def other_demo(self, task):
        n = self.task_n[task]
        j = (torch.rand(len(task), generator=self.g, device=self.b.device) * n).long().clamp(min=0)
        j = torch.minimum(j, (n - 1).clamp(min=0))
        return self.task_demos[task, j]

    def final_goal(self, task):
        """Frame index of the last subtask end of a random training demo of the task."""
        d = self.other_demo(task)
        M = self.b.ep_M[d]
        e = self.b.ep_sub[d, (M - 1).clamp(min=0)]
        return self.b.ep_start[d] + e

    def anchors(self, B):
        b, cfg = self.b, self.cfg
        n = [int(round(B * w)) if len(p) else 0 for w, p in zip(cfg.src_w, self.pools)]
        n[0] = B - n[1] - n[2]  # an empty pool's share goes to the hdf5 demos
        eps = torch.cat([p[self._rand(k, len(p))] for p, k in zip(self.pools, n) if k > 0])
        T = b.ep_len[eps]
        t = (torch.rand(len(eps), generator=self.g, device=b.device) * (T - 1)).long()  # 0 .. T-2
        R = (T - 1 - t).float()
        u = torch.rand(len(eps), generator=self.g, device=b.device)
        lg = math.log(cfg.gamma)
        delta = 1 + torch.floor(torch.log1p(-u * (1 - torch.exp(R * lg))) / lg)
        delta = torch.minimum(delta.clamp(min=1), R).long()
        return eps, t, delta

    def boundary_anchors(self, n):
        """hdf5 anchors Delta ~ Geom(1 - gamma_sub) steps before a random boundary k of a random training demo."""
        b, cfg = self.b, self.cfg
        eps = self.pools[0][self._rand(n, len(self.pools[0]))]
        M = b.ep_M[eps]
        k = (torch.rand(n, generator=self.g, device=b.device) * M).long()
        k = torch.minimum(k, M - 1)
        e = b.ep_sub[eps].gather(1, k[:, None]).squeeze(1)
        prev = torch.where(k > 0, b.ep_sub[eps].gather(1, (k - 1).clamp(min=0)[:, None]).squeeze(1), torch.zeros_like(e))
        R = (e - prev).float()
        ok = R >= 1
        u = torch.rand(n, generator=self.g, device=b.device)
        lg = math.log(cfg.gamma_sub)
        delta = 1 + torch.floor(torch.log1p(-u * (1 - torch.exp(R.clamp(min=1) * lg))) / lg)
        delta = torch.minimum(delta.clamp(min=1), R.clamp(min=1)).long()
        t = e - delta
        return eps[ok], t[ok], k[ok]

    def sub_goal_frames(self, eps, k):
        b = self.b
        same = b.ep_start[eps] + b.ep_sub[eps].gather(1, k[:, None]).squeeze(1)
        if self.cfg.sub_goal == "same":
            return same
        d = self.other_demo(b.ep_task[eps])
        ok = (b.ep_M[d] == b.ep_M[eps]) & (d >= 0)
        cross = b.ep_start[d] + b.ep_sub[d].gather(1, k[:, None]).squeeze(1)
        return torch.where(ok, cross, same)

    def next_sub(self, eps, t):
        """(valid, goal frame index, boundary index) of the next subtask end after t (hdf5 anchors). With sub_end, the
        anchors after the last end get the demo's last frame (boundary index M) as their next boundary."""
        b = self.b
        sub = b.ep_sub[eps]  # [n, 4], -1 padded
        later = (sub > t[:, None]) & (sub >= 0)
        valid = later.any(1)
        k = torch.argmax(later.int(), dim=1)
        g = self.sub_goal_frames(eps, k)
        if self.cfg.sub_end:
            M = b.ep_M[eps]
            after = ~valid & (M > 0) & (t < b.ep_len[eps] - 1)
            d = self.other_demo(b.ep_task[eps]) if self.cfg.sub_goal == "cross" else eps
            d = torch.where(d >= 0, d, eps)
            g_end = b.ep_start[d] + b.ep_len[d] - 1
            g = torch.where(after, g_end, g)
            k = torch.where(after, M, k)
            valid = valid | after
        return valid, g, k


def make_model(cfg: Config):
    if cfg.method == "progress":
        return ProgressRegressor(cfg.H, cfg.dh, cfg.use_state, cfg.drop)
    if cfg.method == "value" and (cfg.w_nce or cfg.w_sub or cfg.w_act or not cfg.w_val):
        raise ValueError("method 'value' trains only the value head (w_val > 0, other weights 0)")
    cls = TiedCritic if cfg.arch == "tied" else Critic
    return cls(cfg.H, cfg.d, cfg.dh, cfg.use_state, value_head=cfg.w_val > 0, drop=cfg.drop, act_feats=cfg.act_feats)


def losses(model, bank: Bank, smp: Sampler, cfg: Config, train: bool):
    out = {}
    B = cfg.B
    eps, t, delta = smp.anchors(B)
    img, st, hs, ch = bank.obs(eps, t, cfg.H)
    drop = (torch.rand(len(eps), generator=smp.g, device=bank.device) < cfg.p_drop) if train else \
        torch.zeros(len(eps), dtype=torch.bool, device=bank.device)
    is_h = bank.ep_src[eps] == 0
    if cfg.method == "progress":
        gf = bank.feat[smp.final_goal(bank.ep_task[eps])].float().reshape(len(eps), -1)
        p = model(img.reshape(len(eps), -1), st, hs, ch, drop, gf)
        gt = progress_at(bank, eps, t)
        m = is_h.float()
        out["prog"] = ((p - gt) ** 2 * m).sum() / m.sum().clamp(min=1)
        out["total"] = out["prog"]
        return out
    h, zphi = model.phi(img.reshape(len(eps), -1), st, hs, ch, drop)
    total = 0.0
    if cfg.w_nce > 0:
        gpos = bank.feat[bank.ep_start[eps] + t + delta].float().reshape(len(eps), -1)
        _, zpsi = model.psi(gpos)
        logits = model.f(zphi, zpsi)
        if cfg.neg_scope == "task":
            tk = bank.ep_task[eps]
            logits = logits.masked_fill(tk[:, None] != tk[None, :], -1e4)
        lab = torch.arange(len(eps), device=bank.device)
        out["nce"] = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
        out["nce_acc"] = (logits.argmax(1) == lab).float().mean()
        total = total + cfg.w_nce * out["nce"]
    if cfg.w_sub > 0:
        if cfg.sub_anchor == "discounted":
            se, stt, sk = smp.boundary_anchors(cfg.n_sub)
            gidx = smp.sub_goal_frames(se, sk)
            simg, sst, shs, sch = bank.obs(se, stt, cfg.H)
            sdrop = (torch.rand(len(se), generator=smp.g, device=bank.device) < cfg.p_drop) if train else \
                torch.zeros(len(se), dtype=torch.bool, device=bank.device)
            _, zsub = model.phi(simg.reshape(len(se), -1), sst, shs, sch, sdrop)
            key = bank.ep_task[se] * 8 + sk
        else:
            hi = torch.where(is_h)[0]
            valid, gidx, sk = smp.next_sub(eps[hi], t[hi])
            hi, gidx, sk = hi[valid], gidx[valid], sk[valid]
            zsub = zphi[hi]
            key = bank.ep_task[eps[hi]] * 8 + sk
        n = len(gidx)
        if n > 1:
            _, zs = model.psi(bank.feat[gidx].float().reshape(n, -1))
            logits = model.f(zsub, zs)
            # goals of the same subtask of the same task (any demo) are not negatives of each other
            same = (key[:, None] == key[None, :]) | (gidx[:, None] == gidx[None, :])
            logits = logits.masked_fill(same & ~torch.eye(n, dtype=torch.bool, device=bank.device), -1e4)
            if cfg.neg_scope == "task":
                tk = key // 8
                logits = logits.masked_fill(tk[:, None] != tk[None, :], -1e4)
            lab = torch.arange(n, device=bank.device)
            out["sub"] = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
            out["sub_acc"] = (logits.argmax(1) == lab).float().mean()
            total = total + cfg.w_sub * out["sub"]
    if cfg.w_val > 0:
        gf = bank.feat[smp.final_goal(bank.ep_task[eps])].float().reshape(len(eps), -1)
        hg_final, _ = model.psi(gf)
        v = model.value(h, hg_final)
        tgt = bank.ep_r[eps] * cfg.gamma_v ** (bank.ep_len[eps] - 1 - t).float()
        out["val"] = F.mse_loss(v, tgt)
        total = total + cfg.w_val * out["val"]
    if (cfg.w_act > 0 or cfg.w_val > 0) and smp.n_groups > 0:
        gi = smp.groups[smp._rand(cfg.G, smp.n_groups)]  # [G, 6] episode ids
        G = gi.shape[0]
        e6 = gi.reshape(-1)
        t6 = torch.zeros_like(e6)
        img6, st6, hs6, ch6 = bank.obs(e6, t6, cfg.H)
        h6, z6 = model.phi(img6.reshape(len(e6), -1), st6, hs6, ch6, None)
        task = bank.ep_task[gi[:, 0]]
        gidx = smp.final_goal(task)
        hgg, zg = model.psi(bank.feat[gidx].float().reshape(G, -1))
        y = (bank.ep_r[gi] > 0).float()  # [G, 6]
        if cfg.w_act > 0:
            lg = model.f_pair(z6, zg.repeat_interleave(6, 0)).reshape(G, 6)
            lse_all = torch.logsumexp(lg, 1)
            lse_pos = torch.logsumexp(lg.masked_fill(y == 0, -1e4), 1)
            out["act"] = (lse_all - lse_pos).mean()
            pos = lg[:, :, None] > lg[:, None, :]
            pairs = (y[:, :, None] * (1 - y[:, None, :]))
            out["act_pair_acc"] = (pos.float() * pairs).sum() / pairs.sum().clamp(min=1)
            total = total + cfg.w_act * out["act"]
        if cfg.w_val > 0:
            v6 = model.value(h6, hgg.repeat_interleave(6, 0))
            tgt6 = bank.ep_r[e6] * cfg.gamma_v ** (bank.ep_len[e6] - 1).float()
            out["val_grp"] = F.mse_loss(v6, tgt6)
            total = total + cfg.w_val * out["val_grp"]
    out["total"] = total
    return out


def progress_at(bank: Bank, eps, t):
    """Ground-truth subtask progress of hdf5 frames (crit.data.progress_from_subtasks), 0 for other sources."""
    sub = bank.ep_sub[eps].float()
    M = bank.ep_M[eps].float()
    starts = torch.cat([torch.zeros_like(sub[:, :1]), sub[:, :-1]], 1)
    tt = t.float()[:, None]
    k = ((sub <= tt) & (sub >= 0)).sum(1).float()  # completed subtasks
    kk = k.long().clamp(max=sub.shape[1] - 1)
    s = starts.gather(1, kk[:, None]).squeeze(1)
    e = sub.gather(1, kk[:, None]).squeeze(1)
    phase = ((t.float() - s) / (e - s).clamp(min=1)).clamp(0, 1)
    p = torch.where(k >= M, torch.ones_like(k), (k + phase) / M.clamp(min=1))
    return torch.where(bank.ep_src[eps] == 0, p, torch.zeros_like(p))


def train(cfg: Config, bank: Bank | None = None, log_path: str | None = None):
    torch.manual_seed(cfg.seed)
    bank = bank or Bank(pu=cfg.pu)
    gen = torch.Generator(device=bank.device).manual_seed(cfg.seed)
    vgen = torch.Generator(device=bank.device)
    smp = Sampler(bank, "train", cfg, gen)
    vsmp = Sampler(bank, "val", cfg, vgen)
    model = make_model(cfg).to(bank.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.03)
    out_dir = f"{cfg.out_dir}/{cfg.name}"
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/config.json", "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=1)
    log_path = log_path or f"{out_dir}/train_log.jsonl"
    logf = open(log_path, "w")
    t0 = time.time()
    run = {}
    print(f"[{cfg.name}] train groups {smp.n_groups} val groups {vsmp.n_groups} pools "
          f"{[len(p) for p in smp.pools]} val pools {[len(p) for p in vsmp.pools]}", flush=True)
    for step in range(1, cfg.steps + 1):
        model.train()
        L = losses(model, bank, smp, cfg, train=True)
        opt.zero_grad(set_to_none=True)
        L["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        for k, v in L.items():
            run[k] = run.get(k, 0.0) + float(v)
        if step % cfg.eval_every == 0 or step == cfg.steps:
            rec = {"step": step, "sec": round(time.time() - t0, 1), "lr": sched.get_last_lr()[0]}
            rec.update({f"train_{k}": v / cfg.eval_every for k, v in run.items()})
            run = {}
            model.eval()
            vgen.manual_seed(1234)
            with torch.no_grad():
                acc = {}
                for _ in range(4):
                    for k, v in losses(model, bank, vsmp, cfg, train=False).items():
                        acc[k] = acc.get(k, 0.0) + float(v) / 4
            rec.update({f"val_{k}": v for k, v in acc.items()})
            if hasattr(model, "log_scale"):
                rec["scale"] = float(model.scale())
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    torch.save({"state_dict": model.state_dict(), "config": dataclasses.asdict(cfg)}, f"{out_dir}/model.pt")
    logf.close()
    return model


def load_model(name: str, models_dir: str = "/high_perf_store3/users/fuhu/zero-wam/critic/outputs/models", device="cuda"):
    ck = torch.load(f"{models_dir}/{name}/model.pt", map_location="cpu")
    fields = {f.name for f in dataclasses.fields(Config)}
    cfg = Config(**{k: (tuple(v) if k == "src_w" else v) for k, v in ck["config"].items() if k in fields})
    m = make_model(cfg)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), cfg
