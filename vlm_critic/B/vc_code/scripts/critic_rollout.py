"""critic v1 and its baselines on the new rollouts (vlm_critic/GOAL.md 4.3, set `rollout`, roles val / test_seen /
test_unseen). Weights read only from critic/outputs/models/<name>/model.pt; code: the clone vlm_critic/A/clones/critic at
92526ba (crit.*).

  python scripts/critic_rollout.py features --gpus 0,...,7     # SigLIP features of every frame of the rollouts
  python scripts/critic_rollout.py score                        # all methods: readout chosen on rollout val
  python scripts/critic_rollout.py render_check --gpu 0         # 20 states: 256 render -> 128 vs direct 128 render

Images: the rollouts are linear-texture, 256 x 256, upright (vc.frames); the critic's unified format is the hdf5 one
(128 x 128, raw orientation, linear). So the decoded vc frame is turned back by 180 degrees and 2 x 2 averaged to 128
(no gxllll U-Net: that one maps default-texture frames to linear ones). Feature correction: critic's
feat_align.npz has no render -> recorded map (only gx_* and mh_*), so the features are not corrected (GOAL.md 4.3).
Reference goals: critic's own protocol (crit.evaluate.Evaluator.goals): the subtask end frames of the task's demo 0 in
critic's feature bank, plus its last frame (end goal of the handover readout).
Readout: crit.evaluate.Evaluator.candidates of each method kind, the one with the best pooled F1@10 on the rollout val
sub subset (GOAL.md 3.6) against the rollout subtask labels; t/T: the reference's boundaries at the same fraction.
Outputs: predictions/<method>/rollout_<role>_done.jsonl (score of the done query at frame t = progress p[t] of the chosen
readout), predictions/<method>/rollout_<role>_episodes.jsonl (boundaries and progress at the sub time points of the sub
subset), predictions/<method>@head/rollout_<role>_done.jsonl (critic, value_dgac: the success head at frame t).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import time

import numpy as np

from vc import episodes as E
from vc import paths as P
from vc import queries as Q
from vc import score as SC
from vc import sources as S

FEAT_ROOT = f"{P.DATA}/critic_feats"
CR_BANK = f"{P.CR}/outputs/features/bank"
METHODS = {  # name -> (scorer kind, model dir)
    "critic": ("critic", "critic"), "critic_s2k": ("critic", "critic_s2k"), "value_dgac": ("value", "value_dgac"),
    "progress_reg": ("progress", "progress_reg"), "siglip_cos": ("cosine", None), "time": ("time", None)}
HEAD = ("critic", "value_dgac")
ROLES = ("val", "test_seen", "test_unseen")


def feat_path(eid: str) -> str:
    e = S.parse_id(eid)
    return (f"{FEAT_ROOT}/{e['model']}/{e['step']}/{e['instruction']}/{e['suite']}/task_{e['task_id']:02d}/"
            f"init_{e['init_state']:02d}.npy")


def to_critic_format(img256: np.ndarray) -> np.ndarray:
    """upright 256 x 256 vc frame -> raw orientation, 2 x 2 average -> 128 x 128 uint8 (critic's unified format)."""
    x = img256[::-1, ::-1].astype(np.float32)
    x = x.reshape(128, 2, 128, 2, 3).mean(axis=(1, 3))
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def rollout_episodes(roles=ROLES) -> list[dict]:
    return [e for e in E.load() if e["source"] == "rollout" and e["role"] in roles]


# ---------------------------------------------------------------------------------------------------------------------
# features

def features_worker(shard: int, nshard: int) -> None:
    from crit.siglip import SiglipEncoder

    enc = SiglipEncoder(batch=256)
    eps = [e for i, e in enumerate(sorted(rollout_episodes(), key=lambda x: x["id"])) if i % nshard == shard]
    t0 = time.time()
    for n, e in enumerate(eps):
        p = feat_path(e["id"])
        if os.path.exists(p):
            continue
        fr = list(range(e["n_frames"]))
        out = []
        for cam in ("top", "wrist"):
            imgs = np.stack([to_critic_format(x) for x in S.read_frames(e["id"], cam, fr)])
            pooled, _ = enc(imgs)
            out.append(pooled)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.save(p + ".tmp.npy", np.stack(out, 1).astype(np.float16))
        os.replace(p + ".tmp.npy", p)
        if n % 100 == 0:
            print(f"shard {shard}: {n}/{len(eps)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"shard {shard}: done {len(eps)} in {time.time() - t0:.0f}s", flush=True)


def features(gpus: list[str], per_gpu: int) -> None:
    slots = [g for g in gpus for _ in range(per_gpu)]
    procs = []
    os.makedirs(f"{P.VA}/logs/m3", exist_ok=True)
    for i, g in enumerate(slots):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, XLA_PYTHON_CLIENT_MEM_FRACTION=str(round(0.8 / per_gpu, 2)))
        log = open(f"{P.VA}/logs/m3/critic_feats_{i:02d}.log", "a")
        procs.append(subprocess.Popen([sys.executable, __file__, "features_worker", "--shard", str(i), "--nshard",
                                       str(len(slots))], env=env, stdout=log, stderr=subprocess.STDOUT))
    rcs = [p.wait() for p in procs]
    print("feature workers:", rcs)


# ---------------------------------------------------------------------------------------------------------------------
# scoring

class Refs:
    """Reference demo 0 of each task in critic's feature bank: goal frame features (critic's goals: subtask end frames
    as stored by critic, then the demo's last frame)."""

    def __init__(self):
        with open(f"{CR_BANK}/episodes.json") as f:
            self.eps = json.load(f)
        self.feat = np.load(f"{CR_BANK}/feat.npy", mmap_mode="r")
        self.by = {(e["suite"], e["task"], e["demo"]): i for i, e in enumerate(self.eps) if e["source"] == "hdf5"}

    def ref(self, suite, task) -> int:
        return self.by[(suite, task, 0)]

    def goals(self, r: int) -> list[int]:
        e = self.eps[r]
        return [e["start"] + x for x in e["sub_end"]] + [e["start"] + e["length"] - 1]

    def frames(self, r: int) -> np.ndarray:
        e = self.eps[r]
        return np.asarray(self.feat[e["start"]:e["start"] + e["length"]], np.float32)


def method_scores(kind: str, model, obs: np.ndarray, goal_feats: np.ndarray, device: str = "cuda"):
    """crit.evaluate.Scorer.scores for features obs [T, 2, 1152] against goals [M + 1, 2, 1152] (action-free readout);
    also the success head against the final subgoal (goals[-2]) for critic / value models."""
    import torch
    import torch.nn.functional as F

    T = len(obs)
    M = len(goal_feats)
    if kind == "time":
        return np.zeros((T, M)), None
    if kind == "cosine":
        o = F.normalize(torch.from_numpy(obs).float(), dim=-1)
        g = F.normalize(torch.from_numpy(goal_feats).float(), dim=-1)
        return (0.5 * torch.einsum("tcd,kcd->tk", o, g)).numpy(), None
    with torch.no_grad():
        img = torch.from_numpy(obs.reshape(T, -1)).float().to(device)
        st = torch.zeros(T, 8, device=device)
        hs = torch.zeros(T, dtype=torch.bool, device=device)
        ch = torch.zeros(T, model.H, 7, device=device)
        na = torch.ones(T, device=device)
        gf = torch.from_numpy(goal_feats.reshape(M, -1)).float().to(device)
        if kind == "critic":
            h, zphi = model.phi(img, st, hs, ch, na)
            hg, zpsi = model.psi(gf)
            s = model.f(zphi, zpsi).cpu().numpy()
            v = None
            if model.value_head is not None:
                hgf, _ = model.psi(gf[-2:-1])
                v = model.value(h, hgf.expand(T, -1)).cpu().numpy()
            return s, v
        if kind == "value":
            h, _ = model.phi(img, st, hs, ch, na)
            hg, _ = model.psi(gf[-2:-1])
            v = model.value(h, hg.expand(T, -1)).cpu().numpy()
            return np.repeat(v[:, None], M, 1), v
        if kind == "progress":
            p = model(img, st, hs, ch, na, gf[-2:-1].expand(T, -1)).cpu().numpy()
            return np.repeat(p[:, None], M, 1), None
    raise ValueError(kind)


def score(methods: list[str]) -> None:
    import torch

    from crit import evaluate as CE
    from crit.train import load_model

    refs = Refs()
    eps_all = E.by_id()
    rows = rollout_episodes()
    subset = {r: {e["id"] for e in Q.sub_subset(list(E.load()), r)} for r in ROLES}
    sub_times = collections.defaultdict(set)
    for r in ROLES:
        for q in Q.load("rollout", r, "sub"):
            sub_times[q["episode"]].add(q["t"])
    done_q = {r: Q.load("rollout", r, "done") for r in ROLES}
    ref_cache = {}
    for name in methods:
        kind, mdir = METHODS[name]
        model = None
        if mdir is not None:
            model, cfg = load_model(mdir, device="cuda")
        t0 = time.time()
        ev = CE.Evaluator.__new__(CE.Evaluator)
        ev.gates = ("none", "abs", "rel")
        ev.eps = {}
        sc, val = {}, {}
        for e in rows:
            r = refs.ref(e["suite"], e["task"])
            if r not in ev.eps:
                ev.eps[r] = {"sub_end": refs.eps[r]["sub_end"], "length": refs.eps[r]["length"]}
            gidx = refs.goals(r)
            gf = np.asarray(refs.feat[gidx], np.float32)
            obs = np.load(feat_path(e["id"])).astype(np.float32)
            s, v = method_scores(kind, model, obs, gf)
            sc[e["id"]] = (r, s, v)
            if (name, r) not in ref_cache and kind != "time":
                ref_cache[(name, r)] = method_scores(kind, model, refs.frames(r), gf)[0]
        ref_scores = {r: ref_cache[(name, r)] for (n, r) in ref_cache if n == name}
        # readout chosen on the rollout val sub subset by pooled F1@10 against our labels
        cal = {i: (sc[i][0], sc[i][1]) for i in subset["val"]}
        if kind == "time":
            best = ("time", None)
        else:
            cands = ev.candidates(kind, cal, ref_scores, ("abs", "rel", "handover"))
            best, best_f1 = None, -1.0
            for mode, param in cands:
                counts = []
                for i, (r, s) in cal.items():
                    det, _ = ev.readout(kind, s, ref_scores.get(r), r, mode, param, len(s), with_progress=False)
                    gt = eps_all[i]["sub_ends"]
                    tp = SC.match_boundaries(det, gt, 10)
                    counts.append((tp, len(det) - tp, len(gt) - tp))
                f = SC.f1_from_counts(np.array(counts))
                if f > best_f1 + 1e-12:
                    best, best_f1 = (mode, param), f
        print(f"{name}: readout {best} ({time.time() - t0:.0f}s)", flush=True)
        for role in ROLES:
            d = f"{P.PREDICTIONS}/{name}"
            os.makedirs(d, exist_ok=True)
            det_p = {}
            for e in rows:
                if e["role"] != role:
                    continue
                r, s, v = sc[e["id"]]
                det, p = ev.readout(kind, s, ref_scores.get(r), r, best[0], best[1], len(s))
                det_p[e["id"]] = (det, np.asarray(p, float), v)
            with open(f"{d}/rollout_{role}_done.jsonl", "w") as f:
                for q in done_q[role]:
                    f.write(json.dumps({"qid": q["qid"], "score": float(det_p[q["episode"]][1][q["t"]])}) + "\n")
            with open(f"{d}/rollout_{role}_episodes.jsonl", "w") as f:
                for eid in sorted(subset[role]):
                    det, p, _ = det_p[eid]
                    f.write(json.dumps({"episode": eid, "det": [int(x) for x in det],
                                        "progress": {str(t): float(p[t]) for t in sorted(sub_times[eid])}}) + "\n")
            if name in HEAD:
                dh = f"{P.PREDICTIONS}/{name}@head"
                os.makedirs(dh, exist_ok=True)
                with open(f"{dh}/rollout_{role}_done.jsonl", "w") as f:
                    for q in done_q[role]:
                        f.write(json.dumps({"qid": q["qid"], "score": float(det_p[q["episode"]][2][q["t"]])}) + "\n")
        with open(f"{P.PREDICTIONS}/{name}/rollout_readout.json", "w") as f:
            json.dump({"method": name, "kind": kind, "model_dir": mdir, "readout": best,
                       "val_f1@10": None if kind == "time" else best_f1, "seconds": round(time.time() - t0, 1),
                       "feature_correction": "none (feat_align.npz has no render -> recorded map)",
                       "image_conversion": "vc frame (256 upright JPEG q95) -> rot180 -> 2x2 mean -> 128"}, f, indent=1)
        del model
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------------------
# render check

def render_check(n_states: int = 20) -> dict:
    import zlib

    from crit.render import StateRenderer
    from crit.siglip import SiglipEncoder

    rng = np.random.default_rng(0)
    eps = [e for e in rollout_episodes(("test_unseen", "val")) if e["suite"] in ("libero_spatial", "libero_object")]
    pick = [eps[i] for i in sorted(rng.choice(len(eps), n_states, replace=False))]
    enc = SiglipEncoder(batch=64)
    rows = []
    rend = {}
    for e in pick:
        z = np.load(e["path"])
        xml = zlib.decompress(bytes(z["xml_zlib"])).decode()
        f = int(rng.integers(0, e["n_frames"]))
        state = z["sim_state"][f]
        key = (e["suite"], e["task"])
        if key not in rend:
            rend[key] = (StateRenderer(e["suite"], e["task"], "linear", 256), StateRenderer(e["suite"], e["task"], "linear", 128))
        r256, r128 = rend[key]
        r256.load(xml)
        r128.load(xml)
        a256, w256 = r256.render(state)
        a128, w128 = r128.render(state)
        rec_top = S.read_frames(e["id"], "top", [f])[0]
        rec_wr = S.read_frames(e["id"], "wrist", [f])[0]

        def down(raw256):
            return raw256.astype(np.float32).reshape(128, 2, 128, 2, 3).mean(axis=(1, 3)).round().astype(np.uint8)

        imgs = np.stack([down(a256), a128, down(w256), w128, to_critic_format(rec_top), to_critic_format(rec_wr)])
        feats, _ = enc(imgs)
        feats = feats.astype(np.float32)

        def cos(i, j):
            return float(np.dot(feats[i], feats[j]) / (np.linalg.norm(feats[i]) * np.linalg.norm(feats[j])))

        rows.append({"episode": e["id"], "frame": f,
                     "top_256to128_vs_128": cos(0, 1), "wrist_256to128_vs_128": cos(2, 3),
                     "top_recorded_vc_vs_128": cos(4, 1), "wrist_recorded_vc_vs_128": cos(5, 3),
                     "top_pixel_mae_256to128_vs_128": float(np.abs(down(a256).astype(int) - a128.astype(int)).mean()),
                     "top_recorded_render_mae_256": float(np.abs(rec_top.astype(int) - a256[::-1, ::-1].astype(int)).mean())})
    summ = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("episode", "frame")}
    summ.update({k + "_min": float(np.min([r[k] for r in rows])) for k in rows[0] if k.endswith("vs_128")})
    out = {"n_states": len(rows), "mean": summ, "rows": rows}
    os.makedirs(f"{P.OUTPUTS}/m3", exist_ok=True)
    with open(f"{P.OUTPUTS}/m3/critic_render_check.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(summ, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "features_worker", "score", "render_check"])
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--per_gpu", type=int, default=2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    args = ap.parse_args()
    if args.cmd == "features":
        features(args.gpus.split(","), args.per_gpu)
    elif args.cmd == "features_worker":
        features_worker(args.shard, args.nshard)
    elif args.cmd == "score":
        score(args.methods)
    else:
        render_check()


if __name__ == "__main__":
    main()
