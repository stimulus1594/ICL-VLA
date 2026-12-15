"""Offline N-hat for CapPro (cappro GOAL.md 8, T2; method of necessity/GOAL.md section 4).

Query frames: the held-out part of $ZW/necessity/outputs/loss/queries.json (S1, S2, O1, O2, 80 frames each, 320 in
all; read-only), the same list every necessity model used. Per query frame and video condition
  correct  the task's LIBERO-Ego demo_00 (the video of the closed-loop h1)
  swap     the paired held-out task's demo_00 (S1<->S2, O1<->O2; h3)
  none     the released make_null_video_support (h2)
with the instruction (CapPro's protocol; "noinstr" = empty instruction, as h4 / h5 / h6, is computed too), the 8 noise
keys of necessity (jax.random.split(jax.random.fold_in(PRNGKey(noise_seed), qid), 8); each key is the rng of one
loss call with a batch of one, which draws (epsilon, tau) from it exactly as in training; train=False, so no image
augmentation).

Loss: the velocity MSE of the first 7 (real) action dims, averaged over the 50 steps and the 8 keys (necessity's L).
The released compute_loss averages over all 32 dims, so `action_error` below repeats the released
compute_loss_with_metrics / _compute_action_loss call by call (the model's own preprocess_observation, image encoders,
compute_caption_outputs, embed_prefix, embed_suffix, PaliGemma.llm, action_out_proj) and stops before the mean over
the action dims; its 32-dim mean is checked against the released compute_loss_with_metrics on the first frames
(stored as check_* in the npz). The 32-dim loss is stored as well. Caption loss (per frame; deterministic with
train=False): the released per-sample caption_loss for the caption of the frame's phase (data/captions_heldout and
data/phases/phases_heldout.json, written with the training rules; held-out captions are never trained on).

N_swap = mean over frames of [L(swap) - L(correct)], N_none = mean[L(none) - L(correct)], 95% intervals by bootstrap
over the 320 frames (10,000 resamples), per task too. necessity's V-R / V-P values are recomputed from its npz files
with the same code.

  source $CP/env.sh; cd $CP/code
  CUDA_VISIBLE_DEVICES=0 python -m contextflow.cappro_nhat run --config cappro_l36 --step 29999
  python -m contextflow.cappro_nhat summary          # outputs/report/nhat.json (+ markdown for REPORT.md)
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import time

import numpy as np

CP = pathlib.Path(os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro"))
ZW = pathlib.Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
QUERIES = ZW / "necessity" / "outputs" / "loss" / "queries.json"
NEC_LOSS = ZW / "necessity" / "outputs" / "loss"
OUT = CP / "outputs" / "loss"
CONDS = ("correct", "swap", "none")
INSTR = ("instr", "noinstr")
LOSS_DIMS = 7


def action_error(model, rng, observation, actions, *, train: bool = False):
    """Per-dim squared velocity error [b, ah, ad] and the per-sample caption metrics (or None), computed exactly as the
    released Pi0.compute_loss_with_metrics + _compute_action_loss (openpi/models/pi0.py of the release), which return
    the mean over the last axis instead."""
    import jax
    import jax.numpy as jnp

    from openpi.models import model as _model

    preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
    observation = _model.preprocess_observation(preprocess_rng, observation, train=train)
    robot_image_tokens = model._encode_robot_images(observation)
    support_image_tokens = model._encode_support_images(observation) if model.use_support_context else None
    caption_metrics, cap_tokens, cap_mask = None, None, None
    if model.use_caption_supervision:
        caption_metrics, cap_tokens, cap_mask = model.compute_caption_outputs(
            observation, support_image_tokens=support_image_tokens, robot_image_tokens=robot_image_tokens)
        if not model.use_caption_action_guidance:
            cap_tokens, cap_mask = None, None
    batch_shape = actions.shape[:-2]
    noise = jax.random.normal(noise_rng, actions.shape)
    time_ = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
    te = time_[..., None, None]
    x_t = te * noise + (1 - te) * actions
    u_t = noise - actions
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(
        observation, support_image_tokens=support_image_tokens, caption_semantic_tokens=cap_tokens,
        caption_semantic_mask=cap_mask, robot_image_tokens=robot_image_tokens)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(observation, x_t, time_)
    from openpi.models.pi0 import make_attn_mask

    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    attn_mask = make_attn_mask(input_mask, ar_mask)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    (_, suffix_out), _ = model.PaliGemma.llm([prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions,
                                             adarms_cond=[None, adarms_cond])
    v_t = model.action_out_proj(suffix_out[:, -model.action_horizon:])
    return jnp.square(v_t - u_t), caption_metrics


def noise_keys(qids, noise_seed: int, k: int):
    import jax
    import jax.numpy as jnp

    base = jax.random.PRNGKey(noise_seed)
    return np.asarray(jax.vmap(lambda q: jax.random.split(jax.random.fold_in(base, q), k))(jnp.asarray(np.asarray(qids, np.uint32))))


class Inputs:
    """Numpy observation dicts for the held-out query frames (CapPro's training format, contextflow.cappro_data)."""

    def __init__(self, cfg):
        from contextflow import data as cfdata
        from contextflow.cappro_data import CaptionTable
        from libero_icl.episodes import list_episodes
        from openpi.models import tokenizer as _tokenizer
        from openpi.policies import support_video as _sv

        self.cfg, self.m = cfg, cfg.model
        self.norm = cfdata.load_norm_stats(f"{cfg.norm_stats_dir}/norm_stats.json")
        self.tok = _tokenizer.PaligemmaTokenizer(self.m.max_token_len)
        self.eps = {(e.task_id, e.ep): e for e in list_episodes(cfg.data_dir)}
        self.bank = _sv.SupportVideoBank(cfg.bank_root, num_frames=self.m.num_support_frames)
        self.null = _sv.make_null_video_support(num_frames=self.m.num_support_frames)
        self.captions = (CaptionTable(str(CP / "data" / "captions_heldout"), str(CP / "data" / "phases" / "phases_heldout.json"),
                                      self.m.caption_max_len) if self.m.use_caption_supervision else None)

    def video(self, ego: str | None) -> dict:
        if ego is None:
            return dict(self.null)
        suite_task, sid = ego.rsplit("/", 1)
        suite, task = suite_task.split("/")
        return self.bank.load(f"{suite}_{task}", "libero", sid, "ego")

    def frame(self, q: dict, instr: bool, ego: str | None) -> tuple[dict, np.ndarray]:
        from contextflow import data as cfdata
        from contextflow.cappro_model import robot_observation
        from libero_icl.episodes import action_chunk

        e = self.eps[(q["task"], q["ep"])]
        s = q["frame"]
        state_n = cfdata.quantile_normalize(np.asarray(e.load("state")[s], np.float32), self.norm["state"])
        tokens, mask = self.tok.tokenize(q["prompt"] if instr else "", state_n)
        obs = robot_observation(e.load("top_image")[s], e.load("wrist_image")[s], state_n, tokens, mask, self.m.action_dim)
        a = cfdata.quantile_normalize(action_chunk(np.asarray(e.load("actions")), s, self.m.action_horizon)[:, :7],
                                      self.norm["actions"])
        acts = np.pad(a, ((0, 0), (0, self.m.action_dim - 7))).astype(np.float32)
        if self.m.use_support_context:
            obs.update(self.video(ego))
            obs["chunk_progress"] = np.asarray([s / (e.length - 1)], np.float32)
        if self.captions is not None:
            obs.update(self.captions.sample_fields(q["task"], q["ep"], s))
        return obs, acts


def run(args) -> None:
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp

    from contextflow import cappro_config
    from openpi.models import model as _model

    qs = json.loads(QUERIES.read_text())
    held = [q for q in qs["queries"] if q["split"] == "held"]
    groups = {g["gid"]: g for g in qs["groups"] if g["split"] == "held"}
    assert len(held) == 320 and len(groups) == 40
    cfg = cappro_config.get_config(args.config)
    ckpt = CP / "checkpoints" / args.config / "run" / str(args.step) if args.checkpoint is None else pathlib.Path(args.checkpoint)
    params = _model.restore_params(ckpt / "params", dtype=jnp.bfloat16)  # as the evaluation policy
    model = cfg.model.load(params)
    model.eval()
    graphdef, state = nnx.split(model)
    inp = Inputs(cfg)
    keys = noise_keys([q["qid"] for q in held], qs["noise_seed"], qs["num_noise"])  # [320, 8, 2]

    @jax.jit
    def per_key(state, key, obs, acts):
        m = nnx.merge(graphdef, state)
        err, cap = action_error(m, key, obs, acts)
        out = {"l7": jnp.mean(err[..., :LOSS_DIMS], axis=(-1, -2)), "l32": jnp.mean(err, axis=(-1, -2))}
        if cap is not None:
            out["cap"] = cap["caption_loss"]
        return out

    vkeys = jax.jit(jax.vmap(per_key, in_axes=(None, 0, None, None)))

    @jax.jit
    def released(state, key, obs, acts):
        m = nnx.merge(graphdef, state)
        loss, metrics = m.compute_loss_with_metrics(key, obs, acts, train=False)
        return metrics["action_loss"]

    res = {f"{c}__{i}__{k}": np.zeros((320, qs["num_noise"]) if k != "cap" else (320,), np.float32)
           for c in CONDS for i in INSTR for k in ("l7", "l32", "cap")}
    check = []
    t0 = time.time()
    for qi, q in enumerate(held):
        g = groups[q["group"]]
        for c in CONDS:
            ego = None if c == "none" else g["demos"][c]["ego"]
            for instr in INSTR:
                obs, acts = inp.frame(q, instr == "instr", ego)
                batch = jax.tree.map(lambda x: jnp.asarray(x)[None], obs)
                o = _model.Observation.from_dict(batch)
                a = jnp.asarray(acts)[None]
                r = vkeys(state, jnp.asarray(keys[qi]), o, a)
                res[f"{c}__{instr}__l7"][qi] = np.asarray(r["l7"])[:, 0]
                res[f"{c}__{instr}__l32"][qi] = np.asarray(r["l32"])[:, 0]
                if "cap" in r:
                    res[f"{c}__{instr}__cap"][qi] = float(np.asarray(r["cap"])[0, 0])
                if qi < 2 and instr == "instr":  # the released loss with the same key equals the 32-dim mean
                    ref = float(released(state, jnp.asarray(keys[qi][0]), o, a))
                    check.append({"qid": q["qid"], "cond": c, "released_action_loss": ref,
                                  "ours_32dim": float(res[f"{c}__instr__l32"][qi][0]),
                                  "rel_diff": abs(ref - float(res[f"{c}__instr__l32"][qi][0])) / abs(ref)})
        if qi % 40 == 0:
            print(f"{time.strftime('%F %T', time.gmtime())} {qi}/320 frames, {time.time() - t0:.0f}s", flush=True)
    meta = {"config": args.config, "step": args.step, "checkpoint": str(ckpt), "host": socket.gethostname(),
            "time_utc": time.strftime("%F %T", time.gmtime()), "queries": str(QUERIES), "noise_seed": qs["noise_seed"],
            "num_noise": qs["num_noise"], "loss_dims": LOSS_DIMS, "check_released_vs_ours": check,
            "seconds": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{args.config}_{args.step}.npz", **res, qid=np.asarray([q["qid"] for q in held]),
             task=np.asarray([q["task"] for q in held]), meta=json.dumps(meta))
    print(json.dumps(meta, indent=1))


def boot(x: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def nhat(correct: np.ndarray, swap: np.ndarray, none: np.ndarray, task: np.ndarray) -> dict:
    """Per-frame losses (mean over the noise keys) -> L, N_swap, N_none with bootstrap intervals, overall and per task."""
    out = {"L_correct": float(correct.mean()), "L_swap": float(swap.mean()), "L_none": float(none.mean()),
           "N_swap": boot(swap - correct), "N_none": boot(none - correct), "per_task": {}}
    for t in sorted(set(task.tolist())):
        sel = task == t
        out["per_task"][int(t)] = {"L_correct": float(correct[sel].mean()), "N_swap": boot(swap[sel] - correct[sel]),
                                   "N_none": boot(none[sel] - correct[sel])}
    return out


def summary(args) -> None:
    rows = {}
    for p in sorted(OUT.glob("*.npz")):
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        key = f"{meta['config']}_{meta['step']}"
        rows[key] = {"meta": meta}
        for instr in INSTR:
            l7 = {c: z[f"{c}__{instr}__l7"].mean(1) for c in CONDS}
            rows[key][instr] = nhat(l7["correct"], l7["swap"], l7["none"], z["task"])
            cap = {c: z[f"{c}__{instr}__cap"] for c in CONDS}
            if np.any(cap["correct"]):
                rows[key][instr]["caption"] = {"L_correct": float(cap["correct"].mean()), "L_swap": float(cap["swap"].mean()),
                                               "L_none": float(cap["none"].mean()),
                                               "N_swap": boot(cap["swap"] - cap["correct"]), "N_none": boot(cap["none"] - cap["correct"])}
    nec = {}
    qs = {q["qid"]: q for q in json.loads(QUERIES.read_text())["queries"]}
    for name in ("vid_a_s42", "vid_a_s43", "vid_b_s42", "vid_b_s43", "vid_a_ds_s42", "vid_b_ds_s42"):
        for step in (10000, 19999):
            p = NEC_LOSS / f"{name}_{step}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            task = np.asarray([qs[int(q)]["task"] for q in z["qid_held"]])  # task of each row of necessity's held block
            nec[f"{name}_{step}"] = {instr: nhat(*(z[f"held__{c}__{instr}"].mean(1) for c in CONDS), task) for instr in INSTR}
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "units": "velocity MSE of the 7 action dims",
           "cappro": rows, "necessity_recomputed": nec, "necessity_files": str(NEC_LOSS)}
    out["markdown"] = markdown(out)
    (CP / "outputs" / "report" / "nhat.json").write_text(json.dumps(out, indent=1))
    print(out["markdown"])


def markdown(r: dict) -> str:
    def f(x):
        return f"{1e3 * x[0]:+.2f} [{1e3 * x[1]:+.2f}, {1e3 * x[2]:+.2f}]"

    L = ["### 离线 N̂（留出任务 320 个查询帧，单位 1e-3，7 维速度 MSE；方括号是按帧 bootstrap 的 95% 区间）", "",
         "| 模型 | 步数 | 指令 | L(正确) | L(配对任务视频) | L(屏蔽) | N̂_swap | N̂_none |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, v in r["cappro"].items():
        cfg, step = v["meta"]["config"], v["meta"]["step"]
        for instr in INSTR:
            x = v[instr]
            L.append(f"| {cfg} | {step} | {'给' if instr == 'instr' else '不给'} | {x['L_correct']:.4f} | {x['L_swap']:.4f} | "
                     f"{x['L_none']:.4f} | {f(x['N_swap'])} | {f(x['N_none'])} |")
    for key, v in r["necessity_recomputed"].items():
        for instr in INSTR:
            x = v[instr]
            L.append(f"| {key.rsplit('_', 1)[0]}（necessity） | {key.rsplit('_', 1)[1]} | {'给' if instr == 'instr' else '不给'} | "
                     f"{x['L_correct']:.4f} | {x['L_swap']:.4f} | {x['L_none']:.4f} | {f(x['N_swap'])} | {f(x['N_none'])} |")
    caps = [(v["meta"]["config"], v["meta"]["step"], v["instr"]["caption"]) for v in r["cappro"].values() if "caption" in v["instr"]]
    if caps:
        L += ["", "caption loss（每帧本阶段描述的平均 NLL，给指令；caption 分支本身不看指令）：", "",
              "| 模型 | 步数 | 正确视频 | 配对任务视频 | 屏蔽视频 | 配对 − 正确 [95%] | 屏蔽 − 正确 [95%] |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for cfg, step, c in caps:
            L.append(f"| {cfg} | {step} | {c['L_correct']:.3f} | {c['L_swap']:.3f} | {c['L_none']:.3f} | "
                     f"{c['N_swap'][0]:+.3f} [{c['N_swap'][1]:+.3f}, {c['N_swap'][2]:+.3f}] | "
                     f"{c['N_none'][0]:+.3f} [{c['N_none'][1]:+.3f}, {c['N_none'][2]:+.3f}] |")
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "summary"])
    p.add_argument("--config", default="cappro_l36")
    p.add_argument("--step", type=int, default=29999)
    p.add_argument("--checkpoint", default=None)
    args = p.parse_args()
    {"run": run, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
