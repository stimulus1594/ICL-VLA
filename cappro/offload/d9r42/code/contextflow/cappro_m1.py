"""cappro M1 (GOAL.md 10): merged-tree consistency and the untrained CapPro.

  batch        4 real training frames (one training task per suite, episode 0, frame length // 3), in openpi's
               observation format (contextflow.cappro_model), plus each task's LIBERO-Ego demo_00 from the support
               bank -> $CP/outputs/m1/batch.npz
  loss         (one process) compute_loss of a pi0.5 Pi0 built by the openpi on PYTHONPATH (merged tree or upstream
               icl/openpi), with the released CapPro fields at their defaults (use_support_context=False,
               use_caption_supervision=False), params = pi05_base (variant base: gemma_2b / gemma_300m; variant lora:
               gemma_2b_lora / gemma_300m_lora, the LoRA tensors from the model's random init with key 0), the batch,
               jax.random.key(rng), train=False. Writes the per-step losses and a fingerprint of all parameters.
  consistency  runs `loss` for both trees in float32 (JAX_DEFAULT_MATMUL_PRECISION=highest) and bfloat16, plus a
               second rng, on 8 GPUs, and compares -> $CP/outputs/m1/consistency.json
  untrained    pi05_base + randomly initialised CapPro modules (cappro_l36's model config), and the baseline
               (pi05lora_l36): lists loaded / new parameters, compute_loss_with_metrics and sample_actions on the
               batch (bf16 model, frozen weights bf16, trainable float32, as in training) -> $CP/outputs/m1/untrained.json;
               --save writes the params as a checkpoint for the M1 evaluation run.

  source $CP/env.sh; cd $CP/code
  python -m contextflow.cappro_m1 batch
  python -m contextflow.cappro_m1 consistency
  python -m contextflow.cappro_m1 untrained --save $CP/checkpoints/cappro_l36_untrained/run/0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

import numpy as np

CP_ROOT = os.environ.get("CP_ROOT", "/high_perf_store3/users/fuhu/zero-wam/cappro")
CF_ROOT = os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05")
ZW_ROOT = os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam")
PI05_BASE = f"{os.environ.get('SHARED_ROOT', '/high_perf_store3/users/fuhu/shared')}/models/pi05_base/params"
OUT = pathlib.Path(CP_ROOT) / "outputs" / "m1"
BATCH = OUT / "batch.npz"
MERGED_SRC = f"{CP_ROOT}/code/third_party/openpi/src"
UPSTREAM_SRC = f"{ZW_ROOT}/icl/openpi/src"
VARIANTS = {"base": ("gemma_2b", "gemma_300m"), "lora": ("gemma_2b_lora", "gemma_300m_lora")}


def _now() -> str:
    return time.strftime("%F %T", time.gmtime())


def build_batch(args) -> None:
    from contextflow import cappro_bank, data as _data
    from contextflow.cappro_model import robot_observation
    from libero_icl.episodes import action_chunk, list_episodes
    from openpi.models import tokenizer as _tokenizer

    splits = json.load(open(f"{CF_ROOT}/data/splits.json"))
    suite_map = {o["cf_task_id"]: o for o in json.load(open(f"{CF_ROOT}/data/libero4/suite_map.json"))}
    train_ids = [100 + i for i in splits["text_train_task_indices"]]
    picks = []
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        picks.append(next(t for t in train_ids if suite_map[t]["suite"] == suite))
    norm = _data.load_norm_stats(f"{CF_ROOT}/data/norm_stats.json")
    tok = _tokenizer.PaligemmaTokenizer(128)
    rows, meta = [], []
    for t in picks:
        ep = list_episodes(f"{CF_ROOT}/data/libero4", [t])[0]
        s = ep.length // 3
        state_n = _data.quantile_normalize(np.asarray(ep.load("state")[s], np.float32), norm["state"])
        tokens, mask = tok.tokenize(ep.prompt, state_n)
        obs = robot_observation(ep.load("top_image")[s], ep.load("wrist_image")[s], state_n, tokens, mask)
        acts = _data.quantile_normalize(action_chunk(np.asarray(ep.load("actions")), s, 50)[:, :7], norm["actions"])
        obs["actions"] = np.pad(acts, ((0, 0), (0, 25))).astype(np.float32)
        o = suite_map[t]
        sup = np.load(cappro_bank.view_dir(cappro_bank.task_name(o["suite"], o["suite_task_id"]), "demo_00") / "frames.npy")
        smeta = json.loads((cappro_bank.view_dir(cappro_bank.task_name(o["suite"], o["suite_task_id"]), "demo_00")
                            / "meta.json").read_text())
        obs["support_images"], obs["support_frame_progress"] = sup, np.asarray(smeta["progress"], np.float32)
        obs["chunk_progress"] = np.asarray([s / (ep.length - 1)], np.float32)
        rows.append(obs)
        meta.append({"cf_task_id": t, "suite": o["suite"], "suite_task_id": o["suite_task_id"], "episode": ep.ep,
                     "frame": s, "length": ep.length, "prompt": ep.prompt, "state_n": state_n.tolist(),
                     "support_video": f"{o['suite']}/task{o['suite_task_id']:02d}/demo_00"})
    arrays = {
        "top": np.stack([r["image"]["base_0_rgb"] for r in rows]),
        "wrist": np.stack([r["image"]["left_wrist_0_rgb"] for r in rows]),
        "state": np.stack([r["state"] for r in rows]),
        "tokens": np.stack([r["tokenized_prompt"] for r in rows]),
        "token_mask": np.stack([r["tokenized_prompt_mask"] for r in rows]),
        "actions": np.stack([r["actions"] for r in rows]),
        "support_images": np.stack([r["support_images"] for r in rows]),
        "support_frame_progress": np.stack([r["support_frame_progress"] for r in rows]),
        "chunk_progress": np.stack([r["chunk_progress"] for r in rows]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(BATCH, **arrays, meta=json.dumps(meta))
    print(f"wrote {BATCH}: {[(m['cf_task_id'], m['suite'], m['frame']) for m in meta]}")


def load_batch(with_support: bool = False) -> tuple[dict, np.ndarray, list[dict]]:
    z = np.load(BATCH)
    b = z["top"].shape[0]
    d = {
        "image": {"base_0_rgb": z["top"], "left_wrist_0_rgb": z["wrist"], "right_wrist_0_rgb": np.zeros_like(z["top"])},
        "image_mask": {"base_0_rgb": np.ones(b, bool), "left_wrist_0_rgb": np.ones(b, bool),
                       "right_wrist_0_rgb": np.zeros(b, bool)},
        "state": z["state"], "tokenized_prompt": z["tokens"], "tokenized_prompt_mask": z["token_mask"],
    }
    if with_support:
        d.update(support_images=z["support_images"], support_image_mask=np.ones(z["support_images"].shape[:2], bool),
                 support_frame_progress=z["support_frame_progress"], chunk_progress=z["chunk_progress"])
    return d, z["actions"], json.loads(str(z["meta"]))


def _fingerprint(pure: dict) -> str:
    import flax.traverse_util as tu

    h = hashlib.sha256()
    for k, v in sorted(tu.flatten_dict(pure, sep="/").items()):
        a = np.asarray(v)
        h.update(k.encode())
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def run_loss(args) -> None:
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp

    import openpi
    from contextflow.cappro_model import merge_pi05_base
    from openpi.models import model as _model
    from openpi.models import pi0_config
    from openpi.models import tokenizer as _tokenizer

    tree = "merged" if os.path.dirname(openpi.__file__).startswith(MERGED_SRC) else "upstream"
    assert tree == args.tree, (tree, args.tree, openpi.__file__)
    t0 = time.time()
    d, actions, meta = load_batch()
    tok = _tokenizer.PaligemmaTokenizer(128)
    for i, m in enumerate(meta):  # this tree's tokenizer gives the stored tokens
        tk, mk = tok.tokenize(m["prompt"], np.asarray(m["state_n"], np.float32))
        assert np.array_equal(tk, d["tokenized_prompt"][i]) and np.array_equal(mk, d["tokenized_prompt_mask"][i]), i
    pv, av = VARIANTS[args.variant]
    cfg = pi0_config.Pi0Config(pi05=True, dtype=args.dtype, paligemma_variant=pv, action_expert_variant=av,
                               action_dim=32, action_horizon=50, max_token_len=128)
    model = cfg.create(jax.random.key(0))
    graphdef, state = nnx.split(model)
    ckpt = _model.restore_params(PI05_BASE, restore_type=np.ndarray)
    merged, report = merge_pi05_base(state.to_pure_dict(), ckpt)
    del ckpt
    state.replace_by_pure_dict(merged)
    model = nnx.merge(graphdef, state)
    fp = _fingerprint(nnx.state(model).to_pure_dict())
    obs = _model.Observation.from_dict(jax.tree.map(jnp.asarray, d))

    @nnx.jit
    def loss_fn(m, rng, o, a):
        return m.compute_loss(rng, o, a, train=False)

    loss = np.asarray(loss_fn(model, jax.random.key(args.rng), obs, jnp.asarray(actions)), np.float64)
    out = {"tree": tree, "openpi": os.path.dirname(openpi.__file__), "variant": args.variant, "dtype": args.dtype,
           "rng": args.rng, "matmul_precision": os.environ.get("JAX_DEFAULT_MATMUL_PRECISION"),
           "mean_loss": float(loss.mean()), "loss": loss.tolist(), "param_fingerprint": fp,
           "num_params_loaded": len(report["loaded"]), "num_params_new": len(report["new"]), "new_params": report["new"],
           "seconds": round(time.time() - t0, 1), "host": socket.gethostname(), "time_utc": _now()}
    pathlib.Path(args.out).write_text(json.dumps(out))
    print(f"{tree} {args.variant} {args.dtype} rng {args.rng}: mean loss {out['mean_loss']:.8f}, params {fp[:12]}, "
          f"{len(report['new'])} new params, {out['seconds']}s")


def consistency(args) -> None:
    runs = [("merged", "base", "float32", 0), ("upstream", "base", "float32", 0),
            ("merged", "base", "bfloat16", 0), ("upstream", "base", "bfloat16", 0),
            ("merged", "base", "float32", 1), ("merged", "base", "bfloat16", 1),
            ("merged", "lora", "float32", 0), ("upstream", "lora", "float32", 0)]
    log_dir = pathlib.Path(CP_ROOT) / "logs" / "m1"
    log_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    for g, (tree, variant, dtype, rng) in enumerate(runs):
        name = f"loss_{tree}_{variant}_{dtype}_rng{rng}"
        out = OUT / f"{name}.json"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % 8))
        if tree == "upstream":
            env["PYTHONPATH"] = env["PYTHONPATH"].replace(MERGED_SRC, UPSTREAM_SRC)
            assert UPSTREAM_SRC in env["PYTHONPATH"] and MERGED_SRC not in env["PYTHONPATH"]
        if dtype == "float32":
            env["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
        else:
            env.pop("JAX_DEFAULT_MATMUL_PRECISION", None)
        cmd = [sys.executable, "-m", "contextflow.cappro_m1", "loss", "--tree", tree, "--variant", variant, "--dtype",
               dtype, "--rng", str(rng), "--out", str(out)]
        log = open(log_dir / f"{name}.log", "w")
        procs.append((name, out, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                   cwd=pathlib.Path(__file__).resolve().parents[1])))
        print(f"{_now()} started {name} on GPU {g % 8}", flush=True)
    res = {}
    for name, out, p in procs:
        p.wait()
        if p.returncode != 0:
            raise SystemExit(f"{name} failed (exit {p.returncode}), see {log_dir}/{name}.log")
        res[name] = json.loads(out.read_text())

    def rel(a, b):
        la, lb = np.asarray(res[a]["loss"]), np.asarray(res[b]["loss"])
        return {"a": a, "b": b, "mean_a": res[a]["mean_loss"], "mean_b": res[b]["mean_loss"],
                "rel_diff_mean": abs(res[a]["mean_loss"] - res[b]["mean_loss"]) / abs(res[b]["mean_loss"]),
                "max_abs_diff_elem": float(np.abs(la - lb).max()),
                "max_abs_diff_elem_over_mean": float(np.abs(la - lb).max() / np.abs(lb).mean()),
                "same_params": res[a]["param_fingerprint"] == res[b]["param_fingerprint"],
                "bitwise_equal": bool(np.array_equal(la, lb))}

    comps = {
        "float32_merged_vs_upstream": rel("loss_merged_base_float32_rng0", "loss_upstream_base_float32_rng0"),
        "bfloat16_merged_vs_upstream": rel("loss_merged_base_bfloat16_rng0", "loss_upstream_base_bfloat16_rng0"),
        "float32_lora_merged_vs_upstream": rel("loss_merged_lora_float32_rng0", "loss_upstream_lora_float32_rng0"),
        "control_float32_rng0_vs_rng1": rel("loss_merged_base_float32_rng1", "loss_merged_base_float32_rng0"),
        "control_bfloat16_rng0_vs_rng1": rel("loss_merged_base_bfloat16_rng1", "loss_merged_base_bfloat16_rng0"),
        "merged_bfloat16_vs_float32": rel("loss_merged_base_bfloat16_rng0", "loss_merged_base_float32_rng0"),
    }
    f32 = comps["float32_merged_vs_upstream"]["rel_diff_mean"]
    ok = (f32 < 1e-5 and comps["float32_lora_merged_vs_upstream"]["rel_diff_mean"] < 1e-5
          and all(c["same_params"] for k, c in comps.items() if "merged_vs_upstream" in k)
          and comps["control_float32_rng0_vs_rng1"]["rel_diff_mean"] > 100 * max(f32, comps["bfloat16_merged_vs_upstream"]["rel_diff_mean"], 1e-12))
    summary = {"host": socket.gethostname(), "time_utc": _now(), "batch": str(BATCH), "comparisons": comps,
               "criterion": "float32 rel diff of the mean loss < 1e-5 (base and lora), same parameters, rng control >> both",
               "pass": bool(ok), "runs": {k: {kk: v[kk] for kk in ("tree", "openpi", "variant", "dtype", "rng",
                                                                    "matmul_precision", "mean_loss", "param_fingerprint",
                                                                    "num_params_loaded", "num_params_new", "seconds")}
                                         for k, v in res.items()}}
    (OUT / "consistency.json").write_text(json.dumps(summary, indent=1))
    for k, c in comps.items():
        print(f"{k:34s} mean {c['mean_a']:.8f} vs {c['mean_b']:.8f}  rel {c['rel_diff_mean']:.3e}  "
              f"max|d| {c['max_abs_diff_elem']:.3e}  bitwise {c['bitwise_equal']}  same params {c['same_params']}")
    print(f"pass: {ok}; written {OUT / 'consistency.json'}")


def untrained(args) -> None:
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp

    from contextflow import cappro_data
    from contextflow.cappro_model import baseline_model, cappro_model, merge_pi05_base, param_groups
    from openpi.models import model as _model
    import openpi.shared.nnx_utils as nnx_utils

    d_sup, actions, meta = load_batch(with_support=True)
    cap = cappro_data.CaptionTable()
    for i, m in enumerate(meta):  # the caption of the phase the frame is in (data/captions, data/phases)
        c = cap.sample_fields(m["cf_task_id"], m["episode"], m["frame"])
        for k, v in c.items():
            d_sup.setdefault(k, []).append(v)
        meta[i]["caption"] = cap.caption_text(m["cf_task_id"], m["episode"], m["frame"])
    for k in cappro_data.CAPTION_FIELDS:
        d_sup[k] = np.stack(d_sup[k])
    ckpt = _model.restore_params(PI05_BASE, restore_type=np.ndarray)
    out = {"host": socket.gethostname(), "time_utc": _now(), "batch": [
        {k: m[k] for k in ("cf_task_id", "suite", "frame", "prompt", "support_video", "caption")} for m in meta]}
    for name, cfg in (("cappro_l36", cappro_model()), ("pi05lora_l36", baseline_model())):
        t0 = time.time()
        model = cfg.create(jax.random.key(42))
        graphdef, state = nnx.split(model)
        merged, report = merge_pi05_base(state.to_pure_dict(), ckpt)
        state.replace_by_pure_dict(merged)
        # as in training (cappro_train.init_train_state): frozen weights in bf16, trainable ones in float32
        trainable = nnx.All(nnx.Param, nnx.Not(cfg.get_freeze_filter()))
        state = nnx_utils.state_map(state, cfg.get_freeze_filter(), lambda p: p.replace(p.value.astype(jnp.bfloat16)))
        state = nnx_utils.state_map(state, trainable, lambda p: p.replace(p.value.astype(jnp.float32)))
        model = nnx.merge(graphdef, state)
        d = d_sup if cfg.use_support_context else load_batch()[0]
        obs = _model.Observation.from_dict(jax.tree.map(jnp.asarray, d))

        @nnx.jit
        def loss_fn(m, rng, o, a):
            loss, metrics = m.compute_loss_with_metrics(rng, o, a, train=True)
            return jnp.mean(loss), metrics

        loss, metrics = loss_fn(model, jax.random.key(0), obs, jnp.asarray(actions))
        t_loss = time.time() - t0
        sample = nnx_utils.module_jit(model.sample_actions)
        acts = np.asarray(sample(jax.random.key(1), obs, num_steps=10))
        t1 = time.time()
        acts = np.asarray(sample(jax.random.key(2), obs, num_steps=10))
        t_sample = time.time() - t1
        n_tr = sum(int(x.size) for x in jax.tree.leaves(nnx.state(model, trainable)))
        out[name] = {
            "model": {k: v for k, v in vars(cfg).items()},
            "loss": float(loss), "metrics": {k: float(v) for k, v in metrics.items()},
            "actions_shape": list(acts.shape), "actions_finite": bool(np.isfinite(acts).all()),
            "actions_abs_mean": float(np.abs(acts[..., :7]).mean()), "sample_seconds_batch4": round(t_sample, 3),
            "loaded_from_pi05_base": len(report["loaded"]), "new": report["new"], "new_groups": param_groups(report["new"]),
            "loaded_groups": param_groups(report["loaded"]), "shape_mismatch": report["shape_mismatch"],
            "unused_checkpoint_keys": report["unused_checkpoint_keys"], "trainable_params": n_tr,
            "seconds_build_and_loss": round(t_loss, 1),
        }
        print(f"{name}: loss {float(loss):.4f} {json.dumps(out[name]['metrics'])}; actions {acts.shape} finite "
              f"{out[name]['actions_finite']}; sample {t_sample:.2f}s (batch 4); {len(report['loaded'])} loaded, "
              f"{len(report['new'])} new {out[name]['new_groups']}; trainable {n_tr / 1e6:.1f}M", flush=True)
        if args.save and name == "cappro_l36":
            import orbax.checkpoint as ocp

            path = pathlib.Path(args.save).resolve() / "params"
            path.parent.mkdir(parents=True, exist_ok=True)
            with ocp.PyTreeCheckpointer() as ckptr:
                ckptr.save(path, {"params": nnx.state(model).to_pure_dict()})
            out[name]["saved"] = str(path)
            print(f"saved {path}")
        del model, state, merged
    (OUT / "untrained.json").write_text(json.dumps(out, indent=1, default=str))


def b0_actions(args) -> None:
    """(one process) B0's evaluation policy (contextflow.policy, config b0, step 29999) on the 4 batch frames with a
    fixed seed, under the openpi on PYTHONPATH; writes the action chunks."""
    import openpi
    from contextflow.policy import ContextFlowPolicy

    tree = "merged" if os.path.dirname(openpi.__file__).startswith(MERGED_SRC) else "upstream"
    z = np.load(BATCH)
    meta = json.loads(str(z["meta"]))
    pol = ContextFlowPolicy("b0", f"{CF_ROOT}/outputs/checkpoints/b0/run/29999", demo="none", seed=7)
    from libero_icl.episodes import list_episodes

    acts = []
    for i, m in enumerate(meta):
        ep = list_episodes(f"{CF_ROOT}/data/libero4", [m["cf_task_id"]])[0]
        state = np.asarray(ep.load("state")[m["frame"]], np.float32)  # raw state (the policy normalises it)
        a, _ = pol.infer(z["top"][i], z["wrist"][i], state, m["prompt"])
        acts.append(np.asarray(a, np.float64))
    out = {"tree": tree, "openpi": os.path.dirname(openpi.__file__), "actions": np.stack(acts).tolist(),
           "host": socket.gethostname(), "time_utc": _now()}
    pathlib.Path(args.out).write_text(json.dumps(out))
    print(f"{tree}: B0 actions {np.stack(acts).shape}, first {np.stack(acts)[0, 0].round(4).tolist()}")


def b0check(args) -> None:
    procs = []
    for g, tree in ((2, "merged"), (3, "upstream")):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        if tree == "upstream":
            env["PYTHONPATH"] = env["PYTHONPATH"].replace(MERGED_SRC, UPSTREAM_SRC)
        out = OUT / f"b0_actions_{tree}.json"
        log = open(pathlib.Path(CP_ROOT) / "logs" / "m1" / f"b0_actions_{tree}.log", "w")
        procs.append((tree, out, subprocess.Popen([sys.executable, "-m", "contextflow.cappro_m1", "b0_actions", "--out", str(out)],
                                                  env=env, stdout=log, stderr=subprocess.STDOUT,
                                                  cwd=pathlib.Path(__file__).resolve().parents[1])))
    res = {}
    for tree, out, p in procs:
        p.wait()
        assert p.returncode == 0, (tree, p.returncode)
        res[tree] = json.loads(out.read_text())
    a, b = np.asarray(res["merged"]["actions"]), np.asarray(res["upstream"]["actions"])
    summary = {"host": socket.gethostname(), "time_utc": _now(), "checkpoint": f"{CF_ROOT}/outputs/checkpoints/b0/run/29999",
               "frames": 4, "bitwise_equal": bool(np.array_equal(a, b)), "max_abs_diff": float(np.abs(a - b).max()),
               "openpi": {k: v["openpi"] for k, v in res.items()}}
    (OUT / "b0_merged_vs_upstream.json").write_text(json.dumps(summary, indent=1))
    print(summary)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["batch", "loss", "consistency", "untrained", "b0_actions", "b0check"])
    p.add_argument("--tree", choices=["merged", "upstream"], default="merged")
    p.add_argument("--variant", choices=list(VARIANTS), default="base")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--rng", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--save", default=None)
    args = p.parse_args()
    {"batch": build_batch, "loss": run_loss, "consistency": consistency, "untrained": untrained,
     "b0_actions": b0_actions, "b0check": b0check}[args.cmd](args)


if __name__ == "__main__":
    main()
