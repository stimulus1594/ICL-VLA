"""Offline fit of training pairs by kind of re-arrangement (PROGRESS.md 2026-12-04).

For the Object training tasks' groups (identity groups: the config's appearance_dir, empty instruction as in training;
shuffled-scene groups: its shuffle_dir, the task's instruction), the policy is conditioned on the group's native-layout
episode (layout 0) and predicts the action chunk at four frames of the approach (0, 1/4, 1/2 and 3/4 of the frames before
the first gripper close) of every other layout of the group. Every layout of a group is executed from the same source
demonstration, so the demonstration's own actions at the same fraction of its approach are what following the
demonstrated place would do, and the target episode's recorded actions are the expert in the current layout.

Per sample: the commanded translation of the first H predicted actions (sum of their xyz, environment units) is compared
with the same sum for the expert and for the demonstration; d_expert, d_demo are the distances, sep the distance between
the two references. Reported per (group kind, layout kind) with kinds from the task's plan.json (shift / place / swap):
mean d_expert, d_demo, sep, and the share of samples with d_demo < d_expert ("nearer the demonstration").
A model with sep-sized d_expert and small d_demo follows the demonstrated place; small d_expert means it found the target.

  python -m relayout.pairfit --config rl_mate_held_shf --checkpoint $RL/outputs/checkpoints/rl_mate_held_shf/run/19999 \
      --out $RL/outputs/report/pairfit_rl_mate_held_shf.json
Data directories default to the config's (--app_dir / --shf_dir override them, e.g. for CF*, whose config has none).
--shuffled_prompt empty conditions the shuffled-scene targets on an empty instruction (the demonstration is then the
only source of the target's identity in these natural-looking scenes).
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

FRACTIONS = (0.0, 0.25, 0.5, 0.75)
RL_ROOT = "/high_perf_store3/users/fuhu/zero-wam/relayout"


def first_close(actions: np.ndarray) -> int:
    """Index of the first gripper-close command (LIBERO: action[6] > 0 closes)."""
    idx = np.nonzero(actions[:, 6] > 0)[0]
    return int(idx[0]) if len(idx) else len(actions)


def mode_kinds(relayout_dir: str) -> dict[int, dict[int, str]]:
    """{task_id: {layout: kind}} from data/relayout_v1/task_*/plan.json (layout 0 = native)."""
    out = {}
    for p in sorted(pathlib.Path(relayout_dir).glob("task_*/plan.json")):
        d = json.loads(p.read_text())
        if d["suite"] != "libero_object":
            continue
        out[d["task_id"]] = {0: "native", **{m["mode"]: m["kind"] for m in d["modes"]}}
    return out


def groups_of(root: str, task_id: int, max_groups: int) -> list[dict[int, pathlib.Path]]:
    """Groups of a group directory (relayout.gen_mate / gen_shuffle layout) that hold the native layout and another."""
    out = []
    for gdir in sorted((pathlib.Path(root) / f"task_{task_id}").glob("g*")):
        lay = {}
        for ep_dir in sorted(gdir.glob("m*_s*")):
            meta = json.loads((ep_dir / "meta.json").read_text())
            lay[int(meta["layout"])] = ep_dir
        if 0 in lay and len(lay) >= 2:
            out.append(lay)
        if len(out) >= max_groups:
            break
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--app_dir", default=None)
    p.add_argument("--shf_dir", default=None)
    p.add_argument("--max_groups", type=int, default=10, help="per task and group directory")
    p.add_argument("--horizon", type=int, default=20, help="number of predicted actions whose xyz are summed")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffled_prompt", choices=("task", "empty"), default="task",
                   help="instruction of the shuffled-scene targets: the task's (as in training) or empty")
    args = p.parse_args()

    import jax
    import jax.numpy as jnp

    from contextflow import data as _data
    from contextflow.model import CFObservation
    from contextflow.policy import ContextFlowPolicy
    from libero_icl.episodes import Episode

    pol = ContextFlowPolicy(args.config, args.checkpoint, demo="task")
    cfg = pol.cfg
    dirs = {"identity": args.app_dir or getattr(cfg, "appearance_dir", None),
            "shuffled": args.shf_dir or getattr(cfg, "shuffle_dir", None)}
    kinds = mode_kinds(f"{RL_ROOT}/data/relayout_v1")
    H = args.horizon

    def episode(path: pathlib.Path) -> Episode:
        meta = json.loads((path / "meta.json").read_text())
        return Episode(index=0, task_id=int(meta["task_id"]), ep=0, path=path, prompt=meta["prompt"],
                       length=int(meta["length"]))

    records = []
    for gkind, root in dirs.items():
        if not root:
            continue
        for t in sorted(kinds):
            for lay in groups_of(root, t, args.max_groups):
                demo = episode(lay[0])
                d = _data.demo_arrays(demo, pol.norm_stats, frames=pol.mc.demo_frames, steps=pol.mc.demo_steps)
                obs = CFObservation.from_dict({"image": None, "image_mask": None, "tokens": None, "token_mask": None,
                                               **jax.tree.map(lambda x: jnp.asarray(x)[None], d)})
                cache = pol._demo_cache(obs)
                demo_act = np.asarray(demo.load("actions"))[:, :7]
                tc_demo = first_close(demo_act)
                for k, path in sorted(lay.items()):
                    if k == 0:
                        continue
                    ep = episode(path)
                    act = np.asarray(ep.load("actions"))[:, :7]
                    tc = first_close(act)
                    top, wrist, state = ep.load("top_image"), ep.load("wrist_image"), ep.load("state")
                    prompt = "" if (gkind == "identity" or args.shuffled_prompt == "empty") else ep.prompt
                    for f in FRACTIONS:
                        s, sd = int(f * tc), int(f * tc_demo)
                        cur = pol.transform.current(np.asarray(top[s]), np.asarray(wrist[s]), np.asarray(state[s]), prompt)
                        o = CFObservation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], cur))
                        rng = jax.random.key(args.seed)
                        a_n = np.asarray(pol._sample(rng, o, num_steps=pol.num_steps, cache=cache))[0]
                        pred = _data.quantile_unnormalize(a_n[:, :7], pol.norm_stats["actions"])
                        tp = pred[:H, :3].sum(0)
                        te = act[s:s + H, :3].sum(0)
                        td = demo_act[sd:sd + H, :3].sum(0)
                        records.append({"group_kind": gkind, "task": t, "group": str(path.parent.name), "layout": k,
                                        "kind": kinds[t].get(k, "?"), "fraction": f,
                                        "d_expert": float(np.linalg.norm(tp - te)), "d_demo": float(np.linalg.norm(tp - td)),
                                        "sep": float(np.linalg.norm(te - td)),
                                        "mae5_expert": float(np.abs(pred[:5] - act[s:s + 5]).mean()),
                                        "mae5_demo": float(np.abs(pred[:5] - demo_act[sd:sd + 5]).mean())})
                print(f"{gkind} task {t} {lay[0].parent.name}: {len(records)} samples", flush=True)

    summary = {}
    for gk in sorted({r["group_kind"] for r in records}):
        for kd in ("shift", "place", "swap"):
            rs = [r for r in records if r["group_kind"] == gk and r["kind"] == kd]
            if not rs:
                continue
            summary[f"{gk}|{kd}"] = {
                "n": len(rs),
                "d_expert": float(np.mean([r["d_expert"] for r in rs])),
                "d_demo": float(np.mean([r["d_demo"] for r in rs])),
                "sep": float(np.mean([r["sep"] for r in rs])),
                "nearer_demo": float(np.mean([r["d_demo"] < r["d_expert"] for r in rs])),
                # frames where the two references differ clearly (more than half of the median separation of swaps)
                "nearer_demo_separated": None,
            }
    seps = [r["sep"] for r in records if r["kind"] == "swap"]
    thr = 0.5 * float(np.median(seps)) if seps else None
    for key, s in summary.items():
        gk, kd = key.split("|")
        rs = [r for r in records if r["group_kind"] == gk and r["kind"] == kd and thr is not None and r["sep"] > thr]
        s["nearer_demo_separated"] = float(np.mean([r["d_demo"] < r["d_expert"] for r in rs])) if rs else None
        s["n_separated"] = len(rs)
    out = {"args": vars(args), "sep_threshold": thr, "summary": summary, "records": records}
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
    for k, s in summary.items():
        print(f"{k:16s} n={s['n']:4d} d_expert {s['d_expert']:.3f} d_demo {s['d_demo']:.3f} sep {s['sep']:.3f} "
              f"nearer demo {s['nearer_demo']:.2f} (separated {s['nearer_demo_separated']}, n={s['n_separated']})")


if __name__ == "__main__":
    main()
