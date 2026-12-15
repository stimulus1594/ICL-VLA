"""Normalization statistics of the A configs (pi0_check GOAL.md 3.4), with the official code only (env_train.sh, CPU).

The target is the output of the official `scripts/compute_norm_stats.py --config-name <config>` with its defaults
(use_delta_joint_actions=True: statistics of the delta actions although training uses absolute actions, as for the
official ContextFlow_run1). The official script only knows registered config names, so this module registers the
derived configs in-process (pc_configs.register) and then calls the official code:

  python -m pc_norm_stats legacy --config pc_a32 [--output_dir D]
      the official scripts/compute_norm_stats.py main(config_name) itself (its legacy path: create_dataset, the
      TorchDataLoader over all frames with the images decoded, RunningStats). Slow.
  python -m pc_norm_stats fast --config pc_a32 [--output_dir D]
      the official fast path of the same main() (openpi.training.libero_norm_stats.load_dataset + compute, numeric
      parquet columns only), which main() takes only for the config name "ContextFlow"; here for the derived config.
  python -m pc_norm_stats subset_check
      both paths on a small subset of A32 training episodes (config pc_a32_subset: pc_a32 whose data config hands
      the subset to LeRobotDataset); writes outputs/norm_stats/subset_check/{legacy,fast}/norm_stats.json and
      outputs/norm_stats/subset_check.json (bitwise comparison of the files and of every array, and if they differ a
      diagnosis: samples of both paths compared bitwise, both accumulators on the same samples).
      Result (2026-12-05): not bitwise equal. state q99 differs in dims 2 and 3; the samples are bitwise equal, the
      difference is the accumulator: SparseRunningStats compares the float32 values with the float64 scalar
      edges[-1] (`values == edges[-1]`), which NumPy 1.26 does in float32, so the first value of a dimension (range
      min - 1e-10 .. max + 1e-10 with min == max) is put in the last bin instead of the middle one (np.histogram of
      RunningStats compares in float64); when a later value lowers the minimum that count falls outside the new range.
      So the trainings use the legacy path (the official main() for these config names).
  python -m pc_norm_stats full [--configs pc_a40,pc_a32]
      for each config in turn: the legacy path into the assets directory (what the trainings read), the fast path
      into outputs/norm_stats/fast/<config>, and their comparison (outputs/norm_stats/full_check_<config>.json).
      Run as one process per config (scripts/norm_stats.sh); creating the legacy dataset builds that config's HF
      arrow cache, so each cache is built by exactly one process.
  python -m pc_norm_stats build_cache --configs pc_a40,pc_a32
      creates the training datasets (official data_loader.create_dataset of each config's data config) one after the
      other in this one process, so that the HF datasets arrow cache ($HF_DATASETS_CACHE) is built by a single process
      before the trainings start (GOAL.md 3.5).
  python -m pc_norm_stats compare
      A32 (and A40) against $CO/checkpoints/ContextFlow/ContextFlow_run1/19999/assets/.../norm_stats.json
      (outputs/report/norm_stats_compare.json).
Default output directory: <assets_base_dir>/<config>/physical-intelligence/libero (= $PA/assets/<config>/...), as the
official main() writes it.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import pathlib
import socket
import subprocess
import sys
import time

import numpy as np

import pc_configs

PA = pc_configs.PA
CO = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official")
OFFICIAL = CO / "code_official"
RUN1_STATS = CO / "checkpoints/ContextFlow/ContextFlow_run1/19999/assets/physical-intelligence/libero/norm_stats.json"
ASSET_ID = "physical-intelligence/libero"
SUBSET_NAME = "pc_a32_subset"
# subset for the legacy / fast comparison: the first two episodes of one A32 training task per suite
# (task_index 0 libero_10, 12 libero_goal, 24 libero_object, 33 libero_spatial)
SUBSET_TASKS = (0, 12, 24, 33)


def official_script(name: str):
    """code_official/scripts/<name>.py as module scripts.<name> (code_official appended to sys.path; spawned data
    loader workers inherit sys.path, so pickled classes such as RemoveStrings resolve there too)."""
    if str(OFFICIAL) not in sys.path:
        sys.path.append(str(OFFICIAL))
    return importlib.import_module(f"scripts.{name}")


def official_commit() -> str:
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(OFFICIAL), "rev-parse", "HEAD"], capture_output=True,
                       text=True, timeout=60)
    return r.stdout.strip() or "unknown"


def default_output(cfg) -> pathlib.Path:
    return cfg.assets_dirs / ASSET_ID


def subset_episodes() -> list[int]:
    tasks = {}
    for line in open(pc_configs.TASKS_JSONL, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            tasks[r["task"]] = int(r["task_index"])
    eps: dict[int, list[int]] = {}
    for line in open(pc_configs.EPISODES_JSONL, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            for t in r["tasks"]:
                eps.setdefault(tasks[t], []).append(int(r["episode_index"]))
    out = []
    for t in SUBSET_TASKS:
        assert t not in pc_configs.UNSEEN_TASK_INDICES
        out += sorted(eps[t])[:2]
    return out


def subset_config(episodes: list[int]):
    """pc_a32 whose data config factory returns the given episodes as train_episode (subclass of the official
    LeRobotLiberoDataConfig; create() is the official one, then train_episode is replaced)."""
    base = pc_configs.derive("pc_a32")
    base_cls = type(base.data)

    @dataclasses.dataclass(frozen=True)
    class SubsetLiberoDataConfig(base_cls):
        subset_episodes: tuple[int, ...] = ()

        def create(self, assets_dirs, model_config):
            dc = super().create(assets_dirs, model_config)
            return dataclasses.replace(dc, train_episode=list(self.subset_episodes))

    fields = {f.name: getattr(base.data, f.name) for f in dataclasses.fields(base.data)}
    data = SubsetLiberoDataConfig(**fields, subset_episodes=tuple(episodes))
    return dataclasses.replace(base, name=SUBSET_NAME, data=data)


def run_legacy(cfg, output_dir: pathlib.Path | None) -> pathlib.Path:
    """The official compute_norm_stats.main for the (registered) config name, default arguments."""
    pc_configs.register(cfg)
    cns = official_script("compute_norm_stats")
    out = pathlib.Path(output_dir) if output_dir else default_output(cfg)
    t0 = time.time()
    cns.main(cfg.name, output_dir=str(out))
    print(f"[pc_norm_stats] legacy {cfg.name}: {time.time() - t0:.0f} s -> {out}", flush=True)
    return out


def run_fast(cfg, output_dir: pathlib.Path | None) -> pathlib.Path:
    """The fast branch of the official compute_norm_stats.main (lines 70-80), for the derived config."""
    from openpi.shared import normalize
    from openpi.training import libero_norm_stats

    t0 = time.time()
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    dataset = libero_norm_stats.load_dataset(cfg, data_config, use_delta_joint_actions=True)
    norm_stats = libero_norm_stats.compute(dataset)
    asset_id = data_config.asset_id or data_config.repo_id
    assert asset_id == ASSET_ID, asset_id
    out = pathlib.Path(output_dir) if output_dir else cfg.assets_dirs / asset_id
    print(f"Writing stats to: {out}")
    normalize.save(out, norm_stats)
    n_eps = len(data_config.train_episode) if data_config.train_episode is not None else None
    print(f"[pc_norm_stats] fast {cfg.name}: {len(dataset)} frames, train_episode {n_eps}, {time.time() - t0:.0f} s -> {out}",
          flush=True)
    return out


def _load_arrays(path: pathlib.Path) -> dict:
    d = json.loads(pathlib.Path(path).read_text())["norm_stats"]
    return {k: {s: np.asarray(v[s], dtype=np.float64) for s in v if v[s] is not None} for k, v in d.items()}


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def compare_files(a: pathlib.Path, b: pathlib.Path) -> dict:
    """Byte and array comparison of two norm_stats.json files."""
    A, B = _load_arrays(a), _load_arrays(b)
    arrays = {}
    for k in sorted(set(A) | set(B)):
        for s in sorted(set(A.get(k, {})) | set(B.get(k, {}))):
            x, y = A.get(k, {}).get(s), B.get(k, {}).get(s)
            if x is None or y is None or x.shape != y.shape:
                arrays[f"{k}.{s}"] = {"missing_or_shape": True}
                continue
            arrays[f"{k}.{s}"] = {"bitwise_equal": bool(np.array_equal(x, y)), "max_abs_diff": float(np.max(np.abs(x - y)))}
    return {"a": str(a), "b": str(b), "sha256_a": sha256(a), "sha256_b": sha256(b),
            "bytes_equal": pathlib.Path(a).read_bytes() == pathlib.Path(b).read_bytes(),
            "all_arrays_bitwise_equal": all(v.get("bitwise_equal", False) for v in arrays.values()), "arrays": arrays}


def diagnose(cfg) -> dict:
    """Where the two paths differ: (1) the accumulated samples (state [32] and actions [50, 32] of every
    4th frame, the legacy loader's batch[key][0]) of the legacy dataset (images decoded, official transforms) and of
    the numeric dataset, compared bitwise; (2) the two accumulators (official normalize.RunningStats of the legacy path,
    libero_norm_stats.SparseRunningStats of the fast path) on the same numeric samples; (3) for each state / action
    dimension, the histogram bin of the very first accumulated value in both accumulators."""
    from openpi.shared import normalize
    from openpi.training import libero_norm_stats

    cns = official_script("compute_norm_stats")
    dcfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, use_delta_joint_actions=True))
    data_config, legacy_ds = cns.create_dataset(dcfg, use_delta_joint_actions=True)
    numeric = libero_norm_stats.load_dataset(cfg, data_config, use_delta_joint_actions=True)
    n = len(numeric)
    assert n == len(legacy_ds), (n, len(legacy_ds))
    idx = sorted({(b % (n // 4)) * 4 for b in range(n)})
    same = {"state": True, "actions": True}
    for i in idx:
        a, b = legacy_ds[i], numeric[i]
        for k in same:
            x, y = np.asarray(a[k]), np.asarray(b[k])
            same[k] &= bool(x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y))
    acc = {"dense": {k: normalize.RunningStats() for k in same}, "sparse": {k: libero_norm_stats.SparseRunningStats()
                                                                           for k in same}}
    first_bins = {}
    for step in range(n):
        s = numeric[(step % (n // 4)) * 4]
        for k in same:
            v = s[k].reshape(-1, s[k].shape[-1])
            acc["dense"][k].update(v)
            acc["sparse"][k].update(v)
        if step == 0:
            for k in same:
                d, sp = acc["dense"][k], acc["sparse"][k]
                first_bins[k] = [[int(np.argmax(d._histograms[j] > 0)), int(np.argmax(sp._histograms[j] > 0))]
                                 for j in range(len(d._histograms))]
    stats = {m: {k: a.get_statistics() for k, a in accs.items()} for m, accs in acc.items()}
    diff = {}
    for k in same:
        for s in ("mean", "std", "q01", "q99"):
            x, y = getattr(stats["dense"][k], s), getattr(stats["sparse"][k], s)
            diff[f"{k}.{s}"] = [int(j) for j in np.nonzero(x != y)[0]]
    return {"samples_compared": len(idx), "samples_bitwise_equal": same,
            "dense_vs_sparse_same_inputs_differing_dims": diff,
            "first_value_bin_dense_sparse": {k: {str(j): b for j, b in enumerate(v) if b[0] != b[1]}
                                             for k, v in first_bins.items()},
            "histogram_counts_dense_sparse": {k: [[float(acc["dense"][k]._histograms[j].sum()),
                                                   float(acc["sparse"][k]._histograms[j].sum())] for j in range(8)]
                                              for k in same}}


def cmd_subset_check(args) -> None:
    eps = subset_episodes()
    cfg = subset_config(eps)
    root = PA / "outputs" / "norm_stats" / "subset_check"
    lengths = {}
    for line in open(pc_configs.EPISODES_JSONL, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            lengths[int(r["episode_index"])] = int(r["length"])
    t0 = time.time()
    legacy = run_legacy(cfg, root / "legacy")
    t1 = time.time()
    fast = run_fast(cfg, root / "fast")
    t2 = time.time()
    res = compare_files(legacy / "norm_stats.json", fast / "norm_stats.json")
    res.update({"episodes": eps, "tasks": list(SUBSET_TASKS), "frames": sum(lengths[e] for e in eps),
                "legacy_seconds": round(t1 - t0, 1), "fast_seconds": round(t2 - t1, 1),
                "official_commit": official_commit(), "host": socket.gethostname(),
                "time_utc": time.strftime("%F %T", time.gmtime()), "use_delta_joint_actions": True})
    if not (res["bytes_equal"] and res["all_arrays_bitwise_equal"]):
        res["diagnosis"] = diagnose(cfg)
    out = PA / "outputs" / "norm_stats" / "subset_check.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"[pc_norm_stats] subset check ({len(eps)} episodes, {res['frames']} frames): bytes_equal "
          f"{res['bytes_equal']}, all arrays bitwise equal {res['all_arrays_bitwise_equal']} -> {out}", flush=True)
    if "diagnosis" in res:
        print(json.dumps({k: v for k, v in res["diagnosis"].items() if k != "histogram_counts_dense_sparse"}), flush=True)


def cmd_full(args) -> None:
    """GOAL.md 3.4 for the given configs, one after the other in this process: the official legacy path into the
    assets directory (the statistics the trainings use), then the fast path into outputs/norm_stats/fast/<config>,
    then their comparison (outputs/norm_stats/full_check_<config>.json). Creating the legacy dataset builds the
    training dataset's HF arrow cache if it is missing; one process per config, and never two processes for the same
    config, so every cache is built by a single process."""
    for name in args.configs.split(","):
        cfg = pc_configs.derive(name)
        t0 = time.time()
        legacy = run_legacy(cfg, None)
        t1 = time.time()
        fast = run_fast(cfg, PA / "outputs" / "norm_stats" / "fast" / name)
        t2 = time.time()
        r = compare_files(legacy / "norm_stats.json", fast / "norm_stats.json")
        r.update({"config": name, "host": socket.gethostname(), "official_commit": official_commit(),
                  "legacy_seconds": round(t1 - t0, 1), "fast_seconds": round(t2 - t1, 1),
                  "finished_utc": time.strftime("%F %T", time.gmtime())})
        (PA / "outputs" / "norm_stats" / f"full_check_{name}.json").write_text(json.dumps(r, indent=1))
        bad = {k: v["max_abs_diff"] for k, v in r["arrays"].items() if not v.get("bitwise_equal")}
        print(f"[pc_norm_stats] full {name}: legacy {t1 - t0:.0f} s, fast {t2 - t1:.0f} s; arrays not bitwise equal: "
              f"{bad} ({time.strftime('%F %T', time.gmtime())})", flush=True)


def cmd_build_cache(args) -> None:
    from openpi.training import data_loader as _data_loader

    for name in args.configs.split(","):
        cfg = pc_configs.derive(name)
        t0 = time.time()
        data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
        ds = _data_loader.create_dataset(data_config, cfg.model)
        n_eps = len(data_config.train_episode) if data_config.train_episode is not None else None
        print(f"[pc_norm_stats] build_cache {name}: dataset of {len(ds)} frames (train_episode {n_eps}) ready after "
              f"{time.time() - t0:.0f} s, {time.strftime('%F %T', time.gmtime())}", flush=True)


def cmd_compare(args) -> None:
    out = {"run1": str(RUN1_STATS), "run1_sha256": sha256(RUN1_STATS), "time_utc": time.strftime("%F %T", time.gmtime()),
           "note": "ContextFlow_run1 was trained on the same 32 tasks as pc_a32 (LIBERO_UNSEEN_TASKS removed); its "
                   "statistics come from the official ContextFlow config (in-context model, same LIBERO state / action "
                   "columns, delta actions for the statistics)."}
    run1 = _load_arrays(RUN1_STATS)
    for name in pc_configs.NAMES:
        p = default_output(pc_configs.derive(name)) / "norm_stats.json"
        if not p.exists():
            continue
        mine = _load_arrays(p)
        per = {}
        for k in ("state", "actions"):
            for s in ("mean", "std", "q01", "q99"):
                x, y = mine[k][s], run1[k][s]
                d = np.abs(x - y)
                per[f"{k}.{s}"] = {"max_abs_diff": float(d.max()), "argmax_dim": int(d.argmax()),
                                   "max_abs_diff_first8": float(d[:8].max()),
                                   "bitwise_equal": bool(np.array_equal(x, y)),
                                   "mine_first8": [float(v) for v in x[:8]], "run1_first8": [float(v) for v in y[:8]]}
        out[name] = {"path": str(p), "sha256": sha256(p), "bytes_equal_run1": p.read_bytes() == RUN1_STATS.read_bytes(),
                     "max_abs_diff": max(v["max_abs_diff"] for v in per.values()), "arrays": per}
    dst = PA / "outputs" / "report" / "norm_stats_compare.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    for name in pc_configs.NAMES:
        if name in out:
            print(f"[pc_norm_stats] {name} vs ContextFlow_run1: max |diff| {out[name]['max_abs_diff']:.3g}, "
                  f"bytes equal {out[name]['bytes_equal_run1']}")
    print(f"-> {dst}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pc_norm_stats")
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("legacy", "fast"):
        s = sub.add_parser(c)
        s.add_argument("--config", choices=pc_configs.NAMES, required=True)
        s.add_argument("--output_dir", default=None)
    sub.add_parser("subset_check")
    s = sub.add_parser("full")
    s.add_argument("--configs", default="pc_a40,pc_a32")
    s = sub.add_parser("build_cache")
    s.add_argument("--configs", default="pc_a40,pc_a32")
    sub.add_parser("compare")
    args = p.parse_args(argv)
    print(f"[pc_norm_stats] {args.cmd} on {socket.gethostname()} at {time.strftime('%F %T', time.gmtime())}, official "
          f"commit {official_commit()}", flush=True)
    if args.cmd == "legacy":
        run_legacy(pc_configs.derive(args.config), args.output_dir)
    elif args.cmd == "fast":
        run_fast(pc_configs.derive(args.config), args.output_dir)
    elif args.cmd == "subset_check":
        cmd_subset_check(args)
    elif args.cmd == "full":
        cmd_full(args)
    elif args.cmd == "build_cache":
        cmd_build_cache(args)
    else:
        cmd_compare(args)


if __name__ == "__main__":
    main()
