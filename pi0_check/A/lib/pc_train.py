"""Training entry of the A models (pi0_check GOAL.md 3.5): the official scripts/train.py main(config) with the derived
config object (lib/pc_configs.py). Runs in env_train.sh; started by scripts/train.sh.

  python -m pc_train <pc_a32|pc_a40> [--exp_name speed] [--num_train_steps 200] [--resume]

--exp_name / --num_train_steps / --resume are dataclasses.replace overrides of the TrainConfig (the speed test uses
exp_name="speed", num_train_steps=200; the trainings use the config as derived: exp_name "run", 30k steps).

In-process additions (no official file is changed, the training computation is not touched):
  - jax.config.update("jax_compilation_cache_dir", ...): scripts/train.py sets ~/.cache/jax (read only for this task);
    that one call is redirected to $JAX_COMPILATION_CACHE_DIR ($PA/.cache/jax/<hostname>);
  - orbax.checkpoint.AsyncOptions defaults to create_directories_asynchronously=False (synchronous_checkpoint_directories:
    with orbax 0.11.13 the official checkpoint save otherwise races with openpi's assets callback and loses the
    norm stats of the checkpoint or fails);
  - records: outputs/train/<config>/<exp_name>/info.json (versions, config, environment), metrics.jsonl (one line per
    official log step, every 100 steps: step, wall time, loss, grad_norm, param_norm, per-device bytes_in_use /
    peak_bytes_in_use), steps.jsonl (wall time at the start of every 10th step). They come from wrapping
    scripts.train.init_wandb (after the official call, wandb.log, a no-op with wandb disabled, is wrapped to write the
    record) and the progress bar class scripts.train.tqdm.tqdm (its iterator records the step start times).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

import pc_configs

PA = pc_configs.PA
CO = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official")
OFFICIAL = CO / "code_official"
ENV_VARS = ("CUDA_VISIBLE_DEVICES", "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE",
            "JAX_DEFAULT_MATMUL_PRECISION", "JAX_PLATFORMS", "JAX_COMPILATION_CACHE_DIR", "PYTHONPATH", "LEROBOT_HOME",
            "HF_LEROBOT_HOME", "HF_DATASETS_CACHE", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "OPENPI_DATA_HOME",
            "XDG_CACHE_HOME", "TMPDIR", "WANDB_MODE", "PYTHONDONTWRITEBYTECODE")


def _git(path: pathlib.Path, *args: str) -> str:
    try:
        r = subprocess.run(["git", "--no-optional-locks", "-C", str(path), *args], capture_output=True, text=True,
                           timeout=60)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def official_script(name: str):
    if str(OFFICIAL) not in sys.path:
        sys.path.append(str(OFFICIAL))
    return importlib.import_module(f"scripts.{name}")


def redirect_compilation_cache() -> None:
    import jax

    cache_dir = os.environ["JAX_COMPILATION_CACHE_DIR"]
    orig_update = jax.config.update

    def update(name, value):
        if name == "jax_compilation_cache_dir" and value != cache_dir:
            print(f"[pc_train] jax_compilation_cache_dir {value} -> {cache_dir}", flush=True)
            value = cache_dir
        return orig_update(name, value)

    jax.config.update = update


def synchronous_checkpoint_directories() -> None:
    """openpi.training.checkpoints.initialize_checkpoint_dir builds its CheckpointManager with
    ocp.AsyncOptions(timeout_secs=7200). With orbax-checkpoint 0.11.13 (this env) the default
    create_directories_asynchronously=True creates the step and item temporary directories in background futures,
    while openpi's CallbackHandler.async_save (the "assets" item) writes norm_stats.json at once, creating the item
    directory itself. Seen in the M1 dry runs: orbax then found the step directory already present and removed it with
    the norm stats in it (pc_a40: empty assets/ in the checkpoint) or failed with FileExistsError (pc_a32). Here
    ocp.AsyncOptions gets the default create_directories_asynchronously=False (a dataclass subclass, looked up by
    checkpoints.py at call time), so the directories exist before any item is written. Only the directory creation
    order changes; the saved arrays and files are the official ones."""
    import orbax.checkpoint as ocp

    base = ocp.AsyncOptions
    if getattr(base, "_pc_sync_dirs", False):
        return

    @dataclasses.dataclass
    class AsyncOptions(base):
        create_directories_asynchronously: bool = False
        _pc_sync_dirs = True

    ocp.AsyncOptions = AsyncOptions


class Recorder:
    def __init__(self, out_dir: pathlib.Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = open(out_dir / "metrics.jsonl", "a", buffering=1)
        self.steps = open(out_dir / "steps.jsonl", "a", buffering=1)

    def log_metrics(self, data: dict, step) -> None:
        import jax

        rec = {"step": int(step) if step is not None else None, "time": time.time(),
               "utc": time.strftime("%F %T", time.gmtime())}
        for k, v in data.items():
            try:
                rec[k] = float(v)
            except Exception:  # noqa: BLE001
                rec[k] = str(v)
        mem = []
        for d in jax.local_devices():
            try:
                s = d.memory_stats() or {}
                mem.append({"id": d.id, "bytes_in_use": s.get("bytes_in_use"),
                            "peak_bytes_in_use": s.get("peak_bytes_in_use"), "bytes_limit": s.get("bytes_limit")})
            except Exception:  # noqa: BLE001
                mem.append({"id": d.id})
        rec["memory"] = mem
        self.metrics.write(json.dumps(rec) + "\n")

    def step_started(self, step: int) -> None:
        if step % 10 == 0:
            self.steps.write(json.dumps({"step": int(step), "time": time.time()}) + "\n")


def instrument(train, recorder: Recorder) -> None:
    import wandb

    orig_init_wandb = train.init_wandb

    def init_wandb(config, *, resuming, log_code=False, enabled=True):
        orig_init_wandb(config, resuming=resuming, log_code=log_code, enabled=enabled)
        orig_log = wandb.log

        def log(data, step=None, *a, **k):
            recorder.log_metrics(data, step)
            return orig_log(data, step=step, *a, **k)

        wandb.log = log

    train.init_wandb = init_wandb

    base_tqdm = train.tqdm.tqdm

    class TimedTqdm(base_tqdm):
        def __iter__(self):
            for x in super().__iter__():
                recorder.step_started(x)
                yield x

    class _TqdmModule:
        tqdm = TimedTqdm

    train.tqdm = _TqdmModule


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pc_train")
    p.add_argument("config", choices=pc_configs.NAMES)
    p.add_argument("--exp_name", default=None)
    p.add_argument("--num_train_steps", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    # dry runs only (M1, before the statistics of the legacy path exist): other assets / checkpoint directories
    p.add_argument("--assets_base_dir", default=None)
    p.add_argument("--checkpoint_base_dir", default=None)
    args = p.parse_args(argv)
    overrides = {}
    if args.exp_name is not None:
        overrides["exp_name"] = args.exp_name
    if args.num_train_steps is not None:
        overrides["num_train_steps"] = args.num_train_steps
    if args.resume:
        overrides["resume"] = True
    if args.assets_base_dir is not None:
        overrides["assets_base_dir"] = args.assets_base_dir
    if args.checkpoint_base_dir is not None:
        overrides["checkpoint_base_dir"] = args.checkpoint_base_dir
    cfg = pc_configs.get(args.config, **overrides)
    pc_configs.register()
    out_dir = PA / "outputs" / "train" / cfg.name / cfg.exp_name
    norm_stats = cfg.assets_dirs / "physical-intelligence" / "libero" / "norm_stats.json"
    import hashlib

    info = {
        "host": socket.gethostname(), "pid": os.getpid(), "start_utc": time.strftime("%F %T", time.gmtime()),
        "argv": sys.argv, "official_commit": _git(OFFICIAL, "rev-parse", "HEAD"),
        "pa_version": _git(PA, "describe", "--tags", "--always", "--dirty"), "python": sys.executable,
        "config": cfg.name, "base_config": pc_configs.BASE_NAME, "overrides": {k: str(v) for k, v in overrides.items()},
        "differs_from_base": pc_configs.field_diff(pc_configs.base_config(), cfg),
        "checkpoint_dir": str(cfg.checkpoint_dir), "assets_dir": str(cfg.assets_dirs),
        "norm_stats": str(norm_stats),
        "norm_stats_sha256": hashlib.sha256(norm_stats.read_bytes()).hexdigest() if norm_stats.exists() else None,
        "weight_loader": str(cfg.weight_loader), "num_train_steps": cfg.num_train_steps, "batch_size": cfg.batch_size,
        "seed": cfg.seed, "ema_decay": cfg.ema_decay, "lr_schedule": str(cfg.lr_schedule),
        "optimizer": str(cfg.optimizer), "save_interval": cfg.save_interval, "keep_period": cfg.keep_period,
        "num_workers": cfg.num_workers, "fsdp_devices": cfg.fsdp_devices,
        "env": {k: os.environ.get(k) for k in ENV_VARS},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ("info_resume.json" if args.resume else "info.json")).write_text(json.dumps(info, indent=1))
    print(f"[pc_train] {json.dumps(info)}", flush=True)
    redirect_compilation_cache()
    synchronous_checkpoint_directories()
    train = official_script("train")
    instrument(train, Recorder(out_dir))
    train.main(cfg)
    print(f"[pc_train] done {cfg.name}/{cfg.exp_name} at {time.strftime('%F %T', time.gmtime())}", flush=True)


if __name__ == "__main__":
    main()
