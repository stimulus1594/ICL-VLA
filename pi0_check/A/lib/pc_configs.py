"""The two A training configs (pi0_check GOAL.md 3.3), derived with dataclasses.replace from the official
`pi0_libero_without_delta` (code_official c6dee89, src/openpi/training/config_libero.py line 365). Runs in the official
environment (env_train.sh / env_server.sh); nothing in code_official is changed.

| field              | pc_a40                                   | pc_a32                                              |
| data               | base_config.local_files_only=True        | same, plus remove_task_list=LIBERO_UNSEEN_TASKS and |
|                    |                                          | episode_json_path=<LeRobot meta/episodes.jsonl>     |
| ema_decay          | None                                     | None                                                |
| weight_loader      | CheckpointWeightLoader(<local pi0_base>) | same                                                |
| other              | num_workers=16, keep_period=10000, wandb_enabled=False, assets_base_dir=$PA/assets,          |
|                    | checkpoint_base_dir=$PA/checkpoints, exp_name="run" (both)                                   |

Everything else (Pi0Config(), LeRobotLiberoDataConfig with use_delta_joint_actions=False and prompt_from_task=True,
30k steps, batch 32, CosineDecaySchedule 1000 / 2.5e-5 / 30k / 2.5e-6, AdamW, seed 42, save_interval 5000,
fsdp_devices 1) is the official config's (tests/test_configs.py checks it field by field).

register() adds both configs to openpi.training.config._CONFIGS_DICT of this process, so that the official
get_config(name) (e.g. in scripts/compute_norm_stats.py main) finds them.
"""

from __future__ import annotations

import dataclasses
import pathlib

PA = pathlib.Path(__file__).resolve().parents[1]
BASE_NAME = "pi0_libero_without_delta"
NAMES = ("pc_a32", "pc_a40")
# local path: openpi.shared.download.maybe_download returns it as is (no cache directory, no expiry check)
PI0_BASE_PARAMS = "/high_perf_store3/users/fuhu/.cache/openpi/openpi-assets/checkpoints/pi0_base/params"
# the LeRobot root lerobot @ 6674e368 reads with LEROBOT_HOME unset (~/.cache/huggingface/lerobot, absolute)
LEROBOT_LIBERO = pathlib.Path("/high_perf_store3/users/fuhu/.cache/huggingface/lerobot/physical-intelligence/libero")
EPISODES_JSONL = str(LEROBOT_LIBERO / "meta" / "episodes.jsonl")
TASKS_JSONL = str(LEROBOT_LIBERO / "meta" / "tasks.jsonl")
# LeRobot task_index of the 8 official held-out tasks (GOAL.md 1.1)
UNSEEN_TASK_INDICES = (1, 5, 10, 17, 25, 28, 35, 36)
# the fields GOAL.md 3.3 changes (dotted paths into the TrainConfig); everything else must equal the base config
CHANGED_FIELDS = {
    "pc_a40": ("name", "data.base_config.local_files_only", "ema_decay", "weight_loader", "num_workers",
               "keep_period", "wandb_enabled", "assets_base_dir", "checkpoint_base_dir", "exp_name"),
}
CHANGED_FIELDS["pc_a32"] = CHANGED_FIELDS["pc_a40"] + ("data.remove_task_list", "data.episode_json_path")


def base_config():
    from openpi.training import config as _config

    return _config.get_config(BASE_NAME)


def derive(name: str):
    """pc_a32 or pc_a40 from the official pi0_libero_without_delta (module docstring)."""
    from openpi.training import config_libero as _config_libero
    from openpi.training import weight_loaders as _weight_loaders

    if name not in NAMES:
        raise ValueError(f"unknown config {name!r}, expected one of {NAMES}")
    base = base_config()
    data_kw = {"base_config": dataclasses.replace(base.data.base_config, local_files_only=True)}
    if name == "pc_a32":
        data_kw.update(remove_task_list=_config_libero.LIBERO_UNSEEN_TASKS, episode_json_path=EPISODES_JSONL)
    return dataclasses.replace(
        base,
        name=name,
        data=dataclasses.replace(base.data, **data_kw),
        ema_decay=None,
        weight_loader=_weight_loaders.CheckpointWeightLoader(PI0_BASE_PARAMS),
        num_workers=16,
        keep_period=10_000,
        wandb_enabled=False,
        assets_base_dir=str(PA / "assets"),
        checkpoint_base_dir=str(PA / "checkpoints"),
        exp_name="run",
    )


def get(name: str, **overrides):
    """derive(name), then dataclasses.replace(config, **overrides) (e.g. exp_name="speed", num_train_steps=200)."""
    cfg = derive(name)
    return dataclasses.replace(cfg, **overrides) if overrides else cfg


def register(*configs) -> None:
    """Make the configs (default: pc_a32 and pc_a40) known to openpi.training.config.get_config in this process."""
    from openpi.training import config as _config

    for cfg in configs or tuple(derive(n) for n in NAMES):
        _config._CONFIGS_DICT[cfg.name] = cfg


def field_diff(a, b, prefix: str = "") -> list[str]:
    """Dotted paths of the fields in which two (nested) dataclass objects differ; leaves are compared with ==.
    A field whose values have different types, or are not dataclasses, is one leaf."""
    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b) and type(a) is type(b):
        out: list[str] = []
        for f in dataclasses.fields(a):
            out += field_diff(getattr(a, f.name), getattr(b, f.name), f"{prefix}{f.name}.")
        return out
    try:
        same = type(a) is type(b) and bool(a == b)
    except Exception:  # noqa: BLE001  (objects without a usable ==)
        same = a is b
    return [] if same else [prefix.rstrip(".")]


def _get(obj, path: str):
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def diff_table(a, b) -> list[dict]:
    """field_diff with the values on both sides (repr, shortened)."""
    def show(v):
        s = repr(v)
        return s if len(s) <= 300 else s[:300] + "..."

    return [{"field": f, "a": show(_get(a, f)), "b": show(_get(b, f))} for f in field_diff(a, b)]


def main(argv: list[str] | None = None) -> None:
    """python -m pc_configs diff: outputs/report/config_diff.json (official env, CPU): each derived config against
    pi0_libero_without_delta (its base) and against pi0_libero_heldout (the official held-out config, 20k steps,
    EMA 0.99), and pc_a32 against pc_a40."""
    import argparse
    import json
    import socket
    import time

    from openpi.training import config as _config

    p = argparse.ArgumentParser(prog="pc_configs")
    p.add_argument("cmd", choices=["diff"])
    p.parse_args(argv)
    a32, a40 = derive("pc_a32"), derive("pc_a40")
    heldout = _config.get_config("pi0_libero_heldout")
    out = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()),
           "pc_a32_vs_pi0_libero_without_delta": diff_table(base_config(), a32),
           "pc_a40_vs_pi0_libero_without_delta": diff_table(base_config(), a40),
           "pc_a32_vs_pi0_libero_heldout": diff_table(heldout, a32),
           "pc_a32_vs_pc_a40": diff_table(a40, a32),
           "note": "a = first named config, b = second; values are repr() of the field"}
    dst = PA / "outputs" / "report" / "config_diff.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if isinstance(v, list):
            print(k, [r["field"] for r in v])
    print("->", dst)


if __name__ == "__main__":
    main()
