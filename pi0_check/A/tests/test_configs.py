"""GOAL.md 3.3 unit tests of lib/pc_configs.py (CPU, official env):

  source $PA/env_train.sh; JAX_PLATFORMS=cpu $SERVER_PY -m pytest -s -p no:cacheprovider tests/test_configs.py

- pc_a32's train_episode (what LeRobotLiberoDataConfig.create hands to LeRobotDataset) is 1350 episodes, exactly the
  episodes of meta/episodes.jsonl whose task has a task_index (meta/tasks.jsonl) outside {1, 5, 10, 17, 25, 28, 35, 36};
  223,060 frames. pc_a40's is None (all 1693 episodes, 273,465 frames).
- Apart from the fields of the GOAL.md 3.3 table, both derived configs equal pi0_libero_without_delta field by field.
"""

from __future__ import annotations

import json

import pytest

import pc_configs


def _meta():
    tasks = {}
    for line in open(pc_configs.TASKS_JSONL, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            tasks[r["task"]] = int(r["task_index"])
    episodes = [json.loads(line) for line in open(pc_configs.EPISODES_JSONL, encoding="utf-8") if line.strip()]
    return tasks, episodes


@pytest.fixture(scope="module")
def configs():
    return {n: pc_configs.derive(n) for n in pc_configs.NAMES}


@pytest.fixture(scope="module")
def data_configs(configs):
    return {n: c.data.create(c.assets_dirs, c.model) for n, c in configs.items()}


def test_unseen_tasks_are_the_eight_indices():
    from openpi.training.config_libero import LIBERO_UNSEEN_TASKS

    tasks, _ = _meta()
    assert len(LIBERO_UNSEEN_TASKS) == 8
    assert sorted(tasks[t] for t in LIBERO_UNSEEN_TASKS) == list(pc_configs.UNSEEN_TASK_INDICES)


def test_a32_train_episodes(data_configs):
    tasks, episodes = _meta()
    expected = [int(e["episode_index"]) for e in episodes
                if not any(tasks[t] in pc_configs.UNSEEN_TASK_INDICES for t in e["tasks"])]
    got = data_configs["pc_a32"].train_episode
    assert got == expected
    assert len(got) == 1350
    length = {int(e["episode_index"]): int(e["length"]) for e in episodes}
    assert sum(length[i] for i in got) == 223_060
    kept_tasks = {tasks[t] for e in episodes if int(e["episode_index"]) in set(got) for t in e["tasks"]}
    assert kept_tasks == set(range(40)) - set(pc_configs.UNSEEN_TASK_INDICES)
    print(f"pc_a32: {len(got)} episodes, {sum(length[i] for i in got)} frames, {len(kept_tasks)} tasks")


def test_a40_all_episodes(data_configs):
    _, episodes = _meta()
    assert data_configs["pc_a40"].train_episode is None
    assert len(episodes) == 1693
    assert sum(int(e["length"]) for e in episodes) == 273_465
    print(f"pc_a40: train_episode None, dataset {len(episodes)} episodes, {sum(int(e['length']) for e in episodes)} frames")


@pytest.mark.parametrize("name", pc_configs.NAMES)
def test_only_the_table_fields_differ(configs, name):
    base = pc_configs.base_config()
    cfg = configs[name]
    diff = pc_configs.field_diff(base, cfg)
    allowed = pc_configs.CHANGED_FIELDS[name]
    unexpected = [d for d in diff if not any(d == a or d.startswith(a + ".") for a in allowed)]
    assert not unexpected, unexpected
    # every field of the table is in fact changed, to the value of the table
    changed_roots = {a for a in allowed if any(d == a or d.startswith(a + ".") for d in diff)}
    assert changed_roots == set(allowed), set(allowed) - changed_roots
    assert cfg.data.base_config.local_files_only is True
    assert cfg.ema_decay is None
    assert type(cfg.weight_loader).__name__ == "CheckpointWeightLoader"
    assert cfg.weight_loader.params_path == pc_configs.PI0_BASE_PARAMS
    assert (cfg.num_workers, cfg.keep_period, cfg.wandb_enabled, cfg.exp_name) == (16, 10_000, False, "run")
    assert cfg.assets_base_dir == str(pc_configs.PA / "assets")
    assert cfg.checkpoint_base_dir == str(pc_configs.PA / "checkpoints")
    if name == "pc_a32":
        from openpi.training.config_libero import LIBERO_UNSEEN_TASKS

        assert cfg.data.remove_task_list == LIBERO_UNSEEN_TASKS
        assert cfg.data.episode_json_path == pc_configs.EPISODES_JSONL
    else:
        assert cfg.data.remove_task_list is None and cfg.data.episode_json_path is None
    # the official recipe values the task keeps (GOAL.md 1.1)
    assert cfg.num_train_steps == 30_000 and cfg.batch_size == 32 and cfg.seed == 42
    assert cfg.save_interval == 5_000 and cfg.fsdp_devices == 1
    assert cfg.data.use_delta_joint_actions is False and cfg.data.base_config.prompt_from_task is True
    lr = cfg.lr_schedule
    assert (type(lr).__name__, lr.warmup_steps, lr.peak_lr, lr.decay_steps, lr.decay_lr) == \
        ("CosineDecaySchedule", 1_000, 2.5e-5, 30_000, 2.5e-6)
    opt = cfg.optimizer
    assert (type(opt).__name__, opt.b1, opt.b2, opt.clip_gradient_norm) == ("AdamW", 0.9, 0.95, 1.0)
    print(f"{name}: differs from {pc_configs.BASE_NAME} only in {sorted(diff)}")


def test_register_and_get_config(configs):
    from openpi.training import config as _config

    pc_configs.register()
    for n in pc_configs.NAMES:
        assert _config.get_config(n) == configs[n]
    assert _config.get_config(pc_configs.BASE_NAME).name == pc_configs.BASE_NAME
