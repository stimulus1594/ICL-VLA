---
license: mit
task_categories:
- robotics
tags:
- LeRobot
- LIBERO
- GR00T
- rollouts
- preference-learning
pretty_name: LIBERO-10 rollouts of a few-shot GR00T N1.7 policy (20 per task)
---

# LIBERO-10 rollouts of a few-shot GR00T N1.7 policy (LeRobot v2.1)

200 policy rollouts in the LIBERO simulator, 20 for each of the 10 LIBERO-10 tasks, successful and
failed. They were collected by `GR00T-N1.7-LIBERO-fewshot5demo` (GR00T N1.7 fine-tuned on
[5 demos per task](https://huggingface.co/datasets/ducido/libero_10_no_noops_1.0.0_lerobot_fewshot5demo))
with `scripts/collect_rollout_parallel.sh` of [Gr17_PbRL](https://github.com/ducido/Gr17_PbRL).
These are the rollouts the PbRL pipeline there labels with progress-based preferences.

| | |
|---|---|
| Episodes / frames | 200 / 80,157, 20 fps; 75 successful (37.5%) |
| Rollout settings | action horizon 16 (16-step chunks executed open-loop), at most 500 steps; an episode ends at success |
| Seeds | 8 shards per task; shard *k* of task *t* uses seed 1000·*t* + 100·*k* |
| Cameras | `observation.images.image` (agent view), `observation.images.wrist_image`: 256×256 MP4 |
| State / action | `observation.state` (8), `action` (7): same layout as the demos; `meta/modality.json` included |
| `success` | bool per frame, True only on the last frame of a successful episode |

Successes per task (of 20), in `task_index` order:

| LRS2 soup | LRS2 butter | KCS3 | KCS4 | LRS5 | SS1 | LRS6 | LRS1 | KCS8 | KCS6 |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 9 | 14 | 13 | 4 | 11 | 11 | 6 | 0 | 4 |

The instruction of each task is in `meta/tasks.jsonl`.

## Download

```bash
hf download ducido/libero_10_all_rollout_20eps_ah16_gr17_fewshot --repo-type dataset \
    --local-dir CP/duci/libero_10_all_rollout_20eps_ah16_gr17_fewshot
```

Only the successful episodes:
[ducido/libero_10_all_rollout_20eps_ah16_gr17_fewshot_filtered](https://huggingface.co/datasets/ducido/libero_10_all_rollout_20eps_ah16_gr17_fewshot_filtered).
