---
tags:
- robotics
- libero
- lerobot
- failure-trajectories
configs:
- config_name: libero_spatial
  data_files:
  - split: train
    path: libero_spatial/data/**/*.parquet
- config_name: libero_object
  data_files:
  - split: train
    path: libero_object/data/**/*.parquet
- config_name: libero_goal
  data_files:
  - split: train
    path: libero_goal/data/**/*.parquet
- config_name: libero_10
  data_files:
  - split: train
    path: libero_10/data/**/*.parquet
---

# LIBERO failure trajectories

Four independent LeRobot datasets of pi0 few-shot SFT rollout failures.
Each suite contains 300 episodes. Images are embedded in Parquet; the original data and metadata layout is preserved.

| Suite | Episodes | Frames | FPS |
| --- | ---: | ---: | ---: |
| libero_spatial | 300 | 66000 | 20 |
| libero_object | 300 | 84000 | 20 |
| libero_goal | 300 | 90000 | 20 |
| libero_10 | 300 | 156000 | 20 |

Each suite has its own `data/` and `meta/` directories. Download and load the selected suite as a separate LeRobot dataset.
Failures were collected with the criterion: timeout reached without success at any point in the episode.
This upload contains the contents of `libero_fail`; preview MP4 files are not part of this source folder.
