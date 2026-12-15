---
language:
- en
task_categories:
- robotics
tags:
- libero
- imitation-learning
- in-context-learning
size_categories:
- 100K<n<1M
---

# P2PVLA LIBERO ICL Training Data

Private staging release for the `libero-icl-from5k` branch of
[TingjunDai/P2PVLA](https://github.com/TingjunDai/P2PVLA/tree/libero-icl-from5k).
This snapshot contains training demonstrations, not benchmark evaluation cases.
Redistribution/license review must be completed before making it public; no new
license is asserted over inherited LIBERO/OpenVLA assets.

## Contents

| Suite | Tasks | Episodes | Frames |
|---|---:|---:|---:|
| LIBERO Spatial | 10 | 432 | 52,970 |
| LIBERO Object | 10 | 454 | 66,984 |
| LIBERO Goal | 10 | 428 | 52,042 |
| LIBERO 10 | 10 | 379 | 101,469 |
| Total | 40 | 1,693 | 273,465 |

`data/` contains the four original no-noop LeRobot datasets, with front and wrist
videos, state/action parquet files, normalization metadata and subtask labels.
`metadata/` contains 3,953 fine segments, cross-episode donor pools, all-frame
Indexer sequences and action-validity indices. The 272,104 eligible query frames
are training windows; they are not an independent test split.

No Piper data, human video, Imitator Game data, LIBERO Plus data, evaluation
rollouts, checkpoints, optimizer states or model-generated feature caches are
included. All episodes are training data. Do not report training reconstruction
or matching diagnostics as held-out generalization.

## Demonstration Contract

Select a different training episode of the same task, excluding identical
state/action source groups. Donors rotate across passes. Subtask and event labels
supervise alignment, but inference must not use ground-truth subtask/progress
labels to select a frame. Equal frame fractions are not alignment ground truth.

Action targets are C7. Mask only unavailable episode-tail actions; do not clip
real actions at subtask boundaries. Keep release and post-release actions.

## Provenance and Limitations

Derived from [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and
[OpenVLA no-noop RLDS data](https://huggingface.co/datasets/openvla/modified_libero_rlds),
with existing project LeRobot conversion and fine subtask annotations. These
labels are reused annotations, not a new exhaustive manual video audit.
Gripper command anchors are weak timing evidence, not grasp/release success.

One Goal wrist video (`episode_000082`) had two corrupted frames. The exported
video substitutes the documented lossless repair using the matching original
RLDS episode; the other 127 decoded frames are unchanged. This is not rerendering
or interpolation. See `provenance/video_repair.json`. The original local dataset
is not modified. Stored video byte-size metadata may describe the original file.

## Paths and Integrity

Set `LIBERO_DATA` to `<download>/data`, `LIBERO_MANIFEST` to
`<download>/metadata`, and `LIBERO_STATISTICS` to
`<download>/metadata/base/dataset_statistics.json` in the code's asset config.
The manifest source root `../data` is relative to its own directory.
`inventory.json` records file sizes and SHA256 for the training payload, excluding
this card and the inventory itself. Small generated metadata must not be edited
in place in a hard-linked staging tree.
