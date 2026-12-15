---
language:
- en
tags:
- robotics
- robocasa
- evaluation
- in-context-learning
configs:
- config_name: results
  data_files:
  - split: test
    path: results.csv
---

# GPT-GEAR RoboCasa GR1: Astra high with multimodal ICL

Task: `PosttrainPnPNovelFromPlacematToPlateSplitA`. **2/5 official successes**, seeds 3986231638, 829037255, 661758555, 1682221540, 2043953886.

All five latest attempts have complete, valid official results. Earlier invalid or runtime-error attempts, if any, are retained and reported separately; they are not task failures or part of the denominator. This is a five-seed evaluation of one task, not a full benchmark.

The model is `gpt-6-astra`, reasoning effort `high`. Every episode proves delivery of demonstration video frames, complete trajectory records and text via the official reference protocol. Video frames are sampled by GPT-GEAR; original videos and all trajectory records are preserved.

Official code: https://github.com/6UOOON9/GPT-GEAR/tree/7d56f2b255ed614fd3032399911dbe2a1221b523. Demonstration source: NVIDIA's [PhysicalAI-Robotics-GR00T-Teleop-Sim](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim), revision `09c6de8af50168090e7e9cc01e1ec3bce788de24`, licensed CC BY-NC 4.0. The selected `demo_1` was rendered into egoview video, its measured state transitions converted to the GPT-GEAR trajectory format, and its sampled images annotated into text. These are transformed reference artifacts, not new evaluation outcomes. See reproduction evidence for extraction details.

`runs/` contains one archive per queue entry, including prior attempts and diagnostic logs. `reference.tar.gz` contains the selected original ICL inputs and accompanying annotation evidence. `reproduction.tar.gz` contains the queue manifest, configuration, packaging script and selected setup/annotation evidence. `artifact_manifest.json` records member hashes, changes and exclusions. Raw HDF5 data, simulation environments, caches, authentication files and `session.json` are excluded. Potential credentials are redacted only in publication copies. Local paths are retained as provenance.
