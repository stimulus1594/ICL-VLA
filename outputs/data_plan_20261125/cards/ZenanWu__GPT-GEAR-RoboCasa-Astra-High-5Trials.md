---
language:
- en
tags:
- robotics
- robocasa
- evaluation
- gpt-gear
size_categories:
- n<1K
---
# GPT-GEAR RoboCasa: Astra high, five trials

Task: **PnPCupToDrawerClose**. Evaluated on 2026-11-02. Five fixed seeds, serial execution. Model: `gpt-6-astra`, reasoning `high`, accessed through Codex CLI 0.166.0 with an existing ChatGPT login. **1/5 successful (20%)** according to the native environment's `_check_success`; all five trials are valid, with zero infrastructure failures. This small sample is not a general benchmark estimate.

| Trial | Seed | Success | Native steps | Video |
|---|---|---|---|---|
| 1 | 1365783547 | True | 806 | [MP4](trials/01_seed_1365783547/episode/episode.mp4) |
| 2 | 2637691299 | False | 541 | [MP4](trials/02_seed_2637691299/episode/episode.mp4) |
| 3 | 3896006956 | False | 506 | [MP4](trials/03_seed_3896006956/episode/episode.mp4) |
| 4 | 1858440439 | False | 168 | [MP4](trials/04_seed_1858440439/episode/episode.mp4) |
| 5 | 4043083461 | False | 906 | [MP4](trials/05_seed_4043083461/episode/episode.mp4) |

## Included evidence

Each `trials/` folder contains the complete rollout MP4 (256x256, 20 FPS), observation RGB/depth/state files, action requests, model event log and final response, effective configuration, exact evaluation prompt, reference-delivery receipt, and native success verdict. `summary.json` is the aggregate result. The superseded no-ICL batch and interface-only smoke trials are excluded.

## Three-modality ICL

Before acting, the model received 15 video images sampled at 1 FPS, all 279 expert trajectory records, and five numbered text steps (1,373 bytes). The source is NVIDIA's `PhysicalAI-Robotics-GR00T-Teleop-Sim`, `HDF5/PnPCupToDrawerClose.hdf5`, `data/demo_1`. Recorded expert states were rendered at 20 FPS to prepare the demonstration video. These are reference demonstrations, not replayed policy actions. Text was generated with Astra high and the upstream annotation prompt; no full human annotation review is claimed. `reference/` contains the actual video, trajectory, text and provenance reports. `checks/` records the real model integration check, including an exact trajectory-tail quotation.

## Sources and reproduction

- Framework: https://github.com/6UOOON9/GPT-GEAR , commit `c00d0bf90005d48e0e5ed5931b0588f8a00ebeee`.
- RoboCasa GR1 commit `4840e671596f93ca03651524b9f72ffb1aadfeff`.
- robosuite commit `51cc01785bab80ffeed20da15e67d7dd4140e76a`.
- Expert dataset: https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim . Respect its CC-BY-NC-4.0 terms for the source and derived reference materials; this repository does not relicense third-party content.

Local execution used Windows + Ubuntu-22.04 WSL2, simulation Python 3.10, independent MCP Python 3.12 / SDK 1.29.1, RGB 256, measured depth, and maximum 1,000 native steps per episode including initialization. `configs/` freezes the run settings. `reproduction/` contains selected local runner and reference preparation scripts for inspection; it is not a self-contained simulator installation. Original project command: `powershell -ExecutionPolicy Bypass -File .\Run-Codex.ps1 -Mode five`.

Asset compatibility: pinned official RoboCasa/NVIDIA asset sources plus legacy fixture visuals from `jianzhang96/robocasa-assets` revision `866be1d2158a6486af2211156b83eeaeb031f54f`. Three invisible legacy bound sites were derived from existing Objaverse `reg_bbox` values. Meshes, collision geometry and task parameters were unchanged; equivalence to the unavailable old Box asset archive is not established.

## Export handling

The exporter omits live session/host descriptors, owner process records, credentials and unrelated files. Known session tokens are redacted and project root paths are normalized to `PROJECT_ROOT` in exported text; raw originals remain local. Large reference bodies already sanitized by upstream diagnostic logging are represented by delivery receipts; actual reference files are included separately. `MANIFEST.json` contains SHA-256 hashes for exported files. Videos and numeric arrays are copied without transformation.
