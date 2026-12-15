# CapPro inference code

This directory contains the inference implementation for CapPro, including one configuration (`pi05_aloha_robotwin_cappro_lora`), the RoboTwin policy interface, tokenizer, and a `click_alarmclock` ego-view support-video example.

## Setup

Place this `cappro` directory at `RoboTwin/policy/cappro`. In a Python 3.11 CUDA environment, install `requirements.txt` and the dependencies required by RoboTwin. The supplied tokenizer is at `assets/paligemma_tokenizer.model`.

Place the Orbax checkpoint at:

```text
RoboTwin/policy/cappro/checkpoints/
  pi05_aloha_robotwin_cappro_lora/cappro/100000/
    _CHECKPOINT_METADATA
    assets/<asset_id>/norm_stats.json
    params/...
```

The metadata and normalization statistics are required. The checkpoint's assets directory provides the `<asset_id>` automatically.

## Check inference

From `RoboTwin/policy/cappro`, run:

```bash
python smoke_infer.py
```

With the checkpoint and a CUDA device, this prints `SMOKE_OK: one finite (50, 14) action sequence`.

For one RoboTwin evaluation, set the Python environment and support bank, then run:

```bash
export EVAL_PYTHON=/path/to/robotwin-python
export SUPPORT_BANK_ROOT=/path/to/support_bank
export SUPPORT_VIEW=ego
export RANDOM_SUPPORT=false
export ACTION_CHUNK_SIZE=50
bash eval.sh click_alarmclock demo_clean pi05_aloha_robotwin_cappro_lora cappro 0 0 100000
```

Other tasks require matching human support videos.
