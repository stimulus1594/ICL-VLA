# Environment for the relayout project (source this file). Copied from contextflow_pi05/env.sh; changes:
#  - PYTHONPATH starts with relayout/code (clone of contextflow_pi05/code, branch relayout) and ends with
#    relayout/layout_lib/lib (clone of layout_test at tag layout_m1, read only) and embodied_icl (eicl.cf_colorspace_eval)
#  - ICL_ROOT (default output root) is relayout, so nothing is written under contextflow_pi05
#  - CF_ROOT still points at contextflow_pi05: its data, splits, norm stats and checkpoints are read only
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export RL_ROOT=$ZW_ROOT/relayout
export CF_ROOT=$ZW_ROOT/contextflow_pi05   # read-only inputs (data/libero4, data/splits.json, data/norm_stats.json, checkpoints)
export ICL_RO=$ZW_ROOT/icl            # read-only
export ICL_ROOT=$RL_ROOT              # default outputs go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$RL_ROOT/code:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$RL_ROOT/layout_lib/lib:$ZW_ROOT/embodied_icl
export LIBERO_CONFIG_PATH=$ICL_RO/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OPENPI_DATA_HOME=$ICL_RO/.cache/openpi
export HF_HOME=$ZW_ROOT/.cache/huggingface
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
