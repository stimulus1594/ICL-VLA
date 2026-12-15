# Environment of machine D (GOAL_D.md 3; source this file). Copy of video_icl/env.sh with one change: the first
# PYTHONPATH entry is $VID_ROOT/code_D (branch video_icl_D) instead of $VID_ROOT/code.
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CF_ROOT=$ZW_ROOT/contextflow_pi05
export VID_ROOT=$ZW_ROOT/video_icl
export ICL_RO=$ZW_ROOT/icl            # read-only
export ICL_ROOT=$CF_ROOT              # default outputs go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$VID_ROOT/code_D:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$ZW_ROOT/embodied_icl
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
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
