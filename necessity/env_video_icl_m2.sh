# Environment for necessity/ with the video_icl_m2 code (vid_a, vid_b, vid_a_robot, vid_b_robot). Copied from
# video_icl/env.sh with these changes: PYTHONPATH starts with $NE/code_video_icl_m2 and ends with $NE/lib; ICL_ROOT,
# caches and temporary files point into $NE; PYTHONDONTWRITEBYTECODE=1.
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export NE=$ZW_ROOT/necessity
export NE_CODE=$NE/code_video_icl_m2
export CF_ROOT=$ZW_ROOT/contextflow_pi05   # read-only: data, splits, norm stats
export VID_ROOT=$ZW_ROOT/video_icl         # read-only: checkpoints, pre-extracted LIBERO-Ego frames
export ICL_RO=$ZW_ROOT/icl            # read-only
export ICL_ROOT=$NE                   # default outputs of libero_icl go here (none are written by necessity/lib)
export ICL_ENV=$ZW_ROOT/conda_envs/openpi
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$NE_CODE:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$ZW_ROOT/embodied_icl:$NE/lib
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
export XDG_CACHE_HOME=$NE/.cache
export TMPDIR=$NE/.cache/tmp
export MPLCONFIGDIR=$NE/.cache/matplotlib
export JAX_COMPILATION_CACHE_DIR=$NE/.cache/jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p $TMPDIR $MPLCONFIGDIR $JAX_COMPILATION_CACHE_DIR
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
