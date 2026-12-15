# Environment for libero_latent (source this file). Copied from layout_test/env_cf.sh with two changes (GOAL.md
# section 3): PYTHONPATH starts with $LL/code_cf (clone of contextflow_pi05/code, detached at tag demo_swap_m1) and ends
# with $LL/lib (multi_attempt, latent, retry_stats) and $ZW_ROOT/embodied_icl (eicl.cf_colorspace_eval). LL_ROOT is
# set, caches and temporary files go to $LL/.cache, and PYTHONDONTWRITEBYTECODE=1 (section 2).
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export LL_ROOT=$ZW_ROOT/libero_latent
export CF_ROOT=$ZW_ROOT/contextflow_pi05
export ICL_RO=$ZW_ROOT/icl            # read-only
export ICL_ROOT=$CF_ROOT              # default outputs go here (every libero_latent run passes its own --out_dir)
export ICL_ENV=$ZW_ROOT/conda_envs/openpi
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$LL_ROOT/code_cf:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$LL_ROOT/lib:$ZW_ROOT/embodied_icl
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
export TMPDIR=$LL_ROOT/.cache/tmp
export XDG_CACHE_HOME=$LL_ROOT/.cache/xdg
export MPLCONFIGDIR=$LL_ROOT/.cache/matplotlib
mkdir -p $TMPDIR $XDG_CACHE_HOME $MPLCONFIGDIR
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
