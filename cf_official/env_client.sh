# Environment of our evaluation client (GOAL.md section 3.3, M2b; source this file). Copied from
# layout_test/env_cf.sh with these changes:
#   - PYTHONPATH: $CO/code_cf (contextflow_pi05/code at demo_swap_m1, read-only clone), our openpi (icl/openpi, same as
#     env_cf.sh), the shared LIBERO checkout (same as env_cf.sh), $CO/layout_lib/lib (layout_test at layout_m1),
#     $CO/lib (this task's modules), $ZW/embodied_icl (eicl.cf_colorspace_eval);
#   - every cache / temporary / default output directory is under $CO/.cache (ICL_ROOT, HF_HOME, XDG_CACHE_HOME, TMPDIR);
#   - JAX in the client stays on the CPU (the model runs in the policy server; the client only simulates and renders,
#     MuJoCo's EGL device is chosen with MUJOCO_EGL_DEVICE_ID).
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CO=$ZW_ROOT/cf_official
export CF_ROOT=$ZW_ROOT/contextflow_pi05     # read-only
export ICL_RO=$ZW_ROOT/icl                   # read-only
export ICL_ROOT=$CO/.cache/icl_root          # default outputs of the model code (none expected) go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$CO/code_cf:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$CO/layout_lib/lib:$CO/lib:$ZW_ROOT/embodied_icl
export LIBERO_CONFIG_PATH=$ICL_RO/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OPENPI_DATA_HOME=$ICL_RO/.cache/openpi
export HF_HOME=$CO/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$CO/.cache/xdg
export TMPDIR=$CO/.cache/tmp
export JAX_PLATFORMS=cpu
export JAX_COMPILATION_CACHE_DIR=$CO/.cache/jax/$(hostname)
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
mkdir -p $ICL_ROOT $HF_HOME $XDG_CACHE_HOME $TMPDIR $JAX_COMPILATION_CACHE_DIR
