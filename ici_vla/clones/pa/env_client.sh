# Environment of our evaluation client (pi0_check GOAL.md 3.6; source this file). Copied from $CO/env_client.sh
# (cf_official official_m1) with every $CO path replaced by its $PA counterpart:
#   - PYTHONPATH: $PA/code_cf (contextflow_pi05/code at demo_swap_m1, read-only clone: libero_icl.eval_libero), our
#     openpi (icl/openpi, as env_client.sh), the shared LIBERO checkout, $PA/layout_lib/lib (layout_test at layout_m1:
#     layout_eval), $PA/lib (this task's modules), $ZW/embodied_icl (eicl.cf_colorspace_eval);
#   - every cache / temporary / default output directory is under $PA/.cache (ICL_ROOT, HF_HOME, XDG_CACHE_HOME, TMPDIR);
#   - JAX in the client stays on the CPU (the model runs in the policy server; the client only simulates and renders,
#     MuJoCo's EGL device is chosen with MUJOCO_EGL_DEVICE_ID).
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CO=$ZW_ROOT/cf_official             # read-only
export PA=$ZW_ROOT/pi0_check/A
export CF_ROOT=$ZW_ROOT/contextflow_pi05     # read-only
export ICL_RO=$ZW_ROOT/icl                   # read-only
export ICL_ROOT=$PA/.cache/icl_root          # default outputs of the model code (none expected) go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi
export SHARED_ROOT=/high_perf_store3/evad-autolabeling/fuhu/shared
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$PA/code_cf:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$PA/layout_lib/lib:$PA/lib:$ZW_ROOT/embodied_icl
export LIBERO_CONFIG_PATH=$ICL_RO/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OPENPI_DATA_HOME=$ICL_RO/.cache/openpi
export HF_HOME=$PA/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$PA/.cache/xdg
export MPLCONFIGDIR=$PA/.cache/matplotlib
export TMPDIR=$PA/.cache/tmp
export JAX_PLATFORMS=cpu
export JAX_COMPILATION_CACHE_DIR=$PA/.cache/jax/$(hostname)
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
mkdir -p $ICL_ROOT $HF_HOME $XDG_CACHE_HOME $MPLCONFIGDIR $TMPDIR $JAX_COMPILATION_CACHE_DIR
