# Environment of the LIBERO evaluation client of ici_vla (GOAL.md 4.3; source this file). Copied from
# pi0_check/B/env.sh and pi0_check/A/env_client.sh; changes:
#   - SHARED_ROOT is the new shared directory $SH (/high_perf_store3/evad-autolabeling/fuhu/shared); the old
#     /high_perf_store3/users/fuhu/shared is never used. LIBERO comes from $SH/libero/LIBERO, its config from
#     $IV/libero_config/config.yaml (the five paths of icl/libero_config/config.yaml with the old prefix replaced);
#   - PYTHONPATH: $IV/clones/pb_code (pi0_check/B/code at pc_b_m1 plus the path commit on branch ici_vla:
#     libero_icl.eval_libero / common), $IV/lib/iv_site (sitecustomize.py copied from pi0_check/B/lib/pb_site: stops
#     numpydantic from rewriting ndarray.pyi inside conda_envs/openpi), icl/openpi (openpi_client, read only), the
#     LIBERO checkout under $SH, $IV/clones/layout_lib/lib (layout_test at layout_m1: layout_eval), $IV (the iv package of this
#     task's client modules), embodied_icl (eicl.cf_colorspace_eval, eicl.libero_subtasks; read only), in this order;
#   - every cache / temporary / default output directory is under $IV/.cache;
#   - JAX stays on the CPU (the client only simulates and renders; MuJoCo's EGL device is MUJOCO_EGL_DEVICE_ID).
# The Python environment is conda_envs/openpi (only used, nothing is installed into it).
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export IV=$ZW_ROOT/ici_rr/code
export SH=/high_perf_store3/evad-autolabeling/fuhu/shared   # read only
export SHARED_ROOT=$SH
export ICL_RO=$ZW_ROOT/icl                                   # read only
export ICL_ROOT=$IV/.cache/icl_root                          # default outputs of the model code (none expected)
export PB_ROOT=$IV/.cache/pb_root                            # default outputs of contextflow (not used)
export ICL_ENV=$ZW_ROOT/conda_envs/openpi                    # read only
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$IV/clones/pb_code:$IV/lib/iv_site:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SH/libero/LIBERO:$IV/clones/layout_lib/lib:$IV:$ZW_ROOT/embodied_icl
export LIBERO_CONFIG_PATH=$IV/libero_config
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OPENPI_DATA_HOME=$IV/.cache/openpi
_IV_HOST=$(hostname)
mkdir -p $ICL_ROOT $PB_ROOT $IV/.cache/tmp $IV/.cache/xdg $IV/.cache/huggingface $IV/.cache/hf_datasets \
  $IV/.cache/matplotlib $IV/.cache/nv $IV/.cache/jax/$_IV_HOST $OPENPI_DATA_HOME
export XDG_CACHE_HOME=$IV/.cache/xdg
export TMPDIR=$IV/.cache/tmp
export HF_HOME=$IV/.cache/huggingface
export HF_DATASETS_CACHE=$IV/.cache/hf_datasets
export MPLCONFIGDIR=$IV/.cache/matplotlib
export CUDA_CACHE_PATH=$IV/.cache/nv
export JAX_PLATFORMS=cpu
export JAX_COMPILATION_CACHE_DIR=$IV/.cache/jax/$_IV_HOST
unset _IV_HOST
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
