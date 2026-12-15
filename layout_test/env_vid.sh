# Environment for layout_test with the code_vid worktree (tag video_icl_m2; vid_a_robot) (source this file). Copied
# from video_icl/env.sh with two changes: PYTHONPATH starts with $ZW_ROOT/layout_test/code_vid, and ends with
# $ZW_ROOT/layout_test/lib (layout_eval) and $ZW_ROOT/embodied_icl (eicl.cf_colorspace_eval; video_icl/env.sh already
# ended with it, so $ZW_ROOT/layout_test/lib is inserted before it instead of listing embodied_icl twice).
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CF_ROOT=$ZW_ROOT/contextflow_pi05
export VID_ROOT=$ZW_ROOT/video_icl
export ICL_RO=$ZW_ROOT/icl            # read-only
export ICL_ROOT=$CF_ROOT              # default outputs go here
export ICL_ENV=$ZW_ROOT/conda_envs/openpi
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared
export PATH=$ICL_ENV/bin:$PATH
export ICL_CODE=$ICL_RO/openpi
export PYTHONPATH=$ZW_ROOT/layout_test/code_vid:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$ZW_ROOT/layout_test/lib:$ZW_ROOT/embodied_icl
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
