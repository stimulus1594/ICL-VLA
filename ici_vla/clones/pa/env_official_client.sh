# Environment of the official evaluation client code_official/examples/libero/main.py (pi0_check GOAL.md 3.6; source
# this file). Copied from $CO/env_official_client.sh (cf_official official_m1; there for main_incontext.py) with:
#   - $PA/lib instead of $CO/lib on PYTHONPATH (lib/pc_official_client.py: the runpy runner);
#   - LEROBOT_HOME not set: main.py (unlike main_incontext.py) does not read meta/tasks.jsonl;
#   - LIBERO_CONFIG_PATH=$PA/.cache/libero_config_official: a copy of $CO/.cache/libero_config_official/config.yaml
#     (every path inside the official LIBERO submodule, no interactive prompt);
#   - caches under $PA/.cache.
# Unchanged: conda_envs/openpi (mujoco 3.8.1, robosuite 1.4.1), the official LIBERO submodule and openpi-client on
# PYTHONPATH (LIBERO_README section 4), TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 (the submodule loads the init states with
# torch.load(path); torch 2.7.1 defaults to weights_only=True, which refuses the pickled numpy arrays).
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CO=$ZW_ROOT/cf_official
export PA=$ZW_ROOT/pi0_check/A
export ICL_ENV=$ZW_ROOT/conda_envs/openpi
export PATH=$ICL_ENV/bin:$PATH
export PYTHONPATH=$CO/code_official/src:$CO/code_official/third_party/libero:$CO/code_official/packages/openpi-client/src:$PA/lib:$ZW_ROOT/embodied_icl
unset LEROBOT_HOME || true
export LIBERO_CONFIG_PATH=$PA/.cache/libero_config_official
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME=$PA/.cache/huggingface
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$PA/.cache/xdg
export MPLCONFIGDIR=$PA/.cache/matplotlib
export TMPDIR=$PA/.cache/tmp
export JAX_PLATFORMS=cpu
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
mkdir -p $HF_HOME $XDG_CACHE_HOME $MPLCONFIGDIR $TMPDIR $LIBERO_CONFIG_PATH
[ -f $LIBERO_CONFIG_PATH/config.yaml ] || cp $CO/.cache/libero_config_official/config.yaml $LIBERO_CONFIG_PATH/config.yaml
