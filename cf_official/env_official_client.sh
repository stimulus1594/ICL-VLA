# Environment of the official evaluation client examples/libero/main_incontext.py (GOAL.md section 3.3, M2a; source
# this file). No Python 3.8 env is built: the client runs in conda_envs/openpi (mujoco 3.8.1, robosuite 1.4.1).
#   - PYTHONPATH as in LIBERO_README section 4 (code_official/src, the official LIBERO submodule, the official
#     openpi-client), then $CO/lib (the runner m2a_client) and $ZW/embodied_icl (eicl.cf_colorspace_eval);
#   - LEROBOT_HOME=$CO/.cache/lerobot: the client only reads meta/tasks.jsonl there (it does not import lerobot);
#   - LIBERO_CONFIG_PATH: a config.yaml whose paths all point into the submodule (no interactive prompt);
#   - TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1: the submodule loads the init states with torch.load(path) (no weights_only
#     argument); torch 2.7.1 of this env defaults to weights_only=True, which refuses the pickled numpy arrays. The
#     variable restores the pre-2.6 default the submodule was written for (PROGRESS.md, M0).
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CO=$ZW_ROOT/cf_official
export ICL_ENV=$ZW_ROOT/conda_envs/openpi
export PATH=$ICL_ENV/bin:$PATH
export PYTHONPATH=$CO/code_official/src:$CO/code_official/third_party/libero:$CO/code_official/packages/openpi-client/src:$CO/lib:$ZW_ROOT/embodied_icl
export LEROBOT_HOME=$CO/.cache/lerobot
export LIBERO_CONFIG_PATH=$CO/.cache/libero_config_official
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME=$CO/.cache/huggingface
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$CO/.cache/xdg
export TMPDIR=$CO/.cache/tmp
export JAX_PLATFORMS=cpu
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
mkdir -p $HF_HOME $XDG_CACHE_HOME $TMPDIR
