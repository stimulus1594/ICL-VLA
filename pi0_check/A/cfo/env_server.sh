# Environment of the official policy server (GOAL.md section 3.2; source this file). Copied from
# scripts/prep/cpu_load_test.sh without JAX_PLATFORMS=cpu and CUDA_VISIBLE_DEVICES= (the server runs on a GPU), plus the
# per-host JAX compilation cache and the python of tools/fallback_env (overlay venv on conda_envs/openpi with
# lerobot @ 6674e368; nothing is installed into it).
#   - PYTHONPATH: only the official code (no openpi of ours);
#   - LEROBOT_HOME must stay unset (scripts/prep/cpu_load_test.sh); HF_LEROBOT_HOME names the private root as the
#     prepared check did. Note (PROGRESS.md, M0): lerobot @ 6674e368 reads the dataset root from LEROBOT_HOME
#     (default ~/.cache/huggingface/lerobot), so with LEROBOT_HOME unset it reads the shared LeRobot cache, read only.
#   - float32 inference: JAX_DEFAULT_MATMUL_PRECISION=float32 here, --policy.inference_dtype=float32 on the command line.
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export CO=$ZW_ROOT/cf_official
export SERVER_PY=$CO/tools/fallback_env/bin/python
export TMPDIR=$CO/.cache/tmp XDG_CACHE_HOME=$CO/.cache PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export JAX_DEFAULT_MATMUL_PRECISION=float32
export PYTHONPATH=$CO/code_official/src:$CO/code_official/packages/openpi-client/src
export OPENPI_DATA_HOME=$ZW_ROOT/icl/.cache/openpi
export HF_LEROBOT_HOME=$CO/.cache/lerobot
export HF_DATASETS_CACHE=$CO/.cache/hf_datasets HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export JAX_COMPILATION_CACHE_DIR=$CO/.cache/jax/$(hostname)
export no_proxy=127.0.0.1,localhost,0.0.0.0
export NO_PROXY=$no_proxy
unset LEROBOT_HOME || true
mkdir -p $TMPDIR $JAX_COMPILATION_CACHE_DIR
