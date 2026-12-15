#!/bin/bash
# Background build of the official server environment (uv, exactly per uv.lock), caches on the shared disk.
set -eu
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
export TMPDIR=$CO/.cache/tmp UV_CACHE_DIR=$CO/.cache/uv UV_PYTHON_INSTALL_DIR=$CO/.cache/uv-python \
       XDG_CACHE_HOME=$CO/.cache/xdg PIP_CACHE_DIR=$CO/.cache/pip PYTHONDONTWRITEBYTECODE=1 GIT_LFS_SKIP_SMUDGE=1 \
       GIT_TERMINAL_PROMPT=0
echo "$(date -u '+%F %T') install uv"
if [ ! -x $CO/tools/uvenv/bin/uv ]; then
  /root/miniconda3/bin/python -m venv $CO/tools/uvenv
  $CO/tools/uvenv/bin/pip install -q uv
fi
UV=$CO/tools/uvenv/bin/uv
$UV --version
cd $CO/code_official
echo "$(date -u '+%F %T') uv sync --frozen"
git -c url."https://github.com/".insteadOf="git@github.com:" config --list >/dev/null  # no-op, keeps set -e happy
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.https://github.com/.insteadOf GIT_CONFIG_VALUE_0=git@github.com: \
  $UV sync --frozen
echo "$(date -u '+%F %T') done"
$CO/code_official/.venv/bin/python -c "import jax, flax, openpi; print('jax', jax.__version__, 'flax', flax.__version__, 'openpi', openpi.__file__)"
