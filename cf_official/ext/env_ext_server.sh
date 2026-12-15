# Environment of the extension task's policy server and offline probe (source this file): the main task's server
# environment ($EXT/core/env_server.sh at official_m1: tools/fallback_env python, official code, offline switches,
# float32) with $EXT/lib and $EXT/core/lib in front of PYTHONPATH, and the JAX compilation cache and temporary files
# under $EXT/.cache. $EXT/.cache/jax/<hostname> starts as a copy of the main task's cache entry (scripts/x1_prepare.sh),
# so the extension's servers run the same compiled executable as the main task's servers.
source /high_perf_store3/users/fuhu/zero-wam/cf_official/ext/core/env_server.sh
export EXT=$CO/ext
export PYTHONPATH=$EXT/lib:$EXT/core/lib:$PYTHONPATH
export TMPDIR=$EXT/.cache/tmp XDG_CACHE_HOME=$EXT/.cache
export JAX_COMPILATION_CACHE_DIR=$EXT/.cache/jax/$(hostname)
mkdir -p $TMPDIR $JAX_COMPILATION_CACHE_DIR
