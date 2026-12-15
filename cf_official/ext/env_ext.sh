# Environment of the extension task's evaluation client (GOAL_EXT.md section 3; source this file): the main task's
# client environment ($EXT/core/env_client.sh at official_m1) with this PYTHONPATH:
#   $EXT/lib, $EXT/core/lib (main task modules at official_m1), then the main task's entries without $CO/lib
#   ($CO/code_cf, our openpi, shared LIBERO, $CO/layout_lib/lib, embodied_icl), and $EXT/relayout_code last (only
#   relayout.retarget / relayout.gen are taken from it; its contextflow / libero_icl packages are shadowed by code_cf).
# $CO/lib is left out so that nothing of the main task is imported except the tagged copy in $EXT/core.
# Caches and temporary files under $EXT/.cache.
source /high_perf_store3/users/fuhu/zero-wam/cf_official/ext/core/env_client.sh
export EXT=$CO/ext
export PYTHONPATH=$EXT/lib:$EXT/core/lib:$CO/code_cf:$ICL_CODE/src:$ICL_CODE/packages/openpi-client/src:$SHARED_ROOT/libero/LIBERO:$CO/layout_lib/lib:$ZW_ROOT/embodied_icl:$EXT/relayout_code
export ICL_ROOT=$EXT/.cache/icl_root
export HF_HOME=$EXT/.cache/huggingface
export XDG_CACHE_HOME=$EXT/.cache/xdg
export TMPDIR=$EXT/.cache/tmp
export JAX_COMPILATION_CACHE_DIR=$EXT/.cache/jax/$(hostname)
mkdir -p $ICL_ROOT $HF_HOME $XDG_CACHE_HOME $TMPDIR $JAX_COMPILATION_CACHE_DIR
