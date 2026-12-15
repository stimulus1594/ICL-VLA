# Source this file: `source embodied_icl/env.sh`
# Uses the shared openpi conda env (robosuite 1.4.1, mujoco 3.8.1) and the shared, read-only LIBERO checkout.
export ZW_ROOT=/high_perf_store3/users/fuhu/zero-wam
export EICL_ROOT=$ZW_ROOT/embodied_icl
export SHARED_ROOT=/high_perf_store3/users/fuhu/shared
export LIBERO_ROOT=$SHARED_ROOT/libero/LIBERO
export LIBERO_RAW_HDF5=$SHARED_ROOT/datasets/libero_original_hdf5
export PYTHONPATH=$EICL_ROOT:$LIBERO_ROOT${PYTHONPATH:+:$PYTHONPATH}
export LIBERO_CONFIG_PATH=$EICL_ROOT/libero_config
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PY=$ZW_ROOT/conda_envs/openpi/bin/python
