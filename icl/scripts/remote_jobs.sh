#!/usr/bin/env bash
# Jobs for the second 8-GPU machine (t-20261118145657-2fbdd, same vePFS). Start it on that machine with:
#
#   nohup bash /high_perf_store3/users/fuhu/zero-wam/icl/scripts/remote_jobs.sh \
#     > /high_perf_store3/users/fuhu/zero-wam/icl/logs/pipeline_remote.log 2>&1 &
#
# It trains pi0.5-ICL v3 (pi05_libero_ricl_mix_ac_pd: action context + prompt dropout) under the vePFS training lock,
# then runs v3's evaluations and probe. The first machine runs the same script (scripts/v3_jobs.sh) after its v2
# training: whichever machine takes the lock trains, the other one waits, and both then share the evaluation tasks
# through the per-task claim files. Starting it here saves about 5 hours.
# Check progress from any machine: tail icl/logs/pipeline_remote.log icl/logs/v3_jobs_*.log
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGES="${STAGES:-train eval probe}" exec bash "$ICL_ROOT/scripts/v3_jobs.sh"
