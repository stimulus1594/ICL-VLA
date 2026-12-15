#!/usr/bin/env bash
# Jobs for the second 8-GPU machine (t-20261118145657-2fbdd, same vePFS). Start it on that machine with:
#
#   nohup bash /high_perf_store3/users/fuhu/zero-wam/icl/scripts/remote_jobs.sh \
#     > /high_perf_store3/users/fuhu/zero-wam/icl/logs/pipeline_remote.log 2>&1 &
#
# It trains the 20-task pi0.5-RICL config (pi05_libero_ricl, same priming data as RICL; the first machine trains
# pi05_libero_ricl_mix), then runs the evaluation stages for it and helps with the shared ones. Finished or claimed
# eval tasks are skipped, so both machines can run their pipelines at the same time.
# Check progress from any machine: tail icl/logs/pipeline_remote.log icl/logs/pipeline_*.log
set -uo pipefail
ICL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGES="${STAGES:-train_pi05 eval_ricl eval_round2 eval_round3}" PI05_CONFIG="${PI05_CONFIG:-pi05_libero_ricl}" \
  exec bash "$ICL_ROOT/scripts/pipeline.sh"
