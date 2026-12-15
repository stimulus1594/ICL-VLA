#!/bin/bash
# M2 offline probe (GOAL.md section 6): both models, the 4 held-out tasks, one GPU per model.
# Start: setsid nohup bash $SW/scripts/m2_probe.sh >> $SW/logs/probe/m2_probe.log 2>&1 < /dev/null &
source /high_perf_store3/users/fuhu/zero-wam/demo_swap/env.sh
export PYTHONDONTWRITEBYTECODE=1
cd $SW_ROOT/code
mkdir -p $SW_ROOT/outputs/probe $SW_ROOT/logs/probe
echo "$(date -u '+%F %T') $(hostname) probe, code $(git -C $SW_ROOT/code describe --tags --always --dirty)"
g=0
for m in cf_a2_demo_siglip cf_a2; do
  CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 python -m contextflow.demo_probe_swap --config $m \
    --checkpoint $CF_ROOT/outputs/checkpoints/$m/run/19999 --out $SW_ROOT/outputs/probe/$m > $SW_ROOT/logs/probe/$m.log 2>&1 &
  g=$((g + 1))
done
wait
echo "$(date -u '+%F %T') done"
