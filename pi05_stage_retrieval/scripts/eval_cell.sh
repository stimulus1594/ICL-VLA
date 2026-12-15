#!/bin/bash
# One closed-loop evaluation cell (copied from ctx_index/scripts/eval_cell.sh, roots and policy changed; GOAL.md 9):
# python -m layout_eval --perturb PERTURB (layout_lib = layout_test at layout_m1: object shift / swap, colour fix) with
# libero_icl.eval_libero --policy psr, init states INIT..INIT+N-1, seed 7, replan 5, --exclude "", 0.18 of the GPU
# memory, MUJOCO_EGL_DEVICE_ID = CUDA_VISIBLE_DEVICES, the task's own instruction, --save_retrieval 1 (every query's
# record). One process per cell (one task); the policy's random key carries over across the trials of the task.
# CELL = <model>_s<seed>_<library>[_nofilter][_nodemo][@<step>]   e.g. psr_k_s42_L1, psr_k_s42_L1_nofilter, psr_k_s42_L1_nodemo;
#   library train / L0 / L1 / L10 / supp (= support_only)
#   model psr_b | psr_g | psr_r | psr_k; seed 42 -> exp run, 43 -> exp s43; checkpoint step STEP (env, frozen plan)
#   or @<step> (smoke: exp speed200)
# usage: eval_cell.sh CELL PERTURB SUITE TASK_ID GPU NUM_TRIALS INIT_OFFSET OUT_ROOT LOG_DIR
C=$1; P=$2; SUITE=$3; TID=$4; G=$5; N=$6; INIT=$7; OUT=$8; LD=$9
PSR=/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval
source $PSR/env.sh
for d in "$OUT" "$LD"; do case $d in $PSR/*) ;; *) echo "output / log directory $d is not under $PSR" >&2; exit 2 ;; esac; done
IFS=_ read -r -a parts <<< "${C%@*}"
MODEL=${parts[0]}_${parts[1]}; SEEDTAG=${parts[2]}; LIB=${parts[3]}; [ "$LIB" = supp ] && LIB=support_only
FILTER=stage; DEMO=on
for x in "${parts[@]:4}"; do case $x in nofilter) FILTER=none ;; nodemo) DEMO=none ;; *) echo "bad cell $C" >&2; exit 2 ;; esac; done
case $SEEDTAG in s42) EXP=run ;; s43) EXP=s43 ;; *) echo "bad seed in $C" >&2; exit 2 ;; esac
if [[ $C == *@* ]]; then STEPDIR=${C#*@}; EXP=speed200; else STEPDIR=${STEP:?set STEP (frozen final checkpoint step)}; fi
CK=$PSR/outputs/checkpoints/$MODEL/$EXP/$STEPDIR
[ -d $CK/params ] || { echo "no checkpoint $CK" >&2; exit 3; }
A=(--policy psr --config $MODEL --checkpoint $CK --psr_library $LIB --psr_filter $FILTER --psr_demo $DEMO)
[ $MODEL = psr_k ] && [ $DEMO = on ] && A+=(--rd_port $((8100 + G)))
O=$OUT/$C/$P/$SUITE
LOG=$LD/${C}_${P}_${SUITE}_$(printf %02d $TID).log
mkdir -p $LD $O
cd $PSR/code
echo "$(date -u '+%F %T') $(hostname) start $C $P $SUITE $TID on GPU $G, init $INIT+$N, layout_eval $(git -C $PSR/layout_lib describe --tags --always --dirty), code $(git -C $PSR/code describe --tags --always --dirty), args ${A[*]}" >> $LOG
XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G python -m layout_eval --perturb $P \
  "${A[@]}" --suite $SUITE --task_ids $TID --exclude "" --num_trials $N --init_offset $INIT --seed 7 \
  --replan_steps 5 --save_retrieval 1 --out_dir $O >> $LOG 2>&1
rc=$?
echo "$(date -u '+%F %T') exit $rc" >> $LOG
exit $rc
