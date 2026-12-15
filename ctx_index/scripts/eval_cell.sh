#!/bin/bash
# One closed-loop evaluation cell with layout_test's protocol (copied from relayout/scripts/eval_cell.sh, roots changed to
# ctx_index; GOAL.md section 5.1): python -m layout_eval --perturb PERTURB (layout_lib = layout_test at tag layout_m1),
# init states 0-49 (N trials), seed 7, replan 5, --exclude "", 0.18 of the GPU memory, MUJOCO_EGL_DEVICE_ID =
# CUDA_VISIBLE_DEVICES, texture colour fix (inside layout_eval), instruction given, A8 demonstration, --save_retrieval 1.
# One process per cell (one task): the policy's random key carries over across the tasks of a process.
# Models (code: ctx_index/code, branch ctx_index):
#   g1_cf_a2                 --policy contextflow --config cf_a2 (CF*'s checkpoint, the original ContextFlowPolicy)   (G1)
#   g2_cf_a2                 --policy ctxindex --config cf_a2 --force_recompute 1 (index U, cache recomputed)         (G2)
#   cf_a2_dact / cf_a2_dimg  --policy ctxindex --config cf_a2 --demo_actions / --demo_images mismatch           (D for U)
#   ci_<x>[_s43]             --policy ctxindex --config ci_<x> --checkpoint outputs/checkpoints/ci_<x>/<run|s43>/19999
#   ci_<x>[_s43]_<align>     the same with --align time|state|vis                                                  (R)
#   ci_<x>[_s43]_dact / _dimg  the same with --demo_actions / --demo_images mismatch                               (D)
#   ci_v9_<x>                --policy ctxindex --config ci_v9_<x> --checkpoint .../ci_v9_<x>/run/19999
#   smoke_<cfg>              --policy ctxindex --config <cfg> --checkpoint outputs/checkpoints/<cfg>/smoke/299  (M1 smoke)
#   replay_phase             --policy replay --replay_mode phase (model-free, JAX on the CPU)
# usage: eval_cell.sh MODEL PERTURB SUITE TASK_ID GPU NUM_TRIALS OUT_ROOT LOG_DIR
M=$1; P=$2; SUITE=$3; TID=$4; G=$5; N=$6; OUT=$7; LD=$8
CI=/high_perf_store3/users/fuhu/zero-wam/ctx_index
source $CI/env.sh
CK=$CI/outputs/checkpoints
CF_CK=$CF_ROOT/outputs/checkpoints/cf_a2/run/19999
EXTRA=()
case $M in
  g1_cf_a2) A=(--policy contextflow --config cf_a2 --checkpoint $CF_CK --demo task --no_prompt 0) ;;
  g2_cf_a2) A=(--policy ctxindex --config cf_a2 --checkpoint $CF_CK --demo task --no_prompt 0 --align phase --force_recompute 1) ;;
  cf_a2_dact) A=(--policy ctxindex --config cf_a2 --checkpoint $CF_CK --demo task --no_prompt 0 --align phase --demo_actions mismatch) ;;
  cf_a2_dimg) A=(--policy ctxindex --config cf_a2 --checkpoint $CF_CK --demo task --no_prompt 0 --align phase --demo_images mismatch) ;;
  replay_phase) A=(--policy replay --replay_mode phase); export JAX_PLATFORMS=cpu ;;
  smoke_*) C=${M#smoke_}; A=(--policy ctxindex --config $C --checkpoint $CK/$C/smoke/299 --demo task --no_prompt 0 --align phase) ;;
  ci_*)
    B=$M; AL=phase
    case $B in *_dact) EXTRA=(--demo_actions mismatch); B=${B%_dact} ;; *_dimg) EXTRA=(--demo_images mismatch); B=${B%_dimg} ;; esac
    case $B in *_time|*_state|*_vis) AL=${B##*_}; B=${B%_*} ;; esac
    EXP=run; case $B in *_s43) EXP=s43; B=${B%_s43} ;; esac
    A=(--policy ctxindex --config $B --checkpoint $CK/$B/$EXP/19999 --demo task --no_prompt 0 --align $AL "${EXTRA[@]}") ;;
  *) echo "unknown model $M" >&2; exit 2 ;;
esac
O=$OUT/$M/$P/$SUITE
LOG=$LD/${M}_${P}_${SUITE}_$(printf %02d $TID).log
mkdir -p $LD $O
cd $CI/code
echo "$(date -u '+%F %T') $(hostname) start $M $P $SUITE $TID on GPU $G, layout_eval $(git -C $CI/layout_lib describe --tags --always --dirty), code $(git -C $CI/code describe --tags --always --dirty), args ${A[*]}" >> $LOG
XLA_PYTHON_CLIENT_MEM_FRACTION=0.18 CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G python -m layout_eval --perturb $P \
  "${A[@]}" --suite $SUITE --task_ids $TID --exclude "" --num_trials $N --init_offset 0 --seed 7 \
  --replan_steps 5 --save_retrieval 1 --out_dir $O >> $LOG 2>&1
rc=$?
echo "$(date -u '+%F %T') exit $rc" >> $LOG
exit $rc
