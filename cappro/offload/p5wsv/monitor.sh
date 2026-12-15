#!/bin/bash
# One-shot status of the cappro_l36_nocap run on p5wsv (GOAL_offload.md 5): finite metrics, the gate tanh(gamma) and
# the losses every 2,000 steps next to r5hcz's cappro_l36 at the same step, speed, checkpoints, the trainer and the
# eval waiter, r5hcz's driver (pipeline.log, state markers) and the GPUs. Read-only.
#   bash $OF/monitor.sh [short]   (short: only the last two rows of the 2,000-step table)
CP=/high_perf_store3/users/fuhu/zero-wam/cappro; OF=$CP/offload/p5wsv
date -u '+%F %T UTC'
MON_SHORT=${1:-} $CP/../conda_envs/openpi/bin/python - <<'PY'
import os
import json, math
CP = "/high_perf_store3/users/fuhu/zero-wam/cappro"
def load(cfg):
    rows = [json.loads(l) for l in open(f"{CP}/checkpoints/{cfg}/run/metrics.jsonl")]
    return sorted({r["step"]: r for r in rows}.values(), key=lambda r: r["step"]), len(rows)
nc, nraw = load("cappro_l36_nocap")
cp, _ = load("cappro_l36")
cpd = {r["step"]: r for r in cp}
keys = [k for k, v in nc[0].items() if isinstance(v, (int, float))]
bad = [(r["step"], k) for r in nc for k in keys if not math.isfinite(r[k])]
last = nc[-1]
st = [r["step_time"] for r in nc[1:]]
print(f"nocap: {len(nc)} log points ({nraw} lines), last step {last['step']} at {last['time_utc']}: "
      f"action_loss {last['action_loss']:.5f} gate {last['caption_action_gate']:.6f} caption_loss {last['caption_loss']:.4f} "
      f"caption_acc {last['caption_token_accuracy']:.4f} grad_norm {last['grad_norm']:.4f} lr {last['lr']:.3e}; "
      f"non-finite values at {bad if bad else 'none'}")
print(f"nocap step_time over steps 1-{last['step']}: mean {sum(st)/len(st):.4f} min {min(st):.4f} max {max(st):.4f}; "
      f"last 5 {[round(x, 3) for x in st[-5:]]}")
print(f"cappro_l36 (r5hcz): last step {cp[-1]['step']} at {cp[-1]['time_utc']}")
print("| step | time (UTC) | nocap action_loss | nocap tanh(gate) | nocap caption_loss | nocap caption_acc | "
      "cappro_l36 action_loss | cappro_l36 tanh(gate) | cappro_l36 caption_acc |")
sel = [r for r in nc if r["step"] % 2000 == 0 or r is last]
for r in (sel[-2:] if os.environ.get("MON_SHORT") else sel):
        c = cpd.get(r["step"])
        cs = (f"{c['action_loss']:.5f} | {c['caption_action_gate']:.6f} | {c['caption_token_accuracy']:.4f}"
              if c else "- | - | -")
        print(f"| {r['step']} | {r['time_utc']} | {r['action_loss']:.5f} | {r['caption_action_gate']:.6f} | "
              f"{r['caption_loss']:.4f} | {r['caption_token_accuracy']:.4f} | {cs} |")
PY
echo "checkpoints: $(ls $CP/checkpoints/cappro_l36_nocap/run | tr '\n' ' ')"
for d in /proc/[0-9]*; do
  c=$(tr '\0' ' ' 2>/dev/null < "$d/cmdline") || continue
  case "$c" in
    *"-m contextflow.cappro_train --config cappro_l36_nocap --exp_name run "*) echo "trainer pid ${d#/proc/}: $c" ;;
    *"bash $OF/eval_nocap_t2.sh"*) echo "waiter pid ${d#/proc/}: $c" ;;
    *"-m contextflow.vid_eval"*) echo "vid_eval pid ${d#/proc/}: ${c:0:160}" ;;
  esac
done
echo "state: $(ls $CP/state | tr '\n' ' ')"
echo "pipeline.log: $(grep -c 'nocap' $CP/logs/pipeline.log) lines mention nocap; tail:"; tail -3 $CP/logs/pipeline.log
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';'; echo
grep -n "Traceback\|non-finite\|Error" $OF/logs/train_cappro_l36_nocap.log | grep -v "slow_operation_alarm\|Unable to initialize backend" | tail -3
if test -f $OF/logs/eval_nocap_t2.log; then echo "eval waiter log tail:"; tail -4 $OF/logs/eval_nocap_t2.log; fi
