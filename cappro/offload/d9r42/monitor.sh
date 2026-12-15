#!/bin/bash
# one-shot status of the pi05lora_l36 run (finite losses, speed, checkpoints, r5hcz driver, GPUs)
CP=/high_perf_store3/users/fuhu/zero-wam/cappro; OF=$CP/offload/d9r42
date -u '+%F %T UTC'
$CP/../conda_envs/openpi/bin/python - <<'PY'
import json, math
rows=[json.loads(l) for l in open("/high_perf_store3/users/fuhu/zero-wam/cappro/checkpoints/pi05lora_l36/run/metrics.jsonl")]
bad=[r["step"] for r in rows if not all(math.isfinite(r[k]) for k in ("loss","action_loss","grad_norm","param_norm"))]
last=rows[-1]
st=[r["step_time"] for r in rows[1:]]
print(f"log points {len(rows)}, last step {last['step']} at {last['time_utc']}: action_loss {last['action_loss']:.5f} grad_norm {last['grad_norm']:.4f} lr {last['lr']:.3e}; non-finite at {bad}")
print(f"step_time mean {sum(st)/len(st):.4f} min {min(st):.4f} max {max(st):.4f} (last 10: {[round(x,3) for x in st[-10:]]})")
for r in rows:
    if r["step"] % 2000 == 0: print(f"  step {r['step']:6d} {r['time_utc']} action_loss {r['action_loss']:.5f} grad_norm {r['grad_norm']:.4f}")
PY
echo "checkpoints: $(ls $CP/checkpoints/pi05lora_l36/run | tr '\n' ' ')"
echo "trainer alive: $(test -e /proc/3018671 && echo yes || echo NO)"; echo "waiter alive: $(test -e /proc/3027088 && echo yes || echo NO)"
echo "state: $(ls $CP/state | tr '\n' ' ')"
echo "pipeline.log tail:"; tail -3 $CP/logs/pipeline.log
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';'; echo
grep -n "Traceback\|Error\|error" $OF/logs/train_pi05lora_l36.log | grep -v "slow_operation_alarm\|Unable to initialize backend\|No errors found" | tail -3
