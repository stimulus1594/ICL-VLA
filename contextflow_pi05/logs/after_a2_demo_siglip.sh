#!/bin/bash
# Waits for the cf_a2_demo_siglip training (logs/train_cf_a2_demo_siglip.pid) to end, then evaluates step 19999 with the
# same protocol and scripts as cf_a2 (eval_cf.sh: 50 trials, init states 0-49, seed 7, replan 5, colour fix on Object):
# c1 (task demo), c2 (demo masked), c3 (mismatched demo), plus the demo probe of embodied_icl/outputs/cf_check, and
# appends the numbers to PROGRESS.md. Start: setsid nohup bash logs/after_a2_demo_siglip.sh >> logs/after_a2_demo_siglip.log 2>&1 &
source /high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/env.sh
L=$CF_ROOT/logs; C=cf_a2_demo_siglip; S=19999
CK=$CF_ROOT/outputs/checkpoints/$C/run/$S
echo "$(date -u '+%F %T') waiting for training pid $(cat $L/train_$C.pid)"
while kill -0 "$(cat $L/train_$C.pid)" 2>/dev/null; do sleep 300; done
if [ ! -d $CK/params ]; then echo "$(date -u '+%F %T') training ended without $CK; not evaluating"; exit 1; fi
sleep 60  # let the checkpoint manager finish
echo "$(date -u '+%F %T') evaluating $CK"
bash $L/eval_cf.sh $C $S task 0 1 2 3 &
bash $L/eval_cf.sh $C $S none 4 5 6 7 &
wait
python - "$ZW_ROOT/embodied_icl/outputs/cf_check/demo_probe_a2.py" "$L/demo_probe_$C.py" <<'EOF'
import sys
src = open(sys.argv[1]).read()
old = """[("CF-A'", "cf_a2", sys.argv[1])]"""
assert old in src
open(sys.argv[2], "w").write(src.replace(old, """[("cf_a2_demo_siglip", "cf_a2_demo_siglip", sys.argv[1])]"""))
EOF
bash $L/eval_cf.sh $C $S mismatch 0 1 2 3 &
(cd $CF_ROOT/code && CUDA_VISIBLE_DEVICES=4 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 python $L/demo_probe_$C.py $CK \
  > $CF_ROOT/outputs/report/demo_probe_$C.txt 2> $L/demo_probe_$C.log) &
wait
python - <<'EOF'
import datetime, glob, json, os, re
R, C, S = os.environ["CF_ROOT"], "cf_a2_demo_siglip", "19999"
names = {("libero_spatial", 3): "S1", ("libero_spatial", 8): "S2", ("libero_object", 7): "O1", ("libero_object", 5): "O2"}
out = [f"\n## {datetime.datetime.utcnow():%Y-%m-%d %H:%M:%S} {C} (CF-A' with a separate demo SigLIP) step {S} evaluated "
       "(auto: logs/after_a2_demo_siglip.sh)"]
losses = re.findall(r"Step (\d+): .*loss=([0-9.]+)", open(f"{R}/logs/train_{C}.log").read())
if losses:
    out.append(f"- training loss {losses[0][1]} (step {losses[0][0]}) -> {losses[-1][1]} (step {losses[-1][0]}); log logs/train_{C}.log")
for cond, d in (("c1", "task"), ("c2", "none"), ("c3", "mismatch")):
    res = {}
    for f in glob.glob(f"{R}/outputs/eval/{C}_{S}/{d}/*/task_*.json"):
        j = json.load(open(f))
        res[names[(j["suite"], j["task_id"])]] = (j["num_success"], j["num_trials"])
    parts = [f"{k} {res[k][0]}/{res[k][1]}" if k in res else f"{k} missing" for k in ("S1", "S2", "O1", "O2")]
    out.append(f"- {cond} (demo {d}): " + ", ".join(parts)
               + f" = {sum(v[0] for v in res.values())}/{sum(v[1] for v in res.values())}; outputs/eval/{C}_{S}/{d}/")
out.append("- for comparison cf_a2 c1: S1 35, S2 30, O1 25, O2 48 = 138/200 (outputs/report/CFA2.md)")
probe = f"{R}/outputs/report/demo_probe_{C}.txt"
lines = [l.strip() for l in open(probe)] if os.path.exists(probe) else []
out.append(f"- demo probe (outputs/report/demo_probe_{C}.txt; cf_a2: images from the other task change 0.0003-0.0006):"
           if lines else "- demo probe: no output (see logs/demo_probe_cf_a2_demo_siglip.log)")
out += [f"  - {l}" for l in lines if l]
open(f"{R}/PROGRESS.md", "a").write("\n".join(out) + "\n")
print("\n".join(out))
EOF
echo "$(date -u '+%F %T') done"
