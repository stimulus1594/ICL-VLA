# R6 D exact commands

```bash
cd $FH_ZW/failure_history_calibration
export ROLE=D FH_ZW=$FH_ZW FHC_ROOT=$FH_ZW/fh_calibration_r6
mkdir -p "$FHC_ROOT/D/run_v1"
bash run.sh D plan | tee "$FHC_ROOT/D/run_v1/plan.log"
bash run.sh D check8 2>&1 | tee -a "$FHC_ROOT/D/run_v1/check.log"
bash run.sh D pilot 2>&1 | tee -a "$FHC_ROOT/D/run_v1/pilot.log"
```

成本观测版以独立输出 `fh_calibration_r6/D/measured_v1/D/run_v1` 重做 plan/check8/pilot，然后：

```bash
bash fh_calibration_r6/D/measured.sh h20 2>&1 | tee -a fh_calibration_r6/D/measured_v1/D/run_v1/driver.log
bash fh_calibration_r6/D/measured.sh score > fh_calibration_r6/D/measured_v1/D/run_v1/recount.json
python3 fh_calibration_r6/D/audit6.py fh_calibration_r6/D/measured_v1/D/run_v1
python3 fh_calibration_r6/D/report6.py fh_calibration_r6/D/measured_v1/D/run_v1
python3 fh_calibration_r6/D/package6.py fh_calibration_r6/D fh_calibration_r6/D/measured_v1/D/run_v1
```

原版 run_v1 仅作非观测 pilot 对照；主结果来自 measured_v1。
