#!/bin/bash
# Scratch end-to-end run of e51_checks, e51_index and e51_report (scratch/lib) on scratch/ll_fake (phase 1 linked
# from the real repository, phase 2 fabricated by fake_phase2.py). Writes only under latent_e51/scratch.
source /high_perf_store3/users/fuhu/zero-wam/latent_e51/ll/env.sh
export LL_ROOT=/high_perf_store3/users/fuhu/zero-wam/latent_e51/scratch/ll_fake
SL=/high_perf_store3/users/fuhu/zero-wam/latent_e51/scratch/lib
export PYTHONPATH=${PYTHONPATH//\/high_perf_store3\/users\/fuhu\/zero-wam\/latent_e51\/ll\/lib/$SL}
echo "PYTHONPATH $PYTHONPATH"
cd $SL
set -e
python /high_perf_store3/users/fuhu/zero-wam/latent_e51/scratch/fake_phase2.py
python -m e51_checks > $LL_ROOT/checks_out.json
python -m e51_index
python - <<'EOF'
import json
import e51_report as Rp
orig = Rp.load
def load(name):
    d = orig(name)
    if name == "checks":
        d["ok"] = True  # the fabricated cells do not pass the checks; the report is tested on their numbers
    return d
Rp.load = load
N = Rp.build_numbers()
text = Rp.write_report(N)
(Rp.REP / "numbers_e51_data.json").write_text(json.dumps(N, indent=1, default=str))
(Rp.REP / "REPORT_E51_DATA.md").write_text(text)
print("report lines", text.count("\n"), "verified", N["verified"])
EOF
