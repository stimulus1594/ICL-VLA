"""Write vlm_critic/A/DONE_A.json (GOAL.md 4.5): A's methods, the metrics file of each, the vc version the final numbers
were computed with, and the report paths.

  python scripts/write_done_a.py --tag vc_a_m3
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import socket
import subprocess
import time

from vc import paths as P

GROUPS = {
    "baselines": ["critic", "critic@head", "critic_s2k", "value_dgac", "value_dgac@head", "progress_reg", "siglip_cos",
                  "time"],
    "zero_shot": ["zs_qwen3vl8b", "zs_qwen3vl8b_cot", "zs_gvl", "zs_roboreward", "zs_sole", "zs_robometer",
                  "zs_robometer@progress", "zs_qwen35_9b"],
}


def sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def git(*a) -> str:
    return subprocess.run(["git", "-C", f"{P.VA}/code", *a], capture_output=True, text=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    commit = git("rev-list", "-n", "1", args.tag)
    vc_diff = git("diff", "--stat", "vc_a_m2", args.tag, "--", "vc/")
    methods = {}
    for g, ms in GROUPS.items():
        for m in ms:
            p = f"{P.METRICS}/{m}.json"
            if not os.path.exists(p):
                methods[m] = {"group": g, "status": "not run"}
                continue
            r = json.load(open(p))
            files = sorted(os.path.basename(x) for x in glob.glob(f"{P.PREDICTIONS}/{m}/*_*_*.jsonl")
                           if ".shard" not in x)
            methods[m] = {"group": g, "metrics": p, "metrics_sha256": sha256(p), "scored_with": r.get("vc_version"),
                          "predictions_dir": f"{P.PREDICTIONS}/{m}", "prediction_files": files,
                          "subset_fraction": (json.load(open(f"{P.OUTPUTS}/m3/estimate_{m}.json"))["fraction"]
                                              if os.path.exists(f"{P.OUTPUTS}/m3/estimate_{m}.json") else
                                              (0.5 if m == "zs_qwen3vl8b_cot" else 1.0))}
    out = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()),
           "vc_version": {"tag": args.tag, "commit": commit,
                          "vc_package_identical_to_vc_a_m2": vc_diff == "", "vc_diff_vs_vc_a_m2": vc_diff},
           "methods": methods,
           "selection_rules": {"critic_for_section_6": "the critic readout (final progress or success head) with the higher "
                                                       "rollout val AUC_end; boundaries: critic's own boundary readout",
                               "zs_gvl": "description only, not in the section 6 selection",
                               "zs_robometer@progress": "progress head of zs_robometer, only for rho"},
           "report": {"md": f"{P.OUTPUTS}/report/REPORT_A.md", "inline": f"{P.OUTPUTS}/report/REPORT_A_inline.md",
                      "numbers": f"{P.OUTPUTS}/report/numbers_a.json",
                      "generated_by": "code/scripts/make_report_a.py at " + git("describe", "--tags", "--always", "--dirty")},
           "done_stage1": f"{P.VA}/DONE_STAGE1.json", "done_data": f"{P.VA}/DONE_DATA.json"}
    with open(f"{P.VA}/DONE_A.json.tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(f"{P.VA}/DONE_A.json.tmp", f"{P.VA}/DONE_A.json")
    print(json.dumps({k: v for k, v in out.items() if k != "methods"}, indent=1))
    print({m: v.get("status", "ok") for m, v in methods.items()})


if __name__ == "__main__":
    main()
