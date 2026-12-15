"""M2 data manifest (GOAL.md M2) -> outputs/m2/data_manifest.json: sha256 of every derived data file (splits, frame
map, signals summary, plans, stages, library entries, norm stats, queries, RD vectors, precomputed contexts), the
read-only sources they come from, and the statement that training reads only these files (no RD service)."""
import glob
import hashlib
import json
import os
import subprocess
import time

PSR = "/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


files = sorted(f for f in glob.glob(f"{PSR}/data/**/*", recursive=True)
               if os.path.isfile(f) and "/signals/ep_" not in f)
sig = sorted(glob.glob(f"{PSR}/data/signals/ep_*.npz"))
hs = hashlib.sha256()
for f in sig:
    hs.update(open(f, "rb").read())
out = {
    "time_utc": time.strftime("%F %T", time.gmtime()),
    "code": subprocess.run(["git", "-C", f"{PSR}/code", "describe", "--tags", "--always", "--dirty"], capture_output=True, text=True).stdout.strip(),
    "files": {os.path.relpath(f, PSR): {"sha256": sha(f), "bytes": os.path.getsize(f)} for f in files},
    "signals_episode_files": {"count": len(sig), "sha256_of_concatenation": hs.hexdigest()},
    "sources_read_only": {
        "converted_episodes": "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/data/libero4",
        "splits": "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/data/splits.json",
        "lerobot_meta": "/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot/meta",
        "manifest": "/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_official_episode_manifest.jsonl",
        "raw_hdf5": "/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_original_hdf5",
        "encoder": "/high_perf_store3/users/fuhu/zero-wam/ici_vla/outputs/retriever/round_1",
        "enc_stats": "/high_perf_store3/users/fuhu/zero-wam/ici_vla/data/stats.json",
        "old_labels_cross_check_only": "/high_perf_store3/users/fuhu/zero-wam/embodied_icl/outputs/subtasks/libero_raw"},
    "manifest_sha256": sha("/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_official_episode_manifest.jsonl"),
    "enc_stats_sha256": sha("/high_perf_store3/users/fuhu/zero-wam/ici_vla/data/stats.json"),
    "cf_splits_sha256": sha("/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05/data/splits.json"),
    "training_needs_rd_service": False,
    "training_reads": ["data/queries/policy_queries.{npy,json}", "data/retrieval/policy_{K,R,G}.npy + policy_retrieval.json",
                       "data/library/entries.npz", "data/norm/norm_stats.json", "data/episodes.json",
                       "the converted episodes (read only)"],
}
os.makedirs(f"{PSR}/outputs/m2", exist_ok=True)
json.dump(out, open(f"{PSR}/outputs/m2/data_manifest.json", "w"), indent=1)
print(len(out["files"]), "files;", out["signals_episode_files"])
