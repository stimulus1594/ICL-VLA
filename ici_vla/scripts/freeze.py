"""Freeze of M3 (GOAL.md 4.4, 8): the sha256 of everything the test cells depend on, at the commit tagged iv_m3:
the code (every tracked file), the prompts, the re-retrieval thresholds, the subtask segmentation and naming
outputs and the other data the servers and clients read, the RD-Encoder, the planner model and the three policies'
step-S checkpoints -> outputs/m3/freeze.json. --verify recomputes it all and compares (scripts/m4.sh runs it first).

  python3 scripts/freeze.py --write --steps 4000     # after M3 at a clean commit; then tag it iv_m3
  python3 scripts/freeze.py --verify                 # exit 1 on any difference

The thresholds come from outputs/m3/val_summary.json (the rule of GOAL.md 4.3, per ICL model).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import pathlib
import subprocess
import sys
import time

IV = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/ici_vla")
sys.path.insert(0, str(IV))
OUT = IV / "outputs" / "m3" / "freeze.json"
DATA_FILES = ["data/splits.json", "data/segments.json", "data/subtask_names.json", "data/microdemos.json",
              "data/stats.json", "data/text_lengths.json", "data/task_map.json", "data/index/episodes.json",
              "data/index/frames.npz", "data/frames/frames.json", "data/frames/top.u8", "data/frames/wrist.u8",
              "data/retrieval/policy_top3.npy", "data/retrieval/policy_top3.json", "libero_config/config.yaml",
              "env.sh", "env_client.sh"]


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(IV), *args], capture_output=True, text=True, check=True).stdout.strip()


def model_files(d: pathlib.Path) -> list[pathlib.Path]:
    fs = sorted(d.glob("*.safetensors")) + sorted(d.glob("*.json")) + sorted(d.glob("*.jinja"))
    assert any(f.suffix == ".safetensors" for f in fs), d
    return fs


def manifest(steps: int) -> dict:
    from iv import planner, prompts

    files = {}
    for f in git("ls-files").splitlines():
        files["code/" + f] = IV / f
    for f in DATA_FILES:
        files[f] = IV / f
    dirs = {"rd_encoder": IV / "outputs" / "retriever" / "round_1",
            "planner": IV / "models" / "Qwen3-VL-8B-Instruct"}
    for k in ("r1", "r2", "r3"):
        dirs[k] = IV / "outputs" / "policy" / k / f"step_{steps}"
    for name, d in dirs.items():
        for f in model_files(d):
            files[f"{name}/{f.name}"] = f
    t0 = time.time()
    with cf.ThreadPoolExecutor(8) as ex:
        sums = dict(zip(files, ex.map(sha256, files.values())))
    val = json.load(open(IV / "outputs" / "m3" / "val_summary.json"))
    thresholds = {m: float(val[m]["threshold"]) for m in ("r2", "r3")}
    text = {"SYSTEM_VLA0": prompts.SYSTEM_VLA0, "SYSTEM_ICL": prompts.SYSTEM_ICL, "DECOMPOSE": planner.DECOMPOSE,
            "DONE": planner.DONE}
    return {"commit": git("rev-parse", "HEAD"), "steps": steps, "thresholds": thresholds,
            "checkpoints": {k: str(v) for k, v in dirs.items()},
            "prompts_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in text.items()},
            "planner_version": planner.PLANNER_VERSION, "sha256": sums, "seconds": round(time.time() - t0, 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    p.add_argument("--steps", type=int, default=None)
    a = p.parse_args()
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("the tree has uncommitted changes to tracked files")
    if a.write:
        m = manifest(a.steps)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        json.dump(m, open(OUT, "w"), indent=1)
        print(f"wrote {OUT}: {len(m['sha256'])} files, commit {m['commit']}, thresholds {m['thresholds']}")
        return
    old = json.load(open(OUT))
    tag = git("rev-list", "-n", "1", "iv_m3")
    new = manifest(old["steps"])
    bad = [k for k in sorted(set(old["sha256"]) | set(new["sha256"])) if old["sha256"].get(k) != new["sha256"].get(k)]
    errs = []
    if tag != old["commit"]:
        errs.append(f"tag iv_m3 is {tag}, the freeze was written at {old['commit']}")
    if new["commit"] != old["commit"]:
        errs.append(f"HEAD is {new['commit']}, the freeze was written at {old['commit']}")
    for k in ("thresholds", "prompts_sha256", "planner_version", "checkpoints"):
        if old[k] != new[k]:
            errs.append(f"{k} changed")
    if bad:
        errs.append(f"{len(bad)} files changed: {bad[:10]}")
    print(json.dumps({"ok": not errs, "errors": errs, "files": len(new["sha256"]), "seconds": new["seconds"]}))
    if errs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
