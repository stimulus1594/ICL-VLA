"""Does the training data of the three robot reward models contain LIBERO? (GOAL.md 4.4) Records the evidence the
report's section 4 cites in outputs/m3/reward_model_data.json.

  python scripts/reward_model_data.py
Reads (no token, HF_ENDPOINT mirror): the hf-mirror dataset API of teetone/RoboReward and Philip-MIT/sole_training_data
(revision, file names); the local model cards models/<name>/README.md; Robometer's training-set list DATASET_MAP in
envs/src/robometer/robometer/data/dataset_category.py and the checkpoint's config.yaml; the SOLE-R1 code repositories
envs/src/sole-r1-model and envs/src/rewardgen.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import time
import urllib.request

VA = "/high_perf_store3/users/fuhu/zero-wam/vlm_critic/A"
MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
DATASETS = {"zs_roboreward": "teetone/RoboReward", "zs_sole": "Philip-MIT/sole_training_data"}
MODELS = {"zs_roboreward": "RoboReward-8B", "zs_sole": "SOLE-R1-8B", "zs_robometer": "Robometer-4B"}


def dataset_info(repo: str) -> dict:
    with urllib.request.urlopen(f"{MIRROR}/api/datasets/{repo}", timeout=120) as r:
        d = json.load(r)
    names = [s["rfilename"] for s in d.get("siblings", [])]
    ext = {}
    for n in names:
        e = n.rsplit(".", 1)[-1] if "." in n else ""
        ext[e] = ext.get(e, 0) + 1
    return {"repo": repo, "sha": d.get("sha"), "files": len(names), "used_storage_bytes": d.get("usedStorage"),
            "files_by_extension": dict(sorted(ext.items(), key=lambda kv: -kv[1])[:6]),
            "file_names_with_libero": [n for n in names if "libero" in n.lower()],
            "description_head": (d.get("description") or "").strip()[:600]}


def grep_tree(root: str, word: str = "libero") -> dict:
    hits, n = [], 0
    for dp, dn, fn in os.walk(root):
        dn[:] = [x for x in dn if x != ".git"]
        for f in fn:
            p = os.path.join(dp, f)
            n += 1
            if word in f.lower():
                hits.append(os.path.relpath(p, root))
                continue
            try:
                if os.path.getsize(p) < 5_000_000 and word in open(p, "rb").read().decode("utf-8", "ignore").lower():
                    hits.append(os.path.relpath(p, root))
            except OSError:
                pass
    return {"files": n, "files_mentioning_libero": hits}


def git_head(path: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", "-C", path, "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def main() -> None:
    out = {"time_utc": time.strftime("%F %T", time.gmtime()), "mirror": MIRROR, "models": {}}
    for m, name in MODELS.items():
        card = f"{VA}/models/{name}/README.md"
        dl = json.load(open(f"{VA}/models/{name}.download.json"))
        text = open(card, encoding="utf-8", errors="ignore").read() if os.path.exists(card) else ""
        out["models"][m] = {"model": dl.get("repo"), "revision": dl.get("revision"),
                            "model_card_mentions_libero": "libero" in text.lower(),
                            "model_card_lines_with_libero": [ln.strip() for ln in text.splitlines() if "libero" in ln.lower()]}
        if m in DATASETS:
            out["models"][m]["dataset"] = dataset_info(DATASETS[m])
    # Robometer: the checkpoint's training sets and the robometer code's list of their sources
    src = f"{VA}/envs/src/robometer"
    tree = ast.parse(open(f"{src}/robometer/data/dataset_category.py").read())
    dmap = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == "DATASET_MAP" for t in n.targets))
    import yaml

    cfg = yaml.safe_load(open(f"{VA}/models/Robometer-4B/config.yaml"))
    train_sets = cfg["data"]["train_datasets"]
    sources = [s for k in train_sets for s in dmap[k]["train"]]
    out["models"]["zs_robometer"]["training"] = {
        "robometer_code": src, "robometer_commit": git_head(src), "config_train_datasets": train_sets,
        "train_sources": len(sources), "libero_train_sources": [s for s in sources if "libero" in s.lower()]}
    # SOLE-R1: its code repositories
    out["models"]["zs_sole"]["code"] = {
        name: {"commit": git_head(f"{VA}/envs/src/{name}"), **grep_tree(f"{VA}/envs/src/{name}")}
        for name in ("sole-r1-model", "rewardgen")}
    vids = []
    for dp, _, fn in os.walk(f"{VA}/envs/src/rewardgen/model_outputs"):
        vids += [f for f in fn if f.endswith(".mp4")]
    out["models"]["zs_sole"]["code"]["rewardgen"]["example_videos"] = len(vids)
    out["models"]["zs_sole"]["code"]["rewardgen"]["example_video_prefixes"] = sorted({v.split("_")[0] for v in vids})
    path = f"{VA}/outputs/m3/reward_model_data.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(path)
    print(json.dumps({m: {k: v for k, v in x.items() if k in ("model_card_mentions_libero",)} for m, x in out["models"].items()}))


if __name__ == "__main__":
    main()
