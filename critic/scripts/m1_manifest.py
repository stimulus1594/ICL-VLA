"""M1: manifest of the feature cache and one consolidated bank for training / evaluation.

Reads every outputs/features/<source>/<suite>/<task>/<episode>.npz and writes
  outputs/features/manifest.json   episode and frame counts per source and split, checked against GOAL.md 4.1
                                   (hdf5 6,500; gxllll 1,200; minhao 9,000 continuations + 1,500 histories)
  outputs/features/bank/           feat.npy fp16 [N, 2, 1152] (agent, wrist), act.npy, act_valid.npy, state.npy,
                                   has_state.npy (frame arrays) and episodes.json (one record per episode: source, suite,
                                   task, episode, start, length, split, success, labels ...)
The bank applies the last step of the image unification: gxllll and minhao features go through the linear map
f' = f W + b of outputs/models/translators/feat_align.npz (fitted on render pairs of training tasks,
scripts/m1_feature_align.py). The per-episode files keep the uncorrected features.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import glob
import json
import os
import sys

import numpy as np

from crit import data as D

BANK = os.environ.get("CR_BANK", f"{D.FEAT_ROOT}/bank")


def episode_files() -> list[tuple[str, str, str, str, str]]:
    out = []
    for source in D.SOURCES:
        for p in sorted(glob.glob(f"{D.FEAT_ROOT}/{source}/*/*/*.npz")):
            if p.endswith(".tmp.npz"):
                continue
            suite, task, ep = p.split("/")[-3], p.split("/")[-2], os.path.basename(p)[:-4]
            out.append((source, suite, task, ep, p))
    return out


ALIGN = None


def align(source: str, feat: np.ndarray) -> np.ndarray:
    """[T, 2, 1152] fp16 -> corrected fp16 for gxllll / minhao, unchanged for hdf5."""
    global ALIGN
    if source == "hdf5":
        return feat
    if ALIGN is None:
        z = np.load(f"{D.CR}/outputs/models/translators/feat_align.npz")
        ALIGN = {k: z[k] for k in z.files}
    key = "gx" if source == "gxllll" else "mh"
    out = np.empty_like(feat)
    for c, cam in enumerate(("agent", "wrist")):
        out[:, c] = (feat[:, c].astype(np.float32) @ ALIGN[f"{key}_{cam}_W"] + ALIGN[f"{key}_{cam}_b"]).astype(np.float16)
    return out


def load_one(item):
    source, suite, task, ep, p = item
    z = np.load(p)
    rec = {"source": source, "suite": suite, "task": task, "episode": ep, "length": int(len(z["agent"])),
           "split": str(z["split"]), "success": int(z["success"]), "has_state": bool(z["has_state"])}
    if source == "hdf5":
        rec["demo"] = D.demo_index(ep)
        rec["sub_end"] = [int(x) for x in z["sub_end"]]
        rec["sub_names"] = [str(x) for x in z["sub_names"]]
    elif source == "gxllll":
        rec["episode_index"] = int(z["episode_index"])
        rec["rank"] = int(z["rank"])
    else:
        rec["demo"] = int(z["demo"])
        rec["branch_index"] = int(z["branch_index"])
        rec["kind"] = "history" if "_h" in ep else "continuation"
        if rec["kind"] == "continuation":
            rec["rung"] = str(z["rung"])
            rec["success_final"] = int(z["success_final"])
    arrays = {"feat": align(source, np.stack([z["agent"], z["wrist"]], axis=1)), "act": z["act"].astype(np.float32),
              "act_valid": z["act_valid"].astype(bool),
              "state": z["state"].astype(np.float32) if rec["has_state"] else np.zeros((rec["length"], 8), np.float32)}
    for k, v in arrays.items():
        if len(v) != rec["length"]:
            raise ValueError(f"{p}: {k} has {len(v)} rows, expected {rec['length']}")
    return rec, arrays


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true", help="debug bank from whatever exists (no manifest)")
    args = ap.parse_args()
    files = episode_files()
    print(f"{len(files)} episode files", flush=True)
    with cf.ThreadPoolExecutor(64) as ex:
        loaded = list(ex.map(load_one, files, chunksize=16))
    N = sum(r["length"] for r, _ in loaded)
    os.makedirs(BANK, exist_ok=True)
    feat = np.lib.format.open_memmap(f"{BANK}/feat.npy.tmp", mode="w+", dtype=np.float16, shape=(N, 2, 1152))
    act = np.zeros((N, 7), np.float32)
    act_valid = np.zeros(N, bool)
    state = np.zeros((N, 8), np.float32)
    has_state = np.zeros(N, bool)
    episodes = []
    pos = 0
    for rec, arr in loaded:
        n = rec["length"]
        feat[pos:pos + n] = arr["feat"]
        act[pos:pos + n] = arr["act"]
        act_valid[pos:pos + n] = arr["act_valid"]
        state[pos:pos + n] = arr["state"]
        has_state[pos:pos + n] = rec["has_state"]
        rec["start"] = pos
        episodes.append(rec)
        pos += n
    feat.flush()
    del feat
    os.replace(f"{BANK}/feat.npy.tmp", f"{BANK}/feat.npy")
    for name, a in (("act", act), ("act_valid", act_valid), ("state", state), ("has_state", has_state)):
        np.save(f"{BANK}/{name}.npy", a)
    with open(f"{BANK}/episodes.json", "w") as f:
        json.dump(episodes, f)

    if args.partial:
        print(f"partial bank in {BANK}: {len(episodes)} episodes, {N} frames")
        return
    # manifest
    man = {"n_frames_total": int(N), "sources": {}}
    for source in D.SOURCES:
        eps = [e for e in episodes if e["source"] == source]
        kinds = collections.defaultdict(list)
        for e in eps:
            kinds[e.get("kind", "episode")].append(e)
        man["sources"][source] = {}
        for kind, es in kinds.items():
            by_split = collections.Counter(e["split"] for e in es)
            fr_split = collections.Counter()
            for e in es:
                fr_split[e["split"]] += e["length"]
            man["sources"][source][kind] = {"episodes": len(es), "frames": int(sum(e["length"] for e in es)),
                                            "episodes_by_split": dict(by_split), "frames_by_split": dict(fr_split),
                                            "tasks": len({(e["suite"], e["task"]) for e in es}),
                                            "heldout_tasks_present": sorted({D.heldout_tasks()[(e["suite"], e["task"])]
                                                                             for e in es if D.is_heldout_task(e["suite"], e["task"])})}
    mh = [e for e in episodes if e["source"] == "minhao" and e.get("kind") == "continuation"]
    man["checks"] = {
        "hdf5_6500": man["sources"]["hdf5"]["episode"]["episodes"] == 6500,
        "gxllll_1200": man["sources"]["gxllll"]["episode"]["episodes"] == 1200,
        "minhao_9000_continuations": len(mh) == 9000,
        "minhao_1500_histories": man["sources"]["minhao"]["history"]["episodes"] == 1500,
        "hdf5_frames_match_m0": man["sources"]["hdf5"]["episode"]["frames"] == 1007618,
        "gxllll_frames_match_m0": man["sources"]["gxllll"]["episode"]["frames"] == 396000,
    }
    with open(f"{D.FEAT_ROOT}/manifest.json", "w") as f:
        json.dump(man, f, indent=1)
    print(json.dumps(man, indent=1))
    sys.exit(0 if all(man["checks"].values()) else 1)


if __name__ == "__main__":
    main()
