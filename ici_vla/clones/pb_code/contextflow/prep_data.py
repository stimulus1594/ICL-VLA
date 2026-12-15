"""M1: suite_map.json, splits.json, norm stats for the contextflow project.

  python -m contextflow.prep_data --data_dir $CF_ROOT/data/libero4
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
HELD = {  # name -> instruction (paper order)
    "S1": "pick up the black bowl on the cookie box and place it on the plate",
    "S2": "pick up the black bowl next to the plate and place it on the plate",
    "O1": "pick up the milk and place it in the basket",
    "O2": "pick up the tomato sauce and place it in the basket",
}
MISMATCH = {"S1": "S2", "S2": "S1", "O1": "O2", "O2": "O1"}
HELD_OBJECTS = ["black bowl on the cookie box", "milk", "tomato sauce"]  # for strict split text matching
ROOT = pathlib.Path("/high_perf_store3/evad-autolabeling/fuhu/shared/datasets/libero_lerobot")


def norm(s: str) -> str:
    return " ".join(s.lower().replace("_", " ").split())


def build_suite_map(data_dir: pathlib.Path):
    from libero.libero import benchmark

    tasks = {}
    for line in (ROOT / "meta/tasks.jsonl").read_text().splitlines():
        r = json.loads(line)
        tasks[r["task_index"]] = r["task"]
    by_text = {norm(t): i for i, t in tasks.items()}
    out = []
    for suite in SUITES:
        b = benchmark.get_benchmark_dict()[suite]()
        for tid in range(b.get_num_tasks()):
            lang = b.get_task(tid).language
            ti = by_text.get(norm(lang))
            assert ti is not None, (suite, tid, lang)
            out.append({"task_index": ti, "cf_task_id": 100 + ti, "suite": suite, "suite_task_id": tid,
                        "instruction": lang, "lerobot_task": tasks[ti]})
    assert len(out) == 40 and len({o["task_index"] for o in out}) == 40
    out.sort(key=lambda o: o["task_index"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--skip_norm", action="store_true")
    a = p.parse_args()
    data_dir = pathlib.Path(a.data_dir)
    sm = build_suite_map(data_dir)
    (data_dir / "suite_map.json").write_text(json.dumps(sm, indent=1))
    print("suite_map: 40 tasks matched one-to-one")

    # episodes per task from LeRobot meta (A8: smallest episode_index)
    eps = {}
    for line in (ROOT / "meta/episodes.jsonl").read_text().splitlines():
        r = json.loads(line)
        eps.setdefault(r["tasks"][0], []).append(r["episode_index"])
    held = {}
    for name, text in HELD.items():
        m = [o for o in sm if norm(o["instruction"]) == norm(text)]
        assert len(m) == 1, (name, m)
        held[name] = m[0]
    held_ids = {o["task_index"] for o in held.values()}
    # strict: also drop goal / libero_10 tasks mentioning a held-out object
    drop_strict = []
    for o in sm:
        if o["suite"] in ("libero_goal", "libero_10") and any(h in norm(o["instruction"]) for h in ["tomato sauce", "milk"]):
            drop_strict.append(o)
    text_train = [o for o in sm if o["task_index"] not in held_ids
                  and not (o["suite"] in ("libero_spatial", "libero_object") and False)]
    # Spatial/Object: 8 train tasks each = the 10 minus 2 held; Goal / 10 all kept
    text_train = [o for o in text_train]
    strict_train = [o for o in text_train if o["task_index"] not in {d["task_index"] for d in drop_strict}]
    # in Object suite the other tasks that mention the held items would be in object suite too: keep (paper only held 2)
    splits = {
        "held_out": {k: {**v, "demo_lerobot_episode_index": min(eps[v["lerobot_task"]]),
                         "num_episodes": len(eps[v["lerobot_task"]])} for k, v in held.items()},
        "mismatch": MISMATCH,
        "text_train_task_indices": [o["task_index"] for o in text_train],
        "strict_train_task_indices": [o["task_index"] for o in strict_train],
        "strict_extra_dropped": [{k: o[k] for k in ("task_index", "suite", "instruction")} for o in
                                 [d for d in drop_strict if d["task_index"] in set(o2["task_index"] for o2 in text_train)]],
        "train_eval_tasks": {},
    }
    splits["train_eval_tasks"] = _pick_train_eval(sm, text_train)
    for n, k in (("text", "text_train_task_indices"), ("strict", "strict_train_task_indices")):
        print(n, len(splits[k]))
    pathlib.Path(data_dir.parent / "splits.json").write_text(json.dumps(splits, indent=1))
    print("held:", {k: (v["suite"], v["suite_task_id"], v["demo_lerobot_episode_index"]) for k, v in splits["held_out"].items()})
    print("strict dropped:", splits["strict_extra_dropped"])

    if not a.skip_norm:
        norm_stats(data_dir, splits["text_train_task_indices"])


def _pick_train_eval(sm, train):
    """2 Spatial + 2 Object training tasks used for the sanity evaluation (first two training tasks of each suite)."""
    out = {}
    for suite, tag in (("libero_spatial", "TS"), ("libero_object", "TO")):
        ts = [o for o in train if o["suite"] == suite][:2]
        for i, o in enumerate(ts):
            out[f"{tag}{i + 1}"] = o
    return out


def norm_stats(data_dir, train_tasks):
    import pyarrow.parquet as pq

    task_names = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in (ROOT / "meta/tasks.jsonl").read_text().splitlines()}
    name_to_ti = {v: k for k, v in task_names.items()}
    S, A = [], []
    for line in (ROOT / "meta/episodes.jsonl").read_text().splitlines():
        r = json.loads(line)
        if name_to_ti[r["tasks"][0]] not in train_tasks:
            continue
        e = r["episode_index"]
        t = pq.read_table(ROOT / f"data/chunk-{e // 1000:03d}/episode_{e:06d}.parquet", columns=["state", "actions"])
        S.append(np.array(t["state"].to_pylist(), dtype=np.float64))
        A.append(np.array(t["actions"].to_pylist(), dtype=np.float64))
    S, A = np.concatenate(S), np.concatenate(A)
    def st(x):
        return {"mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "q01": np.quantile(x, 0.01, axis=0).tolist(),
                "q99": np.quantile(x, 0.99, axis=0).tolist()}
    ns = {"norm_stats": {"state": st(S), "actions": st(A)}}
    dst = data_dir.parent / "norm_stats.json"
    dst.write_text(json.dumps(ns, indent=1))
    ref = json.load(open("/high_perf_store3/evad-autolabeling/fuhu/shared/models/pi05_libero/assets/physical-intelligence/libero/norm_stats.json"))["norm_stats"]
    print(f"frames: {len(S)}")
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    for k in ("state", "actions"):
        for q in ("q01", "q99"):
            print(f"{k:8s}{q}  ours {np.array(ns['norm_stats'][k][q])}\n{'':12s}ref  {np.array(ref[k][q])}")


if __name__ == "__main__":
    main()
