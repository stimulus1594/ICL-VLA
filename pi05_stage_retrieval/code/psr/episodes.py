"""Episode table and splits (GOAL.md 3.1): split by episodes first, slice segments afterwards.

  python -m psr.episodes        # data/episodes.json, data/counts.json

Every converted episode (CF data/libero4/task_<100 + task_index>/ep_<k>) gets its LeRobot episode_index from the task's
summary.json src_episodes (position k; never guessed from directory names), checked against the LeRobot meta
(episodes.jsonl: task and length) and the converted meta.json length, and the official manifest's HDF5 file / demo key.
Training tasks (CF splits.json text_train_task_indices, 36): episodes sorted by LeRobot episode_index, position 0-9
library, 10-14 retrieval_probe, 15-16 val, 17+ policy. Held-out tasks (LeRobot 25, 28, 35, 36 = O1, O2, S1, S2): split
"held_out"; their support episodes are positions 0 (L1) and 0-9 (L10) of the same sort.
"""

from __future__ import annotations

import functools
import hashlib
import json

from psr import consts as C


def _jsonl(path):
    return [json.loads(line) for line in open(path)]


def build() -> tuple[list[dict], dict]:
    splits = json.load(open(C.CF_SPLITS))
    train = set(splits["text_train_task_indices"])
    assert len(train) == 36 and not (train & set(C.HELD_OUT)), "training tasks must be 36 and exclude the held-out ones"
    suite_map = {o["task_index"]: o for o in json.load(open(C.SUITE_MAP))}
    lr_tasks = {d["task_index"]: d["task"] for d in _jsonl(C.LEROBOT / "meta" / "tasks.jsonl")}
    lr_eps = {d["episode_index"]: d for d in _jsonl(C.LEROBOT / "meta" / "episodes.jsonl")}
    manifest = {d["episode_index"]: d for d in _jsonl(C.MANIFEST)}
    rows, problems = [], []
    for ti in sorted(suite_map):
        o = suite_map[ti]
        tdir = C.DATA / f"task_{100 + ti}"
        summ = json.load(open(tdir / "summary.json"))
        src = summ["src_episodes"]
        if src != sorted(src):
            problems.append(f"task {ti}: src_episodes not sorted")
        ep_dirs = sorted(tdir.glob("ep_*"))
        if len(ep_dirs) != len(src) or summ.get("num_kept", len(src)) != len(src):
            problems.append(f"task {ti}: {len(ep_dirs)} ep dirs, {len(src)} src_episodes, num_kept {summ.get('num_kept')}")
        order = sorted(range(len(src)), key=lambda k: src[k])
        pos_of = {k: p for p, k in enumerate(order)}
        held = C.HELD_OUT.get(ti)
        role = "held_out" if held else ("train" if ti in train else "unused")
        for k, d in enumerate(ep_dirs):
            assert d.name == f"ep_{k:02d}", d
            meta = json.load(open(d / "meta.json"))
            le = src[k]
            lm = lr_eps[le]
            man = manifest[le]
            pos = pos_of[k]
            if role == "train":
                split = next((s for s, r in C.SPLIT_POS.items() if pos in r), "policy")
            else:
                split = role
            chk = {
                "lerobot_task_matches": lm["tasks"] == [lr_tasks[ti]] and lr_tasks[ti] == o["lerobot_task"],
                "prompt_matches": meta["prompt"] == summ["prompt"] == o["instruction"],
                "length_matches": int(meta["length"]) == int(lm["length"]) == int(man["length"]),
                "manifest_task_matches": man["task"] == lr_tasks[ti] and man["suite"] == o["suite"],
            }
            for kk, v in chk.items():
                if not v:
                    problems.append(f"episode {le}: {kk} false")
            rows.append({
                "task_index": ti, "task_id": 100 + ti, "suite": o["suite"], "suite_task_id": o["suite_task_id"],
                "instruction": o["instruction"], "role": role, "held_key": held[0] if held else None,
                "ep": k, "dir": str(d), "lerobot_episode": le, "position": pos, "split": split,
                "length": int(meta["length"]), "hdf5_file": man["hdf5_file"], "demo_key": man["demo_key"],
                "manifest_action_sha256": man["action_sha256"],
            })
    rows.sort(key=lambda r: (r["task_index"], r["position"]))
    for g, r in enumerate(rows):
        r["gid"] = g
    counts = {"splits": {}, "per_task": {}, "problems": problems}
    for s in C.SPLITS + ("held_out",):
        rr = [r for r in rows if r["split"] == s]
        counts["splits"][s] = {"episodes": len(rr), "frames": sum(r["length"] for r in rr),
                               "reference_episodes": C.REF_COUNTS[s][0], "reference_frames": C.REF_COUNTS[s][1]}
    for ti in sorted({r["task_index"] for r in rows}):
        rr = [r for r in rows if r["task_index"] == ti]
        counts["per_task"][ti] = {s: sum(r["split"] == s for r in rr) for s in C.SPLITS + ("held_out",)}
    # held-out supports (GOAL.md 5.2)
    sup = {}
    for ti, (key, suite, stid) in C.HELD_OUT.items():
        rr = sorted([r for r in rows if r["task_index"] == ti], key=lambda r: r["position"])
        sup[key] = {"task_index": ti, "suite": suite, "suite_task_id": stid, "L1": [rr[0]["lerobot_episode"]],
                    "L10": [r["lerobot_episode"] for r in rr[:10]], "num_episodes": len(rr),
                    "cf_demo_episode": splits["held_out"][key]["demo_lerobot_episode_index"]}
        if rr[0]["lerobot_episode"] != C.L1_EPISODES[key] or sup[key]["cf_demo_episode"] != C.L1_EPISODES[key]:
            problems.append(f"{key}: L1 {rr[0]['lerobot_episode']} != {C.L1_EPISODES[key]}")
    counts["supports"] = sup
    # closed-loop val tasks (GOAL.md 8.3): per suite the two smallest training task_index
    val_tasks = []
    for suite in C.SUITES:
        tis = sorted(ti for ti in train if suite_map[ti]["suite"] == suite)[:2]
        val_tasks += [{"task_index": ti, "suite": suite, "suite_task_id": suite_map[ti]["suite_task_id"]} for ti in tis]
    counts["val_tasks"] = val_tasks
    counts["train_check"] = {k: {"suite": s, "suite_task_id": t,
                                 "task_index": next(ti for ti, o in suite_map.items() if o["suite"] == s and o["suite_task_id"] == t)}
                             for k, (s, t) in C.TRAIN_CHECK.items()}
    return rows, counts


@functools.lru_cache(maxsize=1)
def load() -> list[dict]:
    return json.load(open(C.PSR_DATA / "episodes.json"))["episodes"]


def by_lerobot() -> dict[int, dict]:
    return {r["lerobot_episode"]: r for r in load()}


def by_split(split: str) -> list[dict]:
    return [r for r in load() if r["split"] == split]


def main() -> None:
    rows, counts = build()
    C.PSR_DATA.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(rows, sort_keys=True).encode()
    json.dump({"episodes": rows, "sha256": hashlib.sha256(blob).hexdigest()}, open(C.PSR_DATA / "episodes.json", "w"),
              indent=0)
    json.dump(counts, open(C.PSR_DATA / "counts.json", "w"), indent=1)
    for s, v in counts["splits"].items():
        print(s, v)
    print("problems:", counts["problems"])
    print("supports:", {k: (v["L1"], v["L10"]) for k, v in counts["supports"].items()})
    print("val tasks:", counts["val_tasks"])
    print("train check:", counts["train_check"])


if __name__ == "__main__":
    main()
