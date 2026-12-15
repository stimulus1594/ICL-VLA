"""pi0_check/B/data/splits.json (GOAL.md 4.3): a copy of contextflow_pi05/data/splits.json plus
official32_train_task_indices = the text split without LeRobot task_index 1, 5, 10, 17 (the official 32 training tasks of
cf_official's LIBERO_UNSEEN_TASKS). Checks, written to outputs/report/splits_check.json:
  - the 32 tasks' LeRobot instructions are, word for word, the 40 tasks without the 8 of LIBERO_UNSEEN_TASKS
    (read from cf_official/code_official/src/openpi/training/config_libero.py with ast, nothing imported or written);
  - episode and frame counts of the text split (36) and of the 32 tasks, from LeRobot meta/episodes.jsonl and from the
    converted data that training reads (contextflow_pi05/data/libero4, the same list_episodes as CFDataset).

  source pi0_check/B/env.sh; python pi0_check/B/scripts/make_splits.py
"""

from __future__ import annotations

import ast
import json
import os
import pathlib

CF = pathlib.Path(os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05"))
PB = pathlib.Path(os.environ.get("PB_ROOT", "/high_perf_store3/users/fuhu/zero-wam/pi0_check/B"))
CO_CONFIG = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official/code_official/src/openpi/training/config_libero.py")
LEROBOT = pathlib.Path("/high_perf_store3/users/fuhu/shared/datasets/libero_lerobot")
DROP = (1, 5, 10, 17)  # libero_10 and libero_goal tasks of LIBERO_UNSEEN_TASKS (GOAL.md 1.1)
EXPECTED = {"text": (1516, 251_068), "official32": (1350, 223_060), "all": (1693, 273_465)}  # GOAL.md 0


def unseen_tasks() -> list[str]:
    tree = ast.parse(CO_CONFIG.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "LIBERO_UNSEEN_TASKS" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise KeyError("LIBERO_UNSEEN_TASKS")


def main() -> None:
    from libero_icl.episodes import list_episodes

    splits = json.loads((CF / "data" / "splits.json").read_text())
    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in (LEROBOT / "meta/tasks.jsonl").read_text().splitlines()}
    eps = [json.loads(l) for l in (LEROBOT / "meta/episodes.jsonl").read_text().splitlines()]
    name_to_index = {v: k for k, v in tasks.items()}
    text = splits["text_train_task_indices"]
    official32 = [i for i in text if i not in DROP]
    unseen = unseen_tasks()

    def counts(indices) -> dict:
        sel = set(indices)
        meta = [e for e in eps if name_to_index[e["tasks"][0]] in sel]
        conv = list_episodes(CF / "data" / "libero4", [100 + i for i in indices])
        return {"tasks": len(sel), "lerobot_episodes": len(meta), "lerobot_frames": sum(e["length"] for e in meta),
                "converted_episodes": len(conv), "converted_frames": sum(e.length for e in conv)}

    remaining = sorted(set(tasks.values()) - set(unseen))
    check = {
        "lerobot_task_count": len(tasks),
        "unseen_tasks": unseen,
        "unseen_task_indices": sorted(name_to_index[t] for t in unseen),
        "official32_train_task_indices": official32,
        "official32_instructions_equal_40_minus_unseen": sorted(tasks[i] for i in official32) == remaining,
        "counts": {"text": counts(text), "official32": counts(official32), "all": counts(sorted(tasks))},
        "expected_goal_md": {k: {"episodes": v[0], "frames": v[1]} for k, v in EXPECTED.items()},
    }
    for k, (n_ep, n_fr) in EXPECTED.items():
        c = check["counts"][k]
        check[f"{k}_counts_match"] = (c["lerobot_episodes"], c["lerobot_frames"], c["converted_episodes"],
                                      c["converted_frames"]) == (n_ep, n_fr, n_ep, n_fr)
    assert check["unseen_task_indices"] == [1, 5, 10, 17, 25, 28, 35, 36], check["unseen_task_indices"]
    assert check["official32_instructions_equal_40_minus_unseen"] and len(official32) == 32
    assert all(check[f"{k}_counts_match"] for k in EXPECTED), check["counts"]
    out = dict(splits)
    out["official32_train_task_indices"] = official32
    (PB / "data").mkdir(parents=True, exist_ok=True)
    (PB / "data" / "splits.json").write_text(json.dumps(out, indent=1))
    (PB / "outputs" / "report").mkdir(parents=True, exist_ok=True)
    (PB / "outputs" / "report" / "splits_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps({k: v for k, v in check.items() if k != "unseen_tasks"}, indent=1))


if __name__ == "__main__":
    main()
