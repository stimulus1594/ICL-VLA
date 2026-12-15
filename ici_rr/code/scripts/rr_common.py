"""ici_rr shared helpers (no ici_vla import): paths, the six groups, loading of task_XX.json / task_XX.layout.json, and
the per-file checks of ici_rr/GOAL.md 3.3 (used as asserts by the gate and the summary).

Every check of check_task():
  host_name is 7qgg5; out_dir is the file's directory and lies under $RC/outputs/rr/<group>/; model, library, planner,
  served models, checkpoints, encoder, planner model, threshold and thresholds as the group; iv_version and
  server_iv_version start with rr_m0; names_sha256, stats_sha256, max_new_tokens, planner_version,
  prompt_system_sha256, gpu_util, min_new_tokens as r5hcz's val; render colorspace_linear, seed 7, replan 25,
  5 trials from init_offset, perturb none, instruction true; port = 8400 + the server's GPU; layout_lib and pb_code
  versions; every query record names the group's model / library / planner (and, ICL, its threshold).
"""

from __future__ import annotations

import json
import os

ZW = "/high_perf_store3/users/fuhu/zero-wam"
RR = f"{ZW}/ici_rr"
RC = f"{RR}/code"
IV0 = f"{ZW}/ici_vla"
HOST = "t-20261203164853-7qgg5-worker-0"
R3_CKPT = f"{IV0}/outputs/policy/r3/step_4000"
R1_CKPT = f"{IV0}/outputs/policy/r1/step_4000"
ENC = f"{IV0}/outputs/retriever/round_1"
PLANNER = f"{IV0}/models/Qwen3-VL-8B-Instruct"
# (task_index, suite, task_id), the cell order of GOAL.md 3.3
TASKS = [(0, "libero_10", 4), (1, "libero_10", 6), (10, "libero_goal", 8), (11, "libero_goal", 9),
         (20, "libero_object", 9), (21, "libero_object", 4), (30, "libero_spatial", 6), (31, "libero_spatial", 4)]
OFFSETS = (40, 45)
GROUP_ORDER = ("r1", "b0", "a0", "a", "b", "c")
# r5hcz runs (GOAL.md 1.1), init states 40-44
R5 = {"r1_val": f"{IV0}/outputs/val/r1/none/none", "r3_val": f"{IV0}/outputs/val/r3/train/vlm",
      "r3_gt": f"{IV0}/outputs/diag/gt_r25/r3/train/gt", "r3_gt8": f"{IV0}/outputs/diag/gt_r8/r3/train/gt"}


def groups() -> dict:
    return json.load(open(f"{RC}/outputs/cells/groups.json"))


def task_path(root: str, suite: str, tid: int) -> str:
    return f"{root}/{suite}/task_{tid:02d}.json"


def group_path(group: str, off: int, suite: str, tid: int) -> str:
    return task_path(f"{RC}/outputs/rr/{group}/i{off}", suite, tid)


def load_task(path: str) -> tuple[dict, dict]:
    d = json.load(open(path))
    lay = json.load(open(path[:-len(".json")] + ".layout.json"))
    assert [t["init_state"] for t in d["trials"]] == [t["init_state"] for t in lay["trials"]], path
    return d, lay


def trials_of(files: list[tuple[str, int, str, int]]) -> dict:
    """[(path, task_index, suite, tid)] -> {(suite, tid, init_state): record}."""
    out = {}
    for path, ti, suite, tid in files:
        d, lay = load_task(path)
        for tr, ly in zip(d["trials"], lay["trials"]):
            out[(suite, tid, tr["init_state"])] = {"trial": tr, "layout": ly, "file": path, "task_index": ti,
                                                    "suite": suite, "task_id": tid, "init_state": tr["init_state"],
                                                    "gpu": (d["args"].get("server") or {}).get("gpu"),
                                                    "port": d["args"].get("port")}
    return out


def group_trials(group: str, offsets=OFFSETS) -> dict:
    return trials_of([(group_path(group, off, s, t), ti, s, t) for off in offsets for ti, s, t in TASKS])


def r5_trials(run: str) -> dict:
    return trials_of([(task_path(R5[run], s, t), ti, s, t) for ti, s, t in TASKS])


def r5_server(run: str) -> dict:
    """The server metadata of an r5hcz run; asserts the fields check_task compares are the same in all 8 files."""
    keys = ("names_sha256", "stats_sha256", "max_new_tokens", "planner_version", "prompt_system_sha256", "gpu_util",
            "min_new_tokens")
    vals = None
    for _, s, t in TASKS:
        srv = json.load(open(task_path(R5[run], s, t)))["args"]["server"]
        v = {k: srv.get(k) for k in keys}
        assert vals is None or v == vals, (run, s, t)
        vals = v
    return vals


def check_task(path: str, group: str, off: int, suite: str, tid: int, ref: dict) -> list[str]:
    """The failed checks of one result file (empty: all pass)."""
    G = groups()[group]
    d, lay = load_task(path)
    a, s = d["args"], d["args"]["server"]
    icl = G["model"] != "r1"
    ckpt = R1_CKPT if G["model"] == "r1" else R3_CKPT
    exp = {
        "host_name": (a.get("host_name"), HOST),
        "out_dir == file dir": (a.get("out_dir"), os.path.dirname(path)),
        "out_dir under group": (os.path.realpath(a.get("out_dir", "")).startswith(f"{RC}/outputs/rr/{group}/"), True),
        "model": (a.get("model"), G["model"]), "library": (a.get("library"), G["library"]),
        "planner": (a.get("planner"), G["planner"]), "server.models": (s.get("models"), [G["model"]]),
        "server.checkpoints": (s.get("checkpoints"), {G["model"]: ckpt}),
        "server.encoder": (s.get("encoder"), ENC if icl else None),
        "server.planner_model": (os.path.realpath(s["planner_model"]) if s.get("planner_model") else None,
                                 PLANNER if icl else None),
        "server.threshold": (s.get("threshold"), G["threshold"]),
        "server.thresholds": (s.get("thresholds"), {G["model"]: G["threshold"]}),
        "iv_version rr_m0": (str(a.get("iv_version")).startswith("rr_m0"), True),
        "server_iv_version rr_m0": (str(a.get("server_iv_version")).startswith("rr_m0"), True),
        "server_iv_version == server.iv_version": (a.get("server_iv_version"), s.get("iv_version")),
        "render": (a.get("render"), "colorspace_linear"), "seed": (a.get("seed"), 7),
        "replan_steps": (a.get("replan_steps"), 25), "num_trials": (a.get("num_trials"), 5),
        "init_offset": (a.get("init_offset"), off), "perturb": (a.get("perturb"), "none"),
        "instruction": (a.get("instruction"), "true"), "port": (a.get("port"), 8400 + int(s.get("gpu", -1))),
        "layout_lib_version": (a.get("layout_lib_version"), "layout_m1"),
        "pb_code_version": (a.get("pb_code_version"), "pc_b_m1-1-g35227af"),
        "suite / task": ((d.get("suite"), d.get("task_id")), (suite, tid)),
        "init states": ([t["init_state"] for t in d["trials"]], list(range(off, off + 5))),
        "layout host": (lay.get("host"), HOST),
    }
    for k, v in ref.items():
        exp[f"server.{k} as r5hcz"] = (s.get(k), v)
    bad = [f"{k}: {got!r} != {want!r}" for k, (got, want) in exp.items() if got != want]
    for tr in d["trials"]:
        for r in tr["retrieval"]:
            got = (r.get("model"), r.get("library"), r.get("planner")) + ((r.get("threshold"),) if icl else ())
            want = (G["model"], G["library"], G["planner"]) + ((G["threshold"],) if icl else ())
            if got != want:
                bad.append(f"trial {tr['trial']} query {r.get('query')}: {got} != {want}")
                break
    return bad


def check_group(group: str) -> dict:
    """All 16 files of a group: {path: [failures]}; raises AssertionError listing the failures."""
    ref = r5_server("r1_val" if groups()[group]["model"] == "r1" else "r3_val")
    res = {}
    for off in OFFSETS:
        for _, suite, tid in TASKS:
            p = group_path(group, off, suite, tid)
            res[p] = ["missing"] if not os.path.exists(p) else check_task(p, group, off, suite, tid, ref)
    bad = {p: f for p, f in res.items() if f}
    assert not bad, json.dumps(bad, indent=1)
    return {"files": len(res), "checks_failed": 0, "reference": ref}
