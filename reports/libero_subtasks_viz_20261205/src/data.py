"""Load the 130 label files into per-task records; read frames and end-effector signals from the raw HDF5 (read only).

Step convention: label steps index the recorded MuJoCo states. In the raw HDF5, obs[t] is recorded after action t,
i.e. it shows state t + 1 (checked: obs/joint_states[t] == states[t + 1][1:8] exactly). So the frame that shows the
state at label step e is obs[e - 1]; for step 0 we use obs[0].
"""

from __future__ import annotations

import collections
import functools
import json

import h5py
import numpy as np

import common as C


def demo_keys(demos: dict) -> list[str]:
    return sorted(demos, key=lambda k: int(k.split("_")[1]))


@functools.lru_cache(maxsize=None)
def label(suite: str, task: str) -> dict:
    return json.loads((C.LABELS / suite / f"{task}.json").read_text())


def _moved(name: str) -> str | None:
    p = name.split()
    return p[1] if p[0] in ("grasp", "on", "in") else None


def load() -> list[dict]:
    """One record per task, in suite order and then official task order."""
    tm = C.task_map()
    out = []
    for suite in C.SUITES:
        for idx, task in enumerate(tm[suite]):
            lab = label(suite, task)
            # Same tie-breaking as the 12-03 report (Counter insertion order of lab["demos"].values()).
            seqs = collections.Counter(tuple(s["name"] for s in d["subtasks"]) for d in lab["demos"].values())
            mode, n_mode = seqs.most_common(1)[0]
            tie = len(seqs) > 1 and seqs.most_common(2)[1][1] == n_mode
            demos = []
            for k in demo_keys(lab["demos"]):
                d = lab["demos"][k]
                subs = [(s["name"], int(s["start"]), int(s["end"]), s["source"]) for s in d["subtasks"]]
                demos.append({"key": k, "T": int(d["T"]), "subs": subs, "seq": tuple(s[0] for s in subs),
                              "success": bool(d["success"])})
            # object order for colour tints: first appearance in the mode sequence, then in other demos
            objs = []
            for seq in [mode] + [d["seq"] for d in demos]:
                for n in seq:
                    o = _moved(n)
                    if o and o not in objs:
                        objs.append(o)
            sources = {}
            for d in demos:
                for n, _, _, src in d["subs"]:
                    sources.setdefault(n, src)
            iss = old_issues()
            for d in demos:
                d["issues"] = iss.get((task, d["key"]), [])
            md = [d for d in demos if d["seq"] == mode]
            ends = np.array([[s[2] for s in d["subs"]] for d in md])  # (n_mode, M)
            T = np.array([d["T"] for d in md])
            starts = np.concatenate([np.zeros((len(md), 1), int), ends[:, :-1]], axis=1)
            out.append({
                "suite": suite, "idx": idx, "task": task, "language": lab["language"], "role": C.ROLES.get((suite, idx)),
                "mode": mode, "n_mode": n_mode, "n": len(demos), "tie": tie, "n_variants": len(seqs),
                "demos": demos, "objs": objs, "sources": sources,
                "ends": ends, "durs": ends - starts, "T_mode": T, "T_all": np.array([d["T"] for d in demos]),
                "tail": T - ends[:, -1],
            })
    return out


ISSUE_ZH = {"order": "顺序和多数不同", "split": "抓取段被拆开，抓取结束点偏晚", "false_grasp": "抓取结束点是误判",
            "missed_grasp": "漏了抓取", "implicit": "漏了隐含步骤"}


@functools.lru_cache(maxsize=None)
def old_issues() -> dict:
    """(task, demo) -> sorted issue types, from the 12-03 label report (numbers.json, issues.lists). Task names are
    unique across suites (checked in load())."""
    lists = json.loads((C.OLD_REPORT / "numbers.json").read_text())["issues"]["lists"]
    out = collections.defaultdict(list)
    for kind, rows in lists.items():
        for task, demo in rows:
            out[(task, demo)].append(kind)
    return {k: sorted(v) for k, v in out.items()}


def seg_color(rec: dict, name: str) -> tuple:
    """Family colour; subtasks on the 2nd / 3rd moved object of a task are drawn lighter."""
    fam = C.family(name, rec["sources"].get(name))
    o = _moved(name)
    k = rec["objs"].index(o) if o in rec["objs"] else 0
    return C.tint(C.FAMILY_COLOR[fam], [0.0, 0.45, 0.65][min(k, 2)])


def short_task(rec: dict) -> str:
    """Compact English description for panel titles."""
    s, lang = rec["suite"], rec["language"]
    if s == "libero_spatial":
        return lang.replace("pick up the black bowl ", "").replace(" and place it on the plate", "")
    if s == "libero_object":
        return lang.replace("pick up the ", "").replace(" and place it in the basket", "")
    return lang


def tag(rec: dict) -> str:
    """'Spatial 3' / 'LIBERO-10 0 · L2' / 'K1'-style identifier plus the experiment role if any."""
    s = C.SUITE_ZH[rec["suite"]]
    sc = C.scene_code(rec["task"])
    base = f"{s} {rec['idx']}" + (f" · {sc}" if sc and rec["suite"] == "libero_10" else "")
    if rec["suite"] == "libero_90":
        base = f"90-{rec['idx']} · {sc}"
    return base + (f"（{rec['role']}）" if rec["role"] else "")


def role_color(rec: dict) -> str:
    return C.ROLE_COLOR[rec["role"][:2]] if rec["role"] else "#222222"


def h5(suite: str, task: str):
    return h5py.File(C.RAW / suite / f"{task}_demo.hdf5", "r")


def frames(suite: str, task: str, demo: str, steps: list[int], view: str = "agentview_rgb") -> list[np.ndarray]:
    """Frames showing the state at each label step, rotated 180 degrees for display."""
    idx = [max(0, s - 1) for s in steps]
    uniq = sorted(set(idx))
    with h5(suite, task) as f:
        arr = f[f"data/{demo}/obs/{view}"][uniq]
    m = {i: arr[j] for j, i in enumerate(uniq)}
    return [m[i][::-1, ::-1] for i in idx]


def signals(suite: str, task: str, demo: str) -> dict:
    """Per label step t (state t): end-effector position, finger width and the gripper command of action t."""
    with h5(suite, task) as f:
        g = f[f"data/{demo}"]
        ee, gs, act = g["obs/ee_pos"][:], g["obs/gripper_states"][:], g["actions"][:]

    def at_state(x):  # state t = obs[t - 1]; state 0 approximated by obs[0]
        return np.concatenate([x[:1], x[:-1]], axis=0)

    ee_s, gs_s = at_state(ee), at_state(gs)
    return {"ee": ee_s, "width": gs_s[:, 0] - gs_s[:, 1], "cmd": act[:, 6]}
