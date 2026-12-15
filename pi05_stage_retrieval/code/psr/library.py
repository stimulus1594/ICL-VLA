"""Demonstration library entries, normalisation statistics and the policy query index (GOAL.md 3.2, 5.1, 5.4).

  python -m psr.library        # data/library/entries.json + entries.npz, data/norm/norm_stats.json, data/queries/*

Entries (micro-demonstrations): inside every stage interval (maximal run of one plan slot in the causal stage sequence
of psr.stage, recorded-state source) an entry starts at the interval start and every STRIDE = 5 frames after it; it
holds the two images and the 8-d state of its start frame and the following SEG_LEN = 25 actions (7-d). The stage of
an entry is the stage of its start frame; its 25 actions may cross the stage boundary (crosses_stage_boundary). Past
the episode end the actions are zero motion with the last gripper command (real_action_length < 25), never a repeated
motion. Entries are built per episode after the split, so no window crosses episodes or splits.

Sources: the 36 training tasks' library episodes (positions 0-9) and, for the held-out supports, positions 0-9 of each
held-out task (L1 = position 0, L10 = positions 0-9). segment_id = index in the list sorted by (task_index, position,
start_frame) - stable for a given data version.

Normalisation (pi0.5 policy): quantile statistics (and mean / std) of the state and the 7 actions over the library +
policy frames of the 36 training tasks, computed like contextflow.prep_data.norm_stats (np.quantile over every frame).

Policy queries: every frame of every policy episode, ordered by (task_index, position, frame); [N, 4] int32 (gid of the
episode table, task_index, lerobot_episode, frame) with its sha256.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from psr import consts as C
from psr import episodes as E
from psr import stage as S

LIB_DIR = C.PSR_DATA / "library"
NORM_DIR = C.PSR_DATA / "norm"
Q_DIR = C.PSR_DATA / "queries"


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_stages() -> tuple[dict, dict]:
    st = np.load(C.PSR_DATA / "stages.npz")
    off = {int(e): (int(st["offsets"][i]), int(st["offsets"][i + 1])) for i, e in enumerate(st["episodes"])}
    plans = {int(k): v for k, v in json.load(open(C.PSR_DATA / "plans.json"))["plans"].items()}
    return {le: st["slots"][a:b] for le, (a, b) in off.items()}, plans


def stage_of_slot(plan: dict, slot: int) -> tuple[str, str]:
    ops = plan["ops"]
    if slot >= len(ops):
        return "DONE", S.DONE_TEXT
    return ops[slot]["stage_type"], ops[slot]["text"]


def intervals(slots: np.ndarray) -> list[tuple[int, int, int]]:
    """[(start, end, slot)] maximal runs of one slot."""
    out, a = [], 0
    for t in range(1, len(slots) + 1):
        if t == len(slots) or slots[t] != slots[a]:
            out.append((a, t, int(slots[a])))
            a = t
    return out


def seg_actions(actions: np.ndarray, s: int, n: int = C.SEG_LEN) -> tuple[np.ndarray, int]:
    """actions[s : s + n] padded past the end with zero motion and the last gripper command; -> (array, valid length)."""
    out = np.zeros((n, actions.shape[1]), np.float32)
    k = max(0, min(n, len(actions) - s))
    out[:k] = actions[s:s + k]
    out[k:, -1] = actions[-1, -1]
    return out, k


def build_entries(eps: list[dict], slots: dict, plans: dict) -> list[dict]:
    rows = [r for r in eps if r["split"] == "library" or (r["role"] == "held_out" and r["position"] < 10)]
    rows.sort(key=lambda r: (r["task_index"], r["position"]))
    out = []
    for r in rows:
        sl = slots[r["lerobot_episode"]]
        T = len(sl)
        src_hash = hashlib.sha256(np.load(f"{r['dir']}/actions.npy").tobytes() + np.load(f"{r['dir']}/state.npy").tobytes()).hexdigest()[:16]
        for a, b, slot in intervals(sl):
            st, text = stage_of_slot(plans[r["task_index"]], slot)
            for s in range(a, b, C.STRIDE):
                k = min(C.SEG_LEN, T - s)
                out.append({
                    "task_index": r["task_index"], "lerobot_episode": r["lerobot_episode"], "gid": r["gid"],
                    "source_split": "library" if r["split"] == "library" else "held_support", "position": r["position"],
                    "held_key": r["held_key"], "stage_type": st, "subtask_slot": slot, "subtask_text": text,
                    "start_frame": s, "stage_start": a, "stage_end": b, "real_action_length": k,
                    "crosses_stage_boundary": bool(min(s + C.SEG_LEN, T) > b), "episode_length": T,
                    "source_hash": src_hash, "phase_adapter_version": S.ADAPTER_VERSION})
    out.sort(key=lambda e: (e["task_index"], e["position"], e["start_frame"]))
    for i, e in enumerate(out):
        e["segment_id"] = i
    return out


def norm_stats(eps: list[dict]) -> dict:
    rows = [r for r in eps if r["split"] in ("library", "policy")]
    Sx = np.concatenate([np.load(f"{r['dir']}/state.npy").astype(np.float64) for r in rows])
    A = np.concatenate([np.load(f"{r['dir']}/actions.npy").astype(np.float64) for r in rows])

    def st(x):
        return {"mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "q01": np.quantile(x, 0.01, axis=0).tolist(),
                "q99": np.quantile(x, 0.99, axis=0).tolist()}

    return {"norm_stats": {"state": st(Sx), "actions": st(A)}, "frames": int(len(Sx)), "episodes": len(rows),
            "from": "36 training tasks, splits library + policy (psr.library.norm_stats)"}


def policy_queries(eps: list[dict]) -> np.ndarray:
    rows = sorted([r for r in eps if r["split"] == "policy"], key=lambda r: (r["task_index"], r["position"]))
    q = [(r["gid"], r["task_index"], r["lerobot_episode"], f) for r in rows for f in range(r["length"])]
    return np.asarray(q, np.int32)


def probe_queries(eps: list[dict]) -> np.ndarray:
    """Offline diagnostics (GOAL.md M2): every frame of the retrieval_probe and val episodes."""
    rows = sorted([r for r in eps if r["split"] in ("retrieval_probe", "val")], key=lambda r: (r["task_index"], r["position"]))
    q = [(r["gid"], r["task_index"], r["lerobot_episode"], f) for r in rows for f in range(r["length"])]
    return np.asarray(q, np.int32)


def query_stages(q: np.ndarray, slots: dict, plans: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """-> stage_type ids [N], slots [N], subtask texts [N]."""
    st = np.zeros(len(q), np.int8)
    sl = np.zeros(len(q), np.int16)
    texts = []
    for i, (_, ti, le, f) in enumerate(q):
        s = int(slots[int(le)][f])
        typ, text = stage_of_slot(plans[int(ti)], s)
        st[i], sl[i] = C.STAGE_ID[typ], s
        texts.append(text)
    return st, sl, texts


def main() -> None:
    eps = E.load()
    slots, plans = load_stages()
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    Q_DIR.mkdir(parents=True, exist_ok=True)
    ent = build_entries(eps, slots, plans)
    arr = {k: np.asarray([e[k] for e in ent], np.int32) for k in
           ("segment_id", "task_index", "lerobot_episode", "gid", "position", "subtask_slot", "start_frame",
            "stage_start", "stage_end", "real_action_length", "episode_length")}
    arr["stage_type"] = np.asarray([C.STAGE_ID[e["stage_type"]] for e in ent], np.int8)
    arr["crosses_stage_boundary"] = np.asarray([e["crosses_stage_boundary"] for e in ent], bool)
    arr["is_support"] = np.asarray([e["source_split"] == "held_support" for e in ent], bool)
    np.savez(LIB_DIR / "entries.npz", **arr)
    blob = json.dumps(ent, sort_keys=True).encode()
    meta = {"entries_sha256": hashlib.sha256(blob).hexdigest(), "num_entries": len(ent),
            "num_library": int((~arr["is_support"]).sum()), "num_support": int(arr["is_support"].sum()),
            "stride": C.STRIDE, "seg_len": C.SEG_LEN, "adapter_version": S.ADAPTER_VERSION,
            "per_stage_type_library": {s: int(((arr["stage_type"] == i) & ~arr["is_support"]).sum())
                                       for s, i in C.STAGE_ID.items()},
            "crosses_boundary_library": int((arr["crosses_stage_boundary"] & ~arr["is_support"]).sum()),
            "short_library": int(((arr["real_action_length"] < C.SEG_LEN) & ~arr["is_support"]).sum())}
    json.dump({"meta": meta, "entries": ent}, open(LIB_DIR / "entries.json", "w"))
    print(json.dumps(meta, indent=1))
    ns = norm_stats(eps)
    json.dump(ns, open(NORM_DIR / "norm_stats.json", "w"), indent=1)
    print("norm frames", ns["frames"], "episodes", ns["episodes"])
    for name, q in (("policy", policy_queries(eps)), ("probe", probe_queries(eps))):
        st, sl, texts = query_stages(q, slots, plans)
        np.save(Q_DIR / f"{name}_queries.npy", q)
        np.save(Q_DIR / f"{name}_stage_type.npy", st)
        np.save(Q_DIR / f"{name}_slot.npy", sl)
        json.dump({"num": int(len(q)), "queries_sha256": sha256_array(q), "stage_type_sha256": sha256_array(st),
                   "columns": ["gid", "task_index", "lerobot_episode", "frame"], "texts": texts},
                  open(Q_DIR / f"{name}_queries.json", "w"))
        print(name, len(q), sha256_array(q)[:16], {s: int((st == i).sum()) for s, i in C.STAGE_ID.items()})


if __name__ == "__main__":
    main()
