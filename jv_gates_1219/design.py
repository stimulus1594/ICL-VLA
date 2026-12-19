"""Fixed schedule and measurement of simulator-only ready/done ablations."""

from __future__ import annotations

import csv
import hashlib
from functools import lru_cache

import numpy as np
import plan
from protocol import DEV, ROOT, array_hash, read, require

MODES = ("A", "B", "C")
REQUESTS = ("requested", "name", "wrong_ordinal")
MODEL = "c7db0a898b6bf26c61070922776f857094dc5b6f5c66a8d0f30072c82c8bdd88"
REFERENCE = ROOT / "reports/jv_validation_1219/jvp19-02-index"


def schedule():
    for task in DEV:
        for i in range(30, 35):
            for src in plan.SOURCES:
                for slot in (1, 2):
                    yield dict(plan.scene(task, i, src), split="dev", support_rank=i - 30, ordinal=slot)
    for c in plan.jobs("C"):
        yield dict(c, split="held")


def key(c):
    return (c["split"], c["source"], c["task"], c["init"], c["ordinal"])


def groups():
    # Keep both sources, both requests and all three modes for one physical start on one card.
    by_start = {}
    for c in schedule():
        by_start.setdefault((c["split"], c["task"], c["init"]), []).append(c)
    # Interleave tasks within split to avoid a long single-task prefix.
    return sorted(by_start.values(), key=lambda g: (g[0]["split"], g[0]["init"], g[0]["task"]))


def assigned(rank, n):
    require(0 <= rank < n <= 8, "invalid worker assignment")
    return [c for group in groups()[rank::n] for c in group]


def requests(c):
    return {
        "requested": c["ordinal"],
        "name": ("grasp", "in" if c["task"].startswith("object") else "on")[c["ordinal"] - 1],
        "wrong_ordinal": 3 - c["ordinal"],
    }


@lru_cache(maxsize=1)
def reference_info():
    meta = read(REFERENCE / "done.json")
    require(
        meta["role"] == "index"
        and meta["checkpoint"] == "partial-1000-ema"
        and meta["training"] is False
        and meta["model"] == MODEL
        and meta["actual"] == 240
        and meta["attempts"] == 720
        and len(meta["code"]) == 40
        and len(meta["supports_sha"]) == 64,
        "wrong baseline",
    )
    return meta


@lru_cache(maxsize=1)
def reference():
    reference_info()
    base = {key(dict(r, split="held")): r for rank in range(8) for r in read(REFERENCE / f"part{rank}.json")}
    require(set(base) == {key(c) for c in schedule() if c["split"] == "held"}, "old coverage")
    return base


def verify_a(case, outcome):
    old = reference()[key(case)]
    require(old["eligible"] and outcome["support_sha"] == old["support_sha"], "wrong replay demo")
    report = {}
    for req in REQUESTS:
        now = outcome["arms"][req]["A"]
        ref = old["detail"][req]
        report[req] = {
            field: now[field] == ref[field]
            for field in (
                "scene_sha",
                "observation_sha",
                "noise_sha",
                "slot",
                "first_status",
                "status",
                "steps",
                "first_sha",
                "trajectory_sha",
                "reached",
                "success",
            )
        }
    return report


def change(mode, status, streak):
    require(
        mode in MODES and status in {"INVALID", "NOT_READY", "CHECK", "DONE", "EXECUTE"},
        "bad manual decision",
    )
    if status == "INVALID":
        return status, 0
    if mode == "C" or (mode == "B" and status == "NOT_READY"):
        return "EXECUTE", 0
    return status, streak


class Recorder:
    """The policy never receives the physical measurements made below."""

    def __init__(self, mode):
        require(mode in MODES, "bad mode")
        self.mode = mode
        self.queries = []
        self.transitions = []
        self.first_pred = None
        self.noise = hashlib.sha256()
        self.first_contact = None
        self.first_lift = None

    def apply(self, status, streak):
        return change(self.mode, status, streak)

    def observe(self, step, req, info, raw, used, held, judge, chunk, noise):
        legal = req >= 0 and bool(np.asarray(info["request_valid"])[0])
        if legal:
            logits = np.asarray(info["status_logits"], float)[0]
            require(logits.shape == (2,) and np.isfinite(logits).all(), "bad status scores")
            probs = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
            rl, dl = map(float, logits)
            p, q = map(float, probs)
        else:
            # Name/ordinal could not be resolved. Do not report the AUTO preview as a manual score.
            require(used == "INVALID", "unauthorized action")
            rl = dl = p = q = None
        if not self.queries:
            self.first_pred = array_hash(chunk) if legal else None
        self.noise.update(array_hash(noise).encode())
        self.queries.append(
            {
                "step": step,
                "slot": req + 1 if legal else None,
                "ready_logit": rl,
                "done_logit": dl,
                "ready": p,
                "done": q,
                "raw": raw,
                "applied": used,
                "contact": int(judge.held()),
                "stable": int(held >= 3),
                "elevated": int(judge.elevated()),
                "ready_reference": int((req == 1 and held >= 3) or (req == 0 and held < 3))
                if req in (0, 1)
                else None,
            }
        )

    def transition(self, step, held, judge, env_done):
        current = self.queries[-1]
        lift = bool(judge.elevated())
        if held and self.first_contact is None:
            self.first_contact = step
        if lift and self.first_lift is None:
            self.first_lift = step
        # Scores are held over the executed chunk, not recomputed between replans.
        self.transitions.append(
            [
                step,
                len(self.queries) - 1,
                current["ready"],
                current["done"],
                int(held > 0),
                int(held >= 3),
                int(lift),
                int(env_done),
            ]
        )

    def finish(self, summary, ordinal):
        q = self.queries
        require(len(self.transitions) == summary["steps"] and q, "unpaired trace")
        require(
            self.mode != "C" or not any(x["applied"] in ("NOT_READY", "CHECK", "DONE") for x in q), "C gate"
        )
        return {
            **summary,
            "initial_ready": q[0]["ready"],
            "initial_done": q[0]["done"],
            "last_ready": q[-1]["ready"],
            "last_done": q[-1]["done"],
            "proposed_sha": self.first_pred,
            "all_noise_sha": self.noise.hexdigest(),
            "n_queries": len(q),
            "first_contact": self.first_contact,
            "first_lift": self.first_lift,
            "n_ready_block": sum(x["raw"] == "NOT_READY" for x in q),
            "n_done_signal": sum(x["raw"] in ("CHECK", "DONE") for x in q),
            "strict_stop": None if ordinal == 1 and self.mode == "C" else summary["success"],
        }


def check_pairing(arms):
    require(set(arms) == set(REQUESTS), "incomplete requests")
    for group in arms.values():
        require(set(group) == set(MODES), "incomplete interventions")
        for field in ("slot", "predicted_count", "verbs", "initial_ready", "initial_done", "proposed_sha"):
            require(all(group[m][field] == group["A"][field] for m in MODES), "not paired: " + field)
        for a, b in (("A", "B"), ("B", "C")):
            if group[a]["steps"] >= 5 and group[b]["steps"] >= 5:
                require(group[a]["first_sha"] == group[b]["first_sha"], "first emitted action changed")
    for field in ("scene_sha", "noise_sha", "observation_sha"):
        require(len({r[field] for g in arms.values() for r in g.values()}) == 1, "different " + field)


def query_csv(path, rows):
    # De-identified small file for independent analysis. Full states and commands stay private.
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "split",
                "source",
                "task",
                "init",
                "target",
                "request",
                "gate",
                "query",
                "step",
                "slot",
                "ready_logit",
                "done_logit",
                "ready",
                "done",
                "base_rule",
                "applied_rule",
                "contact",
                "stable_grasp",
                "elevated",
                "ready_reference",
            ]
        )
        for case, req, mode, queries in rows:
            for i, q in enumerate(queries):
                w.writerow(
                    [
                        *key(case),
                        req,
                        mode,
                        i,
                        q["step"],
                        q["slot"],
                        q["ready_logit"],
                        q["done_logit"],
                        q["ready"],
                        q["done"],
                        q["raw"],
                        q["applied"],
                        q["contact"],
                        q["stable"],
                        q["elevated"],
                        q["ready_reference"],
                    ]
                )
    require(temp.stat().st_size < 5 * 1024 * 1024, "sync limit")
    temp.replace(path)
