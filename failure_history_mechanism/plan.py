"""Fixed per-scene assignments. Standard library only. No GPU process is launched."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

VERSION = "fh-mechanism-20261216-v1"
BASE = "0bfcaf3d95090648459d0d23db93b3b77733a7e2"
TASKS = ("goal07", "goal08", "object04", "object09", "spatial04", "spatial06")
REPEAT = {(t, i) for t in ("goal07", "spatial04") for i in (35, 36)}
TEST = range(35, 50)
DONORS = (*range(30, 35), *range(30))
TRAIN_ANGLES = (25, 28, 31)
TEST_ANGLES = (15, 25, 28, 31, 37, 45)
ARMS = ("empty", "own", "fit25", "within_same", "within_flip", "cross_same",
        "cross_flip", "late_same", "late_flip")
DIRECTIONS = ("R", "U")
FILES = ("plan.py", "controls.py", "review.py", "GOAL.md", "A/GOAL.md", "B/GOAL.md",
         "C/GOAL.md", "inputs.json", "check_inputs.py", "stimulus.py", "test_contract.py", "test_replay.py")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def fingerprint():
    h = hashlib.sha256()
    for name in FILES:
        h.update(name.encode() + b"\0" + (Path(__file__).parent / name).read_bytes())
    return h.hexdigest()


def seeds(task, i):
    # Correspond to multi_attempt.attempt_seed(..., k) for k=2,3,4.
    suite = {"goal": 3, "object": 2, "spatial": 1}[task[:-2]]
    base = 10_000_000 * suite + 100_000 * int(task[-2:]) + 100 * i
    return dict(reset=base+4, collect=base+3, query=base+2)


def signs(angles):
    return [s*a for a in angles for s in (-1, 1)]


def cells(role):
    require(role in ("A", "B", "C"), "unknown role")
    phases = ({"A": [("fit", range(30)), ("val", range(30, 35)), ("test", TEST)],
               "B": [("test", TEST)], "C": [("bank", DONORS), ("test", TEST)]})[role]
    for phase, indices in phases:
        for t, task in enumerate(TASKS):
            for j, i in enumerate(indices):
                if role == "A":
                    angles = signs(TEST_ANGLES if phase == "test" else TRAIN_ANGLES)
                elif role == "B":
                    angles = signs([15, 37, 45])
                else:
                    angles = signs([37])
                slot = (t * len(indices) + j) % 8
                cell = dict(role=role, slot=slot, phase=phase, task=task, init=i,
                            angles=angles, seeds=seeds(task, i), replica=False)
                yield cell
                if phase == "test" and (task, i) in REPEAT:
                    yield dict(cell, slot=(slot+4) % 8, replica=True)


def donor_task(task):
    # Exchange between suites, fixed before looking at results.
    return TASKS[(TASKS.index(task)+2) % len(TASKS)]


def bank_ids(paired_failures):
    return [i for i in DONORS if i in paired_failures][:4]


def source_id(target_init, bank):
    return bank[(target_init-35) % len(bank)] if bank else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["A", "B", "C", "all"])
    parser.add_argument("--jsonl", action="store_true", help="write assignments to stdout")
    args = parser.parse_args()
    for role in ("ABC" if args.role == "all" else args.role):
        rows = list(cells(role))
        if args.jsonl:
            for row in rows:
                print(json.dumps(row, sort_keys=True))
            continue
        print(VERSION, role, fingerprint())
        for phase in dict.fromkeys(x["phase"] for x in rows):
            subset = [x for x in rows if x["phase"] == phase and not x["replica"]]
            by_slot = Counter(x["slot"] for x in subset)
            print(phase, len(subset), "scenes,", sum(len(x["angles"]) for x in subset),
                  "signed inputs,", "slots 0..7:", *[by_slot[i] for i in range(8)])
        print("extra replicas (not scored):", sum(x["replica"] for x in rows))


if __name__ == "__main__":
    main()
