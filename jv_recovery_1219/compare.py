"""Cross-run development summary. Never combine different revisions or mismatched chips/episodes."""

import argparse
import json
from pathlib import Path

from protocol import compare, read, require, sample_key, scenarios, summarize


def compare_all(paths):
    scores = {}
    records = {}
    for path in paths:
        done = read(path / "done.json")
        for name, score in done["results"].items():
            require(name not in scores, "multiple versions of " + name)
            rows = read(path / (name + "_trials.json"))
            expected = (
                list(scenarios(("correct",), ("robot",))) if name.startswith("final2") else list(scenarios())
            )
            fresh = summarize(rows, expected)
            require(
                score["conditions"] == fresh["conditions"] and score["paired"] == fresh["paired"],
                "recount mismatch",
            )
            scores[name] = score
            records[name] = rows
    require(set(scores) == {"original", "strict", "final2_on", "final2_off", "full", "partial"}, "missing arm")
    require(len({s["code"] for s in scores.values()}) == 1, "different code commits")
    require(
        len({json.dumps(s["source_sha"], sort_keys=True) for s in scores.values()}) == 1,
        "runtime source changed",
    )
    require(scores["full"]["inputs_sha"] == scores["partial"]["inputs_sha"], "different training inputs")
    narrow = {sample_key(r) for r in records["final2_off"]}
    summary = {}
    for name, rows in records.items():
        reference = records["original"]
        if name.startswith("final2"):
            reference = [r for r in reference if sample_key(r) in narrow]
        summary[name] = {
            "counts": scores[name]["conditions"],
            "paired": scores[name]["paired"],
            "original": compare(rows, reference),
        }
    summary["full_vs_partial"] = compare(records["full"], records["partial"])
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reports", nargs=4, type=Path)
    print(json.dumps(compare_all(p.parse_args().reports), indent=2, allow_nan=False))
