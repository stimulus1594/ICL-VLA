"""Integration test for the scoring path. Synthetic outcomes never leave a temporary directory."""

from pathlib import Path
import tempfile
import unittest
from copy import deepcopy

import analyze
import protocol as p


def make_fixture(key, theta, stage, slot):
    suite, tid = p.TASKS[key]
    code = {"libero_goal": 3, "libero_object": 2, "libero_spatial": 1}[suite]
    d = dict(
        task=key,
        theta=theta,
        phase=stage,
        suite=suite,
        tid=tid,
        trials=[],
        version=p.version(),
        render="colorspace_linear",
        seed=7,
        replan_steps=5,
        code={"fake": "fixture"},
        cuda=str(slot),
        egl=str(slot),
        checkpoint="/fixture/e51_h/run/9999",
    )
    src = p.load(p.PREV / "results8_verified" / (key + ".json"))["trials"]
    for i in p.indices(stage):
        signed = theta if i % 2 == 0 else -theta
        trial = src[i - 35] if stage != "val" else None
        first = (
            trial["first"]
            if trial
            else dict(
                attempt=1,
                success=i == 30,
                scene=str(i),
                steps=220,
                policy_seed=None,
                l2=dict(theta_deg=signed, compensate=False),
                eef_path=[[0, 0]],
                context={"context_steps": None},
                np_rng_before_reset="fake",
                first_close=None,
            )
        )
        row = dict(init=i, first=first, arms={})
        d["trials"].append(row)
        if first["success"]:
            continue
        row["source_sha256"] = {"fixture": "yes"}
        windows = p.windows(key, i, first["steps"], (first["first_close"] or {}).get("step"), stage)
        row["order"] = list(windows)
        for name, ids in windows.items():
            if trial and name in p.BASE:
                a = deepcopy(trial["arms"][p.BASE[name]])
                a["branch"] = name
            else:
                a = dict(
                    attempt=2,
                    branch=name,
                    policy_seed=code * 10000000 + tid * 100000 + i * 100 + 2,
                    scene=first["scene"],
                    np_rng_before_reset=first["np_rng_before_reset"],
                    eef_path=first["eef_path"][:1],
                    steps=1,
                    first5_cmd_xy=[[0.1, 0.1]] * 5,
                    success=name in ("A4", "B2", "M25") and i % 2 == 0,
                    l2=first["l2"],
                    context=dict(
                        context_steps=len(ids) or None,
                        context_source="mask" if name in p.MASKS else "bank",
                    ),
                )
            a["window"] = p.window_spec(name, ids)
            row["arms"][name] = a
    return d


class Scoring(unittest.TestCase):
    def test_all_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            p.save_json(
                out / "launch.json",
                dict(version=p.version(), devices=[[str(k), str(k)] for k in range(8)]),
            )
            for split in ("val", "test"):
                for i, j in enumerate(p.jobs(split)):
                    dest = p.path(out, j)
                    dest.parent.mkdir(exist_ok=True)
                    p.save_json(dest, make_fixture(*j, i % 8))
            analyze.report(out)
            r = p.load(out / "test/metrics.json")
            self.assertEqual(
                [r["queries"], r["failures"], r["retries"], r["close_eligible"]], [90, 77, 840, 70]
            )
            self.assertEqual(r["archive_mismatch"], [])
            self.assertEqual([e["n"] for e in r["pairs"][:3]], [77, 70, 77])
            self.assertTrue(all("holm" in e for e in r["pairs"][:3]))
            self.assertEqual([e["success"] for e in r["arms"] if e["arm"] in p.BASE], [6, 5, 28])
            self.assertEqual(p.load(out / "val/metrics.json")["failures"], 72)
            self.assertEqual(len(p.load(out / "val/metrics.json")["by_angle"]), 12)
            rfile = out / "replica/goal07_45.json"
            wrong = p.load(rfile)
            wrong["trials"][0]["arms"]["B1"]["first5_cmd_xy"][2][1] += 0.2
            p.save_json(rfile, wrong)
            with self.assertRaisesRegex(ValueError, "cross-device"):
                analyze.collect(out, "test")

    def test_reject_invalid(self):
        item = make_fixture("goal07", 45, "test", 0)
        item["trials"][0]["arms"]["A4"]["policy_seed"] += 1
        with self.assertRaisesRegex(ValueError, "mismatched retry"):
            analyze.verify(("goal07", 45, "test"), item)
        item = make_fixture("spatial04", 45, "test", 4)
        item["trials"][0]["arms"]["B2"]["window"]["indices"][0] = 0
        with self.assertRaisesRegex(ValueError, "bad window"):
            analyze.verify(("spatial04", 45, "test"), item)


if __name__ == "__main__":
    unittest.main()
