"""B adapter and split smoke tests; no model or simulator imports."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent
ZW = Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
R1 = ZW / "joint_video_release_1222/B/snap/pairs-r1"

sys.path.insert(0, str(R1 / "code"))
import adapter


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = adapter.open_dataset(ZW, R1 / "pairs.jsonl")
        cls.rows = [json.loads(x) for x in (R1 / "pairs.jsonl").read_text().splitlines()]

    def test_rows_and_training_boundary(self):
        self.assertEqual(len(self.rows), 1516)
        self.assertEqual(len(self.d.rows), 1225)
        held = {25, 28, 35, 36}
        self.assertFalse({r["task_index"] for r in self.d.rows} & held)
        self.assertEqual(len({r["pair_key"] for r in self.rows}), len(self.rows))
        self.assertTrue(all(r["robot_key"] != r["target_key"] for r in self.rows))
        self.assertGreater(sum(bool(r["hard_negative_key"]) for r in self.rows), 0)

    def test_rgb_and_target_whitelist(self):
        row = self.d.rows[0]
        for key in (row["human_key"], row["robot_key"]):
            x = self.d.video(key)
            self.assertEqual(x.shape, (16, 224, 224, 3))
            self.assertEqual(x.dtype, np.uint8)
            self.assertTrue(np.isfinite(x).all())
        y = self.d.target(row["target_key"], 0, 12)
        self.assertEqual(set(y), {"top", "wrist", "state", "actions", "step_mask"})
        self.assertEqual(y["top"].shape, (224, 224, 3))
        self.assertEqual(y["wrist"].shape, (224, 224, 3))
        self.assertEqual(y["state"].shape, (8,))
        self.assertEqual(y["actions"].shape, (12, 7))
        self.assertEqual(y["step_mask"].shape, (12,))
        self.assertTrue(y["step_mask"].any())

    def test_held_support_is_separate(self):
        for suite, tid in (("libero_spatial", 3), ("libero_spatial", 8),
                           ("libero_object", 7), ("libero_object", 5)):
            for source in ("human", "robot"):
                x = self.d.support(suite, tid, 0, source)
                self.assertEqual(x.shape, (16, 224, 224, 3))


if __name__ == "__main__":
    unittest.main()
