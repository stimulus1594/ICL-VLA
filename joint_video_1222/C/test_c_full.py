"""Full C label/adapter audit on the existing 4,000-row frozen source table."""
import json
import os
from pathlib import Path
import unittest
import numpy as np

from .c_adapter import open_dataset

ZW = Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))
WORK = Path(os.environ.get("J22_ROOT", "/high_perf_store3/users/fuhu/zero-wam/joint_video_release_1222")) / "C"

class FullC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = open_dataset(ZW, WORK / "labels-r1/manifest.json")
        cls.rows = list(cls.ds._rows.values())

    def test_coverage_and_no_duplicate_pairs(self):
        self.assertEqual(len(self.rows), 4000)
        self.assertEqual(len(set((x["video_key"], x["target_key"]) for x in self.rows)), 4000)
        self.assertEqual({x["source"] for x in self.rows}, {"human", "robot"})
        self.assertEqual(len({x["task"] for x in self.rows}), 40)

    def test_real_human_and_robot_rgb(self):
        for source in ("human", "robot"):
            row = next(x for x in self.rows if x["source"] == source and x["matched"])
            frames = self.ds.video(row["video_key"])
            self.assertEqual(frames.shape, (16, 224, 224, 3))
            self.assertEqual(frames.dtype, np.uint8)
            self.assertGreater(float(frames.std()), 1.0)

    def test_real_robot_target_and_supervision(self):
        row = next(x for x in self.rows if x["source"] == "human" and x["matched"] and x["robot_parquet"])
        sample = self.ds.sample(row["video_key"], row["target_key"], 0, horizon=5, request=1)
        self.assertEqual(sample["rgb"].shape, (16,224,224,3))
        self.assertEqual(sample["target"]["state"].shape, (5,8))
        self.assertEqual(sample["target"]["actions"].shape, (5,7))
        self.assertEqual(sample["labels"]["status"], "EXECUTE")
        self.assertTrue(sample["labels"]["step_mask"])

    def test_invalid_and_precondition(self):
        row = next(x for x in self.rows if x["source"] == "robot" and x["matched"] and len(x["target_stages"]) >= 2)
        target = row["target_key"]
        self.assertEqual(self.ds.labels(row["video_key"], target, 0, 0)["status"], "INVALID")
        self.assertEqual(self.ds.labels(row["video_key"], target, 0, 999)["status"], "INVALID")
        later = max(row["target_stages"][1]["frame_start"], row["target_stages"][0]["frame_end"])
        self.assertTrue(self.ds.labels(row["video_key"], target, later, 2)["precondition_satisfied"])

if __name__ == "__main__": unittest.main(verbosity=2)
