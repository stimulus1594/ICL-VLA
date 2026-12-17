import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np

from .c_adapter import open_dataset
from .c_prepare import CONTRACT, build

ZW = Path(os.environ.get("ZW_ROOT", "/high_perf_store3/users/fuhu/zero-wam"))

class CLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory(prefix="j22_c_labels_")
        cls.out = Path(cls.td.name)
        cls.manifest = build(cls.out, limit=8, sample=True)
        cls.ds = open_dataset(ZW, cls.out / "manifest.json")
    @classmethod
    def tearDownClass(cls): cls.td.cleanup()

    def test_real_small_sample_manifest(self):
        self.assertEqual(self.manifest["contract"], CONTRACT)
        self.assertEqual(self.manifest["rows"], 8)
        self.assertEqual(self.manifest["sources"], {"human": 4, "robot": 4})
        self.assertTrue(self.manifest["inputs"]["tasks"])

    def test_real_support_frames_and_white_list(self):
        for key in self.ds.keys():
            frames = self.ds.video(key)
            self.assertEqual(frames.shape, (16, 224, 224, 3))
            self.assertEqual(frames.dtype, np.uint8)
            self.assertFalse(any(x in key for x in ("task_id", "label", "predicate")))

    def test_request_state_machine(self):
        key = self.ds.keys()[0]; target = key.replace("human/", "robot/")
        self.assertEqual(self.ds.labels(key, target, 0, None)["status"], "AUTO")
        self.assertIn(self.ds.labels(key, target, 0, 1)["status"], {"EXECUTE", "NOT_READY", "DONE", "INVALID"})
        self.assertEqual(self.ds.labels(key, target, 0, 999)["status"], "INVALID")
        self.assertEqual(self.ds.labels(key, target, 0, "does-not-exist")["status"], "INVALID")

    def test_no_teacher_in_video_reader(self):
        row = next(iter(self.ds._rows.values()))
        self.assertNotIn("goal_predicates", self.ds.video(row["video_key"]).__class__.__name__)
        labels = self.ds.labels(row["video_key"], row["target_key"], 0, None)
        self.assertIn("matched", labels)

if __name__ == "__main__": unittest.main(verbosity=2)
