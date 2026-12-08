"""Regression checks for current CVAT and legacy score manifests."""

import csv
import runpy
import sys
import tempfile
import unittest
from pathlib import Path


SCORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCORE / "person-detect"))


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runners = {
            name: runpy.run_path(str(SCORE / name / "runner.py"))
            for name in ("person-detect", "fail-detect")
        }

    def test_manifest_schemas(self):
        base = dict(clip_id="clip", video_file="clip.mp4", fps="25", n_frames="10",
                    lighting="daylight", distance="medium", occlusion="none",
                    distractors="none", people="one")
        for name, runner in self.runners.items():
            for legacy in (False, True):
                for encoding in ("utf-8", "utf-8-sig"):
                    with self.subTest(runner=name, legacy=legacy, encoding=encoding):
                        row = base | ({"pose": "walking", "room": "kitchen"} if legacy else
                                      {"label": "false", "capture_mode": "rgb", "room_id": ""})
                        with tempfile.TemporaryDirectory() as directory:
                            path = Path(directory) / "manifest.csv"
                            with path.open("w", encoding=encoding, newline="") as stream:
                                writer = csv.DictWriter(stream, fieldnames=list(row))
                                writer.writeheader()
                                writer.writerow(row)
                            result = runner["load_manifest"](path)["clip"]
                            self.assertEqual(result["pose"], "walking" if legacy else "")
                            self.assertEqual(result["room"], "kitchen" if legacy else "")
                            # Required technical and scenario columns must still be checked.
                            for missing in ("fps", "lighting"):
                                invalid = {key: value for key, value in row.items() if key != missing}
                                with path.open("w", encoding=encoding, newline="") as stream:
                                    writer = csv.DictWriter(stream, fieldnames=list(invalid))
                                    writer.writeheader()
                                    writer.writerow(invalid)
                                with self.assertRaises(ValueError):
                                    runner["load_manifest"](path)


if __name__ == "__main__":
    unittest.main()
