"""IDE entry point: run all project tests without command-line arguments."""

import sys
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(PROJECT_DIR / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)

