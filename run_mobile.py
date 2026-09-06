"""IDE entry point: start the mobile CLI emulator without command-line arguments."""

import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from terentiy.mobile.cli import run  # noqa: E402


if __name__ == "__main__":
    print(PROJECT_DIR)
    run(PROJECT_DIR / "config" / "mobile.toml")
