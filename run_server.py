"""IDE entry point: start the local backend without command-line arguments."""

import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from terentiy.server.app import run  # noqa: E402


if __name__ == "__main__":
    run(PROJECT_DIR / "config" / "server.toml")
