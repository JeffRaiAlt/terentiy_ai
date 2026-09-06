"""IDE entry point: apply SQL scripts to the local database."""

import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from terentiy.common.config import ServerConfig  # noqa: E402
from terentiy.database.provision import provision_database  # noqa: E402


if __name__ == "__main__":
    config = ServerConfig.from_file(PROJECT_DIR / "config" / "server.toml")
    provision_database(config.database_path)
