"""Composition root and console entry point for the mobile emulator."""

from __future__ import annotations

import argparse

from terentiy_mobile_emulator.cli import MobileCli
from terentiy_mobile_emulator.client import MobileApiClient
from terentiy_mobile_emulator.config import MobileEmulatorSettings
from terentiy_mobile_emulator.logging_setup import configure_logging
from terentiy_mobile_emulator.http import ApiError
from terentiy_mobile_emulator.state import MobileSessionStore


def build_mobile_emulator(config_path: str) -> MobileCli:
    settings = MobileEmulatorSettings.from_file(config_path)
    configure_logging(
        settings.logging.level,
        console=settings.logging.console,
        file_path=settings.logging.file_path,
        max_bytes=settings.logging.max_bytes,
        backup_count=settings.logging.backup_count,
    )
    return MobileCli(
        settings,
        MobileApiClient(settings.server.base_url, settings.server.request_timeout_seconds),
        MobileSessionStore(settings.state.session_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Terentiy mobile application CLI emulator")
    parser.add_argument("--config", default="config/mobile.toml")
    parser.add_argument("--pin", help="PIN for local one-shot activation/login automation")
    parser.add_argument("command", nargs="?")
    parser.add_argument("arguments", nargs="*")
    arguments = parser.parse_args()
    emulator = build_mobile_emulator(arguments.config)
    if arguments.command:
        try:
            emulator.execute([arguments.command, *arguments.arguments], pin=arguments.pin)
        except ApiError as error:
            emulator._show_api_error(error)
            raise SystemExit(2)
    else:
        emulator.run()


if __name__ == "__main__":
    main()
