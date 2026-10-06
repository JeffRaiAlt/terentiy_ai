"""Техническое логирование одного evaluation-прогона."""

from __future__ import annotations

import logging
from pathlib import Path


def configure_run_logger(run_directory: Path) -> logging.Logger:
    """Вернуть logger, который пишет в консоль и ``run.log`` данного прогона."""
    logger = logging.getLogger("terentiy.score.person_detect")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(run_directory / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger
