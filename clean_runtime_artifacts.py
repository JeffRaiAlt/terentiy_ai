"""Clean generated runtime files; database, configuration and identity are retained."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

# Directories are kept, but all of their generated contents are removed.  The
# identity directory is deliberately absent: cleaning diagnostics must not
# silently deregister an edge agent.
RUNTIME_DIRECTORIES = (
    "agent/var/logs",
    "agent/var/frame-spool",
    "agent/var/video-buffer",
    "agent/var/video-fragments",
    "server/var/logs",
    "server/var/build-check",
    "server/var/ml-diagnostics",
    "server/var/ml-debug-images",
    "server/var/terentiy-media",
)
RUNTIME_FILES = ("server/var/ml-diagnostic-report.html",)


def _inside_project(relative_path: str) -> Path:
    """Resolve a declared cleanup target and guard against path-scope mistakes."""
    target = (PROJECT_ROOT / relative_path).resolve()
    try:
        target.relative_to(PROJECT_ROOT)
    except ValueError as error:  # pragma: no cover - constants are reviewed, this is a safety net.
        raise ValueError(f"Cleanup target is outside the project: {target}") from error
    return target


def _remove(path: Path, *, apply: bool) -> None:
    action = "Removed" if apply else "Would remove"
    print(f"{action}: {path.relative_to(PROJECT_ROOT)}")
    if not apply:
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def clean(*, apply: bool) -> int:
    """Clear generated runtime outputs and return the number of removed entries."""
    removed = 0
    for relative_path in RUNTIME_DIRECTORIES:
        directory = _inside_project(relative_path)
        if not directory.is_dir():
            continue
        for child in directory.iterdir():
            _remove(child, apply=apply)
            removed += 1
    for relative_path in RUNTIME_FILES:
        path = _inside_project(relative_path)
        if path.exists() or path.is_symlink():
            _remove(path, apply=apply)
            removed += 1
    verb = "Removed" if apply else "Would remove"
    print(f"{verb} {removed} generated runtime artifact(s).")
    print("Database records are not removed. Stop API, worker and agent before cleaning files.")
    print("To clear database history while keeping registration, use server/cleanup_fall_events.py --reset-runtime --apply.")
    if not apply:
        print("Dry run only. Re-run with --apply to perform deletion.")
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean generated Terentiy logs, media, diagnostics, video fragments, and report."
    )
    parser.add_argument(
        "--apply", action="store_true", help="perform deletion (without it the script is a dry run)"
    )
    arguments = parser.parse_args()
    clean(apply=arguments.apply)


if __name__ == "__main__":
    main()
