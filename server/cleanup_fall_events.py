"""Manually remove fall events or reset all persisted server test data.

By default the script only shows what would be removed.  Pass ``--apply`` to
commit the deletion.  Captured frames, their JPEG media and ML jobs are kept;
only ``fall_events``, their ``upload_clip`` commands and clip MP4 media are
removed. ``--reset-runtime`` also clears stream history while preserving device
registration, tokens, zones and their reference images.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from sqlalchemy import delete, exists, func, or_, select, text


SERVER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SERVER_DIR / "src"))

from terentiy_server.config.settings import ServerSettings  # noqa: E402
from terentiy_server.domain.types import MediaKind  # noqa: E402
from terentiy_server.persistence.database import (  # noqa: E402
    create_database_engine,
    create_session_factory,
)
from terentiy_server.persistence.entities import (  # noqa: E402
    AgentCommand,
    AgentMlLease,
    AgentStatus,
    AccessToken,
    Agent,
    CapturedFrame,
    FallEvent,
    Household,
    MediaAsset,
    MlJob,
    MobileDevice,
    CameraMonitoringState,
    MonitoringAcknowledgement,
    MonitoringEvent,
    Zone,
    ZoneBinding,
    ZoneBindingSession,
)
from terentiy_server.persistence.storage import FileSystemMediaStorage  # noqa: E402


def _parse_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 timestamp accepted by PostgreSQL timestamptz."""
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Expected ISO-8601 timestamp, for example 2026-09-26T00:00:00Z"
        ) from error


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remove fall events, related upload commands and MP4 clips."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=SERVER_DIR / "config" / "server.toml",
        help="Path to server.toml (default: server/config/server.toml).",
    )
    parser.add_argument(
        "--agent-id",
        help="Restrict cleanup to one agent ID. By default, all agents are included.",
    )
    parser.add_argument(
        "--before",
        type=_parse_timestamp,
        help="Only remove events captured before this UTC timestamp.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete records and files. Without this flag the script is a dry run.",
    )
    parser.add_argument(
        "--reset-all",
        action="store_true",
        help=(
            "Reset all application tables and all media files. Requires --apply; "
            "cannot be combined with --agent-id or --before."
        ),
    )
    parser.add_argument(
        "--reset-runtime", action="store_true",
        help="Clear frames, jobs, events and commands while keeping device registration and zone reference images.",
    )
    return parser.parse_args()


_APPLICATION_TABLES = (
    Household,
    MobileDevice,
    Agent,
    AccessToken,
    AgentStatus,
    MediaAsset,
    CapturedFrame,
    MlJob,
    AgentMlLease,
    FallEvent,
    AgentCommand,
)


def _storage_files(root: Path) -> list[Path]:
    """Return files below the configured media root without touching diagnostics/logs."""
    if not root.exists():
        return []
    if not root.is_dir():
        raise RuntimeError(f"Configured media root is not a directory: {root}")
    return [path for path in root.rglob("*") if path.is_file()]


def _reset_all(settings: ServerSettings, sessions: object, apply: bool) -> None:
    """Clear every application table while retaining the migrated schema itself."""
    with sessions() as session:  # type: ignore[operator]
        counts = {
            model.__tablename__: session.scalar(select(func.count()).select_from(model))
            for model in _APPLICATION_TABLES
        }
    files = _storage_files(settings.storage.root_directory)
    bytes_total = sum(path.stat().st_size for path in files)
    print("Full reset selected (application data only; migrations, logs and diagnostics are kept):")
    print("  " + ", ".join(f"{name}={count}" for name, count in counts.items()))
    print(f"  media_files={len(files)}, media_bytes={bytes_total}")
    if not apply:
        print("Dry run only. Re-run with --reset-all --apply to erase all listed data.")
        return

    # households owns the relational graph through ON DELETE CASCADE;
    # access_tokens has no foreign key and is reset explicitly.  alembic_version
    # is intentionally not included, so the database remains migrated.
    with sessions() as session:  # type: ignore[operator]
        session.execute(text("TRUNCATE TABLE households, access_tokens RESTART IDENTITY CASCADE"))
        session.commit()

    failures: list[str] = []
    for path in files:
        try:
            path.unlink()
        except OSError as error:
            failures.append(f"{path}: {error}")
    for directory in sorted(
        (path for path in settings.storage.root_directory.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        try:
            directory.rmdir()
        except OSError:
            pass  # Non-empty directories or an already removed directory are harmless.
    print("Full reset complete.")
    if failures:
        print("Database tables were cleared, but these media files need manual removal:")
        print("\n".join(f"  {item}" for item in failures))
        raise SystemExit(1)


def _reset_runtime(settings: ServerSettings, sessions: object, apply: bool) -> None:
    """Reset stream history while retaining identity and usable zone references.

    API, worker and agent must be stopped while this operation runs.
    """
    transient = (
        MonitoringAcknowledgement, MonitoringEvent, CameraMonitoringState,
        AgentCommand, FallEvent, MlJob, AgentMlLease,
    )
    reference_frame = or_(
        exists().where(or_(Zone.reference_frame_id == CapturedFrame.id, Zone.reference_media_id == CapturedFrame.media_id)),
        exists().where(ZoneBinding.validated_frame_id == CapturedFrame.id),
        exists().where(or_(ZoneBindingSession.last_observation_json["frame_id"].as_string() == CapturedFrame.id, ZoneBindingSession.last_observation_json["media_id"].as_string() == CapturedFrame.media_id)),
    )
    with sessions() as session:  # type: ignore[operator]
        retained_frames = select(CapturedFrame.media_id).where(reference_frame)
        removable_media = ~or_(
            MediaAsset.id.in_(retained_frames),
            exists().where(Zone.reference_media_id == MediaAsset.id),
            exists().where(ZoneBindingSession.last_observation_json["media_id"].as_string() == MediaAsset.id),
        )
        counts = {model.__tablename__: session.scalar(select(func.count()).select_from(model)) for model in transient}
        counts["captured_frames"] = session.scalar(select(func.count()).select_from(CapturedFrame).where(~reference_frame))
        media = list(session.scalars(select(MediaAsset).where(removable_media)))
        keys = [item.storage_key for item in media]
        counts["media_assets"] = len(media)
        print("Runtime reset: registration, tokens, zones and zone reference images are kept.")
        print("Stop API, worker and agent before applying this reset.")
        print("  " + ", ".join(f"{name}={count}" for name, count in counts.items()))
        if not apply:
            print("Dry run only. Re-run with --reset-runtime --apply.")
            return
        for model in transient:
            session.execute(delete(model))
        session.execute(delete(CapturedFrame).where(~reference_frame))
        session.execute(delete(MediaAsset).where(removable_media))
        session.commit()
    storage = FileSystemMediaStorage(settings.storage.root_directory)
    failures = []
    for key in keys:
        try:
            storage.delete(key)
        except OSError as error:
            failures.append(f"{key}: {error}")
    print("Runtime reset complete; device registration retained.")
    if failures:
        print("Database cleared; these files need manual removal:")
        print("\n".join(failures))
        raise SystemExit(1)


def main() -> None:
    arguments = _arguments()
    if arguments.reset_runtime and (arguments.reset_all or arguments.agent_id or arguments.before):
        raise SystemExit("--reset-runtime cannot be combined with --reset-all, --agent-id or --before")
    if arguments.reset_all and (arguments.agent_id or arguments.before):
        raise SystemExit("--reset-all cannot be combined with --agent-id or --before")
    if arguments.reset_all and not arguments.apply:
        print("WARNING: --reset-all is destructive. This run is a dry run because --apply was not supplied.")
    settings = ServerSettings.from_file(arguments.config)
    engine = create_database_engine(settings.database)
    sessions = create_session_factory(engine)

    try:
        if arguments.reset_runtime:
            _reset_runtime(settings, sessions, arguments.apply)
            return
        if arguments.reset_all:
            _reset_all(settings, sessions, arguments.apply)
            return
        with sessions() as session:
            statement = select(FallEvent).order_by(FallEvent.captured_at)
            if arguments.agent_id:
                statement = statement.where(FallEvent.agent_id == arguments.agent_id)
            if arguments.before:
                statement = statement.where(FallEvent.captured_at < arguments.before)
            events = list(session.scalars(statement))

            event_ids = [event.id for event in events]
            command_statement = select(AgentCommand).where(AgentCommand.event_id.in_(event_ids)) if event_ids else select(AgentCommand).where(False)
            commands = list(session.scalars(command_statement))
            command_ids = [command.id for command in commands]
            media_statement = (
                select(MediaAsset).where(
                    MediaAsset.kind == MediaKind.CLIP,
                    or_(MediaAsset.event_id.in_(event_ids), MediaAsset.command_id.in_(command_ids)),
                )
                if event_ids or command_ids
                else select(MediaAsset).where(False)
            )
            clips = list(session.scalars(media_statement))

            print(
                f"Selected: events={len(events)}, commands={len(commands)}, "
                f"clip_media={len(clips)}"
            )
            for event in events:
                print(f"  event={event.id} agent={event.agent_id} captured_at={event.captured_at.isoformat()}")

            if not arguments.apply:
                print("Dry run only. Re-run with --apply to delete these records and MP4 files.")
                return

            # The command must go first: its event_id is a foreign key.  Clip
            # metadata/files are removed too, while frame JPEG/media is intact.
            clip_keys = [clip.storage_key for clip in clips]
            for command in commands:
                session.delete(command)
            for clip in clips:
                session.delete(clip)
            for event in events:
                session.delete(event)
            session.commit()

        storage = FileSystemMediaStorage(settings.storage.root_directory)
        failed_files: list[str] = []
        for storage_key in clip_keys:
            try:
                storage.delete(storage_key)
            except OSError as error:
                failed_files.append(f"{storage_key}: {error}")
        print("Cleanup complete.")
        if failed_files:
            print("Database records were removed, but these files need manual removal:")
            print("\n".join(f"  {item}" for item in failed_files))
            raise SystemExit(1)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
