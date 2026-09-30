from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from terentiy_agent.media import FrameOutbox
from terentiy_agent.state import AgentIdentity, AgentIdentityStore, PendingClipCommand, PendingClipCommandStore


class StateTests(unittest.TestCase):
    def test_identity_and_pending_commands_survive_reload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity_store = AgentIdentityStore(root / "state" / "identity.json")
            identity_store.save(AgentIdentity("agent-1", "token-1"))
            self.assertEqual("agent-1", identity_store.load().agent_id)

            command_store = PendingClipCommandStore(root / "state" / "commands.json")
            pending = PendingClipCommand("command-1", "event-1", "2026-09-20T10:00:00Z", 15, 15)
            command_store.save([pending])
            self.assertEqual([pending], command_store.load())


class FrameOutboxTests(unittest.TestCase):
    def test_retries_oldest_frame_and_removes_only_after_success(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            outbox = FrameOutbox(Path(directory), max_pending_frames=3, max_size_mb=1)
            metadata = {"frame_id": "00000000-0000-0000-0000-000000000001", "captured_at": "now"}
            outbox.enqueue(metadata, b"jpeg")
            delivered: list[str] = []

            count = outbox.flush(
                lambda item, content: delivered.append(f"{item['frame_id']}:{content.decode()}"),
                maximum=1,
            )
            self.assertEqual(1, count)
            self.assertEqual(["00000000-0000-0000-0000-000000000001:jpeg"], delivered)
            self.assertEqual(0, outbox.pending_count())

    def test_preserves_frame_when_upload_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            outbox = FrameOutbox(Path(directory), max_pending_frames=3, max_size_mb=1)
            outbox.enqueue(
                {"frame_id": "00000000-0000-0000-0000-000000000001"}, b"jpeg"
            )
            self.assertEqual(0, outbox.flush(lambda _item, _content: (_ for _ in ()).throw(RuntimeError("offline")), maximum=1))
            self.assertEqual(1, outbox.pending_count())
