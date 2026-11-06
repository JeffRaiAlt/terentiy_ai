import asyncio
import io
import json
import logging
import tempfile
import unittest
from pathlib import Path

from terentiy_server.diagnostics.frame_context import FrameContextFilter, current_frame_id, frame_context
from terentiy_server.diagnostics.sink import JsonlMlDiagnosticSink


class FrameLoggingTests(unittest.TestCase):
    def test_nested_context_restores_id_even_after_error(self) -> None:
        self.assertIsNone(current_frame_id())
        with frame_context("outer"):
            with self.assertRaises(RuntimeError):
                with frame_context("inner"):
                    self.assertEqual("inner", current_frame_id())
                    raise RuntimeError("failed")
            self.assertEqual("outer", current_frame_id())
        self.assertIsNone(current_frame_id())

    def test_filter_adds_id_and_preserves_explicit_background_id(self) -> None:
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.addFilter(FrameContextFilter())
        handler.setFormatter(logging.Formatter("frame_id=%(frame_id)s | %(message)s"))
        logger = logging.Logger("frame-test", level=logging.INFO)
        logger.addHandler(handler)
        with frame_context("frame-1"):
            logger.info("stage completed")
            logger.info("background", extra={"frame_id": "frame-2"})
        logger.info("global")
        self.assertEqual(["frame_id=frame-1 | stage completed", "frame_id=frame-2 | background", "frame_id=- | global"], stream.getvalue().splitlines())

    def test_jsonl_uses_context_without_overwriting_payload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sink = JsonlMlDiagnosticSink(Path(directory), "worker")
            with frame_context("frame-1"):
                sink.append("stage", {})
                sink.append("stage", {"frame_id": "frame-2"})
            sink.append("startup", {})
            records = [json.loads(line) for path in Path(directory).rglob("*.jsonl") for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual("frame-1", records[0]["frame_id"])
            self.assertEqual("frame-2", records[1]["frame_id"])
            self.assertNotIn("frame_id", records[2])


class ConcurrentFrameLoggingTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_frames_do_not_mix_and_context_reaches_thread(self) -> None:
        async def observe(frame_id):
            with frame_context(frame_id):
                await asyncio.sleep(0)
                return current_frame_id(), await asyncio.to_thread(current_frame_id)
        self.assertEqual([("a", "a"), ("b", "b")], await asyncio.gather(observe("a"), observe("b")))
        self.assertIsNone(current_frame_id())
