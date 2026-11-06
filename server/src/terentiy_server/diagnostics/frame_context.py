"""Per-frame log correlation, isolated between concurrent tasks and threads."""
import logging
from contextlib import contextmanager
from contextvars import ContextVar

_FRAME_ID: ContextVar[str | None] = ContextVar("frame_id", default=None)


@contextmanager
def frame_context(frame_id: str):
    token = _FRAME_ID.set(frame_id)
    try:
        yield
    finally:
        _FRAME_ID.reset(token)


def current_frame_id() -> str | None:
    return _FRAME_ID.get()


class FrameContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "frame_id"):
            record.frame_id = current_frame_id() or "-"
        return True
