"""Invalidate accumulated dwell time when observation continuity is broken."""
from datetime import datetime
from typing import Any

from terentiy_server.application.common import as_utc, utc_iso
from terentiy_server.application.unit_of_work import ServerUnitOfWork


def reset_delays(state: dict[str, Any]) -> None:
    for zone in state.get("zones", {}).values():
        episode = zone.get("episode", {})
        episode.pop("timers", None)
        episode.pop("outside_frames", None)


def interrupt_observations(uow: ServerUnitOfWork, agent_id: str, since: datetime) -> None:
    uow.monitoring.lock_camera(agent_id)
    state = uow.monitoring.camera_state(agent_id)
    since = as_utc(since)
    cutoff = state.get("observation_cutoff_at")
    if cutoff is not None and since < datetime.fromisoformat(cutoff):
        return
    reset_delays(state)
    state["observation_cutoff_at"] = utc_iso(since)
    uow.monitoring.save_camera_state(agent_id, state)
