"""Единый словарь доменных статусов и типов, хранимых сервером и API.

PostgreSQL намеренно хранит значения в ``VARCHAR``: это не требует миграции при
добавлении значения. ``StrEnum`` всё равно даёт коду единый источник истины и
совместим со старыми строками БД, SQLAlchemy-сравнениями и JSON-сериализацией.
"""

from __future__ import annotations

from enum import StrEnum


class PrincipalType(StrEnum):
    """Вид владельца bearer token и набор разрешённых endpoint-ов."""
    MOBILE = "mobile"
    AGENT = "agent"


class MediaKind(StrEnum):
    """Неизменяемый тип файла в media storage."""
    FRAME = "frame"
    CLIP = "clip"


class MlJobStatus(StrEnum):
    """Жизненный цикл одной очередной обработки кадра."""
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class FallEventStatus(StrEnum):
    """Прикладной статус подтверждённого падения."""
    CONFIRMED = "confirmed"


class EventType(StrEnum):
    """Тип события в общей мобильной ленте."""
    POSSIBLE_FALL = "possible_fall"
    ZONE_ENTERED = "zone_entered"
    ZONE_DWELL = "zone_dwell"
    ZONE_ABSENCE = "zone_absence"
    ZONE_MISSED_WINDOW = "zone_missed_window"
    ZONE_NO_VISIT = "zone_no_visit"
    # Условие «не посетил» не удалось проверить: камера часть времени молчала.
    ZONE_UNVERIFIED = "zone_unverified"


class ZoneTriggerType(StrEnum):
    """Условие, при котором критическая зона формирует событие."""
    INSTANT = "instant"
    DWELL = "dwell"
    ABSENCE = "absence"
    # Ни разу не зашёл в зону за время расписания (окно «с __ до __»).
    MISSED_WINDOW = "missed_window"
    # Ни разу не зашёл в зону за N дней (скользящий период).
    NO_VISIT = "no_visit"


class ZoneTemplate(StrEnum):
    """Шаблон зоны из мобильного приложения; на логику сервера не влияет."""
    WINDOW = "window"
    DOOR = "door"
    STOVE = "stove"
    BATHROOM = "bathroom"
    BED = "bed"
    CUSTOM = "custom"


ZONE_EVENT_TYPES: dict[ZoneTriggerType, EventType] = {
    ZoneTriggerType.INSTANT: EventType.ZONE_ENTERED,
    ZoneTriggerType.DWELL: EventType.ZONE_DWELL,
    ZoneTriggerType.ABSENCE: EventType.ZONE_ABSENCE,
    ZoneTriggerType.MISSED_WINDOW: EventType.ZONE_MISSED_WINDOW,
    ZoneTriggerType.NO_VISIT: EventType.ZONE_NO_VISIT,
}


class AgentCommandType(StrEnum):
    """Действие, которое server просит выполнить edge-агента."""
    UPLOAD_CLIP = "upload_clip"


class AgentCommandStatus(StrEnum):
    """Жизненный цикл команды от создания до terminal ACK."""
    PENDING = "pending"
    DELIVERED = "delivered"
    COMPLETED = "completed"
    FAILED = "failed"


# Terminal-команду нельзя «переоткрыть»: повтор того же ACK идемпотентен,
# а попытка заменить terminal-результат должна быть отклонена сервисом.
COMMAND_TERMINAL_STATUSES = frozenset({AgentCommandStatus.COMPLETED, AgentCommandStatus.FAILED})
COMMAND_TRANSITIONS: dict[AgentCommandStatus, frozenset[AgentCommandStatus]] = {
    AgentCommandStatus.PENDING: frozenset({AgentCommandStatus.DELIVERED, *COMMAND_TERMINAL_STATUSES}),
    AgentCommandStatus.DELIVERED: COMMAND_TERMINAL_STATUSES,
    AgentCommandStatus.COMPLETED: frozenset(),
    AgentCommandStatus.FAILED: frozenset(),
}


def command_status(value: str | AgentCommandStatus) -> AgentCommandStatus:
    """Превратить строку БД/API в enum и отвергнуть неизвестный статус."""
    return AgentCommandStatus(value)


def can_transition_command(
    current: str | AgentCommandStatus,
    target: AgentCommandStatus,
) -> bool:
    """Проверить переход по единой таблице, не меняя entity."""
    return target in COMMAND_TRANSITIONS[command_status(current)]


class FallDecisionStatus(StrEnum):
    """Технический итог rules для ``analysis_json``; это не статус FallEvent."""
    CANDIDATE = "candidate"
    COOLDOWN = "cooldown"
    FALL_CONFIRMED = "fall_confirmed"
    NOT_CANDIDATE = "not_candidate"


class PersonProvider(StrEnum):
    """Поддерживаемые реализации детектора людей."""
    ULTRALYTICS = "ultralytics"
    RTMDET = "rtmdet"


class PoseProvider(StrEnum):
    """Поддерживаемые реализации pose-инференса с общим output-контрактом."""
    ULTRALYTICS = "ultralytics"
    MEDIAPIPE = "mediapipe"
    ONNX_RTMPOSE = "onnx_rtmpose"


class OnnxPersonDetector(StrEnum):
    """Формат person-detector, используемого внутри ONNX RTMPose pipeline."""
    YOLO = "yolo"
    RTMDET = "rtmdet"
