# Contract. ML Person Detection Interface

**Статус:** реализовано  
**Версия:** 1.0

## Вход

```python
FrameInput(
    camera_id: str,
    captured_at: datetime,
    image: numpy.ndarray,
)
```

## Выход

```python
PersonDetectionResult(
    success: bool,
    person_present: bool,
    detections: list[PersonDetection],
    inference_time_ms: float,
    model_name: str,
    model_version: str,
    error_code: str | None,
)

PersonDetection(
    bbox_xyxy: tuple[float, float, float, float],
    confidence: float,
)
```

## Поля

| Поле | Значение |
|---|---|
| `person_present` | `bool(detections)`. |
| `person_count` | `len(detections)`. |
| `bbox_xyxy` | Координаты исходного кадра. |
| `confidence` | Уверенность YOLO. |
| `inference_time_ms` | Время вызова модели. |
| `error_code` | `ml_disabled` или `inference_failed`. |
