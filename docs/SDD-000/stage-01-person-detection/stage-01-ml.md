# Stage 01 ML Specification. Детекция людей

**Статус:** реализовано  
**Версия интерфейса:** 1.0  
**Срез реализации:** 4 сентября 2026 года

## Модель

`UltralyticsYoloPersonDetectionModel` запускает Ultralytics YOLO только для COCO-класса `person` (`class_id = 0`).

| Параметр | Значение по умолчанию |
|---|---|
| `weights` | `yolo26m.pt` |
| `confidence_threshold` | `0.25` |
| `iou_threshold` | `0.45` |
| `image_size` | `640` |
| `device` | `auto` |

`device = auto` выбирает `cuda:0` при доступной CUDA; иначе выбирает `cpu`.

## Вход

```python
FrameInput(
    camera_id: str,
    captured_at: datetime,
    image: numpy.ndarray,
)
```

`image` — BGR-кадр OpenCV из RTSP.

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

`person_present` равен `True`, когда `detections` содержит хотя бы одну рамку. `person_count` равен количеству рамок. `model_version` содержит строку весов.

## JPEG

`JpegEncoder` рисует bbox и confidence на копии кадра. `MlDiagnosticImageWriter` сохраняет JPEG в диагностический каталог. Агент передаёт JPEG и метаданные на backend.

## Motion

`OpenCvFrameDifferenceMotionModel` сравнивает последовательные кадры, игнорирует верхнюю служебную полосу и возвращает `MotionRegion` с bbox и площадью. `MotionJpegEncoder` рисует эти области на отдельном JPEG.

## Проверки

Тесты проверяют параметры вызова YOLO, класс `person`, количество людей, bbox, выбор устройства, motion-области и диагностические JPEG.
