# Contract. Latest Analysis Image Pair

**Статус:** реализовано  
**Версия:** 1.1

## Загрузка

```text
PUT /api/v1/agents/{agent_id}/latest-image
Authorization: Bearer <agent device token>
```

Agent может публиковать только изображение с собственным `agent_id`.

```json
{
  "captured_at": "2026-09-06T10:42:18Z",
  "model_name": "ultralytics-yolo-person-detector",
  "model_version": "yolo26m.pt",
  "detection": {
    "person_present": true,
    "person_count": 1,
    "max_confidence": 0.91,
    "inference_time_ms": 42.5
  },
  "content_base64": "YOLO JPEG",
  "motion": {
    "success": true,
    "background_ready": true,
    "motion_present": true,
    "region_count": 1,
    "changed_area_ratio": 0.0123,
    "processing_time_ms": 5.2,
    "error_code": null
  },
  "motion_content_base64": "motion JPEG"
}
```

Backend проверяет корректность Base64 и заменяет предыдущую пару этого агента в
памяти. Ограничение размера JPEG на сервере Stage 01 не реализовано.

## Чтение

```text
GET /api/v1/agents/{agent_id}/latest-image
Authorization: Bearer <mobile token>
```

Backend разрешает чтение только mobile-клиенту из household, которому принадлежит
агент. Ответ содержит `agent_id`, `captured_at`, `model_name`, `model_version`,
`detection`, `motion`, `content_base64`, `motion_content_base64` и
`media_type = image/jpeg`.
