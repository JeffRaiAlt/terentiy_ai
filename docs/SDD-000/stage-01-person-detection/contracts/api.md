# Contract. Stage 01 Backend API

**Статус:** реализовано  
**Версия:** 1.0

Машиночитаемая OpenAPI-спецификация mobile ↔ server: [mobile-server.openapi.yaml](mobile-server.openapi.yaml).

## Авторизация

Защищённые маршруты принимают `Authorization: Bearer <token>`.

| Principal | Как выдаётся token | Доступ |
|---|---|---|
| Mobile | Активация устройства или вход по PIN. | Агенты и изображения только своего household. |
| Agent | Активация агента по коду установки. | Только свой status, кадры, команды и клипы. |

## Маршруты

| Метод и путь | Действие |
|---|---|
| `GET /health` | Проверка доступности сервера. |
| `POST /api/v1/mobile/activate` | Активировать mobile по коду установки, `device_id` и PIN. |
| `POST /api/v1/mobile/login` | Получить новый mobile token по `device_id` и PIN. |
| `POST /api/v1/agents/activate` | Активировать агента по коду установки. |
| `GET /api/v1/agents` | Получить агентов household и последние статусы. |
| `PUT /api/v1/agents/{agent_id}/status` | Сохранить heartbeat собственного агента. |
| `POST /api/v1/agents/{agent_id}/frames` | Принять JPEG и поставить ML-задачу в очередь. |
| `GET /api/v1/agents/{agent_id}/commands` | Получить команду выгрузки клипа после подтверждённого падения. |
| `POST /api/v1/agents/{agent_id}/clips` | Загрузить MP4 по команде. |
| `POST /api/v1/agents/{agent_id}/commands/{command_id}/ack` | Подтвердить выполнение команды. |
| `GET /api/v1/events` | Получить подтверждённые события падения своего household. |
| `GET /api/v1/media/{media_id}` | Скачать авторизованный MP4-клип события. |

## Status payload

```json
{
  "reported_at": "2026-09-06T10:42:20Z",
  "agent_online": true,
  "camera_connected": true,
  "stream_active": true,
  "ml_ready": true,
  "queue_size": 0,
  "software_version": "0.1.0",
  "model_version": "yolo26m.pt",
  "last_frame_at": "2026-09-06T10:42:19Z"
}
```

## Ошибки

Ошибки прикладного сервиса возвращаются в формате:

```json
{"code": "unauthorized", "message": "Valid bearer token required"}
```
