# Stage 01 Specification. Локальное наблюдение камеры

**Статус:** реализовано  
**Версия:** 1.0  
**Срез реализации:** 6 сентября 2026 года

## Назначение

Stage 01 читает RTSP одной камеры, локально определяет людей и движение,
передаёт технический статус и последнюю пару JPEG в backend. CLI-эмулятор
мобильного приложения показывает агентов дома и сохраняет эти JPEG локально.

## Архитектура

```text
OpenCvRtspCamera → EdgeAgent → BackendClient → TerentiyService
                       │                         ├── SQLiteServerDaos → SQLite
                       ├── ImagePipeline          └── InMemoryImageStore
                       │   ├── ModelMlAdapter
                       │   ├── MotionDetector
                       │   └── JPEG writers
                       └── AgentStateStore
```

## Активация и доступ

Один код установки соответствует домовладению. Мобильное устройство вызывает
`POST /api/v1/mobile/activate`, задаёт шестизначный PIN и получает mobile bearer
token. При повторном запуске используется `POST /api/v1/mobile/login`.

Агент с тем же заранее заданным кодом вызывает `POST /api/v1/agents/activate` и
сохраняет ответ `agent_id` и `device_token` в `agent.state_path`. Mobile bearer
token видит только агентов своего домовладения; agent token разрешает обновлять
статус и изображение только собственному `agent_id`.

## Обработка кадра

В `EdgeAgent.run()` явно задан сценарий: получить кадр, при наступлении
интервала публикации выполнить motion-детекцию, затем детекцию людей,
закодировать две JPEG, сохранить diagnostics, собрать API payload и отправить
его на backend. Heartbeat идёт по независимому интервалу.

`OpenCvRtspCamera` хранит свежий декодированный кадр; при обрыве агент закрывает
поток и повторяет подключение. Motion не доказывает наличие человека и хранится
отдельным сигналом.

## HTTP-операции

| Операция | Маршрут |
|---|---|
| Health | `GET /health` |
| Активация mobile | `POST /api/v1/mobile/activate` |
| Вход mobile | `POST /api/v1/mobile/login` |
| Активация агента | `POST /api/v1/agents/activate` |
| Список агентов дома | `GET /api/v1/agents` |
| Heartbeat агента | `PUT /api/v1/agents/{agent_id}/status` |
| Пара JPEG от агента | `PUT /api/v1/agents/{agent_id}/latest-image` |
| Пара JPEG mobile-клиенту | `GET /api/v1/agents/{agent_id}/latest-image` |

## Проверки

`run_tests.py` выполняет 24 теста: RTSP-reader, ML, motion, активацию mobile и
агента, heartbeat, backend API, diagnostics и CLI.
