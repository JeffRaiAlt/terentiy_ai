# ТЗ: Android UI для демо «Терентий»

## Назначение и ограничения

Демо показывает активацию телефона, состояние агента, подтверждённое падение и
30-секундный клип. Событие создаёт worker только при
`analysis.fall.detected = true`; mobile показывает только `status: confirmed`.

- Android Emulator использует `http://10.0.2.2:8080`; terminal emulator на
  host — `http://127.0.0.1:8080`.
- Push, background work и управление наблюдением в текущем API отсутствуют.
- Открытое приложение опрашивает `GET /api/v1/events` каждые 5 секунд.

## Экраны и API

| Экран | Данные | Действие |
| --- | --- | --- |
| Активация | code, device ID, PIN | `POST /api/v1/mobile/activate` |
| Вход | device ID, PIN | `POST /api/v1/mobile/login` |
| Главный | name, online, camera_connected, stream_active, last_frame_at | `GET /api/v1/agents` |
| История | captured_at, agent_id, status, analysis.fall, clip_media_id | `GET /api/v1/events` |
| Доказательство | clip_media_id | `GET /api/v1/media/{clip_media_id}` |

Активация передаёт `{ "installation_code": "...", "device_id":
"android-emulator-demo", "pin": "123456" }`. Вход передаёт `device_id` и
`pin`. Все последующие запросы используют `Authorization: Bearer <access_token>`.

`clip_media_id` будет `null`, пока агент не выполнит команду `upload_clip`.
Кнопка видео в это время отключена; UI продолжает polling. Текущий API не
отдаёт отдельный `image_media_id`: JPEG доказательства доступен в server
ML-отчёте, а не в mobile UI.

## Последовательный алгоритм проверки демо

1. В `server/config/server.toml` проверить существование `ml.person.weights`,
   `ml.pose.weights` и значение `top_down_crop_margin_ratio = 0.20`.
2. Запустить PostgreSQL, migrate, API и worker. `GET /health` должен вернуть
   `{ "status": "ok", "database": "ok" }`.
3. Запустить agent с virtual camera и фрагментом `fall-04-cam0-rgb.mp4`; дождаться
   heartbeat.
4. Активировать mobile тем же installation code и PIN.
5. Выполнить `GET /api/v1/agents` (или `terentiy-mobile agents`): ожидать
   `online: true`, `camera_connected: true`, `stream_active: true`.
6. Дождаться обработки `fall-04`. В `server/var/ml-diagnostic-report.html`
   ожидать pose-кандидаты, правила отбора и минимум один `fall_confirmed`.
7. Выполнять `GET /api/v1/events` каждые 5 секунд (или `terentiy-mobile events`),
   пока не появится `status: confirmed` и `analysis.fall.detected: true`.
8. Продолжать polling до непустого `clip_media_id`: это подтверждает доставку
   команды агенту, upload MP4 и связывание клипа с событием.
9. Скачать `GET /api/v1/media/{clip_media_id}` (или `terentiy-mobile download
   <clip_media_id>`), проверить `Content-Type: video/mp4` и воспроизвести MP4.
10. Выполнить `logout`: local token удаляется, PIN не сохраняется. Повторный
    login тем же device ID и PIN восстанавливает доступ.

Связанный сценарий экранов: [android-ui-storyboard.md](android-ui-storyboard.md).
