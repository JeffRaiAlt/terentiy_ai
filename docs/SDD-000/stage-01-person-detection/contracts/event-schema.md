# Contract. Events

Server создаёт событие только при `analysis.fall.detected = true`. Оно хранит
`id`, `agent_id`, `frame_id`, `captured_at`, `status = confirmed`, полный
`analysis` и необязательный `clip_media_id`.

Мобильный клиент читает историю через `GET /api/v1/events` и скачивает готовый
клип через `GET /api/v1/media/{clip_media_id}`. Пока агент ещё не выгрузил MP4,
`clip_media_id` равен `null`; клиент повторяет polling истории. События и media
ограничены household мобильного устройства.
