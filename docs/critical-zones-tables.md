# Критические зоны: таблицы

Предложение по хранению для контракта `contracts/openapi/mobile-server.openapi.yaml`
(2.0.0-draft): зоны, привязка зоны и попытки привязки. Миграции нет — это
описание для обсуждения; типы — PostgreSQL, в стиле существующих таблиц
(`VARCHAR(36)` для UUID, `TIMESTAMP WITH TIME ZONE`, `JSON`).

## `zones` — зона на кадре камеры

| Поле | Тип | Зачем |
|---|---|---|
| `id` | `VARCHAR(36)` PK | `zone_id` |
| `agent_id` | `VARCHAR(36)` FK → `agents(id)` ON DELETE CASCADE, индекс | чья камера |
| `camera_id` | `VARCHAR(255)` | камера агента; сверяется с `agents.camera_id` |
| `name` | `VARCHAR(40)` | название, 1–40 символов |
| `polygon_json` | `JSON` | `[[x, y], …]`, 3–12 вершин, доли кадра 0…1 |
| `reference_frame_id` | `VARCHAR(36)` | кадр, на котором рисовали |
| `reference_media_id` | `VARCHAR(36)` | его JPEG — приложение показывает зону поверх него |
| `state` | `VARCHAR(32)` | `draft` / `binding` / `bound` / `needs_rebinding` |
| `version` | `INTEGER` | оптимистическая блокировка `PUT`; растёт при каждом изменении |
| `created_at`, `updated_at` | `TIMESTAMP WITH TIME ZONE` | |

`reference_frame_id` и `reference_media_id` — без внешних ключей: кадры могут
удаляться по сроку хранения, а зона должна это пережить. Лимит зон на камеру
(`zone_limit_reached`) проверяется в сервисе.

## `zone_bindings` — успешная привязка

Запись есть, только пока зона в `bound`. `PUT` с новым контуром или кадром
удаляет её и возвращает зону в `draft`.

| Поле | Тип | Зачем |
|---|---|---|
| `id` | `VARCHAR(36)` PK | `binding_id` |
| `zone_id` | `VARCHAR(36)` FK → `zones(id)` ON DELETE CASCADE, индекс | |
| `zone_version` | `INTEGER` | какую версию контура подтвердили |
| `bound_at` | `TIMESTAMP WITH TIME ZONE` | |
| `validated_frame_id` | `VARCHAR(36)` | кадр, завершивший привязку |
| `accepted_observations` | `INTEGER` | сколько кадров с опорной точкой внутри набралось |
| `evaluator_version` | `VARCHAR(64)` | версия правила опорной точки — чтобы переоценить старые привязки при его смене |

## `zone_binding_sessions` — попытка привязки

Человек стоит в зоне, сервер по свежим проанализированным кадрам ищет его
опорную точку. Незавершённой может быть только одна сессия на зону
(`zone_binding_in_progress`).

| Поле | Тип | Зачем |
|---|---|---|
| `id` | `VARCHAR(36)` PK | `binding_session_id` |
| `zone_id` | `VARCHAR(36)` FK → `zones(id)` ON DELETE CASCADE, индекс | |
| `zone_version` | `INTEGER` | версия, которую пользователь видел при старте |
| `state` | `VARCHAR(32)`, индекс | `waiting_for_frame` / `waiting_for_person` / `collecting` / `bound` / `failed` / `expired` / `cancelled` |
| `started_at`, `expires_at` | `TIMESTAMP WITH TIME ZONE` | окно попытки |
| `required_observations` | `INTEGER` | порог, фиксируется при старте (в API — `progress.required_observations`) |
| `accepted_observations` | `INTEGER` | сколько кадров с точкой внутри уже набрано |
| `last_frame_captured_at` | `TIMESTAMP WITH TIME ZONE` NULL | граница обработанных кадров: кадр не учитывается дважды |
| `last_observation_json` | `JSON` NULL | `ZoneAnchorObservation` из контракта: кадр, точка, `quality`, `in_zone` |
| `saw_frame`, `saw_person`, `saw_support_point` | `BOOLEAN` | что вообще удалось увидеть — по ним выбирается `failure.code` при истечении: `camera_unavailable` → `no_person_detected` → `no_reliable_support_point` → `insufficient_inside_observations` |
| `binding_id` | `VARCHAR(36)` NULL | ссылка на `zone_bindings` после `bound` |
| `failure_code`, `failure_message` | `VARCHAR(64)` / `TEXT` NULL | `ZoneBindingFailure` |
| `finished_at` | `TIMESTAMP WITH TIME ZONE` NULL | когда сессия стала терминальной |

## Связь с существующими таблицами

Новых данных от агента не нужно: опорная точка считается по уже сохранённому
`captured_frames.analysis_json` (`poses[].keypoints` — щиколотки, `people[].bbox_xyxy`)
кадров той же камеры с `captured_at` после `started_at` сессии.
