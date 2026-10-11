# Contract. Critical Zones

**Статус:** реализовано на сервере
**Версия:** 1.2
**Владелец контракта:** terentiy_ai
**Машиночитаемый контракт:** `contracts/openapi/mobile-server.openapi.yaml` 1.1.0

## 1. Операции

| Операция | Маршрут | Доступ |
|---|---|---|
| Текущий кадр для разметки | `GET /api/v1/agents/{agent_id}/current-frame` | mobile token своего домовладения |
| Список зон агента | `GET /api/v1/agents/{agent_id}/zones` | mobile token |
| Создать зону, можно сразу с условиями | `POST /api/v1/agents/{agent_id}/zones` | mobile token |
| Изменить место и, если передан `rules`, список условий | `PUT /api/v1/agents/{agent_id}/zones/{zone_id}` | mobile token |
| Часовой пояс дома | `PUT /api/v1/agents/{agent_id}/zone-settings` | mobile token |
| Удалить зону вместе с условиями | `DELETE /api/v1/agents/{agent_id}/zones/{zone_id}` | mobile token |
| Добавить условие к зоне | `POST /api/v1/agents/{agent_id}/zones/{zone_id}/rules` | mobile token |
| Изменить условие | `PUT /api/v1/agents/{agent_id}/zones/{zone_id}/rules/{rule_id}` | mobile token |
| Удалить условие | `DELETE /api/v1/agents/{agent_id}/zones/{zone_id}/rules/{rule_id}` | mobile token |
| Лента событий | `GET /api/v1/events` | mobile token |

Зона — место, у места до 5 условий. Место и условия меняются раздельно.
Агент другого домовладения неотличим от несуществующего: ответ `404 agent_not_found`.

## 2. Текущий кадр

Возвращает последний кадр, принятый от агента через
`POST /api/v1/agents/{agent_id}/frames`. На нём пользователь рисует зону.

```text
GET /api/v1/agents/{agent_id}/current-frame
Authorization: Bearer <mobile token>
```

```json
{
  "frame_id": "uuid",
  "media_id": "uuid",
  "captured_at": "2026-10-07T17:39:58Z",
  "width": 1280,
  "height": 720
}
```

JPEG загружается через существующий `GET /api/v1/media/{media_id}`. Если кадров
не было дольше `server.agent_offline_after_seconds` (по умолчанию 30 секунд),
ответ `404` с кодом `camera_unavailable`, и приложение
показывает «Камера сейчас недоступна, попробуйте позже». Кадр, на котором
нарисована зона, связан с ней через `reference_media_id`.

## 3. Список зон

```text
GET /api/v1/agents/{agent_id}/zones
Authorization: Bearer <mobile token>
```

```json
{
  "zones_version": 7,
  "timezone": "Europe/Moscow",
  "timezone_configured": true,
  "items": [
    {
      "zone_id": "uuid",
      "agent_id": "uuid",
      "camera_id": "camera-01",
      "name": "Плита",
      "template": "stove",
      "polygon": [[0.12, 0.55], [0.31, 0.52], [0.33, 0.80], [0.10, 0.83]],
      "reference_media_id": "uuid",
      "last_visit_at": "2026-10-07T17:35:12Z",
      "version": 3,
      "rules": [
        { "rule_id": "uuid", "trigger": { "type": "instant" }, "schedule": null, "version": 1 },
        { "rule_id": "uuid", "trigger": { "type": "dwell", "seconds": 7200 }, "schedule": { "days": [1, 2, 3, 4, 5] }, "version": 1 },
        { "rule_id": "uuid", "trigger": { "type": "missed_window" }, "schedule": { "from": "08:00", "to": "10:00", "days": [1, 2, 3, 4, 5, 6, 7] }, "version": 1 },
        { "rule_id": "uuid", "trigger": { "type": "no_visit", "seconds": 259200 }, "schedule": null, "version": 1 }
      ],
      "created_at": "2026-10-07T17:30:00Z",
      "updated_at": "2026-10-07T17:40:00Z"
    }
  ]
}
```

## 4. Зона и её условия

Создание зоны — сразу с условиями (`rules` можно не передавать или передать
пустым списком и добавить условия позже):

```text
POST /api/v1/agents/{agent_id}/zones
```

```json
{
  "name": "Кровать",
  "template": "bed",
  "polygon": [[0.55, 0.60], [0.92, 0.58], [0.95, 0.90], [0.52, 0.93]],
  "reference_frame_id": "uuid",
  "rules": [
    { "trigger": { "type": "instant" }, "schedule": { "from": "23:00", "to": "07:00" } },
    { "trigger": { "type": "absence", "seconds": 1200 } }
  ]
}
```

Условие:

| `trigger.type` | `trigger.seconds` | `schedule` |
|---|---|---|
| `instant` | нет | необязательно |
| `dwell`, `absence` | 10–14 400 (до 4 часов) | необязательно |
| `missed_window` | нет | обязательно; каждый интервал — окно, в которое человек должен зайти |
| `no_visit` | целые сутки, 86 400–2 592 000 (1–30 дней) | `null` |

`schedule`: `days` — ISO-номера дней недели 1–7 (по умолчанию все), `from` и
`to` в формате `HH:MM` задаются вместе (без них — весь день). Часы считаются по
времени дома — часовому поясу агента (`timezone` в списке зон); присланный в
`schedule` пояс сервер не хранит. Визитом считается пребывание в зоне не меньше
20 секунд; начало последнего визита сервер отдаёт в `last_visit_at` зоны.

Часовой пояс дома задаётся отдельно и действует на все условия агента:

```text
PUT /api/v1/agents/{agent_id}/zone-settings
{ "timezone": "Europe/Moscow" }
```

Пока его не задавали, `timezone_configured = false` и сервер использует
`zones.default_timezone` из конфигурации. Приложение задаёт пояс телефона при
сохранении первой зоны и предлагает сменить его, если пояс телефона другой.

`reference_frame_id` — кадр из `GET /api/v1/agents/{agent_id}/current-frame`, на
котором рисовалась зона. Сервер сохраняет его JPEG как `reference_media_id`.

Изменение зоны — `PUT .../zones/{zone_id}` с полями `name`, `template`,
`polygon`, необязательным `reference_frame_id` (не передан — кадр прежний) и
обязательным `version`. Без `rules` условия не меняются. С `rules` это итоговый
список условий, и сервер применяет его в той же транзакции, что и место:
условие с `rule_id` остаётся (и меняется, если отличается), без `rule_id` —
создаётся, условия зоны, которых в списке нет, удаляются. Либо сохраняется
всё, либо ничего. Так сохраняет зону редактор приложения.

```json
{
  "name": "Кухня", "polygon": [[0.1, 0.5], [0.3, 0.5], [0.3, 0.8]], "version": 3,
  "rules": [
    { "rule_id": "uuid", "trigger": { "type": "instant" } },
    { "trigger": { "type": "no_visit", "seconds": 86400 } }
  ]
}
```

`DELETE` удаляет зону вместе с условиями мягко: прошлые события остаются в
ленте.

Новое условие к существующей зоне:

```text
POST /api/v1/agents/{agent_id}/zones/{zone_id}/rules
```

```json
{ "trigger": { "type": "dwell", "seconds": 600 }, "schedule": null }
```

`PUT .../rules/{rule_id}` принимает те же поля и обязательный `version`
условия; изменённое условие проверяется заново. `DELETE .../rules/{rule_id}`
удаляет одно условие. Выключателя у условия нет: ненужное условие удаляется.

Ошибки возвращаются в общем формате сервера `{"code": "...", "message": "..."}`.

| Код | `code` | Когда |
|---|---|---|
| `201` / `200` | — | Создано / изменено, в теле — зона или условие с новым `version`. |
| `204` | — | Удалено. |
| `404` | `agent_not_found` | Агент не найден или принадлежит другому домовладению. |
| `404` | `zone_not_found`, `zone_rule_not_found` | Зона или условие не найдены либо удалены. |
| `409` | `zone_version_conflict`, `zone_rule_version_conflict` | `version` не совпадает с текущей: приложение перечитывает список зон. |
| `422` | `invalid_zone` | Нарушены правила места: `name`, `template`, `polygon`, `reference_frame_id`, `version`; поле названо в `message`. |
| `422` | `invalid_zone_rule` | Нарушены правила условия: `trigger`, `schedule`, `rules`, неизвестный `rule_id`. |
| `422` | `invalid_zone_settings` | `timezone` — не IANA-зона. |
| `422` | `zone_limit_reached` | У агента уже 10 зон. |
| `422` | `zone_rule_limit_reached` | У зоны уже 5 условий. |

## 5. Zone-события в ленте

`GET /api/v1/events` возвращает события всех типов от новых к старым. У каждого
события есть поля `event_type` и `zone` (у падения `zone = null`); схема в
OpenAPI называется `Event`.

```json
{
  "id": "uuid",
  "agent_id": "uuid",
  "event_type": "zone_dwell",
  "captured_at": "2026-10-07T18:12:05Z",
  "status": "confirmed",
  "frame_id": "uuid",
  "frame_media_id": "uuid",
  "clip_media_id": null,
  "zone": {
    "zone_id": "uuid",
    "rule_id": "uuid",
    "name": "Плита",
    "polygon": [[0.12, 0.55], [0.31, 0.52], [0.33, 0.80], [0.10, 0.83]],
    "trigger": { "type": "dwell", "seconds": 600 },
    "schedule": null,
    "occupied_since": "2026-10-07T18:02:05Z",
    "left_at": null,
    "period_start": null,
    "period_end": null
  },
  "analysis": {},
  "created_at": "2026-10-07T18:12:06Z"
}
```

| `event_type` | Когда формируется | `zone` |
|---|---|---|
| `possible_fall` | Как сейчас. | `null` |
| `zone_entered` | Вход в зону `instant`. | заполнено |
| `zone_dwell` | Пребывание в зоне `dwell` дольше `seconds`. | заполнено, `occupied_since` |
| `zone_absence` | Отсутствие в зоне `absence` дольше `seconds`. | заполнено, `left_at` |
| `zone_missed_window` | Окно `missed_window` закончилось без визита. | заполнено, `period_start`/`period_end` — окно |
| `zone_no_visit` | В зону `no_visit` не заходили `seconds`. | заполнено, `period_start`/`period_end` — период |
| `zone_unverified` | Окно или период закончились, но камера подолгу не присылала кадры — проверить не удалось. | заполнено, `period_start`/`period_end`; `analysis.uncovered_seconds` |

- `zone` — снимок зоны и сработавшего условия (`rule_id`, `trigger`) на момент
  события; переименование или удаление зоны его не меняет.
- `clip_media_id` у zone-событий всегда `null`: доказательство — кадр
  `frame_media_id`. Падение, как и раньше, появляется в ленте только после
  загрузки клипа.
- Необязательный фильтр `?event_type=zone_dwell`; неизвестное значение — `422`.
- `analysis` — техническая диагностика, на экран не выводится.
- События зон хранятся 30 дней (`zones.event_retention_days`). Если кадр
  события удалён раньше, `frame_id` и `frame_media_id` равны `null`, а снимок
  зоны остаётся.

## 6. Синхронизация с edge-агентом

Пока не реализовано: сейчас зоны считает серверный worker. После переезда
инференса на агента сервер будет ставить агенту команду при каждом изменении
зон:

```json
{
  "command_id": "uuid",
  "type": "zones_updated",
  "payload": { "zones_version": 7, "items": [] }
}
```

`items` — полный список зон агента с условиями, без `reference_media_id`, и
часовой пояс дома. Агент применяет список целиком и подтверждает команду
через `POST /api/v1/agents/{agent_id}/commands/{command_id}/ack`.
