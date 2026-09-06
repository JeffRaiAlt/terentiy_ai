# Stage 01 Backend Specification

**Статус:** реализовано  
**Версия:** 1.0  
**Срез реализации:** 6 сентября 2026 года

## Компоненты

```text
FastAPI HTTP adapter → TerentiyService
                           ├── SQLiteServerDaos → SQLite
                           ├── InstallationCodeRegistry
                           └── InMemoryImageStore
```

`create_http_app(service)` получает готовый `TerentiyService` через dependency
injection. `HTTPBearer` извлекает bearer credentials; `ServiceError` единообразно
преобразуется в JSON `{ "code", "message" }` глобальным обработчиком FastAPI.

## SQLite

| Таблица | Данные |
|---|---|
| `households` | Домовладения, определённые кодами установки. |
| `mobile_devices` | ID устройства, household и PBKDF2-хеш PIN. |
| `access_tokens` | SHA-256-хеши mobile и agent bearer tokens. |
| `agents` | Агенты дома, camera ID и версия ПО. |
| `device_status` | Последний heartbeat агента. |

`SQLiteServerDaos` собирает DAO одной БД и предоставляет общую транзакцию. При
активации агента создание `agents` и `access_tokens` выполняется атомарно.

## Сценарии

1. Код установки сопоставляется с household из отдельного реестра TOML.
2. Mobile активируется по коду и PIN либо входит по сохранённому PIN.
3. Агент активируется тем же кодом и получает `agent_id` с `device_token`.
4. Mobile token даёт доступ только к агентам своего household.
5. Agent token разрешает изменять только собственный status и latest image.

## Последняя пара JPEG

`save_latest_image()` проверяет Base64 person и motion JPEG и заменяет последнюю
пару данного агента в `InMemoryImageStore`. `get_latest_image()` сначала
проверяет принадлежность агента household мобильного клиента.
