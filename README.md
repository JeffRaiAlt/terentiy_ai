# Terentiy

Terentiy — система видеонаблюдения с edge-агентом, серверной обработкой и
клиентами для просмотра состояния и событий.

## Структура проекта

```text
RTSP-камера / видео
        │
        ▼
     agent/ ─── кадры и состояние ───► server/
            ◄────── команды API ────────┤
 android-app/ ── draft API (интеграция ожидается) ┄┄┄►├── API
 mobile-emulator/ ─────── HTTP API ─────►├── ML worker
                                         ├── PostgreSQL
                                         └── медиахранилище
```

| Каталог | Назначение | Документация |
| --- | --- | --- |
| `agent/` | Edge-агент камеры: RTSP/виртуальный источник, локальный буфер и обмен с сервером | [agent/README.md](agent/README.md) |
| `server/` | HTTP API, PostgreSQL, медиахранилище и ML worker | [server/README.md](server/README.md) |
| `mobile-emulator/` | Консольный клиент для проверки пользовательских сценариев и API | [mobile-emulator/README.md](mobile-emulator/README.md) |
| `android-app/` | Демонстрационное Android-приложение; согласование с текущим API ещё не выполнено | [android-app/README.md](android-app/README.md) |
| `contracts/openapi/` | Машиночитаемые контракты между компонентами | [контракты](contracts/openapi/) |
| `docs/` | Архитектурные материалы, исследования и описания этапов | [документация](docs/) · [проверки и регрессии](docs/verification/) |

Каждый исполняемый компонент является отдельным подпроектом со своими
зависимостями, конфигурацией, тестами и инструкциями в соответствующем
`README.md`. Общий сценарий локального запуска описан в
[docs/quick-start.md](docs/quick-start.md).

Корневые `run_*.py`, `src/`, `tests/` и `pyproject.toml` относятся к прежнему
монолитному прототипу и не используются актуальными подпроектами.
