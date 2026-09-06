# Stage 01 Infrastructure Specification

**Статус:** реализовано  
**Версия:** 1.0  
**Срез реализации:** 6 сентября 2026 года

## Среда

```text
IP-камера ── RTSP ── edge-ноутбук ── HTTP/JSON ── backend + SQLite ── CLI
```

Backend по умолчанию слушает `127.0.0.1:8080`.

## Точки запуска

```text
run_db_provision.py
run_server.py
run_agent.py
run_mobile.py
run_tests.py
```

После editable-установки пакет предоставляет `terentiy-db-provision`,
`terentiy-server`, `terentiy-agent` и `terentiy-mobile`.

## Конфигурация

Каждый компонент читает отдельный файл, а не общий `config.toml`.

| Файл | Разделы |
|---|---|
| `config/server.toml` | `[server]`, `[logging]` |
| `config/agent.toml` | `[agent]`, `[agent.camera]`, `[agent.ml]`, `[agent.motion]`, `[logging]` |
| `config/mobile.toml` | `[mobile]`, `[logging]` |

Локальные файлы исключены из Git; шаблоны `config/*.example.toml` можно безопасно
версировать. Значения поддерживают `${NAME}` и `${NAME:-default}`. Пути из
конфигурации нормализуются относительно файла TOML.

## Файлы

| Путь | Данные |
|---|---|
| `var/server.db` | SQLite backend. |
| `var/agent-state.json` | ID и device token агента. |
| `var/ml-diagnostics` | Person и motion JPEG агента. |
| `var/mobile-images` | JPEG, сохранённые CLI. |
| `var/logs/mobile.log` | Лог CLI. |
