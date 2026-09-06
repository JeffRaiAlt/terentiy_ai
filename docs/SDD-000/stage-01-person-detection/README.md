# Stage 01. Локальное наблюдение камеры

**Статус:** реализовано  
**Срез реализации:** 6 сентября 2026 года

## Контур

```text
RTSP-камера → EdgeAgent → backend + SQLite → CLI-эмулятор
                  │              │
          YOLO + motion     последняя пара JPEG в RAM
```

| Компонент | Функция |
|---|---|
| Камера | RTSP через OpenCV/FFmpeg; агент использует свежий декодированный кадр. |
| Агент | Активация по коду установки, heartbeat, YOLO, motion-анализ и публикация пары JPEG. |
| Backend | Активация mobile и агента, bearer-аутентификация, статусы и последняя пара JPEG. |
| CLI | Активация mobile по коду установки, вход по PIN, просмотр статуса и сохранение JPEG. |

## Запуск

Каждый компонент читает свой файл: `config/server.toml`, `config/agent.toml` или
`config/mobile.toml`. Шаблоны без секретов лежат рядом как `*.example.toml`.

```text
run_db_provision.py
run_server.py
run_agent.py
run_mobile.py
```

Команды CLI:

```text
activate <код установки>
login
status
image [имя]
help
quit
```

## Проверка

```text
.venv\Scripts\python.exe run_tests.py
```
