# Edge-агент Terentiy

Автономный процесс рядом с камерой. Агент читает RTSP-поток или локальные
видеофрагменты, отправляет JPEG-кадры и heartbeat на сервер, хранит кольцевой
видеобуфер и исполняет серверные команды на загрузку MP4.

ML-кода в этом подпроекте нет: Ultralytics, MediaPipe, ONNX Runtime, pose- и
fall detection находятся в `server/` и выполняются отдельным worker.

## Состав подпроекта

| Путь | Назначение |
| --- | --- |
| `src/terentiy_agent/` | Камеры, HTTP-клиент, локальные очереди, видеобуфер и основной цикл агента |
| `config/agent.example.toml` | Полный шаблон конфигурации без секретов |
| `.env.example` | Шаблон переменных с installation code и RTSP URL |
| `tests/` | Модульные тесты конфигурации, расписания, состояния и виртуальной камеры |
| `var/` | Локальное состояние, очередь кадров, видеобуфер и логи; создаётся при работе и не хранится в Git |

## Установка и запуск

Требуется Python 3.13 или новее. Из корня репозитория выполните:

```powershell
cd agent
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item config\agent.example.toml config\agent.toml
Copy-Item .env.example .env.local
```

Для RTSP-камеры задайте в `.env.local` оба секрета:

```dotenv
TERENTIY_INSTALLATION_CODE=<код из server/config/installation-codes.toml>
TERENTIY_RTSP_URL=rtsp://<user>:<password>@<camera-host>:554/<stream>
```

Затем запустите агент:

```powershell
terentiy-agent --config config/agent.toml
```

Агент сначала активируется на сервере. До успешной активации камера, запись
видеобуфера и отправка кадров не запускаются. Полученные `agent_id` и device
token сохраняются в `var/state/identity.json`, поэтому при следующем запуске
повторная активация не нужна.

`config/agent.toml`, `.env.local`, `var/` и выданные токены являются локальными
данными и не должны попадать в Git. Переменные процесса, Docker, systemd или IDE
имеют приоритет над `.env.local`. Все относительные пути из TOML вычисляются от
каталога, в котором находится файл конфигурации.

## Режимы камеры

### RTSP

Для обычной камеры оставьте:

```toml
[camera]
source = "rtsp"
rtsp_url = "${TERENTIY_RTSP_URL:-}"
```

Декодирование выполняется в фоновом потоке. При обрыве или устаревании потока
агент освобождает `VideoCapture` и повторяет подключение через
`camera.reconnect_delay_seconds`.

### Виртуальная камера

Для локальной диагностики переключите источник и укажите каталог фрагментов:

```toml
[camera]
source = "virtual"

[virtual_camera]
directory = "../var/video-fragments"
loop = false
archive_directory = ""
```

Поддерживаются `.avi`, `.m4v`, `.mkv`, `.mov`, `.mp4` и `.webm`. Файлы
обрабатываются по имени и воспроизводятся с записанной в них частотой кадров.

- При `loop = false` агент завершается, когда очередное сканирование каталога
  не находит необработанных фрагментов.
- При `loop = true` пустой каталог считается исправным ожидающим источником:
  агент остаётся запущенным и обрабатывает каждый новый файл один раз.
- `archive_directory` перемещает полностью проигранные файлы из входного
  каталога и тем самым не даёт повторить их после перезапуска агента.

Копируйте большой файл под временным расширением и переименовывайте в
поддерживаемое только после завершения копирования. В режиме virtual RTSP не
открывается, поэтому достаточно задать `TERENTIY_INSTALLATION_CODE`.

Каждый отправленный virtual-кадр отбирается по времени исходного фрагмента, а
не по скорости его декодирования: `frames.upload_interval_seconds` задаёт шаг
по непрерывной шкале MP4. Поэтому повторный прогон одного набора файлов
передаёт на сервер те же позиции ролика. Если server подтвердил падение на
виртуальном `.mp4`, агент загружает этот
исходный файл как доказательство. Для других контейнеров анализ кадров работает,
но загрузка evidence clip завершается ошибкой `unsupported_source_video`, так
как сервер принимает только MP4.

## Локальная надёжность

- JPEG сначала попадает в дисковую FIFO-очередь `frames.spool_directory`.
  Недоступность сервера не останавливает получение кадров; при достижении
  заданных лимитов удаляются самые старые элементы.
- Кольцевой MP4-буфер ограничен временем и объёмом из `[video_buffer]`.
  Завершённые сегменты сохраняются между перезапусками.
- Принятые, но ещё не выполненные команды сохраняются в
  `state.pending_commands_path` и продолжаются после перезапуска.
- Частоты загрузки JPEG, записи видеобуфера, heartbeat и опроса команд задаются
  независимо в секциях `[frames]`, `[video_buffer]`, `[health]` и `[commands]`.

## Контракт с сервером

Каноническая спецификация:
[`../contracts/openapi/terentiy-api.openapi.yaml`](../contracts/openapi/terentiy-api.openapi.yaml).
Все защищённые запросы используют `Authorization: Bearer <device_token>`.

| Запрос | Назначение |
| --- | --- |
| `POST /api/v1/agents/activate` | Активировать агент и получить `agent_id` с device token |
| `PUT /api/v1/agents/{agent_id}/status` | Передать heartbeat и состояние камеры |
| `POST /api/v1/agents/{agent_id}/frames` | Передать metadata и JPEG как `multipart/form-data` |
| `GET /api/v1/agents/{agent_id}/commands?limit=N` | Получить ожидающие команды |
| `POST /api/v1/agents/{agent_id}/commands/{command_id}/ack` | Подтвердить успешное или ошибочное выполнение команды |
| `POST /api/v1/agents/{agent_id}/clips` | Передать metadata и MP4 как `multipart/form-data` |

`frame_id` и `command_id` служат ключами идемпотентности. Поддерживается одна
команда — `upload_clip`:

```json
{
  "id": "UUID",
  "type": "upload_clip",
  "payload": {
    "event_id": "UUID",
    "captured_at": "2026-09-20T12:34:56.789Z",
    "before_seconds": 15,
    "after_seconds": 15
  }
}
```

Для RTSP агент ждёт окончания запрошенного интервала, собирает MP4 из
кольцевого буфера, загружает его и только затем подтверждает команду. Если
интервал уже вытеснен или имеет разрыв, команда завершается с
`clip_unavailable`.

## Тесты

```powershell
cd agent
python -m pytest
```
