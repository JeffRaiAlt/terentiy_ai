# CLI-эмулятор мобильного приложения Terentiy

Независимый терминальный клиент для проверки пользовательского HTTP API. Он не
импортирует код `agent/` или `server/`: активация, вход, просмотр агентов и
событий, а также скачивание JPEG/MP4 выполняются только сетевыми запросами.

## Состав подпроекта

| Путь | Назначение |
| --- | --- |
| `src/terentiy_mobile_emulator/` | HTTP-клиент, интерактивная оболочка, конфигурация и локальная сессия |
| `config/mobile.example.toml` | Шаблон адреса сервера, путей и идентификатора устройства |
| `.env.example` | Перечень поддерживаемых переменных окружения |
| `tests/` | Тесты HTTP-клиента, CLI, конфигурации и хранилища сессии |
| `var/` | Локальная сессия, скачанные медиа и логи; создаётся при работе и не хранится в Git |

Машиночитаемый контракт клиента:
[`../contracts/openapi/mobile-server.openapi.yaml`](../contracts/openapi/mobile-server.openapi.yaml).

## Установка и запуск

Требуется Python 3.13 или новее. Из корня репозитория выполните:

```powershell
cd mobile-emulator
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item config\mobile.example.toml config\mobile.toml
$env:TERENTIY_MOBILE_INSTALLATION_CODE = "<код из server/config/installation-codes.toml>"
terentiy-mobile --config config/mobile.toml
```

При необходимости задайте отдельный стабильный ID эмулятора:

```powershell
$env:TERENTIY_MOBILE_DEVICE_ID = "mobile-emulator-01"
```

Эмулятор сам не загружает dotenv-файлы. Передавайте переменные через текущий
процесс PowerShell, IDE или другой launcher; `.env.example` служит только
шаблоном. Все относительные пути в `mobile.toml` вычисляются от каталога
конфигурации.

## Команды

```text
activate [installation-code]  активировать устройство и задать шестизначный PIN
login                         получить новую сессию по сохранённому device ID и PIN
health                        проверить доступность API и PostgreSQL
agents                        показать edge-агентов и их состояние
events [agent-id] [--full]    показать готовые события; --full добавляет исходный ML JSON
download <media-id> [file]    сохранить JPEG или MP4 локально
session                       показать device ID и household ID без bearer token
logout                        удалить локальную сессию
help
quit
```

`activate` берёт installation code из аргумента либо из
`TERENTIY_MOBILE_INSTALLATION_CODE`, после чего интерактивно запрашивает новый
PIN. Повторно активировать тот же `device_id` нельзя: после первого запуска
используйте `login`.

Bearer token и household ID сохраняются в `var/state/mobile-session.json`; PIN
никогда не записывается на диск. `logout` удаляет только этот файл. Скачанные
медиа попадают в `var/downloads`, если каталог не изменён в конфигурации.

В интерактивном режиме недоступность API не завершает оболочку: следующая
команда повторит запрос. Тайм-аут одного запроса задаётся параметром
`server.request_timeout_seconds`.

## Сквозная проверка

1. Запустите API и ML worker из `server/` с действующим кодом в локальном
   `config/installation-codes.toml`.
2. Передайте тот же installation code агенту и эмулятору.
3. Запустите `agent/` и дождитесь успешной активации и heartbeat.
4. В эмуляторе выполните `activate`, затем `agents`.
5. Передайте агенту кадры с падением. Для виртуальной камеры можно поместить
   `fall-04-cam0-rgb.mp4` в настроенный `virtual_camera.directory`.
6. Worker создаст событие только при `fall.detected = true`; после этого агент
   получит команду и загрузит evidence clip.
7. Повторяйте `events`. Пока MP4 не загружен, событие намеренно не видно. Когда
   оно появится, у него уже будут непустые `frame_media_id` и `clip_media_id`.
8. Выполните `download <clip_media_id>`, чтобы сохранить и проверить MP4.

Обычный вывод `events` не содержит keypoints. Полный исходный ML JSON доступен
интерактивной командой `events --full` или `events <agent-id> --full`.

Для одноразовой автоматизации команда передаётся после общих параметров:

```powershell
terentiy-mobile --config config/mobile.toml health
terentiy-mobile --config config/mobile.toml agents
terentiy-mobile --config config/mobile.toml events
```

`activate` и `login` обычно запрашивают PIN интерактивно. Параметр `--pin`
предназначен только для локальных тестов; не передавайте реальный PIN через
общую историю командной строки.

## Тесты

```powershell
cd mobile-emulator
python -m pytest
```
