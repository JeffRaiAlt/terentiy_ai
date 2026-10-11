# Сервер Terentiy

Автономный backend проекта Terentiy. API принимает данные от edge-агентов и
мобильного клиента, хранит метаданные в PostgreSQL и медиафайлы на диске.
Отдельный worker обрабатывает ML-задачи; после подтверждённого падения он
создаёт для агента команду `upload_clip`. Модель не загружается и не запускается
в процессе API.

## Состав подпроекта

| Путь | Назначение |
| --- | --- |
| `src/terentiy_server/` | HTTP API, прикладные сервисы, PostgreSQL persistence, ML pipeline и worker |
| `config/server.example.toml` | Шаблон общей конфигурации API и worker |
| `config/installation-codes.example.toml` | Шаблон локального реестра installation codes |
| `config/fall-rules.toml` | Правила отбора и подтверждения падения |
| `migrations/` | Ревизии Alembic и версионированный PostgreSQL SQL |
| `models/` | Локальные ML-веса; содержимое каталога не хранится в Git |
| `tests/` | Тесты API, persistence, конфигурации и правил pose/fall detection |
| `compose.yaml`, `compose.gpu.yaml`, `Dockerfile` | CPU/GPU-контейнеры PostgreSQL, миграций, API и worker |
| `var/` | Логи, media storage и ML-диагностика локального запуска |

## Локальный запуск без Docker

Ниже — основной сценарий для Windows и PowerShell. Он запускает PostgreSQL,
API и ML worker непосредственно на компьютере разработчика.

### Что потребуется

- Python **3.13** или новее (`py -3.13 --version`);
- локально установленный и запущенный PostgreSQL;
- доступ к `psql` либо pgAdmin для создания роли и базы данных.

Проверьте, что PostgreSQL принимает соединения:

```powershell
pg_isready -h 127.0.0.1 -p 5432
```

Если команда недоступна в `PATH`, запустите `pg_isready.exe` из каталога `bin`
вашей установки PostgreSQL или проверьте службу через «Службы» Windows.

### 1. Создать роль и базу PostgreSQL

Если роль и база уже существуют, этот шаг можно пропустить. Подключитесь к
PostgreSQL от имени администратора (обычно `postgres`) и выполните:

```sql
CREATE ROLE terentiy LOGIN PASSWORD 'задайте-надежный-локальный-пароль';
CREATE DATABASE terentiy OWNER terentiy;
```

Например, в PowerShell можно открыть консоль PostgreSQL так:

```powershell
psql -U postgres -h 127.0.0.1 -p 5432 -d postgres
```

Строка подключения в `.env.local` должна содержать те же имя роли, пароль,
хост, порт и имя базы. Не добавляйте этот файл в Git.

### 2. Подготовить виртуальное окружение и зависимости

Из каталога `server` выполните:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ml]"
```

Если PowerShell запрещает активацию скрипта, разрешите её только для текущего
процесса и повторите команду активации:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Создать локальную конфигурацию

Скопируйте шаблоны один раз:

```powershell
Copy-Item .env.local.example .env.local
Copy-Item config\server.example.toml config\server.toml
Copy-Item config\installation-codes.example.toml config\installation-codes.toml
```

В `.env.local` задайте как минимум следующие параметры:

```dotenv
TERENTIY_DATABASE_URL=postgresql+psycopg://terentiy:<пароль>@127.0.0.1:5432/terentiy
TERENTIY_TOKEN_PEPPER=<длинное-случайное-секретное-значение>
TERENTIY_MEDIA_ROOT=../var/terentiy-media
TERENTIY_ML_DEVICE=cpu
```

Для генерации `TERENTIY_TOKEN_PEPPER` подойдёт команда:

```powershell
[Convert]::ToBase64String((1..32 | ForEach-Object { Get-Random -Maximum 256 }))
```

Путь `TERENTIY_MEDIA_ROOT` вычисляется относительно `config/server.toml`; в
примере медиафайлы попадут в `server/var/terentiy-media`. Значения из переменных
окружения IDE имеют приоритет над `.env.local`.

В `config/installation-codes.toml` укажите локальные коды установки, если
планируете активировать агента. Этот файл, как и `.env.local` и
`config/server.toml`, не отслеживается Git.

### 4. Применить миграции

В том же активированном окружении выполните:

```powershell
terentiy-server-migrate --config config/server.toml
```

Команда создаст или обновит схему базы данных. Повторный запуск безопасен: если
все миграции уже применены, будет выведено сообщение `Database schema is already
up to date`. Не запускайте SQL-файлы из `migrations/sql` вручную.

### 5. Запустить API

```powershell
terentiy-server --config config/server.toml
```

По умолчанию API слушает порт `8080` на всех сетевых интерфейсах (`0.0.0.0`).
Локально он доступен по `http://127.0.0.1:8080`; в новом окне PowerShell
проверьте его готовность:

```powershell
Invoke-WebRequest http://127.0.0.1:8080/health
```

Для остановки API нажмите `Ctrl+C` в окне, где он запущен. Логи запуска,
остановки и HTTP-запросов API пишутся в `server/var/logs/server.log`; worker
пишет свои ML-записи отдельно в `server/var/logs/worker.log`.

### 6. Подготовить обязательные ML-веса и запустить worker

Worker — обязательная часть сервера: он обрабатывает принятые кадры и создаёт
события падения. До запуска поместите веса person и pose в `server/models/` и
в `config/server.toml` задайте доступные локальному процессу пути в
`ml.person.weights`, `ml.pose.weights` и, если требуется выбранному provider,
`ml.pose.onnx_detector_weights`. Относительные пути вычисляются от каталога
`server/config/`, поэтому локальный файл обычно использует значения вида
`../models/model-name.pt`. Затем откройте второе окно PowerShell, перейдите в
`server`, активируйте то же окружение и выполните:

```powershell
.\.venv\Scripts\Activate.ps1
terentiy-server-worker --config config/server.toml
```

ML не имеет отключаемого режима. Если веса или зависимости отсутствуют, worker
завершится при старте с явной ошибкой и не будет принимать задания как
«не оценённые». API и worker должны использовать одни и те же `.env.local` и
`config/server.toml`. Для CPU оставьте `TERENTIY_ML_DEVICE=cpu`.

Для одной GPU запускайте один worker: он один раз загружает модели и владеет
своим CUDA context. Не масштабируйте `worker` репликами на той же GPU без
измерений памяти, throughput и задержки: каждая реплика дублирует модели и
конкурирует за устройство. При нескольких GPU назначайте по одному worker на
устройство с явным `CUDA_VISIBLE_DEVICES`; пояснение также находится в
`compose.gpu.yaml`.

Person provider выбирается в `ml.person.provider`: `ultralytics` или `rtmdet`.
Pose provider выбирается отдельно в `ml.pose.provider`: `ultralytics`,
`mediapipe` или `onnx_rtmpose`. Все они приводятся к общему контракту bbox и
именованных keypoints; правила падения не зависят от библиотеки инференса.
Вместо полного `.[dev,ml]` можно установить нужное объединение extras:
`ml-ultralytics`, `ml-onnx` и `ml-mediapipe`. Учитывайте обе стадии pipeline:
например, pose через MediaPipe всё равно требует `ml-ultralytics` или `ml-onnx`
для выбранного person provider.

При первом `Ctrl+C` worker перестаёт брать новые задания, завершает уже
анализируемый кадр и освобождает lease агентов. Повторный `Ctrl+C` прерывает
ожидание немедленно: текущая задача возвращается в `queued`, а lease
освобождается. В Docker для worker задано `stop_grace_period: 5m`, чтобы
обычная остановка успела завершить активный ML-анализ.

### Диагностика ML и отчёты

Worker дополнительно ведёт append-only JSONL в каталоге
`[diagnostics].ml_jsonl_directory` (по умолчанию `server/var/ml-diagnostics`).
Каждая строка — самостоятельный JSON-объект без JPEG-байтов. Он фиксирует
`worker_started`, `ml_job_claimed`, `ml_analysis`, `ml_job_persisted`, ошибки и
штатное/принудительное завершение. Запись `ml_analysis` содержит полный
результат: provider и веса, людей, poses с keypoints, статус падения,
candidate/confirmation rules и `processing_time_ms`.

Файлы разделены по дате и worker (`YYYY-MM-DD/worker-<id>.jsonl`), поэтому
отчёт должен читать все `*.jsonl` рекурсивно. Такой журнал предназначен для
анализа качества правил и не заменяет БД: в БД сохраняется прикладной результат
кадра, а JSONL — подробная техническая телеметрия обработки.

Для интерактивной проверки сформируйте HTML-отчёт:

```powershell
.\run-ml-diagnostic-report.bat
```

Батник создаст `server/var/ml-diagnostic-report.html` и
`server/var/ml-rule-features.csv`. В таблице одна строка на обработанный кадр:
число pose-кандидатов, track, решение и время инференса. Столбец «Правила» содержит отдельную таблицу всех результатов
`track × rule`: значение, единицу измерения, порог, margin, score, вес, passed,
причину пропуска и параметры. При `diagnostics.debug_images_enabled = true` последний
столбец содержит кликабельное аннотированное JPEG-превью из
`diagnostics.debug_images_directory`; при значении по умолчанию `false` в нём
будет прочерк. Исходные и аннотированные debug-кадры сохраняются только в этом
явно включаемом диагностическом режиме.

Для выгрузки признаков будущей ML-модели укажите CSV явно:

```powershell
terentiy-server-diagnostic-report --config config/server.toml --features-csv var/ml-rule-features.csv
```

CSV содержит одну строку на `track_reports[]`, fingerprint конфигурации и
фиксированную версионированную схему для всех правил. Для каждого правила
сохраняются `value`, `unit`, `threshold`, `margin`, `score`, `weight`, `passed`,
`skip_reason` и параметры; отсутствующее измерение оставляет ячейки пустыми.

### Очистка тестовых событий падения

Остановите worker, чтобы он не создавал новые события во время очистки. Скрипт
сначала работает в режиме просмотра и не изменяет БД:

```powershell
python .\cleanup_fall_events.py
```

Для удаления всех событий, связанных команд `upload_clip` и MP4-клипов выполните:

```powershell
python .\cleanup_fall_events.py --apply
```

Можно ограничить операцию одним агентом или удалить только старые события:

```powershell
python .\cleanup_fall_events.py --agent-id <UUID> --before 2026-09-26T00:00:00Z --apply
```

Кадры JPEG, записи ML-задач, агенты и учётные данные скрипт не удаляет.

Для полностью чистой тестовой базы используйте отдельный явно опасный режим:

```powershell
python .\cleanup_fall_events.py --reset-all
python .\cleanup_fall_events.py --reset-all --apply
```

Первый вызов покажет количество данных к удалению. Второй очистит все
прикладные таблицы (агенты, мобильные устройства, токены, кадры, ML-задачи,
события и команды) и все файлы в настроенном media storage. Миграции БД, логи и
ML-диагностика сохраняются. Перед этим остановите API, worker и agent: иначе
они могут сразу создать новые записи.

## Частые проблемы

- `connection refused` или `password authentication failed` при миграции —
  PostgreSQL не запущен либо параметры в `TERENTIY_DATABASE_URL` не совпадают с
  ролью и базой данных.
- `No module named ...` или команда `terentiy-server-*` не найдена —
  активируйте `.venv` и повторите установку `python -m pip install -e ".[dev,ml]"`
  либо установите extras выбранных ML providers.
- API не открывается на порту 8080 — проверьте, что другой процесс не занял
  порт; при необходимости измените `server.port` в `config/server.toml`.
- Ошибка активации агента — проверьте коды в
  `config/installation-codes.toml`.

## Миграции схемы

Alembic хранит версию применённой схемы и выполняет только ожидающие миграции.
SQL-изменения лежат в `migrations/sql/<revision>/upgrade.sql` и
`downgrade.sql`, а одноимённая ревизия Alembic управляет их применением.
Используйте для этого только `terentiy-server-migrate`.

## Контракт API

Машиночитаемая спецификация API:
[`../contracts/openapi/terentiy-api.openapi.yaml`](../contracts/openapi/terentiy-api.openapi.yaml).
Контракт для мобильного клиента:
[`../contracts/openapi/mobile-server.openapi.yaml`](../contracts/openapi/mobile-server.openapi.yaml).

Основные маршруты для агента:

- `POST /api/v1/agents/activate`
- `PUT /api/v1/agents/{agent_id}/status`
- `POST /api/v1/agents/{agent_id}/frames`
- `GET /api/v1/agents/{agent_id}/commands`
- `POST /api/v1/agents/{agent_id}/commands/{command_id}/ack`
- `POST /api/v1/agents/{agent_id}/clips`

Идентификаторы кадров и команд являются ключами идемпотентности. Токен агента
даёт доступ только к его собственному ID; мобильный токен — только к агентам,
зонам, событиям и медиа своего домохозяйства.

## Критические зоны

Зона — это место на кадре камеры (контур в долях кадра, название), у места —
одно или несколько условий тревоги:

- «сразу при входе» (`instant`);
- «дольше N» (`dwell`, до 4 часов);
- «ушёл и не вернулся за N» (`absence`, до 4 часов);
- «не посетил в окне» (`missed_window`): никто не зашёл в зону в интервал
  расписания, например с 8:00 до 10:00 по будням;
- «не посещал N дней» (`no_visit`, от 1 до 30 суток).

У каждого условия своё расписание: дни недели и, необязательно, часы. Часы
считаются по часам дома — часовому поясу агента (`zone_settings.timezone`,
по умолчанию `zones.default_timezone`), а не телефона, с которого настраивают.
Пользователь может создать новую зону сразу с условиями, добавить условие к
существующей или одним запросом сохранить место вместе с итоговым списком
условий; ненужное условие удаляется.

Визитом считается непрерывное пребывание в зоне не меньше
`ml.zones.visit_min_seconds` (20 с). Если камера не присылала кадров заметную
часть окна или периода (`ml.zones.unverified_ratio`), вместо «не посетил»
создаётся событие «не удалось проверить» (`zone_unverified`). Окно, которое
worker впервые увидел с середины (например, условие только что создано), не
проверяется.

Таблицы:

- `zones` — место: агент, камера, контур `polygon_json`, название, кадр
  разметки, `last_visit_at` (начало последнего визита), `version`, даты
  создания, изменения и удаления;
- `zone_rules` — условия зоны: тип, секунды, расписание (без часового пояса),
  `state_json` — снимок рабочего состояния условия (пребывание, таймер, ход
  проверки «не посетил»), с которого worker продолжает после перезапуска, даты;
- `zone_settings` — общие настройки зон агента: часовой пояс дома и счётчик
  изменений `zones_version`;
- `zone_events` — сработавшие события: зона, условие, кадр, время входа или
  ухода, проверенный промежуток `period_start`–`period_end` и снимок зоны на
  момент события. Хранятся `zones.event_retention_days` (30 дней), удаление
  старых кадров событие не стирает.

Маршруты мобильного клиента:

- `GET /api/v1/agents/{agent_id}/current-frame` — последний кадр для разметки;
- `PUT /api/v1/agents/{agent_id}/zone-settings` — часовой пояс дома;
- `GET`, `POST /api/v1/agents/{agent_id}/zones` — список зон с условиями и
  часовым поясом дома, создание зоны (можно сразу с `rules`);
- `PUT`, `DELETE /api/v1/agents/{agent_id}/zones/{zone_id}` — место; `PUT` с
  `rules` заменяет список условий в той же транзакции;
- `POST /api/v1/agents/{agent_id}/zones/{zone_id}/rules`,
  `PUT`, `DELETE .../rules/{rule_id}` — условия;
- `GET /api/v1/events?event_type=...` — общая лента падений и zone-событий.

Новой детекции зоны не добавляют. Worker берёт людей, позы и треки, которые
уже получены существующим конвейером (`_build_observations`), находит по ним
точку контакта человека с полом (лодыжки, затем низ bbox; для лежащего —
бёдра) и проверяет её попадание в контур. Для каждого условия ведётся своё
состояние в `ml/zones.py`; его снимок пишется в `zone_rules.state_json` при
значимом изменении и не реже раза в `ml.zones.state_checkpoint_seconds`.
Результат сохраняется в `analysis_json["zones"]`, события — в `zone_events`.
Пороги временной логики задаются в секции `[ml.zones]`, хранение — в `[zones]`.

Зоны не могут остановить распознавание падений: ошибка при оценке зон пишется
в журнал, и кадр обрабатывается без них, а повреждённое условие в БД worker
пропускает с предупреждением.

## Тесты

После установки extra `dev` тесты не требуют запущенного PostgreSQL:

```powershell
cd server
python -m pytest
```

## Docker

Из каталога `server` подготовьте локальные файлы и обязательные веса:

```powershell
Copy-Item .env.example .env
Copy-Item config\server.example.toml config\server.toml
Copy-Item config\installation-codes.example.toml config\installation-codes.toml
# Отредактируйте .env и installation-codes.toml, затем положите веса в models/.
docker compose up --build
```

`compose.yaml` поднимает PostgreSQL, одноразовый сервис `migrate`, API и один
CPU worker. Пути `/models/...` из шаблона соответствуют read-only mount
`server/models/` внутри worker-контейнера. Миграции применяются до запуска API
и worker.

На машине с NVIDIA Container Toolkit можно добавить GPU override:

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

Override собирает target `worker-gpu`, предоставляет worker доступ к GPU и
задаёт `TERENTIY_ML_DEVICE=cuda`. Для одной GPU по умолчанию запускается один
worker.
