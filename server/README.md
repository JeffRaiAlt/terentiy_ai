# Сервер Terentiy

Автономный backend проекта Terentiy. API принимает данные от edge-агентов и
мобильного клиента, хранит метаданные в PostgreSQL и медиафайлы на диске.
Отдельный worker обрабатывает ML-задачи; после подтверждённого падения он
создаёт для агента команду `upload_clip`. Модель не загружается и не запускается
в процессе API.

## Состав подпроекта

Worker сопоставляет людей с треками сначала по IoU, затем восстанавливает
однозначные совпадения после резкого изменения позы. Второй этап учитывает
возраст последней pose, смещение центра и общих точек плеч/таза, размер bbox.
При нехватке точек требуется сильное пересечение с меньшей рамкой. Параметры
`[ml].tracking_recovery_*` описаны в `config/server.example.toml`; расстояния
нормированы на диагональ предыдущего bbox. По умолчанию восстановление
допускается в течение 1 секунды. Неоднозначные совпадения с близкими людьми
отбрасываются. Одна детекция может поддерживать только один трек, включая
кадры, где person найден, но pose отсутствует.

В JSON анализа и колонке «Причина» HTML-отчёта поле `tracking` / «привязка
треков» показывает `iou`, `pose_recovery` либо `new_track`. Восстановленный
ID сохраняет историю и кандидата; пропуск pose не считается подтверждением
лежания и не продлевает его таймер.

Pose принимается для правил только при наличии уверенной одноимённой пары
«плечо–таз» и минимального размаха точек. Одних точек руки,
лица или ног недостаточно. Непустой, но непригодный ответ, неполный корпус,
отсутствие ног, слишком короткая ось либо резкий скачок масштаба корпуса запускают одну дополнительную
попытку на crop, повёрнутом на 90°. Выбор учитывает согласованность масштаба,
полноту корпуса и ног, затем общую confidence; ориентация «лежит/стоит» не
используется как предпочтение. Обе попытки приводятся в исходные координаты.
Слишком короткая ось не участвует в угловых правилах, но не уничтожает
остальные доступные измерения и историю tracking.
Диагностика `pose_diagnostics.attempts` сохраняет причины повтора и выбор.

У `lying_position` три результата: `positive`, `negative`, `unknown` в
`parameters.evidence_state`. Неизвестный результат имеет `value=null` и
`skip_reason=insufficient_pose_evidence`: он не запускает confirmation и не
создаёт FallEvent. Уже начатое подтверждение сохраняется только в пределах
`confirmation.maximum_missing_observation_seconds`; после возврата pose снова
нужен положительный результат. Если разрыв превысил лимит, таймер начинается
заново. Достоверно отрицательная поза сбрасывает его сразу.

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
событиям и медиа своего домохозяйства.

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

### Наблюдение зон и события для мобильного приложения

Новая зона выключена. После успешной привязки включите её через
`POST /api/v1/agents/{agent_id}/cameras/{camera_id}/zones/{zone_id}/monitoring/enable`:

```json
{
  "revision": 1,
  "rules": [{"trigger": "enter", "hold_seconds": 10, "schedule": null}]
}
```

Для выключения используйте `POST .../monitoring/disable` с текущим `revision`.
Перерисовка выключает наблюдение и сбрасывает привязку. Настройки правил можно
редактировать через PATCH только при выключенном наблюдении. При каждом
включении передаётся полный набор правил; без `rules` используются «вход,
круглосуточно, без задержки», а не сохранённые ранее настройки.

Worker обрабатывает занятость всей зоны, а не идентичность человека. При нулевой
задержке первая детекция внутри создаёт событие. Одновременные правила объединяются;
после тревоги требуется освобождение и новое занятие зоны. Свежий обработанный
кадр без людей означает пустую зону; потеря наблюдений сбрасывает задержку.
Сообщение об отключении камеры и окончательная ошибка ML-задачи сбрасывают
задержку в своей транзакции, без ожидания фонового контроля. Кадры из очереди,
снятые до разрыва, не восстанавливают прежний отсчёт. Уже отправленная тревога
о занятой зоне при кратком разрыве повторно не создаётся.
Гистерезис выхода — 3% меньшей стороны ограничивающего прямоугольника зоны
в пикселях. Вход определяется исходным полигоном без дополнительной задержки.
Расписание применяется по времени кадра в часовом поясе правила, поддерживает
интервалы через полночь и сбрасывает отсчёт на границе интервалов.

Общие настройки находятся в `[monitoring]` TOML: `detection_loss_timeout_seconds`
(20), `zone_boundary_margin_percent` (3), `observation_timeout_seconds` (30).
Последняя настройка ограничивает возраст кадров и разрывы наблюдений. Изменения
конфигурации требуют перезапуска API и worker. Контроль отсутствия человека
работает в API раз в секунду даже без поступления кадров; создаётся одно
событие на эпизод до восстановления детекции. До первого кадра отсчёт начинается
с первого прохода контроля камеры.

Мобильное приложение с bearer-токеном опрашивает `GET /api/v1/mobile/events?limit=100`
(рекомендуемый интервал — 5 секунд). Типы событий: `zone`, `detection_lost`, `fall`.
Событие зоны содержит `event_id`, `zone_id`, снимок `zone_name`, `triggered_at`,
`trigger`, `rule_ids`, `frame_id`, `frame_media_id`, `agent_id`, `camera_id`.
После надёжного сохранения события приложение вызывает
`POST /api/v1/mobile/events/{event_id}/acknowledgement` без тела. Ответ — 204,
повторное подтверждение допустимо. До подтверждения сервер возвращает то же
событие; приложение устраняет дубли по `event_id`. Подтверждение одного телефона
не исключает событие для другого. При заполненной порции подтвердите сохранённые
события и запросите следующую. Новый телефон получает всю историю, которую ещё
не подтвердил; push-доставка для работы этого протокола не требуется.

После перезапуска worker (или смены владельца потока камеры) занятость и задержки
начинаются заново. Настройки включения, события и подтверждения сохраняются в БД.
Повторные и устаревшие кадры не изменяют состояние наблюдения. События и состояние
камеры фиксируются одной транзакцией с результатом ML-задачи.

TODO: пересмотреть обработку потерь детекции/камеры, периодические напоминания
о занятой зоне и восстановление таймеров. Пока выбраны простые согласованные правила.
Схема расширена в существующей ревизии `0004_zone_rules` для развёртывания с нуля;
обновление старой БД этой ревизией не поддерживается.
