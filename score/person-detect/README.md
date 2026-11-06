# Покадровая оценка обнаружения человека

Этот контур измеряет только наличие человека на каждом исходном кадре MP4.
Он использует тот же server person-provider и тот же снимок `[ml.person]`, что
и production worker, но не запускает pose, правила падения, БД, HTTP или
создание событий.

В `config/V1/server.toml` выбран **RF-DETR Large**: `provider = "rfdetr_large"`,
веса `../../../../server/models/rf-detr-large-2026.pth`, `image_size = 704`.
Конфигурация score фиксирована и не наследует выбор модели из `server/.env.local`.
Поддерживаются `ultralytics`, `rtmdet`, `dfine`, `rfdetr_large`; при переключении
меняйте вместе provider, weights и image_size. Для текущих YOLO/RTMDet/D-FINE
используется 640, для RF-DETR Large — 704. Варианты приведены в комментариях TOML.
Для RF-DETR нужен установленный server extra `ml-rfdetr`; для D-FINE — `ml-onnx`.
Установка, веса и команды: [RF-DETR](../../server/scripts/README-rfdetr.md),
[D-FINE](../../server/scripts/README-dfine.md).
Новые запуски создают отдельные результаты; старые run-каталоги сохраняются.

Для каждого клипа обязателен raw-экспорт CVAT `../data/adl/annotations/<clip_id>.json`;
отчёт дополнительно содержит `bbox_iou`. Эта метрика сопоставляет bbox
детектора с bbox реального человека из CVAT: несовпадающая рамка на картине
считается FP, а не найденный bbox реального человека — FN. При отсутствии XML
сохраняется базовая presence-метрика.

Каждый запуск создаёт в `runs/<run-id>/` технический журнал `run.log`.
В нём фиксируются конфигурации, параметры видео, ход обработки, результат
подсчёта и traceback при ошибке. Это диагностический журнал, не замена
`predictions.jsonl` или файлов метрик.

## Структура

- `config/V*/server.toml` — неизменяемый снимок используемых evaluator-ом
  настроек `[ml]` и `[ml.person]` из server-конфигурации.
- `config/V*/score.toml` — сценарий evaluator: manifest, версия разметки и
  каталог результатов.
- `config/V*/h*.txt` — тестовый набор: один `clip_id` на строку.
- `../data/adl/manifest.csv` — соответствие `clip_id`, MP4, FPS и числа кадров.
- `../data/adl/annotations/<clip_id>.json` — треки person; scorer сам получает из них presence.
- `../data/adl/annotations/` — первичные XML CVAT for video 1.1.
- `../data/adl/videos/` — исходные MP4.
- `runs/` — производные результаты запусков; в Git не добавляются.

Все текстовые файлы должны быть в UTF-8. Результаты run не коммитятся; в
manifest фиксируется SHA-256 входного MP4. Малые обезличенные видео можно
версионировать вместе с набором; для крупных или чувствительных видео нужен
отдельный storage либо Git LFS.

`manifest.csv` имеет обязательные поля:

```csv
clip_id,video_file,fps,n_frames,lighting,pose,distance,occlusion,distractors,people,room
0001,0001.mp4,25,198,artificial,standing|crouching,medium,none,furniture,one,bedroom
```

Поля сценария обязательны и являются закрытым словарём: runner не позволит
запустить оценку с опечаткой или произвольным значением. `pose` и
`distractors` допускают несколько значений через `|`; остальные поля — ровно
одно значение.

| Поле | Допустимые значения |
| --- | --- |
| `lighting` | `artificial`, `daylight`, `mixed`, `low_light`, `backlit` |
| `pose` | `standing`, `walking`, `sitting`, `crouching`, `lying`, `falling` |
| `distance` | `close`, `medium`, `far` |
| `occlusion` | `none`, `partial`, `heavy` |
| `distractors` | `none`, `furniture`, `reflection`, `screen_or_poster`, `animal`, `other_person`, `person_like_object` |
| `people` | `zero`, `one`, `two`, `three_plus` |
| `room` | `bedroom`, `living_room`, `kitchen`, `bathroom`, `hallway`, `stairwell`, `office`, `outdoor`, `other` |

В `report.html` раздел «Покрытие сценариев» показывает все допустимые
значения и ролики текущего запуска для каждого из них. Выход человека за
границу кадра не является `occlusion`: это отдельный признак `truncated` в
presence-разметке.

Runner сверяет FPS с container metadata и `n_frames` с фактически
декодированным числом кадров. Это фиксирует точную временную шкалу источника,
по которой virtual-агент передаёт `source_video_offset_seconds`.

## Запуск

После запуска `py -3 score\build_annotations.py` и заполнения сценарных полей
manifest запускайте из корня
репозитория запускается:

```bat
score\run-person-detect-v1.bat
```

Батник сначала запускает `runner.py`, затем `scorer.py`; в конце получается
`report.html` в созданном каталоге `runs/<run-id>/`. При необходимости
передайте runner параметр `--run-id`, например:

```bat
score\run-person-detect-v1.bat --run-id baseline-v1
```

Прямой запуск Python-скриптов остаётся доступным:

```powershell
.\server\.venv\Scripts\python.exe score\person-detect\runner.py `
  --config score\person-detect\config\V1\score.toml `
  --clip-set score\person-detect\config\V1\h1_presence_v1.txt

.\server\.venv\Scripts\python.exe score\person-detect\scorer.py `
  --run score\person-detect\runs\<run-id>
```

`runner.py` печатает созданный каталог run. `scorer.py` записывает в него
`metrics.json` и `report.html`.

В `metrics.json` всегда есть `overall` и `per_clip` для presence. Поле
`bbox_iou` добавляет IoU-порог, список размеченных клипов и отдельные
`TP/FP/FN/precision/recall/F1` для bbox, когда соответствующие XML доступны.
Отдельный раздел `detection_summary` показывает для каждого ролика число
кадров с детекциями, общее число bbox и все кадры, где детектор выдал две или
более рамки. Он помогает отличить «152 bbox» от «151 кадра с детекцией» и
находить такие случаи в последующих запусках.

При `artifacts.save_detection_frames = true` runner также сохраняет каждый
кадр с хотя бы одной детекцией в `detections/<clip_id>/frame_XXXXXX.jpg`.
На изображении зелёной рамкой отмечены все bbox, а в `predictions.jsonl`
содержится относительный путь к этому файлу. Это позволяет вручную проверить
ложные срабатывания и пропуски без повторного запуска модели.

## Конфигурация путей

Пути к весам в `config/V*/server.toml` разрешаются относительно этого файла.
Поэтому для весов из `server/models` используйте путь вида
`../../../../server/models/<file>`; секреты и deployment-настройки evaluator
не требуются.
