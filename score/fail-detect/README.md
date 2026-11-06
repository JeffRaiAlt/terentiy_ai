# Оценка детекции падения

Этот каталог содержит воспроизводимый набор для оценки полного события падения.
Ground truth определяется как **первый исходный кадр MP4, на котором любая
часть тела человека впервые касается пола**. Нумерация кадров начинается с
нуля.

В `config/V1/server.toml` выбран person-provider **RF-DETR Large**:
`provider = "rfdetr_large"`, веса `../../../../server/models/rf-detr-large-2026.pth`,
`image_size = 704`. Pose остаётся `yolo26l-pose.pt` с `image_size = 640`.
Поддерживаются `ultralytics`, `rtmdet`, `dfine`, `rfdetr_large`; при переключении
меняйте вместе provider, weights и image_size. Текущие YOLO/RTMDet/D-FINE
используют 640, RF-DETR Large — 704; варианты приведены в комментариях TOML.
Конфигурация score не наследует выбор модели из `server/.env.local`.
Для RF-DETR нужен server extra `ml-rfdetr`, для D-FINE — `ml-onnx`.
Инструкции: [RF-DETR](../../server/scripts/README-rfdetr.md),
[D-FINE](../../server/scripts/README-dfine.md).

## Структура

- `config/V1/score.toml` — параметры сценария и допустимая задержка тревоги.
- `config/V1/server.toml` и `config/V1/fall-rules.toml` — самодостаточный
  снимок ML-настроек и правил этой версии score.
- `config/V1/h1_fall_v1.txt` — список `clip_id` тестового набора; по одному
  идентификатору на строку.
- `../data/fall/manifest.csv` — производное описание роликов и атрибуты сценария.
- `../data/fall/actions.json` — действия и разметка падений из CVAT.
- `../data/fall/annotations/` — первичные XML-экспорты CVAT.
- `../data/fall/videos/` — исходные MP4.
- `runs/` — результаты запусков; каталог игнорируется Git.

## Manifest

Заполняйте одну строку на ролик. `clip_id` должен совпадать с именем MP4,
строкой в `h1_fall_v1.txt` и записью в `actions.json`.

```csv
clip_id,video_file,fps,n_frames,lighting,pose,distance,occlusion,distractors,people,room
0001,0001.mp4,25,300,artificial,standing|falling|lying,medium,none,furniture,one,bedroom
```

Сценарные поля используют тот же словарь значений, что и `person-detect`.
Признак падения и его временные границы намеренно хранятся только в отдельной
разметке, а не дублируются в manifest.

## Разметка события

`../data/fall/actions.json` содержит действия, сгруппированные по клипам.
Падение извлекается из двух тегов `action_event` (`start` и `touch_floor`):

```json
{"clips":{"0001":{"actions":[{"subject_track_id":"0","action":"fall","start_action_frame":98,"touch_floor_frame":127}]}}}
```

- отсутствие действия `fall` для клипа означает отсутствие падения;
- `subject_track_id`: идентификатор трека `person` из CVAT;
- `start_action_frame`: первый кадр, на котором начинается падение: потеря
  устойчивого положения или движения, которое приводит к падению. Поле
  значение — целое неотрицательное
  число, не больше `touch_floor_frame`;
- `touch_floor_frame`: целое неотрицательное число только при `has_fall=true`;

Версия V1 evaluator-а допускает не более одного падения на ролик. JSON создаёт
`score/build_annotations.py`; вручную его не редактируют. Кадры на границе
размечают в CVAT по самому исходному MP4.

## Запланированная оценка

Система будет сравнивать первую тревогу с `touch_floor_frame`. Успешным
событием будет тревога в окне от кадра касания до
`max_detection_delay_frames` исходных кадров после него. В отчёт войдут TP/FP/FN, precision,
recall, F1, ложные тревоги на роликах без падения, а также задержка в кадрах и
секундах (median/p95). Ранняя тревога будет показана отдельно и не станет
автоматически успешным обнаружением.

## Запуск

После заполнения видео, manifest, разметки и `h1_fall_v1.txt` запустите из
корня репозитория:

```bat
score\run-fail-detect-v1.bat
```

`runner.py` обрабатывает каждый исходный кадр тем же `ServerFrameAnalyzer`,
но с зафиксированным `config/V1/server.toml` и его локальным
`config/V1/fall-rules.toml`. Production worker может развиваться независимо.
Он записывает покадровые решения в `predictions.jsonl` и
метаданные/снимки входов в `run.json`. Затем `scorer.py` создаёт
`metrics.json` и `report.html`.

Начиная с формата `predictions.jsonl` v2 каждая строка также содержит
`track_reports`: это полный результат правил для всех track на кадре. Внутри
`track_reports[].rule_results` есть измерения, пороги, score, причины пропуска
и параметры; для `lying_position` параметр `reason` показывает сработавшую
ветку лежачей позы. Плоские
поля (`fall_status`, scores и т. п.) сохранены для совместимости scorer-а.

Во время обработки runner выводит в консоль начало и завершение каждого MP4:
его имя, число кадров, затраченное время и число тревог. Итоговый путь run
сохраняется отдельно в stdout, поэтому bat-файл корректно запускает scorer.
