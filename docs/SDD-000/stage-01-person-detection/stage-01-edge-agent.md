# Stage 01 Edge Agent Specification

**Статус:** реализовано  
**Версия:** 1.0  
**Срез реализации:** 6 сентября 2026 года

## Компоненты

```text
OpenCvRtspCamera → EdgeAgent
                         ├── BackendClient
                         ├── AgentStateStore
                         └── ImagePipeline
                              ├── ModelMlAdapter
                              ├── MotionDetector
                              ├── JpegEncoder / MotionJpegEncoder
                              └── diagnostic writers
```

`ImagePipeline` группирует связанные зависимости обработки кадра; конструктор
`EdgeAgent` получает инфраструктуру агента и один pipeline, а не набор
кодировщиков и writers отдельными параметрами.

## Состояние и активация

`AgentStateStore` хранит атомарный JSON только с полями:

```text
agent_id
device_token
```

Если файла нет, агент активируется по `agent.installation_code`. После успешного
ответа backend он сохраняет ID и token; при следующем запуске активация не нужна.

## Цикл работы

`run()` показывает последовательность сценария:

1. обеспечить RTSP-соединение;
2. получить следующий кадр;
3. при наступлении `image_publish_interval_seconds` выполнить motion-детекцию;
4. выполнить детекцию людей;
5. закодировать person и motion JPEG;
6. сохранить diagnostics;
7. собрать latest-image payload и опубликовать его;
8. при наступлении `heartbeat_interval_seconds` отправить status;
9. дождаться следующего цикла.

Кирпичики сценария (`detect_motion`, `detect_people`, `encode_person_image`,
`encode_motion_image`, `save_*_diagnostic`, `build_image_payload`,
`publish_image`) выполняют по одной операции и возвращают результат вызывающему
коду.

## Status

Heartbeat содержит `reported_at`, `agent_online`, `camera_connected`,
`stream_active`, `ml_ready`, `queue_size`, `software_version`, `model_version`
и `last_frame_at`. В текущей реализации `queue_size` равен `0`.
