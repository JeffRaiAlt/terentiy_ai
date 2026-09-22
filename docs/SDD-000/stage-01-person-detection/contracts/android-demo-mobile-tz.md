# ТЗ: Android UI для демо «Терентий»

## Назначение

Локальное Android-приложение для демонстрации сценария: активация, управление
наблюдением, получение тревоги о возможном падении, просмотр кадра и
30-секундного видео.

**Base URL в Android Emulator:** `http://10.0.2.2:8080`.

## Ограничения демо

- Только одно событие: `possible_fall`.
- Тревога появляется только при открытом приложении.
- Push-уведомления и фоновая работа не используются.
- Главный экран опрашивает сервер с интервалом `poll_after_seconds`.

## Экраны

| Экран | Содержание | Действия |
| --- | --- | --- |
| Активация | Код активации, логин, пароль | Зарегистрироваться, перейти на главный экран |
| Вход | Логин, пароль | Войти, перейти на главный экран |
| Главный экран | Статус наблюдения, камеры, агента, непросмотренные события | Включить/выключить наблюдение, открыть историю, выйти |
| История | Список `possible_fall` | Открыть карточку события |
| Карточка события | Время, нейтральная формулировка, кадр, статус клипа | Открыть кадр, посмотреть 30-секундное видео |

## Состояния наблюдения

| Значение API | Отображение |
| --- | --- |
| `disabled` | Наблюдение отключено |
| `starting` | Включаем наблюдение |
| `enabled` | Наблюдение включено |
| `stopping` | Выключаем наблюдение |
| `unavailable` | Наблюдение недоступно |

## Сценарии и API

### 1. Первый запуск и активация

```text
Экран активации
  -> POST /api/v1/auth/register
  -> сохранить Session
  -> GET /api/v1/home
  -> главный экран
```

```json
{
  "activation_code": "...",
  "device_id": "android-emulator-demo",
  "username": "...",
  "password": "..."
}
```

### 2. Вход

```text
Экран входа
  -> POST /api/v1/auth/login
  -> сохранить Session
  -> GET /api/v1/home
  -> главный экран
```

```json
{
  "device_id": "android-emulator-demo",
  "username": "...",
  "password": "..."
}
```

### 3. Главный экран

```text
GET /api/v1/home
```

Отображаемые поля:

- `agents[].name`;
- `agents[].observation.state`;
- `agents[].camera`;
- `agents[].agent_online`;
- `unreviewed_event_count`;
- `latest_unreviewed_event`;
- `poll_after_seconds`.

### 4. Включение и выключение наблюдения

```text
Нажатие «Включить наблюдение»
  -> PUT /api/v1/agents/{agent_id}/observation { "desired_state": "enabled" }
  -> GET /api/v1/home
  -> состояние starting / enabled
```

```text
Нажатие «Выключить наблюдение»
  -> PUT /api/v1/agents/{agent_id}/observation { "desired_state": "disabled" }
  -> GET /api/v1/home
  -> состояние stopping / disabled
```

### 5. Тревога в открытом приложении

```text
Главный экран
  -> GET /api/v1/home каждые poll_after_seconds
  -> новое latest_unreviewed_event
  -> показать «Возможное падение»
```

Нажатие «Открыть событие»:

```text
GET /api/v1/events/{event_id}
  -> карточка события
```

### 6. История

```text
Нажатие «История событий»
  -> GET /api/v1/events?limit=30
  -> список событий

Нажатие на событие
  -> GET /api/v1/events/{event_id}
  -> карточка события
```

### 7. Кадр и видео

После `GET /api/v1/events/{event_id}`:

```text
GET /api/v1/media/{image_media_id}
  -> JPEG-кадр

GET /api/v1/media/{clip.media_id}
  -> MP4, 30 секунд
```

Кнопка видео доступна при `clip.status = available`. При `preparing` отображается
статус подготовки.

### 8. Обновление сессии

```text
Истёк access token или получен 401
  -> POST /api/v1/auth/refresh
  -> сохранить новую Session
  -> повторить исходный запрос
```

```json
{
  "refresh_token": "..."
}
```

### 9. Выход

```text
Нажатие «Выйти»
  -> POST /api/v1/auth/logout
  -> удалить локальную Session
  -> экран входа
```

## Авторизация

Все маршруты, кроме `register`, `login` и `refresh`, используют:

```http
Authorization: Bearer <access_token>
```

## Связанные материалы

- [OpenAPI-контракт](mobile-server.openapi.yaml)
- [Сториборд экранов](android-ui-storyboard.md)
