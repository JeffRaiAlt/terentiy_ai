from __future__ import annotations

import argparse
import base64
import binascii
import json
import logging
import shlex
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from terentiy.common.config import LoggingConfig, MobileConfig
from terentiy.common.logging import configure_logging
from terentiy.mobile.client import MobileClient


LOGGER = logging.getLogger(__name__)


HELP = """Доступные команды:
  activate <код> — активировать это приложение и задать PIN
  login          — войти по PIN на уже активированном приложении
  status       — показать связанные агенты и состояние камеры
  image [имя]  — сохранить пару YOLO/motion в каталог mobile-images
  help         — повторить эту справку
  quit         — завершить эмулятор"""


def to_local_time(value: str) -> str:
    """Преобразовать API-время ISO 8601 из UTC в часовой пояс компьютера."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    if parsed.tzinfo is None:
        return value
    return parsed.astimezone().isoformat(timespec="seconds")


def localize_response_times(value: Any) -> Any:
    """Рекурсивно преобразовать поля ``*_at`` перед показом пользователю."""
    if isinstance(value, list):
        return [localize_response_times(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        key: to_local_time(item) if key.endswith("_at") and isinstance(item, str)
        else localize_response_times(item)
        for key, item in value.items()
    }


class MobileCli:
    """Интерактивный интерфейс отладочного эмулятора мобильного приложения."""

    def __init__(
        self, client: MobileClient, server_url: str, image_directory: Path,
        log_path: Path | None = None,
    ) -> None:
        """Связать интерфейс с API-клиентом и адресом отображаемого backend."""
        self._client = client
        self._server_url = server_url
        self._image_directory = image_directory
        self._log_path = log_path
        self._last_image_captured_at: str | None = None

    def run(self) -> None:
        """Читать и выполнять команды до явного выхода или закрытия консоли."""
        print(f"Эмулятор мобильного приложения. Backend: {self._server_url}")
        if self._log_path is not None:
            print(f"Технический журнал: {self._log_path}")
        print(HELP)
        while True:
            try:
                parts = shlex.split(input("terentiy> ").strip())
                if not parts:
                    continue
                if not self._execute(parts):
                    return
            except (EOFError, KeyboardInterrupt):
                print("\nЭмулятор остановлен")
                return
            except (RuntimeError, ValueError, OSError) as error:
                print(f"Ошибка: {error}")

    def _execute(self, parts: Sequence[str]) -> bool:
        """Выполнить разобранную команду и вернуть False для завершения цикла."""
        command, *arguments = parts
        LOGGER.info("CLI command | command=%s | argument_count=%s", command, len(arguments))
        if command in {"quit", "exit"}:
            return False
        if command == "help":
            print(HELP)
        elif command == "activate" and len(arguments) == 1:
            self._activate(arguments[0])
        elif command == "login" and not arguments:
            self._login()
        elif command == "status" and not arguments:
            self._print_json(self._client.agents())
        elif command == "image" and len(arguments) <= 1:
            self._save_latest_image(arguments)
        else:
            print("Неизвестная команда или неверное число аргументов. Введите help.")
        return True

    def _activate(self, code: str) -> None:
        pin = input("Новый PIN из шести цифр: ")
        if not (pin.isdigit() and len(pin) == 6):
            raise ValueError("PIN должен состоять из шести цифр")
        self._client.activate(code, pin)
        print("Приложение активировано")

    def _login(self) -> None:
        pin = input("PIN: ")
        if not (pin.isdigit() and len(pin) == 6):
            raise ValueError("PIN должен состоять из шести цифр")
        self._client.login(pin)
        print("Вход выполнен")

    def _save_latest_image(self, arguments: Sequence[str]) -> None:
        """Запросить и сохранить отдельные YOLO и motion JPEG одного момента."""
        response = self._client.latest_image()
        captured_at = str(response.get("captured_at", "latest"))
        if captured_at == self._last_image_captured_at:
            LOGGER.info("Image unchanged | captured_at=%s", captured_at)
            print(f"Нового кадра пока нет. Последний кадр: {to_local_time(captured_at)}")
            return
        try:
            person_content = base64.b64decode(
                response["content_base64"], validate=True
            )
            motion_content = base64.b64decode(
                response["motion_content_base64"], validate=True
            )
        except (KeyError, ValueError, binascii.Error) as error:
            raise ValueError("Backend вернул поврежденное изображение") from error

        if arguments:
            filename = Path(arguments[0]).name
            if filename != arguments[0]:
                raise ValueError("Укажите только имя файла без пути")
            if not filename.lower().endswith((".jpg", ".jpeg")):
                filename += ".jpg"
            suffix = Path(filename).suffix
            stem = Path(filename).stem
            person_filename = f"person-{stem}{suffix}"
            motion_filename = f"motion-{stem}{suffix}"
        else:
            local_captured_at = to_local_time(captured_at)
            safe_time = local_captured_at.replace(":", "-").replace("/", "-")
            person_filename = f"person-detection-{safe_time}.jpg"
            motion_filename = f"motion-detection-{safe_time}.jpg"

        self._image_directory.mkdir(parents=True, exist_ok=True)
        person_destination = self._image_directory / person_filename
        motion_destination = self._image_directory / motion_filename
        person_destination.write_bytes(person_content)
        motion_destination.write_bytes(motion_content)
        self._last_image_captured_at = captured_at
        LOGGER.info(
            "Analysis images saved | person_path=%s | motion_path=%s | person_bytes=%s | motion_bytes=%s | captured_at=%s",
            person_destination, motion_destination, len(person_content), len(motion_content),
            captured_at,
        )
        print(f"YOLO-изображение сохранено: {person_destination}")
        print(f"Motion-изображение сохранено: {motion_destination}")
        print(
            f"Модель: {response.get('model_name')} {response.get('model_version')}; "
            f"детекция: {response.get('detection')}"
        )
        print(f"Движение: {response.get('motion')}")

    @staticmethod
    def _print_json(value: object) -> None:
        """Вывести JSON, преобразовав UTC-поля времени в локальное время."""
        print(json.dumps(localize_response_times(value), ensure_ascii=False, indent=2))


def run(config_path: str | Path = "config/mobile.toml") -> None:
    """Run the mobile emulator with an explicit config path."""
    config = MobileConfig.from_file(config_path)
    configure_logging(
        "MOBILE",
        LoggingConfig.from_file(config_path).level,
        console=False,
        file_path=config.log_path,
    )
    LOGGER.info("Mobile emulator starting | backend=%s | images=%s", config.server_url, config.image_directory)
    MobileCli(
        MobileClient(config.server_url, config.device_id), config.server_url,
        config.image_directory, config.log_path,
    ).run()


def main() -> None:
    """Разобрать аргументы консольной точки входа и запустить эмулятор."""
    parser = argparse.ArgumentParser(description="Terentiy mobile CLI emulator")
    parser.add_argument("--config", default="config/mobile.toml")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
