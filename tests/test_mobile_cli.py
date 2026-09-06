from __future__ import annotations

import base64
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from terentiy.mobile.cli import MobileCli, localize_response_times, to_local_time


class FakeMobileClient:
    """Запоминающий вызовы API test double интерактивного эмулятора."""

    def __init__(self) -> None:
        self.pin: str | None = None
        self.image_requests = 0

    def login(self, pin: str) -> None:
        self.pin = pin

    def activate(self, code: str, pin: str) -> None:
        del code
        self.pin = pin

    def agents(self) -> list[dict[str, str]]:
        return [{"status": "online"}]

    def latest_image(self, agent_id: str | None = None) -> dict[str, object]:
        del agent_id
        self.image_requests += 1
        return {
            "captured_at": "2026-08-17T10:00:00Z",
            "model_name": "test-model",
            "model_version": "1.0",
            "detection": {"person_present": True},
            "motion": {"motion_present": True, "region_count": 1},
            "content_base64": base64.b64encode(b"\xff\xd8image\xff\xd9").decode("ascii"),
            "motion_content_base64": base64.b64encode(
                b"\xff\xd8motion\xff\xd9"
            ).decode("ascii"),
        }


class MobileCliTest(unittest.TestCase):
    """Проверки пользовательской последовательности без запущенного backend."""

    def test_login_from_ide_console_and_status(self) -> None:
        client = FakeMobileClient()
        output = StringIO()

        with patch("builtins.input", side_effect=["login", "123456", "status", "quit"]):
            with redirect_stdout(output):
                MobileCli(client, "http://127.0.0.1:8080", Path("unused")).run()

        self.assertEqual("123456", client.pin)
        self.assertIn("Вход выполнен", output.getvalue())
        self.assertIn('"status": "online"', output.getvalue())

    def test_utc_timestamp_is_shown_in_local_timezone(self) -> None:
        """Пользовательский вывод не должен оставлять API-время с суффиксом Z."""
        localized = to_local_time("2026-08-18T07:10:24.438520Z")

        self.assertFalse(localized.endswith("Z"))
        self.assertIn("T", localized)
        self.assertRegex(localized, r"[+-]\d{2}:\d{2}$")

    def test_status_timestamps_are_localised_recursively(self) -> None:
        """Преобразовать даты внутри списков status, не меняя прочие строки."""
        response = [{
            "reported_at": "2026-08-18T07:10:24Z",
            "nested": {"last_frame_at": "2026-08-18T07:10:20Z"},
            "status": "online",
        }]

        localized = localize_response_times(response)

        self.assertFalse(localized[0]["reported_at"].endswith("Z"))
        self.assertFalse(localized[0]["nested"]["last_frame_at"].endswith("Z"))
        self.assertEqual("online", localized[0]["status"])

    def test_login_rejects_empty_password_and_continues(self) -> None:
        client = FakeMobileClient()
        output = StringIO()

        with patch("builtins.input", side_effect=["login", "", "quit"]):
            with redirect_stdout(output):
                MobileCli(client, "http://127.0.0.1:8080", Path("unused")).run()

        self.assertIsNone(client.pin)
        self.assertIn("PIN должен состоять из шести цифр", output.getvalue())

    def test_image_command_saves_jpeg_to_mobile_directory(self) -> None:
        client = FakeMobileClient()
        output = StringIO()
        with tempfile.TemporaryDirectory() as directory:
            image_directory = Path(directory)
            with patch("builtins.input", side_effect=["image check.jpg", "quit"]):
                with redirect_stdout(output):
                    MobileCli(client, "http://127.0.0.1:8080", image_directory).run()

            self.assertEqual(
                b"\xff\xd8image\xff\xd9",
                (image_directory / "person-check.jpg").read_bytes(),
            )
            self.assertEqual(
                b"\xff\xd8motion\xff\xd9",
                (image_directory / "motion-check.jpg").read_bytes(),
            )
            self.assertIn("YOLO-изображение сохранено", output.getvalue())
            self.assertIn("Motion-изображение сохранено", output.getvalue())

    def test_repeated_image_command_reports_unchanged_frame_and_keeps_running(self) -> None:
        """Повторный запрос того же кадра должен дать ясный ответ, а не зависнуть."""
        client = FakeMobileClient()
        output = StringIO()
        with tempfile.TemporaryDirectory() as directory:
            with patch("builtins.input", side_effect=["image", "image", "status", "quit"]):
                with redirect_stdout(output):
                    MobileCli(client, "http://127.0.0.1:8080", Path(directory)).run()

        self.assertEqual(2, client.image_requests)
        self.assertIn("Нового кадра пока нет", output.getvalue())
        self.assertIn('"status": "online"', output.getvalue())


if __name__ == "__main__":
    unittest.main()
