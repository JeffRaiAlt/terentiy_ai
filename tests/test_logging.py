from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path

from terentiy.common.logging import configure_logging


class LoggingConfigurationTest(unittest.TestCase):
    """Проверка файлового журнала без вывода в пользовательскую консоль."""

    def test_mobile_can_log_only_to_file(self) -> None:
        """Запись MOBILE должна попасть в файл при отключённом console handler."""
        root = logging.getLogger()
        previous_handlers = root.handlers[:]
        previous_level = root.level
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "mobile.log"
            try:
                configure_logging("MOBILE", "INFO", console=False, file_path=log_path)
                logging.getLogger("terentiy.mobile.test").info("file-only-message")
                for handler in root.handlers:
                    handler.flush()

                content = log_path.read_text(encoding="utf-8")
                self.assertIn("MOBILE", content)
                self.assertIn("file-only-message", content)
                self.assertFalse(any(type(handler) is logging.StreamHandler for handler in root.handlers))
            finally:
                for handler in root.handlers:
                    handler.close()
                root.handlers.clear()
                root.handlers.extend(previous_handlers)
                root.setLevel(previous_level)


if __name__ == "__main__":
    unittest.main()
