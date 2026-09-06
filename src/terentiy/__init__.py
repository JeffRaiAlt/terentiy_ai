"""Terentiy local-first monitoring prototype."""

import logging

__version__ = "0.1.0"

# Библиотечные классы не настраивают глобальный logging самостоятельно. Это
# устраняет случайный неформатированный вывод в тестах; run-скрипты подключают
# настоящий handler через configure_logging().
logging.getLogger(__name__).addHandler(logging.NullHandler())
