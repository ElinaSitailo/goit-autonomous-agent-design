"""Модуль централізованого логування та виводу в консоль із мітками часу.

Забезпечує:
1. Форматований вивід у консоль із датою та часом [YYYY-MM-DD HH:MM:SS].
2. Налаштування стандартного логера Python (logging) із мітками часу.
3. Допоміжні функції для структурованого логування подій агента.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from typing import Any, Optional


TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_current_timestamp() -> str:
    """Повертає поточний локальний час у форматі YYYY-MM-DD HH:MM:SS."""
    return datetime.now().strftime(TIME_FORMAT)


class TimestampFormatter(logging.Formatter):
    """Кастомний форматер для logging із міткою часу [YYYY-MM-DD HH:MM:SS]."""

    def __init__(self, fmt: Optional[str] = None, datefmt: str = TIME_FORMAT):
        if fmt is None:
            fmt = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
        super().__init__(fmt=fmt, datefmt=datefmt)


def setup_logger(name: str = "hw2", level: int = logging.INFO) -> logging.Logger:
    """Створює або повертає логер із консольним обробником, що містить часові мітки."""
    logger = logging.getLogger(name)
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(TimestampFormatter())
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger


def log_print(message: Any = "", *, component: Optional[str] = None) -> None:
    """Виводить повідомлення в консоль із часовою міткою [YYYY-MM-DD HH:MM:SS].

    Args:
        message: Рядок або об'єкт для друку.
        component: Необов'язковий ідентифікатор компонента (наприклад: 'PLANNER', 'EXECUTOR').
    """
    ts = get_current_timestamp()
    prefix = f"[{ts}] [{component}]" if component else f"[{ts}]"

    text = str(message)
    if not text:
        print()
        return

    for line in text.splitlines():
        if line.strip():
            print(f"{prefix} {line}")
        else:
            print()
