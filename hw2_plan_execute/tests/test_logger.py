"""Тести для модуля логування logger.py у hw2_plan_execute."""

import logging
from datetime import datetime

from logger import (
    TIME_FORMAT,
    TimestampFormatter,
    get_current_timestamp,
    log_print,
    setup_logger,
)


def test_get_current_timestamp_format():
    ts = get_current_timestamp()
    # Перевіряємо відповідність формату YYYY-MM-DD HH:MM:SS
    parsed = datetime.strptime(ts, TIME_FORMAT)
    assert parsed is not None


def test_timestamp_formatter():
    formatter = TimestampFormatter()
    record = logging.LogRecord(
        name="test_logger",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="Тестове повідомлення",
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    assert " [INFO] [test_logger] Тестове повідомлення" in formatted
    assert formatted.startswith("[")


def test_setup_logger_creates_stream_handler():
    logger = setup_logger("custom_test_logger")
    assert logger.name == "custom_test_logger"
    assert len(logger.handlers) >= 1
    assert any(isinstance(h, logging.StreamHandler) for h in logger.handlers)


def test_log_print_with_timestamp(capsys):
    log_print("Привіт світ")
    captured = capsys.readouterr().out
    assert "Привіт світ" in captured
    assert captured.startswith("[")


def test_log_print_with_component(capsys):
    log_print("Крок виконано", component="EXECUTOR")
    captured = capsys.readouterr().out
    assert "[EXECUTOR] Крок виконано" in captured
    assert captured.startswith("[")


def test_log_print_empty_message(capsys):
    log_print("")
    captured = capsys.readouterr().out
    assert captured == "\n"
