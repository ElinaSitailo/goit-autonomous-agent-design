"""Тести для захисних механізмів (safety.py) та логера (logger.py).

Перевіряється:
1. LoopDetector детектує 3 однакові виклики поспіль.
2. SafetyController коректно оцінює timeout та max_steps.
3. TrajectoryLogger записує кроки та коректно експортує у JSON.
"""

import time
import os
import tempfile
import json
import pytest
from safety import LoopDetector, SafetyConfig, SafetyController
from logger import TrajectoryLogger


class TestLoopDetector:
    """Тестування виявлення зациклення."""

    def test_no_loop_on_different_calls(self):
        detector = LoopDetector(max_repeats=3)
        assert not detector.check("get_weather", {"city": "Kyiv", "days": 1})
        assert not detector.check("get_weather", {"city": "Lviv", "days": 1})
        assert not detector.check("get_weather", {"city": "Kyiv", "days": 2})

    def test_loop_detected_after_max_repeats(self):
        detector = LoopDetector(max_repeats=3)
        args = {"city": "Kyiv", "days": 1}
        assert not detector.check("get_weather", args)
        assert not detector.check("get_weather", args)
        assert detector.check("get_weather", args) # 3-й однаковий виклик -> зациклення!

    def test_reset_clears_history(self):
        detector = LoopDetector(max_repeats=3)
        args = {"city": "Kyiv", "days": 1}
        detector.check("get_weather", args)
        detector.check("get_weather", args)
        detector.reset()
        assert not detector.check("get_weather", args)


class TestSafetyController:
    """Тестування лімітів кроків та часу."""

    def test_max_steps_exceeded(self):
        controller = SafetyController(SafetyConfig(max_steps=5))
        assert not controller.is_max_steps_exceeded(4)
        assert controller.is_max_steps_exceeded(5)
        assert controller.is_max_steps_exceeded(6)
        msg = controller.format_max_steps_message(5)
        assert "5" in msg
        assert "ліміт кроків" in msg

    def test_timeout_exceeded(self):
        controller = SafetyController(SafetyConfig(timeout_seconds=0.1))
        start_time = time.monotonic() - 0.2 # 0.2 сек тому
        assert controller.is_timeout_exceeded(start_time)
        msg = controller.format_timeout_message(0.2)
        assert "тайм-аут" in msg

    def test_loop_delegation(self):
        controller = SafetyController(SafetyConfig(max_repeats=2))
        args = {"city": "Odesa"}
        assert not controller.check_tool_call_loop("get_weather", args)
        assert controller.check_tool_call_loop("get_weather", args)
        msg = controller.format_loop_message("get_weather", args)
        assert "Loop Detected" in msg


class TestTrajectoryLogger:
    """Тестування логування траєкторії."""

    def test_log_and_save(self):
        logger = TrajectoryLogger()
        logger.start_new_session()
        logger.log_step(1, "agent", "query", "tool call", ["get_weather"])
        logger.log_step(2, "tools", "get_weather(Kyiv)", "Kyiv: 18°C")

        data = logger.to_dict()
        assert data["total_steps"] == 2
        assert len(data["trajectory"]) == 2

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            logger.save(tmp_path)
            with open(tmp_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            assert loaded["total_steps"] == 2
            assert loaded["trajectory"][0]["node"] == "agent"
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
