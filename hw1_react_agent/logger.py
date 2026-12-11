"""Модуль логування траєкторії виконання агента (Trajectory Logger).

Зберігає кожен крок графа LangGraph:
- номер кроку (step)
- назва вузла (node: agent, tools, formatter тощо)
- вхідні дані (input)
- вихідні дані (output)
- виклики інструментів (tool_calls)
- часова мітка (timestamp)
- час виконання кроку та сумарний час (elapsed_ms)
"""

import json
import time
from datetime import datetime, timezone
from typing import Any, Optional


class TrajectoryLogger:
    """Логер траєкторії виконання ReAct-агента у JSON форматі."""

    def __init__(self):
        """Ініціалізація логера."""
        self.steps: list[dict[str, Any]] = []
        self.start_time: float = time.monotonic()
        self.last_step_time: float = self.start_time
        self.case_start_time: float = self.start_time
        self.case_id: Optional[str] = None

    def start_new_session(self) -> None:
        """Починає нову сесію логування."""
        self.steps.clear()
        self.start_time = time.monotonic()
        self.last_step_time = self.start_time
        self.case_start_time = self.start_time
        self.case_id = None

    def start_case(self, case_id: str, start_time: float) -> None:
        """Позначає початок тест-кейсу в спільній траєкторії."""
        self.case_id = case_id
        self.case_start_time = start_time
        self.last_step_time = start_time

    def log_step(
        self,
        step_num: int,
        node: str,
        input_data: Any,
        output_data: Any,
        tool_calls: Optional[list] = None,
        metadata: Optional[dict] = None,
    ) -> dict[str, Any]:
        """Записує окремий крок виконання в історію траєкторії.

        Args:
            step_num: Номер поточного кроку.
            node: Назва вузла графа (наприклад, 'agent', 'tools', 'formatter').
            input_data: Вхідні дані кроку або текстовий опис.
            output_data: Вихідні дані кроку або згенерована відповідь.
            tool_calls: Список інструментів або викликів на цьому кроці.
            metadata: Додаткові метадані.

        Returns:
            Словник запису кроку.
        """
        now = time.monotonic()
        step_duration_ms = int((now - self.last_step_time) * 1000)
        total_elapsed_ms = int((now - self.case_start_time) * 1000)
        self.last_step_time = now

        # Обмежуємо завеликі рядки для компактності JSON, але зберігаємо сутність
        input_str = str(input_data)
        if len(input_str) > 800:
            input_str = input_str[:800] + "... [обрізано для логу]"

        output_str = str(output_data)
        if len(output_str) > 800:
            output_str = output_str[:800] + "... [обрізано для логу]"

        record = {
            "step": step_num,
            "node": node,
            "input": input_str,
            "output": output_str,
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "step_duration_ms": step_duration_ms,
            "elapsed_ms": total_elapsed_ms,
        }

        if metadata:
            record["metadata"] = metadata
        if self.case_id is not None:
            record["test_id"] = self.case_id

        self.steps.append(record)
        return record

    def to_dict(self) -> dict[str, Any]:
        """Повертає всю збережену траєкторію як словник."""
        total_time_ms = int((time.monotonic() - self.start_time) * 1000)
        return {
            "total_steps": len(self.steps),
            "total_time_ms": total_time_ms,
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
            "trajectory": self.steps,
        }

    def save(self, filepath: str = "trajectory.json", *, summaries: Optional[list[dict[str, Any]]] = None) -> None:
        """Зберігає траєкторію у JSON-файл з підтримкою UTF-8."""
        data = self.to_dict()
        if summaries is not None:
            data["safety_demos"] = summaries
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts}] Траєкторію успішно збережено у: {filepath} ({len(self.steps)} кроків)")
