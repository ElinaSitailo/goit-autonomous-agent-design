"""Модуль захисних механізмів агента (Safety Controls).

Містить:
1. LoopDetector — детекція повторюваних або зациклених викликів інструментів.
2. SafetyConfig — конфігурація обмежень (max_steps, timeout, max_repeats).
3. SafetyController — централізований контроль безпеки виконання ReAct-циклу.
"""

import time
import hashlib
import json
from collections.abc import Callable
from concurrent.futures import Future, wait
from contextvars import copy_context
from threading import Thread
from typing import Optional, Any, TypeVar


T = TypeVar("T")


class AgentDeadlineExceeded(TimeoutError):
    """Закінчився час, відведений на поточний запуск агента."""


class LoopDetector:
    """Детектор зациклення агента при повторюваних tool calls з однаковими аргументами."""

    def __init__(self, max_repeats: int = 3):
        """Ініціалізація детектора.

        Args:
            max_repeats: Кількість поспіль однакових викликів інструмента,
                         після якої фіксується зациклення (за замовчуванням 3).
        """
        self.max_repeats = max_repeats
        self.recent_calls: list[str] = []
        self.call_history: list[dict[str, Any]] = []

    def _hash_call(self, tool_name: str, args: dict) -> str:
        """Створює детермінований хеш виклику інструмента."""
        try:
            serialized_args = json.dumps(args, sort_keys=True, ensure_ascii=False)
        except Exception:
            serialized_args = str(sorted(args.items())) if isinstance(args, dict) else str(args)

        payload = f"{tool_name.strip().lower()}:{serialized_args}".encode("utf-8")
        return hashlib.md5(payload).hexdigest()

    def check(self, tool_name: str, args: dict) -> bool:
        """Перевіряє, чи не зациклився виклик інструмента.

        Args:
            tool_name: Назва інструмента.
            args: Словник аргументів виклику.

        Returns:
            True, якщо виявлено зациклення (max_repeats однакових викликів поспіль), інакше False.
        """
        call_hash = self._hash_call(tool_name, args)
        self.recent_calls.append(call_hash)
        self.call_history.append({"tool": tool_name, "args": args, "hash": call_hash})

        if len(self.recent_calls) >= self.max_repeats:
            last_n = self.recent_calls[-self.max_repeats:]
            if len(set(last_n)) == 1:
                return True

        return False

    def reset(self) -> None:
        """Скидає історію викликів детектора."""
        self.recent_calls.clear()
        self.call_history.clear()


class SafetyConfig:
    """Конфігурація захисних лімітів агента."""

    def __init__(
        self,
        max_steps: int = 10,
        timeout_seconds: float = 60.0,
        max_repeats: int = 3,
    ):
        """Параметри захисних механізмів.

        Args:
            max_steps: Максимальна кількість кроків у графі ReAct (за замовчуванням 10).
            timeout_seconds: Загальний ліміт часу виконання в секундах (за замовчуванням 60.0).
            max_repeats: Поріг однакових викликів для LoopDetector (за замовчуванням 3).
        """
        if max_steps < 1:
            raise ValueError("max_steps повинен бути >= 1")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds повинен бути > 0")
        if max_repeats < 2:
            raise ValueError("max_repeats повинен бути >= 2")

        self.max_steps = max_steps
        self.timeout_seconds = timeout_seconds
        self.max_repeats = max_repeats


class SafetyController:
    """Центральний контролер захисних механізмів агента."""

    def __init__(self, config: Optional[SafetyConfig] = None):
        self.config = config or SafetyConfig()
        self.loop_detector = LoopDetector(max_repeats=self.config.max_repeats)

    def is_timeout_exceeded(self, start_time: float) -> bool:
        """Перевіряє, чи не перевищено ліміт часу."""
        return self.remaining_time(start_time) <= 0

    def remaining_time(self, start_time: float) -> float:
        return self.config.timeout_seconds - (time.monotonic() - start_time)

    def run_within_deadline(self, start_time: float, operation: Callable[[], T]) -> T:
        """Обмежує очікування синхронного виклику залишком часу запуску."""
        if self.is_timeout_exceeded(start_time):
            raise AgentDeadlineExceeded

        result: Future[T] = Future()
        context = copy_context()

        def execute() -> None:
            try:
                value = context.run(operation)
            except BaseException as exc:
                result.set_exception(exc)
            else:
                result.set_result(value)

        # Синхронні виклики вже в роботі можуть завершитися після повернення агента.
        Thread(target=execute, daemon=True).start()
        if not wait([result], timeout=self.remaining_time(start_time)).done or self.is_timeout_exceeded(start_time):
            raise AgentDeadlineExceeded
        return result.result()

    def is_max_steps_exceeded(self, step_count: int) -> bool:
        """Перевіряє, чи не досягнуто ліміт кроків."""
        return step_count >= self.config.max_steps

    def check_tool_call_loop(self, tool_name: str, args: dict) -> bool:
        """Перевіряє виклик інструмента на зациклення."""
        return self.loop_detector.check(tool_name, args)

    def format_max_steps_message(self, step_count: int) -> str:
        """Формує зрозуміле користувачу повідомлення про досягнення ліміту кроків."""
        return (
            f"⚠️ [Захисний механізм] Досягнуто максимальний ліміт кроків ({self.config.max_steps}). "
            f"Виконано кроків — {step_count}. Повертаю доступні результати."
        )

    def format_timeout_message(self, elapsed_seconds: float) -> str:
        """Формує повідомлення про перевищення тайм-ауту."""
        return (
            f"⚠️ [Захисний механізм] Перевищено загальний тайм-аут виконання ({self.config.timeout_seconds} сек). "
            f"Агент припинив очікування через {elapsed_seconds:.2f} сек."
        )

    def format_loop_message(self, tool_name: str, args: dict) -> str:
        """Формує повідомлення про зупинку через зациклення."""
        return (
            f"⚠️ [Захисний механізм] Виявлено зациклення (Loop Detected)! "
            f"Модель запропонувала виклик '{tool_name}' {self.config.max_repeats} разів поспіль "
            f"з однаковими параметрами {args}. Повторний виклик заблоковано."
        )

    def reset(self) -> None:
        """Скидає внутрішній стан контролера."""
        self.loop_detector.reset()
