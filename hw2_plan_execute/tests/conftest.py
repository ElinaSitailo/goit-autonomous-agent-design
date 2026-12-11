"""Спільні фікстури тестів ДЗ2.

Тести графа працюють на OfflineScriptedLLM, тому не роблять мережевих викликів до LLM.
Тести бази знань використовують реальний ChromaDB (embedding-модель завантажується один раз).
"""

import pytest

from llm import OfflineScriptedLLM
from plan_execute import build_graph, open_checkpointer
from tools import reset_booking_ledger


@pytest.fixture(autouse=True)
def clean_booking_ledger():
    """Кожен тест починає з порожнім реєстром бронювань."""
    reset_booking_ledger()
    yield
    reset_booking_ledger()


@pytest.fixture
def offline_llm() -> OfflineScriptedLLM:
    return OfflineScriptedLLM()


@pytest.fixture
def db_path(tmp_path):
    """Окремий файл SQLite на тест (не :memory:), щоб перевіряти persistence."""
    return tmp_path / "test_state.db"


@pytest.fixture
def file_app(db_path):
    """Граф із SqliteSaver у файлі. Закриває з'єднання після тесту."""
    conn, saver = open_checkpointer(db_path)
    app = build_graph(llm=OfflineScriptedLLM(), checkpointer=saver)
    yield app
    conn.close()
