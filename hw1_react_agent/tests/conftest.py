"""Конфігурація pytest для тестів hw1_react_agent."""

import sys
from pathlib import Path

# Додаємо батьківську директорію (hw1_react_agent) до sys.path для безпомилкового імпорту модулів
PACKAGE_DIR = Path(__file__).resolve().parent.parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))
