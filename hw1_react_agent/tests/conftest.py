"""Конфігурація pytest для тестів hw1_react_agent."""

import sys
from pathlib import Path

# Додаємо батьківську директорію (hw1_react_agent) до sys.path для безпомилкового імпорту модулів
PACKAGE_DIR = str(Path(__file__).resolve().parent.parent)
while PACKAGE_DIR in sys.path:
    sys.path.remove(PACKAGE_DIR)
sys.path.insert(0, PACKAGE_DIR)

# Видаляємо з sys.path шляхи hw2 для уникнення колізій однакових назв модулів
for p in list(sys.path):
    if "hw2" in p.lower():
        sys.path.remove(p)

# Очищуємо кеш модулів з однаковими назвами
for mod in ["tools", "agent", "logger", "safety"]:
    sys.modules.pop(mod, None)
