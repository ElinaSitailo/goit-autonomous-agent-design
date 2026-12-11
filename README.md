# Автономні агенти в LangGraph

Репозиторій містить виконання завдань курсу з розробки автономних агентів:
- **[Домашнє завдання №1](hw1_react_agent/README.md)**: ReAct-агент у LangGraph із Pydantic v2 валідацією, захисними механізмами та логуванням траєкторії.
- **[Домашнє завдання №2](hw2_plan_execute/README.md)**: Plan-and-Execute агент із SQLite-пам'яттю (`SqliteSaver`), Agentic RAG на базі `ChromaDB` та Human-in-the-Loop (`interrupt()`).

Усі виклики логування та виводу в консоль виконуються з точними часовими мітками у форматі `[YYYY-MM-DD HH:MM:SS]`.

---

## Швидкий запуск

### Домашнє завдання №1 (ReAct-агент)
```bash
python hw1_react_agent/agent.py
python hw1_react_agent/test_runner.py
```

### Домашнє завдання №2 (Plan-and-Execute)
```bash
python hw2_plan_execute/demo.py plan
python hw2_plan_execute/demo.py hitl
```

### Запуск тестів
```bash
python -m pytest
```
