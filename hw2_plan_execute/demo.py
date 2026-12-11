"""Демонстрація ДЗ2: Plan-and-Execute, persistence, Agentic RAG та HITL.

Запуск із папки hw2_plan_execute:
    python demo.py all             # усі сценарії (persist у два етапи з «перезапуском» процесу)
    python demo.py plan            # Завдання 1: 3 задачі різної складності
    python demo.py persist-start   # Завдання 2: зупинка посередині плану
    python demo.py persist-resume  # Завдання 2: відновлення з того самого thread_id (окремий запуск!)
    python demo.py threads         # Завдання 2: незалежність thread_id
    python demo.py rag             # Завдання 3: вибір search_knowledge та інших tools
    python demo.py hitl            # Завдання 4: approve / edit / reject

Провайдер LLM обирається через .env (див. llm.py). Без ключа запускається офлайн-заглушка.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command

from llm import get_llm_with_label
from logger import log_print
from plan_execute import (
    ALL_TOOLS,
    DB_PATH,
    EXECUTOR_PROMPT,
    build_graph,
    initial_input,
    make_config,
    open_checkpointer,
    stream_until_executor_steps,
)
from tools import BOOKING_LEDGER, reset_booking_ledger


# ═══════════════════════════════════════════════════════════════════
# Тестові дані сценаріїв
# ═══════════════════════════════════════════════════════════════════

# Завдання 1: три задачі різної складності
PLAN_TASKS = [
    ("plan-simple", "простий (1 інструмент)", "Яка погода у Львові на 2 дні?"),
    (
        "plan-medium",
        "середній (3 інструменти)",
        "Сплануй 3-денну поїздку до Львова: погода на 3 дні, пам'ятки міста і бюджет для 2 осіб за стандартним класом.",
    ),
    (
        "plan-complex",
        "складний (база знань + 3 інструменти)",
        "Ми з другом їдемо до Парижа на 4 дні. Перевір погоду в Парижі на 4 дні, порадь, що подивитися, "
        "розкажи про правила безвізу для українців у ЄС і порахуй бюджет на 2 особи за стандартним класом.",
    ),
]

# Завдання 2: довга задача, на якій імітуємо зупинку посередині плану
PERSIST_THREAD = "trip-042"
PERSIST_TASK = PLAN_TASKS[2][2]
PERSIST_STOP_AFTER = 2

# Завдання 2: дві незалежні сесії
THREAD_A = ("trip-A", "Сплануй 3-денну поїздку до Львова: погода на 3 дні, пам'ятки міста і бюджет для 2 осіб за стандартним класом.")
THREAD_B = ("trip-B", "Яка погода в Одесі на 4 дні і які там пам'ятки?")

# Завдання 3: (запит, очікуваний tool). Кроки подано без планувальника, лише вибір інструмента.
RAG_CASES = [
    ("Які правила безвізу ЄС для громадян України з біометричним паспортом?", "search_knowledge"),
    ("Яка мінімальна сума страхового покриття для шенгенської візи?", "search_knowledge"),
    ("Скільки коштує квиток на Ейфелеву вежу і чи відкрита вона щодня?", "search_knowledge"),
    ("Чи працює Лувр у вівторок?", "search_knowledge"),
    ("Що варто знати про кишенькових злодіїв у Парижі?", "search_knowledge"),
    ("Яка погода в Парижі на 3 дні?", "get_weather"),
    ("Порахуй бюджет на 4 дні для 2 осіб за стандартним класом.", "calculate_budget"),
    ("Які пам'ятки є у Львові?", "get_attractions"),
    ("Як дістатися з Києва до Львова потягом?", "find_transport"),
    ("Заброньюй готель 'Hotel Paris Centre' у Парижі: заїзд 2027-03-10, 3 ночі, 240 EUR.", "book_hotel"),
]

# Завдання 4: ризикова задача з повними параметрами
HITL_TASK = "Заброньюй готель 'Hotel Paris Centre' у Парижі: заїзд 2027-03-10, 3 ночі, загальна вартість 240 EUR."
HITL_SCENARIOS = [
    ("hitl-approve", "approve", {"decision": "approve"}),
    ("hitl-edit", "edit", {"decision": "edit", "args": {"nights": 2, "total_cost_eur": 160.0}}),
    ("hitl-reject", "reject", {"decision": "reject", "reason": "Бюджет перевищено, шукаємо дешевший варіант"}),
]


# ═══════════════════════════════════════════════════════════════════
# Допоміжні функції виводу
# ═══════════════════════════════════════════════════════════════════

def banner(title: str) -> None:
    log_print()
    log_print("═" * 78)
    log_print(title)
    log_print("═" * 78)


def show_state(values: dict[str, Any]) -> None:
    """Друкує ключові поля стану графа з мітками часу."""
    log_print(f"Ціль: {values.get('goal')}")
    log_print("План:")
    for i, step in enumerate(values.get("plan", []), start=1):
        mark = "✓" if i <= values.get("current_step", 0) else " "
        log_print(f"  [{mark}] {i}. {step}")
    log_print(f"Поточний крок (current_step): {values.get('current_step')}")
    log_print(f"Виконано executor: {values.get('executions')}, перепланувань: {values.get('replans')}")
    for result in values.get("results", []):
        log_print(f"  результат → {result[:220]}")
    if values.get("completed"):
        log_print(f"Підсумок: {values.get('final_answer')}")


def show_interrupts(out: dict[str, Any]) -> list[Any]:
    """Друкує запит на підтвердження (якщо граф зупинився) і повертає список interrupt-ів."""
    interrupts = out.get("__interrupt__") or []
    for item in interrupts:
        payload = item.value
        log_print("⏸  ГРАФ ЗУПИНЕНО через interrupt(). Потрібне підтвердження людини:")
        log_print(f"   Дія: {payload['tool']} (крок {payload['step']})")
        log_print(f"   Параметри: {payload['args']}")
    return list(interrupts)


# ═══════════════════════════════════════════════════════════════════
# Сценарії
# ═══════════════════════════════════════════════════════════════════

def scenario_plan(app) -> None:
    """Завдання 1: planner → executor → replanner на трьох задачах різної складності."""
    for thread_id, label, task in PLAN_TASKS:
        banner(f"Plan-and-Execute: {label}\nЗапит: {task}")
        out = app.invoke(initial_input(task), make_config(thread_id), durability="sync")
        show_state(out)


def scenario_persist_start(llm, path) -> None:
    """Завдання 2, етап 1: запуск і ручна зупинка посередині плану (процес завершується)."""
    banner(f"Persistence, етап 1: запуск thread_id='{PERSIST_THREAD}' і зупинка після кроку {PERSIST_STOP_AFTER}")
    conn, saver = open_checkpointer(path)
    try:
        app = build_graph(llm=llm, checkpointer=saver)
        config = make_config(PERSIST_THREAD)
        done = stream_until_executor_steps(app, config, initial_input(PERSIST_TASK), stop_after=PERSIST_STOP_AFTER)
        log_print(f"Зупинено після {done} кроків executor. Процес завершується (імітація падіння).")
        snapshot = app.get_state(config)
        log_print(f"Наступний вузол за станом у файлі: {snapshot.next}")
        show_state(snapshot.values)
    finally:
        conn.close()


def scenario_persist_resume(llm, path) -> None:
    """Завдання 2, етап 2: новий процес відновлює стан з файлу і продовжує з того самого місця."""
    banner(f"Persistence, етап 2: новий процес, відновлення thread_id='{PERSIST_THREAD}'")
    conn, saver = open_checkpointer(path)
    try:
        app = build_graph(llm=llm, checkpointer=saver)
        config = make_config(PERSIST_THREAD)
        snapshot = app.get_state(config)
        log_print(f"Стан відновлено з {Path(path).name}. Наступний вузол: {snapshot.next}")
        show_state(snapshot.values)

        log_print("\n— Продовжуємо виконання з того самого місця (invoke(None, config)) —")
        out = app.invoke(None, config, durability="sync")
        show_state(out)
    finally:
        conn.close()


def scenario_threads(app) -> None:
    """Завдання 2: різні thread_id мають незалежний стан."""
    banner("Незалежність thread_id: дві сесії в одному графі")
    (id_a, task_a), (id_b, task_b) = THREAD_A, THREAD_B
    stream_until_executor_steps(app, make_config(id_a), initial_input(task_a), stop_after=1)
    stream_until_executor_steps(app, make_config(id_b), initial_input(task_b), stop_after=1)

    before_b = app.get_state(make_config(id_b)).values
    log_print(f"[{id_a}] зупинено на кроці {app.get_state(make_config(id_a)).values['current_step']}")
    log_print(f"[{id_b}] зупинено на кроці {before_b['current_step']}")

    log_print(f"\n— Завершуємо тільки '{id_a}' —")
    out_a = app.invoke(None, make_config(id_a), durability="sync")
    after_b = app.get_state(make_config(id_b)).values
    log_print(f"[{id_a}] completed={out_a['completed']}, кроків виконано: {out_a['current_step']} з {len(out_a['plan'])}")
    log_print(
        f"[{id_b}] після завершення '{id_a}': current_step={after_b['current_step']} "
        f"(було {before_b['current_step']}) — стан НЕ змінився: {after_b['current_step'] == before_b['current_step']}"
    )

    log_print(f"\n— Завершуємо '{id_b}' —")
    out_b = app.invoke(None, make_config(id_b), durability="sync")
    log_print(f"[{id_b}] completed={out_b['completed']}, кроків виконано: {out_b['current_step']} з {len(out_b['plan'])}")


def scenario_rag(llm) -> None:
    """Завдання 3: агент сам обирає tool для кроку. Без планувальника і без маршрутизаційного коду."""
    banner("Agentic RAG: чи LLM сама обирає search_knowledge чи інший tool")
    executor_llm = llm.bind_tools(ALL_TOOLS)
    correct = 0
    log_print(f"{'Очікуваний':<18} {'Обраний LLM':<18} Запит")
    log_print("-" * 78)
    for query, expected in RAG_CASES:
        response = executor_llm.invoke([
            SystemMessage(content=EXECUTOR_PROMPT),
            HumanMessage(content=f"Початковий запит користувача: {query}\nКрок 1: {query}\nПопередні результати:\nнемає"),
        ])
        chosen = response.tool_calls[0]["name"] if response.tool_calls else "(без інструмента)"
        correct += chosen == expected
        mark = "" if chosen == expected else "  <-- не збіглося"
        log_print(f"{expected:<18} {chosen:<18} {query[:60]}{mark}")
        if chosen == "search_knowledge":
            log_print(f"{'':<37}запит до бази (англ.): {response.tool_calls[0]['args'].get('query')}")
    log_print("-" * 78)
    log_print(f"Збіг з очікуваним вибором: {correct} з {len(RAG_CASES)}")


def scenario_hitl(app) -> None:
    """Завдання 4: interrupt() перед book_hotel і три рішення людини."""
    for thread_id, label, resume_value in HITL_SCENARIOS:
        reset_booking_ledger()  # кожен сценарій починає з порожнім реєстром, щоб лічильники були читабельні
        banner(f"HITL: сценарій '{label}' (thread_id='{thread_id}')")
        config = make_config(thread_id)
        out = app.invoke(initial_input(HITL_TASK), config, durability="sync")

        # Цикл: після відхилення replanner може запропонувати ще одну спробу, яка знову потребує підтвердження
        interrupted = False
        for _round in range(3):
            interrupts = show_interrupts(out)
            if not interrupts:
                break
            interrupted = True
            log_print(f"   Ledger до рішення: {len(BOOKING_LEDGER)} бронювань")
            log_print(f"   Рішення людини: {resume_value}")
            out = app.invoke(Command(resume=resume_value), config, durability="sync")

        if not interrupted:
            log_print("Граф не дійшов до ризикової дії (LLM не викликала book_hotel).")
        show_state(app.get_state(config).values)
        log_print(f"Ledger після рішення: {len(BOOKING_LEDGER)} бронювань "
                  f"{[b['booking_id'] + ' ' + str(b['nights']) + ' ніч(ей)' for b in BOOKING_LEDGER]}")


# ═══════════════════════════════════════════════════════════════════
# Точка входу
# ═══════════════════════════════════════════════════════════════════

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # кирилиця у консолі Windows

    parser = argparse.ArgumentParser(description="Демо ДЗ2: Plan-and-Execute з persistence, RAG та HITL.")
    parser.add_argument(
        "scenario",
        choices=["all", "plan", "persist-start", "persist-resume", "threads", "rag", "hitl"],
        help="Який сценарій запустити",
    )
    parser.add_argument("--db", default=str(DB_PATH), help="Шлях до файлу SQLite (за замовчуванням agent_state.db)")
    args = parser.parse_args()

    llm, label = get_llm_with_label()
    log_print(f"LLM-провайдер: {label}")
    db_path = args.db

    def graph_with_file_checkpointer():
        conn, saver = open_checkpointer(db_path)
        return conn, build_graph(llm=llm, checkpointer=saver)

    if args.scenario == "persist-start":
        scenario_persist_start(llm, db_path)
        return
    if args.scenario == "persist-resume":
        scenario_persist_resume(llm, db_path)
        return
    if args.scenario == "rag":
        scenario_rag(llm)
        return

    if args.scenario == "all":
        conn, app = graph_with_file_checkpointer()
        try:
            scenario_plan(app)
        finally:
            conn.close()
        # Імітація перезапуску: окремий етап з новим з'єднанням і новим графом
        scenario_persist_start(llm, db_path)
        scenario_persist_resume(llm, db_path)
        scenario_rag(llm)
        conn, app = graph_with_file_checkpointer()
        try:
            scenario_threads(app)
            scenario_hitl(app)
        finally:
            conn.close()
        return

    conn, app = graph_with_file_checkpointer()
    try:
        {"plan": scenario_plan, "threads": scenario_threads, "hitl": scenario_hitl}[args.scenario](app)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
