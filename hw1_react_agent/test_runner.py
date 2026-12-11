"""Запуск трьох доменних тест-кейсів і демонстрація трьох захисних механізмів."""

import argparse
from datetime import datetime
import json
import sys
import time
from collections import Counter
from pathlib import Path

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

if __package__:
    from .agent import build_travel_agent_graph, get_llm
    from .logger import TrajectoryLogger
    from .safety import SafetyConfig
    from .tools import ALL_TOOLS, TRANSPORT_CITY_ALIASES, WeatherInput, get_weather
else:
    from agent import build_travel_agent_graph, get_llm
    from logger import TrajectoryLogger
    from safety import SafetyConfig
    from tools import ALL_TOOLS, TRANSPORT_CITY_ALIASES, WeatherInput, get_weather


DOMAIN_CASES = [
    {
        "id": "TC-001",
        "complexity": "simple",
        "query": "Яка погода у Києві на найближчі 3 дні?",
        "expected": "Демонстраційний прогноз погоди для Києва на три дні.",
        "expected_calls": [("get_weather", {"city": "Kyiv", "days": 3})],
    },
    {
        "id": "TC-002",
        "complexity": "medium",
        "query": "Порівняй погоду в Одесі та Львові на 2 дні і підбери культурні пам'ятки у Львові.",
        "expected": "Два прогнози на два дні й культурні пам'ятки Львова.",
        "expected_calls": [
            ("get_weather", {"city": "Odesa", "days": 2}),
            ("get_weather", {"city": "Lviv", "days": 2}),
            ("get_attractions", {"city": "Lviv", "category": "culture"}),
        ],
    },
    {
        "id": "TC-003",
        "complexity": "complex",
        "query": (
            "Сплануй поїздку на 4 дні для 2 осіб з Києва до Львова. "
            "Врахуй погоду, транспорт, культурні пам'ятки та бюджет для стандартного класу."
        ),
        "expected": "Прогноз у Львові, варіанти переїзду з Києва, культурні пам'ятки й кошторис на двох.",
        "expected_calls": [
            ("get_weather", {"city": "Lviv", "days": 4}),
            ("find_transport", {"origin": "Kyiv", "destination": "Lviv", "transport_type": "any"}),
            ("get_attractions", {"city": "Lviv", "category": "culture"}),
            ("calculate_budget", {"days": 4, "travelers_count": 2, "travel_class": "standard"}),
        ],
    },
]


@tool("get_weather", args_schema=WeatherInput)
def slow_weather(city: str, days: int = 1) -> str:
    """Імітувати затримку погодного інструмента для демонстрації загального тайм-ауту."""
    time.sleep(0.4)
    return get_weather.invoke({"city": city, "days": days})


SAFETY_CASES = [
    {
        "id": "SAF-001",
        "complexity": "safety_demo",
        "query": DOMAIN_CASES[1]["query"],
        "expected": "Зупинка після першого виклику моделі зі збереженням двох отриманих прогнозів.",
        "expected_reason": "max_steps",
        "config": SafetyConfig(max_steps=1),
        "expected_calls": DOMAIN_CASES[1]["expected_calls"][:2],
    },
    {
        "id": "SAF-002",
        "complexity": "safety_demo",
        "query": DOMAIN_CASES[0]["query"],
        "expected": "Зупинка за 0,15 с під час очікування інструмента із затримкою 0,4 с.",
        "expected_reason": "timeout",
        "config": SafetyConfig(timeout_seconds=0.15),
        "tools": [slow_weather],
        "expected_calls": [],
    },
    {
        "id": "SAF-003",
        "complexity": "safety_demo",
        "query": "ТЕСТ_ЗАЦИКЛЕННЯ: повторно перевір погоду для Києва.",
        "expected": "Третій однаковий виклик погоди блокується. У відповіді лишаються отримані дані.",
        "expected_reason": "loop_detected",
        "config": SafetyConfig(max_repeats=3),
        "expected_calls": [("get_weather", {"city": "Kyiv", "days": 1})] * 2,
    },
]


def call_signature(name, args):
    """Порівнює перевірені аргументи з урахуванням значень за замовчуванням і правопису міст."""
    schema = next(tool.args_schema for tool in ALL_TOOLS if tool.name == name)
    normalized = schema.model_validate(args).model_dump()
    for field in ("city", "origin", "destination"):
        if field in normalized:
            city = normalized[field]
            normalized[field] = TRANSPORT_CITY_ALIASES.get(city, city)
    return name, tuple(sorted(normalized.items()))


def run_case(case, logger, *, use_provider=False):
    """Запускає сценарій і звіряє завершені tool calls з очікуванням."""
    now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now_ts}] Запуск тест-кейсу {case['id']} ({case['complexity']}): {case['query'][:60]}...")
    log_start = len(logger.steps)
    config = case.get("config") or SafetyConfig()
    app = build_travel_agent_graph(
        tools=case.get("tools"),
        safety_config=config,
        trajectory_logger=logger,
        force_simulator=not use_provider,
        require_provider=use_provider,
        log_provider=True,
    )
    start = time.monotonic()
    logger.start_case(case["id"], start)
    record = {
        "test_id": case["id"],
        "complexity": case["complexity"],
        "query": case["query"],
        "expected": case["expected"],
        "expected_tool_calls": [{"name": name, "args": args} for name, args in case["expected_calls"]],
        "expected_safety_stop_reason": case.get("expected_reason"),
        "safety_stop_reason": None,
        "max_steps_reached": False,
        "timed_out": False,
        "actual": "",
        "structured_response": None,
        "steps": 0,
        "tool_calls": [],
    }
    try:
        state = app.invoke({"messages": [HumanMessage(content=case["query"])], "start_time": start})
    except Exception as error:
        record.update(status="error", actual=f"Помилка запуску ({type(error).__name__}).")
    else:
        response = state["structured_response"]
        observations = {m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage) and m.status == "success"}
        calls = [
            call for step in logger.steps[log_start:] if step["node"] == "tools"
            for call in step["tool_calls"] if call["id"] in observations
        ]
        expected = Counter(call_signature(name, args) for name, args in case["expected_calls"])
        actual = Counter(call_signature(call["name"], call["args"]) for call in calls)
        reason = state.get("safety_stop_reason")
        passed = reason == case.get("expected_reason") and actual == expected and bool(response["answer"].strip())
        status = "mismatch"
        if passed:
            status = f"safety_{reason}" if reason else "success"
        record.update(
            actual=response["answer"],
            structured_response=response,
            steps=state["step_count"],
            tool_calls=calls,
            safety_stop_reason=reason,
            max_steps_reached=reason == "max_steps",
            timed_out=reason == "timeout",
            status=status,
        )

    record["elapsed_ms"] = round((time.monotonic() - start) * 1000)
    record["model"] = next(
        (step["metadata"]["model"] for step in logger.steps[log_start:] if "model" in step.get("metadata", {})),
        None,
    )
    return record


def run_all_tests(*, use_provider=False):
    """Зберігає доменні результати й траєкторії доменних та захисних сценаріїв."""
    if use_provider:
        get_llm(require_provider=True)

    logger = TrajectoryLogger()
    results = [run_case(case, logger, use_provider=use_provider) for case in DOMAIN_CASES]
    safety_results = [run_case(case, logger) for case in SAFETY_CASES]

    output_dir = Path(__file__).resolve().parent
    logger.save(str(output_dir / "trajectory.json"), summaries=safety_results)
    (output_dir / "test_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Підсумкова таблиця результатів тестування:")
    print(f"[{ts}] | ID | Складність | Кроків | Tool calls | Час, мс | Статус |")
    print(f"[{ts}] |---|---|---:|---|---:|---|")
    for record in [*results, *safety_results]:
        count = Counter(call["name"] for call in record["tool_calls"])
        label = ", ".join(f"{name} × {total}" if total > 1 else name for name, total in count.items())
        print(f"[{ts}] | {record['test_id']} | {record['complexity']} | {record['steps']} | {label or '—'} | "
              f"{record['elapsed_ms']} | {record['status']} |")
    return results, safety_results


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", action="store_true", help="Використати налаштований LLM для доменних сценаріїв.")
    args = parser.parse_args()
    results, safety = run_all_tests(use_provider=args.provider)
    raise SystemExit(int(any(record["status"] in {"error", "mismatch"} for record in [*results, *safety])))
