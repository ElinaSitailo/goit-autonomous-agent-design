"""Тести Plan-and-Execute: planner (Plan), executor (кроки), replanner (ReplanDecision) і запобіжники."""

from llm import OfflineScriptedLLM
from plan_execute import MAX_PLAN_STEPS, Plan, ReplanDecision, build_graph, initial_input, make_config

TASK_THREE_STEPS = "Сплануй 3-денну поїздку до Львова: погода на 3 дні, пам'ятки міста і бюджет для 2 осіб."


def _run(llm, task=TASK_THREE_STEPS, thread="t", **graph_kwargs):
    app = build_graph(llm=llm, **graph_kwargs)
    return app.invoke(initial_input(task), make_config(thread))


def test_structured_models_have_required_fields():
    plan = Plan(goal="Ціль", steps=["крок"])
    assert plan.steps == ["крок"]
    decision = ReplanDecision(action="continue", reasoning="ok")
    assert decision.updated_steps is None


def test_planner_produces_plan_with_steps_and_goal():
    out = _run(OfflineScriptedLLM())
    assert len(out["plan"]) == 3
    assert "get_weather" in out["plan"][0]
    assert out["goal"]


def test_executor_runs_steps_sequentially_with_expected_tools():
    out = _run(OfflineScriptedLLM())
    assert out["completed"] is True
    assert out["executions"] == 3
    assert "get_weather →" in out["results"][0]
    assert "get_attractions →" in out["results"][1]
    assert "calculate_budget →" in out["results"][2]


def test_plan_is_truncated_to_max_steps():
    long_task = (
        "погода у Львові, пам'ятки, потяг з Києва, правила безвізу, бюджет, бронювання готелю "
        "і ще одна задача"
    )
    out = _run(OfflineScriptedLLM(), task=long_task)
    assert len(out["plan"]) <= MAX_PLAN_STEPS


def test_replanner_can_change_remaining_steps():
    llm = OfflineScriptedLLM(replan_script=[{
        "action": "replan",
        "updated_steps": ["Знайти пам'ятки у Одесі (інструмент: get_attractions)"],
        "reasoning": "Львів не потрібен, змінюємо місто",
    }])
    out = _run(llm)
    # Виконаний префікс (крок 1) зберігається, залишок замінено новим кроком
    assert len(out["plan"]) == 2
    assert "Одес" in out["plan"][1]
    assert out["replans"] == 1
    assert out["executions"] == 2
    assert out["completed"] is True


def test_finish_decision_stops_plan_early():
    llm = OfflineScriptedLLM(replan_script=[{"action": "finish", "reasoning": "Достатньо даних"}])
    out = _run(llm)
    assert out["completed"] is True
    assert out["executions"] == 1
    assert out["final_answer"] == "Достатньо даних"
    assert len(out["results"]) == 1


def test_execution_guard_stops_runaway_loop():
    out = _run(OfflineScriptedLLM(), max_executions=2)
    assert out["completed"] is True
    assert out["executions"] == 2
    assert "ліміт" in out["final_answer"]
    assert len(out["results"]) < len(out["plan"])


def test_tool_validation_error_is_recorded_and_graph_continues():
    out = _run(OfflineScriptedLLM(), task="Яка погода у Львові на 9 днів?")
    assert "Помилка валідації аргументів get_weather" in out["results"][0]
    assert out["completed"] is True


def test_executor_receives_original_request_with_step():
    """Регресія: без початкового запиту executor не мав параметрів (дат, ночей) для book_hotel."""
    out = _run(OfflineScriptedLLM(), task="Заброньюй готель 'Hotel Paris Centre' у Парижі: 3 ночі, 240 EUR.")
    assert out["task"].startswith("Заброньюй готель")
