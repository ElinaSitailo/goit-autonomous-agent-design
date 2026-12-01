"""Тести для модуля ReAct-агента (agent.py).

Перевіряється:
1. Робота ReAct-циклу: запит користувача -> виклик інструменту -> фінальна структурована відповідь.
2. Структурований вивід AgentStructuredResponse.
3. Коректне спрацювання захисних механізмів:
   - max_steps
   - timeout
   - loop detection
"""

import time
from threading import Event

from langchain_core.messages import HumanMessage
from agent import build_travel_agent_graph, SimulatedTravelAgentLLM
from safety import SafetyConfig
from logger import TrajectoryLogger


class TestTravelAgentGraph:
    """Тестування LangGraph графа туристичного агента."""

    def test_simple_weather_query(self):
        logger = TrajectoryLogger()
        app = build_travel_agent_graph(trajectory_logger=logger, force_simulator=True)

        res = app.invoke({
            "messages": [HumanMessage(content="Яка погода у Києві на 2 дні?")],
            "step_count": 0,
            "start_time": time.monotonic(),
            "safety_stop_reason": None,
            "structured_response": None,
            "tools_called_history": [],
        })

        assert res["step_count"] >= 2
        assert res["structured_response"] is not None
        assert "get_weather" in res["structured_response"]["tools_used"]
        assert len(logger.steps) >= 3

    def test_structured_output_fields(self):
        app = build_travel_agent_graph(force_simulator=True)
        res = app.invoke({
            "messages": [HumanMessage(content="Розрахуй бюджет поїздки на 4 дні для 2 осіб")],
            "step_count": 0,
            "start_time": time.monotonic(),
            "safety_stop_reason": None,
            "structured_response": None,
            "tools_called_history": [],
        })

        structured = res["structured_response"]
        assert "answer" in structured
        assert "confidence" in structured
        assert "sources" in structured
        assert "tools_used" in structured
        assert "calculate_budget" in structured["tools_used"]

    def test_safety_max_steps_stop(self):
        cfg = SafetyConfig(max_steps=1)
        app = build_travel_agent_graph(safety_config=cfg, force_simulator=True)

        res = app.invoke({
            "messages": [HumanMessage(content="Яка погода у Львові на 2 дні?")],
        })

        assert res.get("safety_stop_reason") == "max_steps"
        assert res["step_count"] == 1
        assert "ліміт кроків" in res["structured_response"]["answer"]
        assert "День 2" in res["structured_response"]["answer"]

    def test_safety_timeout_stop(self):
        cfg = SafetyConfig(timeout_seconds=0.01)
        app = build_travel_agent_graph(safety_config=cfg, force_simulator=True)

        res = app.invoke({
            "messages": [HumanMessage(content="Погода в Одесі")],
            "step_count": 0,
            "start_time": time.monotonic() - 1.0, # Прострочений час
            "safety_stop_reason": None,
            "structured_response": None,
            "tools_called_history": [],
        })

        assert res.get("safety_stop_reason") == "timeout"
        assert "тайм-аут" in res["structured_response"]["answer"]

    def test_timeout_during_model_call(self, monkeypatch):
        started = Event()
        release = Event()
        generate = SimulatedTravelAgentLLM._generate

        def slow_generate(self, *args, **kwargs):
            started.set()
            release.wait(2)
            return generate(self, *args, **kwargs)

        monkeypatch.setattr(SimulatedTravelAgentLLM, "_generate", slow_generate)
        app = build_travel_agent_graph(safety_config=SafetyConfig(timeout_seconds=0.2), force_simulator=True)
        start = time.monotonic()
        try:
            res = app.invoke({"messages": [HumanMessage(content="Яка погода у Львові?")]})
            assert started.is_set()
            assert time.monotonic() - start < 1
            assert res["safety_stop_reason"] == "timeout"
            assert res["structured_response"]["tools_used"] == []
        finally:
            release.set()

    def test_safety_loop_detection_stop(self):
        cfg = SafetyConfig(max_repeats=2)
        app = build_travel_agent_graph(safety_config=cfg, force_simulator=True)

        for _ in range(2):
            res = app.invoke({"messages": [HumanMessage(content="ТЕСТ_ЗАЦИКЛЕННЯ: Яка погода?")]})
            assert res["safety_stop_reason"] == "loop_detected"
            assert res["tools_called_history"] == ["get_weather"]
            assert res["step_count"] == 2
            assert "Loop Detected" in res["structured_response"]["answer"]

    def test_invalid_tool_input_returns_validation_message(self):
        app = build_travel_agent_graph(force_simulator=True)
        res = app.invoke({"messages": [HumanMessage(content="Яка погода у Львові на 9 днів?")]})
        assert "від 1 до 7" in res["structured_response"]["answer"]
        assert res["structured_response"]["tools_used"] == []
