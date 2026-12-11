"""Тести HITL: interrupt() перед ризиковим tool і сценарії approve / edit / reject."""

from langgraph.types import Command

from hitl import normalize_decision
from llm import OfflineScriptedLLM
from plan_execute import build_graph, initial_input, make_config
from tools import BOOKING_LEDGER

BOOKING_TASK = "Заброньюй готель 'Hotel Paris Centre' у Парижі: заїзд 2027-03-10, 3 ночі, 240 EUR."


def _start(app, thread):
    return app.invoke(initial_input(BOOKING_TASK), make_config(thread), durability="sync")


def test_graph_interrupts_before_risky_tool_with_details(file_app):
    out = _start(file_app, "hitl-pause")
    interrupts = out.get("__interrupt__") or []
    assert len(interrupts) == 1
    payload = interrupts[0].value
    assert payload["type"] == "approval_request"
    assert payload["tool"] == "book_hotel"
    assert payload["args"]["nights"] == 3
    # До підтвердження дія не виконана
    assert BOOKING_LEDGER == []
    assert file_app.get_state(make_config("hitl-pause")).next == ("approval",)


def test_approve_executes_tool_once(file_app):
    config = make_config("hitl-approve")
    _start(file_app, "hitl-approve")
    out = file_app.invoke(Command(resume={"decision": "approve"}), config, durability="sync")
    assert len(BOOKING_LEDGER) == 1
    assert any("book_hotel [approved]" in result for result in out["results"])
    assert out["completed"] is True


def test_reject_does_not_execute_tool(file_app):
    config = make_config("hitl-reject")
    _start(file_app, "hitl-reject")
    out = file_app.invoke(
        Command(resume={"decision": "reject", "reason": "занадто дорого"}), config, durability="sync"
    )
    assert BOOKING_LEDGER == []
    assert any("ВІДХИЛЕНО ЛЮДИНОЮ (занадто дорого)" in result for result in out["results"])
    assert out["completed"] is True


def test_edit_executes_tool_with_changed_arguments(file_app):
    config = make_config("hitl-edit")
    _start(file_app, "hitl-edit")
    file_app.invoke(
        Command(resume={"decision": "edit", "args": {"nights": 2, "total_cost_eur": 160.0}}),
        config,
        durability="sync",
    )
    assert len(BOOKING_LEDGER) == 1
    assert BOOKING_LEDGER[0]["nights"] == 2
    assert BOOKING_LEDGER[0]["total_cost_eur"] == 160.0


def test_unknown_decision_is_treated_as_reject(file_app):
    config = make_config("hitl-unknown")
    _start(file_app, "hitl-unknown")
    file_app.invoke(Command(resume={"decision": "maybe"}), config, durability="sync")
    assert BOOKING_LEDGER == []


def test_normalize_decision_accepts_legacy_approved_flag():
    assert normalize_decision({"approved": True})["decision"] == "approve"
    assert normalize_decision({"approved": False})["decision"] == "reject"
    assert normalize_decision(None)["decision"] == "reject"


class InvalidBookingLLM(OfflineScriptedLLM):
    """Заглушка, яка пропонує book_hotel з порушеною схемою (nights=40 при обмеженні 1–30)."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop, run_manager, **kwargs)
        for call in result.generations[0].message.tool_calls:
            if call["name"] == "book_hotel":
                call["args"]["nights"] = 40
        return result


def test_invalid_risky_call_never_reaches_approval():
    # Без checkpointer: якщо б граф дійшов до interrupt(), він упав би — тому тест це теж перевіряє
    app = build_graph(llm=InvalidBookingLLM())
    out = app.invoke(initial_input(BOOKING_TASK), make_config("hitl-invalid"))
    assert not out.get("__interrupt__")
    assert BOOKING_LEDGER == []
    assert any("Помилка валідації аргументів book_hotel" in result for result in out["results"])
    assert out["completed"] is True


def test_invalid_edit_is_not_executed(file_app):
    config = make_config("hitl-bad-edit")
    _start(file_app, "hitl-bad-edit")
    out = file_app.invoke(
        Command(resume={"decision": "edit", "args": {"nights": 40}}), config, durability="sync"
    )
    assert BOOKING_LEDGER == []
    assert any("book_hotel [invalid]" in result for result in out["results"])
    assert out["completed"] is True
