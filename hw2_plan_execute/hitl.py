"""Human-in-the-Loop: підтвердження ризикових дій через interrupt() у LangGraph.

Потік HITL:
1. executor обирає ризиковий tool (book_hotel). Граф НЕ виконує його, а переходить
   у вузол approval (plan_execute.py).
2. approval викликає request_approval() → interrupt(payload). Граф зупиняється,
   стан зберігається в checkpointer (SQLite). Payload показує людині назву дії,
   аргументи та крок плану.
3. Людина відповідає одним із рішень:
   - {"decision": "approve"}                      — виконати з початковими аргументами;
   - {"decision": "edit", "args": {...}}          — виконати зі зміненими аргументами;
   - {"decision": "reject", "reason": "..."}      — НЕ виконувати, записати відмову.
   Для сумісності з прикладом курсу приймається також {"approved": True/False}.
4. apply_decision() виконує tool лише при approve/edit; при reject повертає опис відмови.
   replanner далі бачить результат і вирішує, що робити.

Вузол approval починається з interrupt() і до нього не має побічних ефектів.
Тому повторний запуск вузла під час resume безпечний: LangGraph викличе його знову,
а interrupt() поверне відповідь людини.
"""

from typing import Any

from langgraph.types import interrupt

from tools import check_tool_args, run_tool_call


# Набір ризикових інструментів: їх виклик завжди йде через HITL
RISKY_TOOLS = {"book_hotel"}

VALID_DECISIONS = {"approve", "edit", "reject"}


def is_risky(tool_name: str) -> bool:
    """Чи потребує виклик підтвердження людини."""
    return tool_name in RISKY_TOOLS


def build_approval_request(pending: dict[str, Any]) -> dict[str, Any]:
    """Payload для людини: що саме буде зроблено і з якими параметрами."""
    return {
        "type": "approval_request",
        "step": pending["step_index"] + 1,
        "step_description": pending["step"],
        "tool": pending["tool"],
        "args": pending["args"],
        "message": (
            f"Підтвердіть ризикову дію '{pending['tool']}' (крок {pending['step_index'] + 1}). "
            f"Параметри: {pending['args']}"
        ),
    }


def normalize_decision(raw: Any) -> dict[str, Any]:
    """Приводить відповідь людини до формату {decision, args, reason}.

    Невідома або порожня відповідь трактується як reject: без явного підтвердження
    ризикова дія не виконується (безпечний режим за замовчуванням).
    """
    if isinstance(raw, str):
        raw = {"decision": raw}
    if not isinstance(raw, dict):
        return {"decision": "reject", "args": None, "reason": "некоректна відповідь оператора"}

    if "decision" in raw:
        decision = str(raw["decision"]).strip().lower()
    elif "approved" in raw:
        decision = "approve" if raw["approved"] else "reject"
    else:
        decision = "reject"

    if decision not in VALID_DECISIONS:
        return {"decision": "reject", "args": None, "reason": f"невідоме рішення '{decision}'"}
    return {
        "decision": decision,
        "args": raw.get("args") if isinstance(raw.get("args"), dict) else None,
        "reason": str(raw.get("reason", "")),
    }


def request_approval(pending: dict[str, Any]) -> dict[str, Any]:
    """Зупиняє граф через interrupt() і повертає нормалізоване рішення людини.

    Викликається всередині вузла approval. Коли граф відновлюють через
    Command(resume=...), interrupt() повертає значення resume.
    """
    raw = interrupt(build_approval_request(pending))
    return normalize_decision(raw)


def apply_decision(pending: dict[str, Any], decision: dict[str, Any], tools_by_name: dict[str, Any]) -> tuple[str, str]:
    """Виконує ризикову дію лише після підтвердження.

    Returns:
        (статус, опис результату). Статус: approved | edited | rejected | invalid.
        invalid — правка людини порушує схему інструмента, дію не виконано.
    """
    tool_name = pending["tool"]

    if decision["decision"] == "reject":
        reason = decision.get("reason") or "причину не вказано"
        return "rejected", f"ВІДХИЛЕНО ЛЮДИНОЮ ({reason}). Дію {tool_name} НЕ виконано."

    args = dict(pending["args"])
    status = "approved"
    if decision["decision"] == "edit" and decision.get("args"):
        args.update(decision["args"])  # часткове редагування: змінені поля перекривають початкові
        status = "edited"

    # Перевірка перед виконанням: відредагована дія має пройти ту саму схему, що й початкова
    error = check_tool_args(tool_name, args, tools_by_name)
    if error:
        return "invalid", f"{error} Дію {tool_name} НЕ виконано."

    outcome = run_tool_call({"name": tool_name, "args": args}, tools_by_name)
    return status, outcome
