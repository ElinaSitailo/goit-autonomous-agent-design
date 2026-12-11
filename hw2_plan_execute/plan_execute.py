"""Plan-and-Execute у LangGraph: planner → executor → [approval] → replanner → ...

Вузли графа:
- planner    — з’ясовує ціль і складає план (Plan через with_structured_output);
- executor   — виконує ОДИН поточний крок плану через tool calling;
- approval   — HITL-пауза interrupt() перед ризиковим tool (hitl.py);
- replanner  — після кроку обирає continue / replan / finish (ReplanDecision).

Маршрути:
START → planner → executor → replanner → (executor | END)
                     └→ approval → replanner   (якщо executor обрав ризиковий tool)

Стан зберігається через SqliteSaver (файл), тому виконання можна відновити з того самого
thread_id після перезапуску процесу. Див. open_checkpointer() і make_config().
"""

import operator
import sqlite3
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from hitl import apply_decision, is_risky, request_approval
from knowledge import search_knowledge
from llm import get_llm_with_label
from logger import setup_logger
from tools import (
    book_hotel,
    calculate_budget,
    check_tool_args,
    find_transport,
    get_attractions,
    get_weather,
    run_tool_call,
)


HW2_DIR = Path(__file__).resolve().parent
DB_PATH = HW2_DIR / "agent_state.db"

MAX_PLAN_STEPS = 5     # максимум кроків у плані (зайві обрізаються)
MAX_EXECUTIONS = 10    # запобіжник: максимум викликів executor за один запуск
MAX_REPLANS = 3        # запобіжник: максимум перепланувань

ALL_TOOLS = [get_weather, get_attractions, calculate_budget, find_transport, search_knowledge, book_hotel]
TOOLS_BY_NAME = {tool.name: tool for tool in ALL_TOOLS}

logger = setup_logger("plan_execute")


# ═══════════════════════════════════════════════════════════════════
# 1. Структуровані відповіді (Pydantic)
# ═══════════════════════════════════════════════════════════════════

class Plan(BaseModel):
    """План виконання задачі, який повертає planner."""

    goal: str = Field(description="Головна ціль задачі одним реченням")
    steps: list[str] = Field(
        description=(
            "Упорядкований список кроків (2–5). Кожен крок — одна конкретна дія з орієнтовним "
            "інструментом у дужках, наприклад: 'Перевірити погоду у Львові (інструмент: get_weather)'"
        )
    )


class ReplanDecision(BaseModel):
    """Рішення replanner після кроку: продовжити, змінити залишок плану або завершити."""

    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "continue — виконати наступний крок як є; "
            "replan — змінити залишкові кроки; "
            "finish — ціль досягнуто або продовжувати немає сенсу"
        )
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="НОВІ залишкові кроки (лише якщо action=replan); виконані кроки не повторювати",
    )
    reasoning: str = Field(description="Коротке пояснення рішення українською")


# ═══════════════════════════════════════════════════════════════════
# 2. Стан графа
# ═══════════════════════════════════════════════════════════════════

class PlanExecuteState(TypedDict):
    """Стан, що передається між вузлами та зберігається в checkpointer."""

    messages: Annotated[list[BaseMessage], operator.add]  # журнал повідомлень для користувача
    task: str                        # початковий запит користувача (executor бачить його разом із кроком)
    goal: str
    plan: list[str]                  # поточний план (кроки)
    current_step: int                # індекс наступного кроку (0-based)
    results: list[str]               # результати виконаних кроків
    completed: bool                  # чи завершено задачу
    final_answer: Optional[str]      # підсумок від replanner
    pending_action: Optional[dict]   # ризикова дія, що чекає підтвердження людини
    executions: int                  # скільки разів executor уже виконував крок
    replans: int                     # скільки разів план змінювали


# ═══════════════════════════════════════════════════════════════════
# 3. Промпти (українською)
# ═══════════════════════════════════════════════════════════════════

PLANNER_PROMPT = """Ти — планувальник туристичного асистента. Склади план виконання задачі користувача.
Правила:
- 2–5 кроків; кожен крок — одна конкретна дія, яку можна виконати одним інструментом.
- У КОЖНОМУ кроці наведи всі конкретні параметри з задачі (міста, дати, кількість днів і ночей, назву
  готелю, суми, кількість осіб): виконавець бачить лише крок і початковий запит.
- Для кожного кроку в дужках вкажи орієнтовний інструмент:
  get_weather, get_attractions, find_transport, calculate_budget,
  search_knowledge (довідка з бази знань),
  book_hotel (РИЗИКОВА дія: бронювання — окремим кроком).
- Не додавай кроків, яких немає в задачі."""

EXECUTOR_PROMPT = """Ти — виконавець плану. Виконай ЛИШЕ поточний крок, викликавши потрібний інструмент.
Самостійно обери інструмент:
- факти, правила, ціни, поради з довідника → search_knowledge (запит АНГЛІЙСЬКОЮ);
- погода → get_weather; пам'ятки → get_attractions; маршрути → find_transport;
  бюджет → calculate_budget; бронювання → book_hotel (потребує підтвердження людини).
Не вигадуй параметрів, яких немає в кроці чи в попередніх результатах.
Якщо жоден інструмент не потрібен — дай коротку текстову відповідь."""

REPLANNER_PROMPT = """Ти — оцінювач прогресу плану. Після щойно виконаного кроку обери дію:
- continue — залишкові кроки актуальні, продовжити як є;
- replan — залишкові кроки потрібно змінити: передай updated_steps з НОВИМИ залишковими кроками;
- finish — ціль досягнуто або продовжувати немає сенсу.
Якщо людина відхилила ризикову дію, враховуй це: запропонуй альтернативу через replan
або заверши задачу з поясненням, якщо альтернативи немає."""


# ═══════════════════════════════════════════════════════════════════
# 4. Допоміжні функції стану та checkpointer
# ═══════════════════════════════════════════════════════════════════

def _last_user_text(messages: list[BaseMessage]) -> str:
    """Текст останнього запиту користувача."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.text
    return ""


def finish_step(state: dict[str, Any], outcome: str) -> dict[str, Any]:
    """Записує результат поточного кроку й переводить вказівник на наступний."""
    idx = state["current_step"]
    entry = f"Крок {idx + 1} ({state['plan'][idx]}): {outcome}"
    return {
        "results": [*state["results"], entry],
        "current_step": idx + 1,
        "pending_action": None,
        "messages": [AIMessage(content=f"Крок {idx + 1} виконано: {outcome}")],
    }


def initial_input(task: str) -> dict[str, Any]:
    """Вхідні дані для нової задачі в thread (planner заповнить решту полів)."""
    return {"messages": [HumanMessage(content=task)]}


def make_config(thread_id: str) -> dict[str, Any]:
    """Конфігурація запуску: thread_id визначає незалежну сесію зі своїм станом."""
    return {"configurable": {"thread_id": thread_id}}


def open_checkpointer(path: Path | str = DB_PATH) -> tuple[sqlite3.Connection, SqliteSaver]:
    """Відкриває SQLite-файл для SqliteSaver. Файл (не :memory:) забезпечує persistence між запусками."""
    conn = sqlite3.connect(str(path), check_same_thread=False)
    return conn, SqliteSaver(conn)


def stream_until_executor_steps(app, config: dict[str, Any], inputs: Any, stop_after: int) -> int:
    """Запускає граф і зупиняє стрім після `stop_after` кроків executor.

    Імітує падіння або ручну зупинку процесу посередині плану. Завдяки durability="sync"
    стан після останнього завершеного вузла вже записано у SQLite.
    Повертає кількість виконаних кроків executor.
    """
    seen = 0
    for chunk in app.stream(inputs, config, stream_mode="updates", durability="sync"):
        if "executor" in chunk:
            seen += 1
            if seen >= stop_after:
                break
    return seen


# ═══════════════════════════════════════════════════════════════════
# 5. Побудова графа
# ═══════════════════════════════════════════════════════════════════

def build_graph(
    llm: BaseChatModel | None = None,
    checkpointer: Any = None,
    *,
    max_executions: int = MAX_EXECUTIONS,
):
    """Створює та компілює граф Plan-and-Execute.

    Args:
        llm: LLM для всіх вузлів. Якщо None — береться з get_llm_with_label() (.env / офлайн).
        checkpointer: SqliteSaver (або інший checkpointer). Без нього HITL і persistence не працюють.
        max_executions: запобіжник від нескінченного циклу executor ↔ replanner.

    Returns:
        Скомпільований граф LangGraph.
    """
    if llm is None:
        llm, _ = get_llm_with_label()

    # Три різні «ролі» однієї LLM: structured output для planner/replanner, tool calling для executor
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(ReplanDecision)
    executor_llm = llm.bind_tools(ALL_TOOLS)

    # ── ВУЗОЛ 1: planner ──
    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Складає план через Plan (structured output)."""
        task = _last_user_text(state["messages"])
        logger.info("Planner: формування плану для задачі: '%s'", task[:70])
        plan: Plan = planner_llm.invoke([SystemMessage(content=PLANNER_PROMPT), HumanMessage(content=task)])
        steps = plan.steps[:MAX_PLAN_STEPS]
        logger.info("Planner: складено план із %d кроків (ціль: %s)", len(steps), plan.goal[:60])
        numbered = "\n".join(f"{i}. {step}" for i, step in enumerate(steps, start=1))
        return {
            "task": task,
            "goal": plan.goal,
            "plan": steps,
            "current_step": 0,
            "results": [],
            "completed": not steps,
            "final_answer": None,
            "pending_action": None,
            "executions": 0,
            "replans": 0,
            "messages": [AIMessage(content=f"Ціль: {plan.goal}\nПлан:\n{numbered}")],
        }

    # ── ВУЗОЛ 2: executor (ОДИН крок за ітерацію) ──
    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        """Виконує поточний крок: LLM обирає tool, звичайні tools виконуються одразу.

        Ризикова дія НЕ виконується тут: executor лише записує pending_action,
        а граф переходить у approval, де спрацьовує interrupt().
        """
        idx = state["current_step"]
        step = state["plan"][idx]
        logger.info("Executor: крок %d/%d ('%s')", idx + 1, len(state["plan"]), step[:70])
        context = "\n".join(state["results"]) or "немає"
        response = executor_llm.invoke([
            SystemMessage(content=EXECUTOR_PROMPT),
            HumanMessage(content=(
                f"Початковий запит користувача: {state['task']}\n"
                f"Крок {idx + 1}: {step}\n"
                f"Попередні результати:\n{context}"
            )),
        ])
        calls = list(response.tool_calls or [])
        update: dict[str, Any] = {"executions": state["executions"] + 1}

        if not calls:
            return {**update, **finish_step(state, f"без інструмента: {response.text}")}

        outputs: list[str] = []
        for position, call in enumerate(calls):
            if is_risky(call["name"]):
                # Перевірка схеми ДО паузи: людина не підтверджує дію, яка однаково впаде на валідації
                error = check_tool_args(call["name"], call["args"] or {}, TOOLS_BY_NAME)
                if error:
                    outputs.append(f"{call['name']} → {error}")
                    continue
                # Виклики після ризикового відкладаються: їх не виконуємо без підтвердження
                return {
                    **update,
                    "pending_action": {
                        "step_index": idx,
                        "step": step,
                        "tool": call["name"],
                        "args": call["args"],
                        "prior_outputs": outputs,
                        "deferred": [c["name"] for c in calls[position + 1:]],
                    },
                    "messages": [AIMessage(content=f"Очікує підтвердження людини: {call['name']}")],
                }
            outputs.append(f"{call['name']} → {run_tool_call(call, TOOLS_BY_NAME)}")
        return {**update, **finish_step(state, "; ".join(outputs))}

    # ── ВУЗОЛ 3: approval (HITL) ──
    def approval_node(state: PlanExecuteState) -> dict[str, Any]:
        """Зупиняє граф через interrupt() і виконує ризикову дію лише після підтвердження."""
        pending = state["pending_action"]
        logger.warning("Approval: очікує підтвердження ризикової дії '%s'", pending["tool"])
        decision = request_approval(pending)  # тут граф зупиняється (або повертає рішення при resume)
        status, outcome = apply_decision(pending, decision, TOOLS_BY_NAME)
        logger.info("Approval: виконано дію '%s' зі статусом [%s]", pending["tool"], status)
        parts = [*pending["prior_outputs"], f"{pending['tool']} [{status}] → {outcome}"]
        if pending["deferred"]:
            parts.append(f"відкладено без виконання: {', '.join(pending['deferred'])}")
        return finish_step(state, "; ".join(parts))

    # ── ВУЗОЛ 4: replanner ──
    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Після кроку вирішує: continue, replan (змінити залишок) або finish."""
        if state["executions"] >= max_executions:
            return {
                "completed": True,
                "final_answer": f"Зупинено: досягнуто ліміт {max_executions} викликів executor.",
                "messages": [AIMessage(content="Зупинено запобіжником: ліміт кроків.")],
            }

        plan, idx = state["plan"], state["current_step"]
        remaining = plan[idx:]
        done_lines = "\n".join(f"{i}. [виконано] {s}" for i, s in enumerate(plan[:idx], start=1))
        todo_lines = "\n".join(f"{i}. [залишилось] {s}" for i, s in enumerate(remaining, start=idx + 1))
        prompt = (
            f"Ціль: {state['goal']}\n"
            f"План:\n{done_lines}\n{todo_lines}\n"
            f"Виконано кроків: {idx} з {len(plan)}\n"
            f"Залишилось кроків: {len(remaining)}\n"
            f"Результати:\n" + ("\n".join(state["results"]) or "немає") + "\n"
        )
        decision: ReplanDecision = replanner_llm.invoke([
            SystemMessage(content=REPLANNER_PROMPT),
            HumanMessage(content=prompt),
        ])
        logger.info("Replanner: дія '%s' (%s)", decision.action, decision.reasoning[:70])

        if decision.action == "replan" and decision.updated_steps and state["replans"] < MAX_REPLANS:
            new_steps = decision.updated_steps[:MAX_PLAN_STEPS]
            return {
                "plan": [*plan[:idx], *new_steps],  # виконаний префікс зберігаємо, змінюємо лише залишок
                "replans": state["replans"] + 1,
                "messages": [AIMessage(content=f"Перепланування: {decision.reasoning}")],
            }
        if decision.action == "finish" or not remaining:
            # Без залишкових кроків продовження неможливе, тому завершуємо
            return {
                "completed": True,
                "final_answer": decision.reasoning,
                "messages": [AIMessage(content=f"Завершено: {decision.reasoning}")],
            }
        return {"messages": [AIMessage(content=f"Продовжую план: {decision.reasoning}")]}

    # ── Маршрутизація (conditional edges) ──
    def route_after_planner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        return END if state["completed"] else "executor"

    def route_after_executor(state: PlanExecuteState) -> Literal["approval", "replanner"]:
        return "approval" if state.get("pending_action") else "replanner"

    def route_after_replanner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        return END if state["completed"] else "executor"

    # ── Збирання графа ──
    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("approval", approval_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", route_after_planner, {"executor": "executor", END: END})
    graph.add_conditional_edges("executor", route_after_executor, {"approval": "approval", "replanner": "replanner"})
    graph.add_edge("approval", "replanner")
    graph.add_conditional_edges("replanner", route_after_replanner, {"executor": "executor", END: END})

    return graph.compile(checkpointer=checkpointer)
