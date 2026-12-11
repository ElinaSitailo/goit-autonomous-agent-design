"""Модуль ReAct-агента у LangGraph (agent.py).

Архітектура:
- StateGraph з циклом LLM–tools–LLM:
  START -> agent -> (conditional edge: should_continue)
  - якщо є tool_calls і немає захисної зупинки -> tools -> agent
  - якщо немає tool_calls або спрацював захисний механізм -> formatter -> END
- Захисні механізми (safety): max_steps, timeout, LoopDetector
- Логування траєкторії (TrajectoryLogger)
- Структурований вивід (AgentStructuredResponse)
- Підтримка провайдерів: Google Gemini, OpenAI, Mistral, Ollama та
  локальний детермінований режим симуляції ReAct для автономного тестування.
"""

import os
import re
import time
from datetime import datetime
from typing import TypedDict, Annotated, Literal, Optional, Any, List
import operator

from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatResult, ChatGeneration
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

if __package__:
    from .tools import ALL_TOOLS
    from .safety import AgentDeadlineExceeded, LoopDetector, SafetyController, SafetyConfig
    from .logger import TrajectoryLogger
else:
    from tools import ALL_TOOLS
    from safety import AgentDeadlineExceeded, LoopDetector, SafetyController, SafetyConfig
    from logger import TrajectoryLogger


# ═══════════════════════════════════════════════════════════════════
# 1. Структурована відповідь (Structured Output)
# ═══════════════════════════════════════════════════════════════════

class AgentStructuredResponse(BaseModel):
    """Фінальна структурована відповідь ReAct-агента."""

    answer: str = Field(
        description="Повна, змістовна та інформативна відповідь на запит користувача"
    )
    confidence: float = Field(
        default=0.95,
        ge=0,
        le=1,
        description="Оцінка впевненості агента у відповіді від 0.0 до 1.0"
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Джерела даних або перелік використаних сервісів"
    )
    tools_used: list[str] = Field(
        default_factory=list,
        description="Список назв інструментів, що були задіяні під час виконання"
    )
    safety_notes: Optional[str] = Field(
        default=None,
        description="Зауваження захисних механізмів (якщо спрацював max_steps, timeout або loop detection)"
    )


# ═══════════════════════════════════════════════════════════════════
# 2. Стан графа (AgentState)
# ═══════════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    """Стан, що передається між вузлами LangGraph."""

    messages: Annotated[list[BaseMessage], operator.add]
    step_count: int
    start_time: float
    safety_stop_reason: Optional[str]
    structured_response: Optional[dict[str, Any]]
    tools_called_history: Annotated[list[str], operator.add]


# ═══════════════════════════════════════════════════════════════════
# 3. Інтелектуальний симулятор для автономного запуску без API-ключа
# ═══════════════════════════════════════════════════════════════════

class SimulatedTravelAgentLLM(BaseChatModel):
    """Локальний ReAct-симулятор моделі для автономного виконання тестів та перевірки графа.

    Реалізує повну семантику ReAct:
    1. Аналізує запит користувача та історію спостережень (ToolMessage).
    2. Якщо потрібні дані — генерує відповідні tool_calls з валідними аргументами.
    3. Якщо результати інструментів отримано — синтезує фінальну структуровану відповідь.
    """

    model_name: str = "simulated-react-travel-llm"
    bound_tools: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "simulated-travel-agent-llm"

    def bind_tools(self, tools: list, **kwargs: Any) -> "SimulatedTravelAgentLLM":
        clone = self.model_copy()
        clone.bound_tools = tools
        return clone

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Логіка міркування (Reasoning) та генерації дій (Acting)."""
        # Аналізуємо спостереження лише останнього запиту.
        user_query = ""
        tool_messages = []
        for message in messages:
            if isinstance(message, HumanMessage):
                user_query = message.text
                tool_messages.clear()
            elif isinstance(message, ToolMessage):
                tool_messages.append(message)

        available = {tool.name for tool in self.bound_tools}
        executed = {message.name for message in tool_messages}
        query = user_query.lower().replace("’", "'")
        calls = []

        def add_call(name: str, args: dict) -> None:
            calls.append({"name": name, "args": args, "id": f"call_{len(messages)}_{len(calls)}", "type": "tool_call"})

        if "тест_зациклення" in query and "get_weather" in available:
            add_call("get_weather", {"city": "Kyiv", "days": 1})
        else:
            city_patterns = {
                "Kyiv": r"kyiv|kiev|київ|києв\w*",
                "Lviv": r"lviv|львів|львов\w*",
                "Odesa": r"odess?a|одес\w*",
                "Kharkiv": r"kharkiv|харків|харков\w*",
                "Dnipro": r"dnipro|дніпр\w*",
                "Krakow": r"krak[oó]w|крак[іо]в\w*",
                "Warsaw": r"warsaw|варшав\w*",
            }
            matches = [
                (match.start(), city)
                for city, pattern in city_patterns.items()
                for match in re.finditer(rf"\b(?:{pattern})\b", query)
            ]
            cities = list(dict.fromkeys(city for _, city in sorted(matches)))
            city = cities[-1] if cities else None
            duration = re.search(r"\b(\d+)\s*(?:день|дні(?:в)?|дня|days?)\b", query)
            travelers = re.search(r"\b(\d+)\s*(?:осіб|особ\w*|люд\w*|мандрів\w*|people|travelers?)\b", query)
            days = int(duration[1]) if duration else 1
            count = int(travelers[1]) if travelers else 1
            trip = re.search(r"\b(?:сплануй|спланувати|план подорож)", query)
            plan = []

            if city and (trip or re.search(r"погод|прогноз|температур|weather", query)):
                weather_cities = [city] if trip else cities
                forecast_days = min(days, 7) if trip else days
                plan.append(("get_weather", [{"city": name, "days": forecast_days} for name in weather_cities]))

            if len(cities) >= 2 and (trip or re.search(r"транспорт|дістатися|квитк|поїзд|рейс|потяг|автобус", query)):
                transport = "any"
                if re.search(r"\b(?:поїзд(?:и|ом|ів|а|у|і)?|потяг\w*)\b", query):
                    transport = "train"
                elif "автобус" in query:
                    transport = "bus"
                plan.append(("find_transport", [{"origin": cities[0], "destination": city, "transport_type": transport}]))

            if city and (trip or re.search(r"пам'ятк|памятк|локаці|подивит|цікав|музе|attraction", query)):
                category = "culture" if re.search(r"культур|музе", query) else "all"
                plan.append(("get_attractions", [{"city": city, "category": category}]))

            if trip or re.search(r"бюджет|вартіст|цін|грош|cost|budget", query):
                travel_class = "standard"
                if re.search(r"економ|budget", query):
                    travel_class = "budget"
                elif re.search(r"преміум|люкс|luxury", query):
                    travel_class = "luxury"
                plan.append(("calculate_budget", [{"days": days, "travelers_count": count, "travel_class": travel_class}]))

            for name, args_list in plan:
                if name in available and name not in executed:
                    for args in args_list:
                        add_call(name, args)
                    break

        if calls:
            names = ", ".join(dict.fromkeys(call["name"] for call in calls))
            message = AIMessage(content=f"Збираю дані через {names}.", tool_calls=calls)
        elif tool_messages:
            observations = "\n\n".join(
                f"• {item.text}" if item.status == "success" else f"• Помилка {item.name}: {item.text}"
                for item in tool_messages
            )
            message = AIMessage(content=f"Демонстраційні дані для вашого запиту\n\n{observations}")
        else:
            message = AIMessage(content=(
                "Уточніть напрямок подорожі й потрібні дані: погоду, пам'ятки, транспорт або бюджет."
            ))
        return ChatResult(generations=[ChatGeneration(message=message)])


# ═══════════════════════════════════════════════════════════════════
# 4. Фабрика LLM
# ═══════════════════════════════════════════════════════════════════

def get_llm(
    force_simulator: bool = False,
    *,
    require_provider: bool = False,
    timeout_seconds: float = 60.0,
) -> BaseChatModel:
    """Повертає сконфігурований LLM екземпляр залежно від наявних ключів або налаштувань."""
    if force_simulator or (not require_provider and os.getenv("USE_MOCK_LLM") == "1"):
        return SimulatedTravelAgentLLM()

    # Варіант 1: Google Gemini API
    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        options = {} if "gemini-3" in model_name else {"temperature": 0.1}
        return ChatGoogleGenerativeAI(model=model_name, timeout=timeout_seconds, retries=0, **options)

    # Варіант 2: OpenAI API
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(model=model_name, timeout=timeout_seconds, base_url="https://openrouter.ai/api/v1", max_retries=0)

    # Варіант 3: Mistral API
    if os.getenv("MISTRAL_API_KEY"):
        from langchain_mistralai import ChatMistralAI

        return ChatMistralAI(model=os.getenv("MISTRAL_MODEL", "mistral-large-latest"), temperature=0.1)

    # Варіант 4: Ollama
    if os.getenv("OLLAMA_MODEL"):
        from langchain_ollama import ChatOllama

        return ChatOllama(model=os.environ["OLLAMA_MODEL"], temperature=0.1)

    if require_provider:
        raise RuntimeError("Налаштуйте GOOGLE_API_KEY, OPENAI_API_KEY, MISTRAL_API_KEY або OLLAMA_MODEL.")

    # Fallback: надійний автономний симулятор
    return SimulatedTravelAgentLLM()


# ═══════════════════════════════════════════════════════════════════
# 5. Побудова LangGraph графа
# ═══════════════════════════════════════════════════════════════════

def build_travel_agent_graph(
    tools: Optional[list] = None,
    safety_config: Optional[SafetyConfig] = None,
    trajectory_logger: Optional[TrajectoryLogger] = None,
    force_simulator: bool = False,
    checkpointer: Optional[Any] = None,
    *,
    require_provider: bool = False,
    log_provider: bool = False,
):
    """Створює та компілює ReAct-граф у LangGraph.

    Args:
        tools: Список інструментів (за замовчуванням ALL_TOOLS).
        safety_config: Конфігурація захисних механізмів.
        trajectory_logger: Логер кроків виконання.
        force_simulator: Примусово використати детермінований симулятор LLM.
        checkpointer: Об'єкт збереження стану (пам'ять діалогу).
        require_provider: Вимагати налаштований LLM-провайдер.
        log_provider: Вивести в консоль обраного провайдера та модель.

    Returns:
        Скомпільований додаток LangGraph.
    """
    tools = ALL_TOOLS if tools is None else tools
    safety = SafetyController(safety_config or SafetyConfig())
    logger = trajectory_logger or TrajectoryLogger()

    llm = get_llm(
        force_simulator=force_simulator,
        require_provider=require_provider,
        timeout_seconds=safety.config.timeout_seconds,
    )
    llm_with_tools = llm.bind_tools(tools)
    model_class = type(llm).__name__
    model_name = getattr(llm, "model_name", None) or getattr(llm, "model", model_class)
    if log_provider:
        provider = {
            "ChatGoogleGenerativeAI": "Google Gemini",
            "ChatOpenAI": "OpenAI",
            "ChatMistralAI": "Mistral AI",
            "ChatOllama": "Ollama",
            "SimulatedTravelAgentLLM": "Локальний симулятор",
        }.get(model_class, model_class)
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{now_ts}] LLM-провайдер — {provider} ({model_name})")
    system_message = SystemMessage(content=(
        "Ти туристичний асистент. Використовуй відповідні інструменти для погоди, пам'яток, "
        "транспорту та бюджету. Передавай міста, кількість днів, кількість осіб і категорії з запиту. "
        "Якщо бракує обов'язкових параметрів, запитай уточнення. Виправляй невалідні виклики "
        "з урахуванням повідомлень інструментів. Відповідай українською, спирайся на отримані дані "
        "і позначай погоду, ціни, рейтинги та рейси як демонстраційні."
    ))

    def turn_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
        for index in range(len(messages) - 1, -1, -1):
            if isinstance(messages[index], HumanMessage):
                return messages[index:]
        return messages

    def timeout_message(start_time: float) -> str:
        return safety.format_timeout_message(time.monotonic() - start_time)

    def stop_agent(step: int, start_time: float, reason: str, message: str, calls: Optional[list] = None) -> dict:
        logger.log_step(
            step_num=step,
            node="agent",
            input_data="Перевірка обмежень",
            output_data=message,
            tool_calls=calls,
            metadata={"reason": reason, "model": model_name},
        )
        return {
            "messages": [AIMessage(content=message)],
            "step_count": step,
            "start_time": start_time,
            "safety_stop_reason": reason,
        }

    # ── ВУЗОЛ 1: agent (LLM міркує та обирає дію) ──
    def agent_node(state: AgentState) -> dict:
        step = state.get("step_count", 0)
        start_time = state.get("start_time", time.monotonic())

        if safety.is_timeout_exceeded(start_time):
            return stop_agent(step, start_time, "timeout", timeout_message(start_time))

        if safety.is_max_steps_exceeded(step):
            return stop_agent(step, start_time, "max_steps", safety.format_max_steps_message(step))

        messages = state["messages"]
        input_preview = [f"{type(m).__name__}: {m.text}" for m in messages[-2:]]
        try:
            response = safety.run_within_deadline(
                start_time, lambda: llm_with_tools.invoke([system_message, *messages])
            )
        except AgentDeadlineExceeded:
            return stop_agent(step + 1, start_time, "timeout", timeout_message(start_time))
        except Exception as exc:
            logger.log_step(step + 1, "agent", " | ".join(input_preview), type(exc).__name__, metadata={"model": model_name})
            raise

        # Попередні виклики беремо з поточного запиту, щоб запуски графа були незалежними.
        calls = response.tool_calls
        if calls:
            detector = LoopDetector(safety.config.max_repeats)
            past_calls = [tc for msg in turn_messages(messages) if isinstance(msg, AIMessage) for tc in msg.tool_calls]
            for tc in past_calls[-(safety.config.max_repeats - 1):]:
                detector.check(tc["name"], tc["args"])
            for tc in calls:
                if detector.check(tc["name"], tc["args"]):
                    message = safety.format_loop_message(tc["name"], tc["args"])
                    return stop_agent(step + 1, start_time, "loop_detected", message, calls)

        logger.log_step(
            step_num=step + 1,
            node="agent",
            input_data=" | ".join(input_preview),
            output_data=response.text,
            tool_calls=calls,
            metadata={"model": model_name},
        )

        return {
            "messages": [response],
            "step_count": step + 1,
            "start_time": start_time,
            "safety_stop_reason": None,
        }

    # ── ВУЗОЛ 2: tools (Виконання інструментів) ──
    raw_tool_node = ToolNode(tools)

    def tools_wrapper_node(state: AgentState) -> dict:
        step = state.get("step_count", 0)
        start_time = state["start_time"]
        calls = state["messages"][-1].tool_calls
        try:
            result = safety.run_within_deadline(start_time, lambda: raw_tool_node.invoke(state))
        except AgentDeadlineExceeded:
            message = timeout_message(start_time)
            logger.log_step(step, "tools", "Очікування результатів інструментів", message, calls, {"reason": "timeout"})
            cancelled = [ToolMessage(content=message, name=tc["name"], tool_call_id=tc["id"], status="error") for tc in calls]
            return {"messages": [*cancelled, AIMessage(content=message)], "safety_stop_reason": "timeout"}

        observations = [m for m in result.get("messages", []) if isinstance(m, ToolMessage)]

        logger.log_step(
            step_num=step,
            node="tools",
            input_data="Виконання викликів моделі",
            output_data=" | ".join(f"{m.name} [{m.status}]: {m.text}" for m in observations),
            tool_calls=calls,
        )
        result["tools_called_history"] = [m.name for m in observations if m.name]
        return result

    # ── ВУЗОЛ 3: formatter (Структурований вивід Pydantic) ──
    def formatter_node(state: AgentState) -> dict:
        last_msg = state["messages"][-1]
        raw_text = last_msg.text
        safety_stop = state.get("safety_stop_reason")
        observations = [
            m for m in turn_messages(state["messages"])
            if isinstance(m, ToolMessage) and m.status == "success" and m.name
        ]
        tool_names = list(dict.fromkeys(m.name for m in observations))
        sources = {
            "get_weather": "Демонстраційна база погоди",
            "get_attractions": "Демонстраційний каталог пам'яток",
            "find_transport": "Демонстраційна база транспорту",
            "calculate_budget": "Розрахунок за демонстраційними тарифами",
        }
        if safety_stop and observations:
            partial = "\n\n".join(m.text for m in observations)
            raw_text = f"{raw_text}\n\nОтримані демонстраційні дані\n{partial}"

        # Формування structured response
        structured = AgentStructuredResponse(
            answer=raw_text,
            confidence=(0.7 if safety_stop else 0.95) if observations else 0.0,
            sources=[sources.get(name, name) for name in tool_names],
            tools_used=tool_names,
            safety_notes=safety_stop,
        )

        logger.log_step(
            step_num=state.get("step_count", 0),
            node="formatter",
            input_data=raw_text[:200],
            output_data=structured.model_dump_json(),
            tool_calls=[],
        )

        return {
            "structured_response": structured.model_dump(),
        }

    # ── ROUTER: Conditional Edge ──
    def should_continue(state: AgentState) -> Literal["tools", "formatter"]:
        """Визначає, чи продовжувати виконання циклу ReAct чи переходити до фіналізації."""
        if state.get("safety_stop_reason"):
            return "formatter"

        last_msg = state["messages"][-1]
        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
            return "tools"

        return "formatter"

    # ── Збирання графа ──
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tools_wrapper_node)
    workflow.add_node("formatter", formatter_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue, {
        "tools": "tools",
        "formatter": "formatter",
    })
    workflow.add_conditional_edges("tools", lambda state: "formatter" if state.get("safety_stop_reason") else "agent", {
        "agent": "agent",
        "formatter": "formatter",
    })
    workflow.add_edge("formatter", END)

    if checkpointer is not None:
        return workflow.compile(checkpointer=checkpointer)
    return workflow.compile()


if __name__ == "__main__":
    import argparse
    import sys
    # Забезпечення коректного виводу кирилиці у Windows консолі
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    def log_print(msg: str = "") -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not msg:
            print()
            return
        for line in str(msg).splitlines():
            if line.strip():
                print(f"[{ts}] {line}")
            else:
                print()

    log_print("═══════════════════════════════════════════════════════════════")
    log_print(" Демонстраційний запуск ReAct-агента планування подорожей")
    log_print("═══════════════════════════════════════════════════════════════\n")

    parser = argparse.ArgumentParser(description="Туристичний ReAct-агент.")
    parser.add_argument("query", nargs="?", default="Яка погода у Львові на 2 дні та які культурні пам'ятки варто відвідати?")
    parser.add_argument("--simulator", action="store_true", help="Запустити локальний симулятор.")
    args = parser.parse_args()
    app = build_travel_agent_graph(force_simulator=args.simulator, log_provider=True)
    sample_query = args.query
    log_print(f"Користувач: {sample_query}\n")

    start_t = time.monotonic()
    result = app.invoke({
        "messages": [HumanMessage(content=sample_query)],
        "step_count": 0,
        "start_time": start_t,
        "safety_stop_reason": None,
        "structured_response": None,
        "tools_called_history": [],
    })

    elapsed_ms = int((time.monotonic() - start_t) * 1000)
    structured = result.get("structured_response") or {}

    log_print("─── Результат виконання ReAct-циклу ───")
    log_print(f"Кількість кроків графа: {result.get('step_count')}")
    log_print(f"Час виконання: {elapsed_ms} мс")
    log_print(f"Використані інструменти: {structured.get('tools_used', [])}")
    log_print(f"Оцінка впевненості: {structured.get('confidence')}")
    log_print(f"Джерела: {structured.get('sources', [])}")
    log_print("\n[Фінальна відповідь агента]:")
    log_print(structured.get("answer"))
    log_print("\n═══════════════════════════════════════════════════════════════")
