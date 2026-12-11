"""Фабрика LLM-провайдерів і офлайн-заглушка для тестів.

Порядок вибору провайдера (перший налаштований):
1. USE_OFFLINE_LLM=1         — детермінована офлайн-заглушка (без мережі, для тестів);
2. GOOGLE_API_KEY            — Google Gemini напряму (GEMINI_MODEL, за замовчуванням gemini-3.8-flash);
3. OPENAI_API_KEY            — OpenAI (OPENAI_MODEL, за замовчуванням gpt-5.2; OPENAI_BASE_URL — опційно);
4. OPENROUTER_API_KEY        — OpenAI-сумісний шлюз OpenRouter (OPENROUTER_MODEL, OPENROUTER_BASE_URL);
5. MISTRAL_API_KEY           — Mistral (MISTRAL_MODEL, потрібен пакет langchain-mistralai);
6. OLLAMA_MODEL              — локальна модель Ollama (потрібен пакет langchain-ollama).

Змінні читаються з середовища або з файлу .env у корені репозиторію (файл у .gitignore).
Якщо жоден провайдер не налаштовано, повертається офлайн-заглушка з явним попередженням.
"""

import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field


HW2_DIR = Path(__file__).resolve().parent
REPO_ROOT = HW2_DIR.parent


# ═══════════════════════════════════════════════════════════════════
# Офлайн-заглушка: детермінована імітація structured output і tool calling
# ═══════════════════════════════════════════════════════════════════

CITY_WORDS = {"київ": "Київ", "львів": "Львів", "одес": "Одеса", "париж": "Париж"}


def _last_human_text(messages: list[BaseMessage]) -> str:
    """Текст останнього HumanMessage (або порожній рядок)."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.text
    return ""


def _city_in(text: str) -> str:
    """Знаходить першу відому назву міста в тексті (українською)."""
    lowered = text.lower()
    for stem, city in CITY_WORDS.items():
        if stem in lowered:
            return city
    return "Львів"


def _days_in(text: str, default: int = 2) -> int:
    """Знаходить кількість днів виразом типу '3 дні' або '9 днів'."""
    found = re.search(r"(\d+)\s*(?:дн|день|дні|днів)", text.lower())
    return int(found.group(1)) if found else default


class OfflineScriptedLLM(BaseChatModel):
    """Детермінована заглушка LLM для тестів і запуску без API-ключа.

    Правила поведінки: планувальник будує план за ключовими словами задачі;
    виконавець обирає tool за ключовими словами кроку; replanner повертає
    finish, коли залишкових кроків немає, інакше continue (або сценарій replan_script).

    ВАЖЛИВО: це правила, а не міркування моделі. Результати з цієї заглушки
    перевіряють граф, стан і HITL, але НЕ оцінюють якість реальної LLM.
    """

    bound_tool_names: list[str] = Field(default_factory=list)
    # Сценарій рішень replanner для тестів: список словників ReplanDecision у порядку викликів
    replan_script: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "offline-scripted"

    def bind_tools(self, tools: list, **kwargs: Any) -> "OfflineScriptedLLM":
        """Повертає копію, яка знає, які інструменти доступні (як у реальних провайдерах)."""
        return self.model_copy(update={"bound_tool_names": [tool.name for tool in tools]})

    def with_structured_output(self, schema: type, *, include_raw: bool = False, **kwargs: Any):
        """Імітація with_structured_output: повертає екземпляр Pydantic-схеми."""
        return RunnableLambda(lambda messages: self._structured(schema, messages))

    def _structured(self, schema: type, messages: list[BaseMessage]):
        prompt = _last_human_text(messages)
        name = getattr(schema, "__name__", "")
        if name == "Plan":
            steps = _plan_steps(prompt)
            return schema(goal=f"Виконати запит: {prompt[:80]}", steps=steps)
        if name == "ReplanDecision":
            if self.replan_script:
                return schema(**self.replan_script.pop(0))
            left = re.search(r"Залишилось кроків: (\d+)", prompt)
            if left and int(left.group(1)) == 0:
                return schema(action="finish", reasoning="Усі кроки плану виконано.")
            return schema(action="continue", reasoning="Залишкові кроки актуальні, продовжую.")
        raise ValueError(f"Офлайн-заглушка не підтримує схему {name!r}")

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        """Виконавець: обирає tool за текстом кроку або відповідає текстом."""
        step_match = re.search(r"Крок \d+: (.+)", _last_human_text(messages))
        step = step_match.group(1) if step_match else ""
        call = _choose_call(step, set(self.bound_tool_names))
        if call is None:
            message = AIMessage(content=f"Без інструмента: {step}")
        else:
            name, args = call
            message = AIMessage(
                content="",
                tool_calls=[{"name": name, "args": args, "id": f"call_{name}", "type": "tool_call"}],
            )
        return ChatResult(generations=[ChatGeneration(message=message)])


def _plan_steps(task: str) -> list[str]:
    """Складає план із кроків за ключовими словами задачі."""
    lowered = task.lower()
    city = _city_in(task)
    days = _days_in(task, default=2)
    steps: list[str] = []
    if "погод" in lowered:
        steps.append(f"Перевірити погоду у {city} на {days} дн. (інструмент: get_weather)")
    if "пам'ятк" in lowered or "подивит" in lowered:
        steps.append(f"Знайти пам'ятки у {city} (інструмент: get_attractions)")
    if "потяг" in lowered or "дістат" in lowered:
        steps.append(f"Знайти потяг з Києва до {city} (інструмент: find_transport)")
    if "безвіз" in lowered or "правил" in lowered:
        steps.append("Знайти у базі знань правила безвізу для українців у ЄС (інструмент: search_knowledge)")
    if "бюджет" in lowered:
        steps.append(f"Розрахувати бюджет на {days} дн. для 2 осіб (інструмент: calculate_budget)")
    if "брон" in lowered:
        steps.append(f"Забронювати готель у {city} на 3 ночі (інструмент: book_hotel, ризикова дія)")
    if not steps:
        steps.append("Відповісти на запит на основі бази знань (інструмент: search_knowledge)")
    return steps[:5]


def _choose_call(step: str, available: set[str]) -> tuple[str, dict[str, Any]] | None:
    """Обирає tool call за текстом кроку. Повертає None, якщо інструмент не потрібен."""
    lowered = step.lower()
    city = _city_in(step)
    days = _days_in(step, default=2)
    if "брон" in lowered and "book_hotel" in available:
        return "book_hotel", {
            "hotel_name": f"Готель у {city}",
            "check_in": "2027-03-10",
            "nights": 3,
            "total_cost_eur": 240.0,
        }
    if "погод" in lowered and "get_weather" in available:
        return "get_weather", {"city": city, "days": days}
    if ("пам'ятк" in lowered or "подивит" in lowered) and "get_attractions" in available:
        return "get_attractions", {"city": city}
    if ("потяг" in lowered or "дістат" in lowered) and "find_transport" in available:
        return "find_transport", {"origin": "Київ", "destination": city}
    if "бюджет" in lowered and "calculate_budget" in available:
        return "calculate_budget", {"days": days, "travelers_count": 2, "travel_class": "standard"}
    if "search_knowledge" in available and any(
        key in lowered for key in ("безвіз", "правил", "страхув", "квиток", "безпек", "довід", "знан")
    ):
        query = (
            "travel medical insurance requirement for EU trips" if "страхув" in lowered
            else "visa-free stay for Ukrainian citizens in the EU"
        )
        return "search_knowledge", {"query": query}
    return None


# ═══════════════════════════════════════════════════════════════════
# Фабрика реальних провайдерів
# ═══════════════════════════════════════════════════════════════════

def get_llm_with_label() -> tuple[BaseChatModel, str]:
    """Повертає LLM і людиночитну назву провайдера (для логів і звітів)."""
    load_dotenv(REPO_ROOT / ".env", override=False)

    if os.getenv("USE_OFFLINE_LLM") == "1":
        return OfflineScriptedLLM(), "офлайн-заглушка (USE_OFFLINE_LLM=1)"

    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        # Для Gemini 3 temperature залишаємо за замовчуванням, як у ДЗ1
        return ChatGoogleGenerativeAI(model=model), f"Google Gemini ({model})"

    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        model = os.getenv("OPENAI_MODEL", "gpt-5.2")
        kwargs: dict[str, Any] = {}
        if os.getenv("OPENAI_BASE_URL"):
            kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]
        return ChatOpenAI(model=model, timeout=60, max_retries=2, **kwargs), f"OpenAI ({model})"

    if os.getenv("OPENROUTER_API_KEY"):
        from langchain_openai import ChatOpenAI

        model = os.getenv("OPENROUTER_MODEL", "google/gemini-3.8-flash")
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        llm = ChatOpenAI(
            model=model,
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url=base_url,
            timeout=60,
            max_retries=2,
        )
        return llm, f"OpenRouter ({model})"

    if os.getenv("MISTRAL_API_KEY"):
        from langchain_mistralai import ChatMistralAI

        model = os.getenv("MISTRAL_MODEL", "mistral-large-latest")
        return ChatMistralAI(model=model, temperature=0.1), f"Mistral ({model})"

    if os.getenv("OLLAMA_MODEL"):
        from langchain_ollama import ChatOllama

        model = os.environ["OLLAMA_MODEL"]
        return ChatOllama(model=model, temperature=0.1), f"Ollama ({model})"

    return OfflineScriptedLLM(), "офлайн-заглушка (не знайдено жодного API-ключа)"


def get_llm() -> BaseChatModel:
    """Повертає налаштовану LLM без назви провайдера."""
    llm, _ = get_llm_with_label()
    return llm
