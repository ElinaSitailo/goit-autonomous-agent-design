"""Інструменти (tools) агента Plan-and-Execute з Pydantic v2 схемами та валідацією.

Чотири доменні інструменти перенесено з ДЗ1 (hw1_react_agent/tools.py):
- get_weather      — прогноз погоди;
- get_attractions  — визначні місця та заклади;
- find_transport   — міжміські маршрути;
- calculate_budget — орієнтовний бюджет подорожі.

Додано ризикову дію book_hotel: бронювання незворотне й фінансове, тому
виконується лише після підтвердження людини (див. hitl.py).
Інструмент пошуку по базі знань search_knowledge винесено в knowledge.py.
"""

from datetime import date
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


# ═══════════════════════════════════════════════════════════════════
# Спільне: нормалізація назв міст
# ═══════════════════════════════════════════════════════════════════

CITY_ALIASES = {
    "Київ": "Kyiv",
    "Львів": "Lviv",
    "Одеса": "Odesa",
    "Париж": "Paris",
    "Харків": "Kharkiv",
    "Дніпро": "Dnipro",
    "Краків": "Krakow",
    "Варшава": "Warsaw",
}


def normalize_city(name: str) -> str:
    """Приводить назву міста до ключа демонстраційних баз (наприклад, 'Київ' -> 'Kyiv')."""
    cleaned = name.strip()
    return CITY_ALIASES.get(cleaned, cleaned.title())


def _validate_city(value: str) -> str:
    """Спільна перевірка назви міста: щонайменше 2 символи, без цифр."""
    if len(value) < 2:
        raise ValueError("Назва міста повинна містити мінімум 2 символи.")
    if any(char.isdigit() for char in value):
        raise ValueError("Назва міста не може містити цифри.")
    return normalize_city(value)


# ═══════════════════════════════════════════════════════════════════
# 1. Погода (get_weather)
# ═══════════════════════════════════════════════════════════════════

class WeatherInput(BaseModel):
    """Схема аргументів для прогнозу погоди."""

    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(description='Назва міста для прогнозу (наприклад: "Kyiv", "Lviv", "Paris")')
    days: int = Field(default=1, description="Кількість днів прогнозу (від 1 до 7)")

    @field_validator("city")
    @classmethod
    def validate_city(cls, value: str) -> str:
        return _validate_city(value)

    @field_validator("days")
    @classmethod
    def validate_days(cls, value: int) -> int:
        if not 1 <= value <= 7:
            raise ValueError("Кількість днів прогнозу має бути в межах від 1 до 7.")
        return value


WEATHER_DB = {
    "Kyiv": {"temp": 18, "condition": "Мінлива хмарність", "rain_prob": "20%"},
    "Lviv": {"temp": 14, "condition": "Короткочасний дощ", "rain_prob": "75%"},
    "Odesa": {"temp": 22, "condition": "Сонячно і тепло", "rain_prob": "5%"},
    "Paris": {"temp": 16, "condition": "Хмарно з проясненнями", "rain_prob": "35%"},
}


@tool(args_schema=WeatherInput)
def get_weather(city: str, days: int = 1) -> str:
    """Отримати демонстраційний прогноз погоди для міста на 1–7 днів.

    Використовуйте, коли користувач питає про погоду, температуру чи опади
    для планування поїздки. Для довідкових фактів (правила, ціни) — search_knowledge.

    Args:
        city: Назва міста.
        days: Кількість днів прогнозу (1–7).

    Returns:
        Текстовий прогноз по днях.
    """
    normalized = normalize_city(city)
    info = WEATHER_DB.get(normalized)
    if info is None:
        return f"Демонстраційна база не містить прогнозу для м. {normalized}."

    details = [
        f"День {day}: {info['temp'] + (day - 1) % 3 - 1}°C, {info['condition']}"
        for day in range(1, days + 1)
    ]
    return (
        f"Демонстраційна погода у м. {normalized} (прогноз на {days} дн.), "
        f"ймовірність опадів {info['rain_prob']}. " + "; ".join(details) + "."
    )


# ═══════════════════════════════════════════════════════════════════
# 2. Пам'ятки та заклади (get_attractions)
# ═══════════════════════════════════════════════════════════════════

ATTRACTION_CATEGORIES = {"culture", "nature", "food", "all"}


class AttractionsInput(BaseModel):
    """Схема аргументів для пошуку пам'яток."""

    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(description='Назва міста для пошуку пам\'яток (наприклад: "Lviv", "Paris")')
    category: str = Field(
        default="all",
        description='Категорія: "culture" (культура), "nature" (парки), "food" (гастрономія) або "all"',
    )

    @field_validator("city")
    @classmethod
    def validate_city(cls, value: str) -> str:
        return _validate_city(value)

    @field_validator("category")
    @classmethod
    def validate_category(cls, value: str) -> str:
        norm = value.strip().lower()
        if norm not in ATTRACTION_CATEGORIES:
            raise ValueError(
                f"Невідома категорія '{value}'. Допустимі: {', '.join(sorted(ATTRACTION_CATEGORIES))}."
            )
        return norm


# (назва, категорія, рейтинг, опис)
ATTRACTIONS_DB = {
    "Kyiv": [
        ("Софійський собор", "culture", "4.9/5", "пам'ятка 11 ст. з унікальними фресками"),
        ("Маріїнський парк", "nature", "4.7/5", "парк над Дніпром"),
        ('Ресторан "Канапа"', "food", "4.8/5", "сучасна українська кухня"),
    ],
    "Lviv": [
        ("Площа Ринок та Ратуша", "culture", "4.9/5", "серце старого міста з оглядовим майданчиком"),
        ("Парк Високий Замок", "nature", "4.6/5", "найвища точка міста з панорамою"),
        ("Львівська Копальня Кави", "food", "4.8/5", "кав'ярня з підземеллям"),
    ],
    "Odesa": [
        ("Одеський оперний театр", "culture", "4.9/5", "архітектура віденського бароко"),
        ("Приморський бульвар", "nature", "4.7/5", "прогулянкова алея над морем"),
        ('Ресторан "Дача"', "food", "4.8/5", "одеська домашня кухня"),
    ],
    "Paris": [
        ("Ейфелева вежа", "culture", "4.8/5", "символ Парижа з оглядовими майданчиками"),
        ("Лувр", "culture", "4.9/5", "найбільший музей світу"),
        ("Люксембурзький сад", "nature", "4.7/5", "парк у центрі Парижа"),
        ("Бістро в Марэ", "food", "4.5/5", "класична французька кухня"),
    ],
}


@tool(args_schema=AttractionsInput)
def get_attractions(city: str, category: str = "all") -> str:
    """Знайти визначні місця, музеї, парки та заклади у місті.

    Використовуйте, коли користувач питає, що подивитися або куди піти в місті.
    Для загальних довідкових питань (квитки, години роботи) — search_knowledge.

    Args:
        city: Назва міста.
        category: Категорія ("culture", "nature", "food" або "all").

    Returns:
        Список рекомендованих локацій з рейтингом і коротким описом.
    """
    normalized = normalize_city(city)
    locations = ATTRACTIONS_DB.get(normalized)
    if not locations:
        return (
            f"Для міста '{normalized}' немає детального каталогу пам'яток. "
            "Рекомендовано відвідати центральну історичну площу та місцеві парки."
        )

    filtered = [loc for loc in locations if category == "all" or loc[1] == category]
    if not filtered:
        return f"У м. {normalized} не знайдено локацій у категорії '{category}'."

    lines = [f"• {name} ({rating}) [{cat}]: {desc}" for name, cat, rating, desc in filtered]
    return f"Визначні локації м. {normalized} ({category}):\n" + "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
# 3. Бюджет (calculate_budget)
# ═══════════════════════════════════════════════════════════════════

# Добові тарифи у гривнях (UAH), як у ДЗ1
BUDGET_RATES = {
    "budget": {"hotel": 900, "food": 500, "activities": 250, "transport": 150},
    "standard": {"hotel": 2200, "food": 1100, "activities": 600, "transport": 350},
    "luxury": {"hotel": 5500, "food": 2800, "activities": 1500, "transport": 1000},
}


class BudgetInput(BaseModel):
    """Схема аргументів для розрахунку бюджету."""

    model_config = ConfigDict(str_strip_whitespace=True)

    days: int = Field(description="Тривалість подорожі у днях (від 1 до 30)")
    travelers_count: int = Field(default=1, description="Кількість мандрівників (від 1 до 10)")
    travel_class: str = Field(
        default="standard",
        description='Клас витрат: "budget" (економ), "standard" (середній), "luxury" (преміум)',
    )

    @field_validator("days")
    @classmethod
    def validate_days(cls, value: int) -> int:
        if not 1 <= value <= 30:
            raise ValueError("Тривалість поїздки має бути від 1 до 30 днів.")
        return value

    @field_validator("travelers_count")
    @classmethod
    def validate_travelers(cls, value: int) -> int:
        if not 1 <= value <= 10:
            raise ValueError("Кількість мандрівників має бути від 1 до 10 осіб.")
        return value

    @field_validator("travel_class")
    @classmethod
    def validate_travel_class(cls, value: str) -> str:
        norm = value.strip().lower()
        if norm not in BUDGET_RATES:
            raise ValueError(
                f"Невідомий клас подорожі '{value}'. Оберіть з: {', '.join(sorted(BUDGET_RATES))}."
            )
        return norm


@tool(args_schema=BudgetInput)
def calculate_budget(days: int, travelers_count: int = 1, travel_class: str = "standard") -> str:
    """Розрахувати орієнтовний бюджет подорожі в гривнях (проживання, їжа, активності, транспорт).

    Використовуйте, коли користувач питає про вартість поїздки або бюджет на людину.

    Args:
        days: Кількість днів (1–30).
        travelers_count: Кількість мандрівників (1–10).
        travel_class: "budget", "standard" або "luxury".

    Returns:
        Деталізований розрахунок у гривнях.
    """
    rates = BUDGET_RATES[travel_class]
    hotel = rates["hotel"] * days * ((travelers_count + 1) // 2)  # номери на 2 особи
    food = rates["food"] * days * travelers_count
    activities = rates["activities"] * days * travelers_count
    transport = rates["transport"] * days * travelers_count
    total = hotel + food + activities + transport
    per_person = int(total / travelers_count)
    return (
        f"Орієнтовний бюджет ({travel_class} клас, {days} дн., {travelers_count} ос.): "
        f"проживання {hotel:,} грн, харчування {food:,} грн, "
        f"розваги {activities:,} грн, транспорт {transport:,} грн. "
        f"ЗАГАЛЬНИЙ БЮДЖЕТ: {total:,} грн (близько {per_person:,} грн на особу)."
    )


# ═══════════════════════════════════════════════════════════════════
# 4. Транспорт (find_transport)
# ═══════════════════════════════════════════════════════════════════

TRANSPORT_TYPES = {"train", "bus", "any"}

# Маршрути з демонстраційної бази: (місто A, місто B) -> список рейсів
ROUTES_DB = {
    ("Kyiv", "Lviv"): [
        ("train", "Інтерсіті+ 743К", "5 год 15 хв", "520–950 грн"),
        ("bus", "Еколайнс Автолюкс", "8 год 00 хв", "480–650 грн"),
    ],
    ("Kyiv", "Odesa"): [
        ("train", "Інтерсіті 763Д", "7 год 10 хв", "580–1100 грн"),
        ("bus", "Гюнсел Експрес", "6 год 30 хв", "550–750 грн"),
    ],
    ("Lviv", "Odesa"): [
        ("train", "Нічний швидкий 026Ш", "11 год 20 хв", "620–1450 грн"),
        ("bus", "Busfor Direct", "12 год 00 хв", "700–900 грн"),
    ],
}


class TransportInput(BaseModel):
    """Схема аргументів для пошуку міжміського транспорту."""

    model_config = ConfigDict(str_strip_whitespace=True)

    origin: str = Field(description='Місто відправлення (наприклад: "Kyiv")')
    destination: str = Field(description='Місто прибуття (наприклад: "Lviv")')
    transport_type: str = Field(
        default="any",
        description='Тип транспорту: "train" (потяг), "bus" (автобус) або "any"',
    )

    @field_validator("origin", "destination")
    @classmethod
    def validate_city_name(cls, value: str) -> str:
        return _validate_city(value)

    @field_validator("transport_type")
    @classmethod
    def validate_type(cls, value: str) -> str:
        norm = value.strip().lower()
        if norm not in TRANSPORT_TYPES:
            raise ValueError(
                f"Невідомий тип транспорту '{value}'. Допустимі: {', '.join(sorted(TRANSPORT_TYPES))}."
            )
        return norm

    @field_validator("destination")
    @classmethod
    def validate_different_cities(cls, value: str, info) -> str:
        origin = info.data.get("origin")
        if origin is not None and origin == value:
            raise ValueError("Місто відправлення та місто прибуття не можуть збігатися.")
        return value


@tool(args_schema=TransportInput)
def find_transport(origin: str, destination: str, transport_type: str = "any") -> str:
    """Знайти міжміські маршрути (потяги, автобуси) у демонстраційній базі.

    Використовуйте, коли користувач питає, як дістатися з одного міста в інше,
    шукає рейс, розклад або вартість переїзду.

    Args:
        origin: Місто відправлення.
        destination: Місто прибуття.
        transport_type: "train", "bus" або "any".

    Returns:
        Перелік рейсів з часом у дорозі та орієнтовною ціною.
    """
    origin_norm = normalize_city(origin)
    dest_norm = normalize_city(destination)
    options = ROUTES_DB.get((origin_norm, dest_norm)) or ROUTES_DB.get((dest_norm, origin_norm))
    if not options:
        return f"Демонстраційна база не містить маршруту {origin_norm} → {dest_norm}."

    filtered = [opt for opt in options if transport_type == "any" or opt[0] == transport_type]
    if not filtered:
        return f"Між {origin_norm} та {dest_norm} немає рейсів типу '{transport_type}'."

    lines = [f"• [{kind.upper()}] {name}: у дорозі {time}, вартість {price}" for kind, name, time, price in filtered]
    return f"Демонстраційні рейси {origin_norm} → {dest_norm}:\n" + "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
# 5. РИЗИКОВИЙ інструмент: бронювання готелю (book_hotel)
# ═══════════════════════════════════════════════════════════════════

class BookingInput(BaseModel):
    """Схема аргументів для бронювання готелю."""

    model_config = ConfigDict(str_strip_whitespace=True)

    hotel_name: str = Field(min_length=2, description='Назва готелю (наприклад: "Hotel Paris Center")')
    check_in: date = Field(description="Дата заїзду у форматі YYYY-MM-DD")
    nights: int = Field(description="Кількість ночей (від 1 до 30)")
    total_cost_eur: float = Field(description="Загальна вартість проживання в євро (більше 0, не більше 10000)")

    @field_validator("nights")
    @classmethod
    def validate_nights(cls, value: int) -> int:
        if not 1 <= value <= 30:
            raise ValueError("Кількість ночей має бути від 1 до 30.")
        return value

    @field_validator("total_cost_eur")
    @classmethod
    def validate_cost(cls, value: float) -> float:
        if not 0 < value <= 10_000:
            raise ValueError("Вартість має бути більшою за 0 і не більшою за 10000 EUR.")
        return value


# Реєстр виконаних бронювань: імітація зовнішнього API. Заповнюється ЛИШЕ після підтвердження.
BOOKING_LEDGER: list[dict[str, Any]] = []


@tool(args_schema=BookingInput)
def book_hotel(hotel_name: str, check_in: date, nights: int, total_cost_eur: float) -> str:
    """Забронювати готель. РИЗИКОВА ДІЯ: бронювання фінансове й незворотне.

    Виконується ЛИШЕ після підтвердження людини (HITL). Не викликайте без явного запиту
    користувача на бронювання з конкретними датами та сумою.

    Args:
        hotel_name: Назва готелю.
        check_in: Дата заїзду (YYYY-MM-DD).
        nights: Кількість ночей.
        total_cost_eur: Загальна вартість у євро.

    Returns:
        Підтвердження бронювання з номером.
    """
    booking = {
        "booking_id": f"BK-{len(BOOKING_LEDGER) + 1:04d}",
        "hotel_name": hotel_name,
        "check_in": str(check_in),
        "nights": nights,
        "total_cost_eur": total_cost_eur,
    }
    BOOKING_LEDGER.append(booking)
    return (
        f"Заброньовано {booking['booking_id']}: {hotel_name}, заїзд {booking['check_in']}, "
        f"{nights} ніч(ей), {total_cost_eur:.2f} EUR."
    )


def reset_booking_ledger() -> None:
    """Очищає реєстр бронювань (використовується в тестах і демо)."""
    BOOKING_LEDGER.clear()


# Інструменти, які агент може викликати (search_knowledge додається в plan_execute.py)
DOMAIN_TOOLS = [get_weather, get_attractions, calculate_budget, find_transport]


# ═══════════════════════════════════════════════════════════════════
# Безпечний виклик інструмента
# ═══════════════════════════════════════════════════════════════════

def _format_validation_error(name: str, exc: ValidationError) -> str:
    details = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors())
    return f"Помилка валідації аргументів {name} ({details})."


def check_tool_args(name: str, args: dict[str, Any], registry: dict[str, Any]) -> str | None:
    """Перевіряє аргументи за Pydantic-схемою інструмента БЕЗ виконання інструмента.

    Повертає текст помилки або None, якщо аргументи коректні. Використовується до HITL,
    щоб людина не підтверджувала дію, яка однаково впаде на валідації.
    """
    tool_fn = registry.get(name)
    if tool_fn is None:
        return f"Помилка: інструмент '{name}' не знайдено."
    try:
        tool_fn.args_schema.model_validate(args)
    except ValidationError as exc:
        return _format_validation_error(name, exc)
    return None


def run_tool_call(call: dict, registry: dict[str, Any]) -> str:
    """Виконує один tool call від LLM і повертає текст результату.

    Помилки НЕ піднімаються назовні: невалідні аргументи або збій інструмента
    повертаються як текст, щоб replanner побачив їх і міг перепланувати крок.
    """
    name = call.get("name", "")
    tool_fn = registry.get(name)
    if tool_fn is None:
        return f"Помилка: інструмент '{name}' не знайдено."
    try:
        return str(tool_fn.invoke(call.get("args") or {}))
    except ValidationError as exc:
        return _format_validation_error(name, exc)
    except Exception as exc:  # збій інструмента не повинен зупиняти граф
        return f"Помилка виконання {name}: {exc}"
