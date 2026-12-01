"""Модуль інструментів (Tools) з Pydantic v2 схемами для ReAct-агента туристичного планувальника.

Кожен інструмент містить:
- BaseModel схему параметрів з model_config
- Field з детальними описами (description) для LLM
- field_validator для суворої валідації вхідних даних
- Докладні docstrings з прикладами використання
"""

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, ConfigDict


TRANSPORT_CITY_ALIASES = {'Київ': 'Kyiv', 'Львів': 'Lviv', 'Одеса': 'Odesa'}


# ═══════════════════════════════════════════════════════════════════
# 1. Інструмент: Погода (get_weather)
# ═══════════════════════════════════════════════════════════════════

class WeatherInput(BaseModel):
    """Схема вхідних параметрів для перевірки погоди."""
    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(
        description='Назва міста для прогнозу погоди (наприклад: "Kyiv", "Lviv", "Odesa")'
    )
    days: int = Field(
        default=1,
        description='Кількість днів для прогнозу (від 1 до 7)'
    )

    @field_validator('city')
    @classmethod
    def validate_city(cls, v: str) -> str:
        """Перевіряє, що назва міста не порожня і має щонайменше 2 символи."""
        if not v or len(v) < 2:
            raise ValueError('Назва міста повинна містити мінімум 2 символи.')
        if any(char.isdigit() for char in v):
            raise ValueError('Назва міста не може містити цифри.')
        return v.title()

    @field_validator('days')
    @classmethod
    def validate_days(cls, v: int) -> int:
        """Перевіряє коректність діапазону днів прогнозу."""
        if not 1 <= v <= 7:
            raise ValueError('Кількість днів прогнозу має бути в межах від 1 до 7.')
        return v


@tool(args_schema=WeatherInput)
def get_weather(city: str, days: int = 1) -> str:
    """Отримати демонстраційні погодні дані та прогноз для вказаного міста.

    Використовуйте цей інструмент, коли користувач запитує інформацію про
    погодні умови, температуру, опади або прогноз на кілька днів для планування поїздки.

    Args:
        city: Назва міста (наприклад: Kyiv, Lviv, Odesa).
        days: Кількість днів для прогнозу (1-7).

    Returns:
        Текстовий звіт про погоду та рекомендація.
    """
    normalized_city = city.strip().title()

    # База погодних даних для типових міст
    weather_db = {
        'Kyiv': {'temp': 18, 'condition': 'Мінлива хмарність', 'rain_prob': '20%'},
        'Київ': {'temp': 18, 'condition': 'Мінлива хмарність', 'rain_prob': '20%'},
        'Lviv': {'temp': 14, 'condition': 'Короткочасний дощ', 'rain_prob': '75%'},
        'Львів': {'temp': 14, 'condition': 'Короткочасний дощ', 'rain_prob': '75%'},
        'Odesa': {'temp': 22, 'condition': 'Сонячно і тепло', 'rain_prob': '5%'},
        'Одеса': {'temp': 22, 'condition': 'Сонячно і тепло', 'rain_prob': '5%'},
        'Kharkiv': {'temp': 17, 'condition': 'Хмарно з проясненнями', 'rain_prob': '30%'},
        'Харків': {'temp': 17, 'condition': 'Хмарно з проясненнями', 'rain_prob': '30%'},
        'Dnipro': {'temp': 19, 'condition': 'Ясно', 'rain_prob': '10%'},
        'Дніпро': {'temp': 19, 'condition': 'Ясно', 'rain_prob': '10%'},
        'Krakow': {'temp': 15, 'condition': 'Хмарно', 'rain_prob': '40%'},
        'Краков': {'temp': 15, 'condition': 'Хмарно', 'rain_prob': '40%'},
        'Warsaw': {'temp': 13, 'condition': 'Вітряно, легкий дощ', 'rain_prob': '60%'},
        'Варшава': {'temp': 13, 'condition': 'Вітряно, легкий дощ', 'rain_prob': '60%'},
    }

    info = weather_db.get(normalized_city)
    if info is None:
        return f"Демонстраційна база не містить прогнозу для м. {normalized_city}."

    forecast_details = []
    for day in range(1, days + 1):
        day_temp = info['temp'] + (day - 1) % 3 - 1
        forecast_details.append(f"День {day}: {day_temp}°C, {info['condition']}")

    forecast_str = "; ".join(forecast_details)
    return (
        f"Демонстраційна погода у м. {normalized_city} (прогноз на {days} дн.): "
        f"Базова температура: {info['temp']}°C, стан: {info['condition']}, "
        f"ймовірність опадів: {info['rain_prob']}. Деталі: [{forecast_str}]."
    )


# ═══════════════════════════════════════════════════════════════════
# 2. Інструмент: Визначні місця та пам'ятки (get_attractions)
# ═══════════════════════════════════════════════════════════════════

class AttractionsInput(BaseModel):
    """Схема вхідних параметрів для пошуку туристичних локацій."""
    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(
        description='Назва міста для пошуку пам\'яток (наприклад: "Lviv", "Kyiv")'
    )
    category: str = Field(
        default='all',
        description='Категорія локацій: "culture" (культура/історія), "nature" (парки), "food" (гастрономія), "entertainment" (розваги) або "all"'
    )

    @field_validator('city')
    @classmethod
    def validate_city(cls, v: str) -> str:
        if not v or len(v) < 2:
            raise ValueError('Назва міста повинна містити мінімум 2 символи.')
        if any(char.isdigit() for char in v):
            raise ValueError('Назва міста не може містити цифри.')
        return v.title()

    @field_validator('category')
    @classmethod
    def validate_category(cls, v: str) -> str:
        valid_categories = {'culture', 'nature', 'food', 'entertainment', 'all'}
        norm = v.lower()
        if norm not in valid_categories:
            raise ValueError(
                f"Невідома категорія '{v}'. Допустимі: {', '.join(sorted(valid_categories))}."
            )
        return norm


@tool(args_schema=AttractionsInput)
def get_attractions(city: str, category: str = 'all') -> str:
    """Знайти найкращі визначні місця, музеї, парки та заклади у місті.

    Використовуйте цей інструмент, коли користувач запитує що подивитися,
    куди піти, які пам'ятки відвідати або шукає рекомендації дозвілля у місті.

    Args:
        city: Назва міста.
        category: Категорія ("culture", "nature", "food", "entertainment", "all").

    Returns:
        Список рекомендованих локацій з коротким описом та рейтингом.
    """
    normalized_city = city.strip().title()
    category_norm = category.strip().lower()

    attractions_db = {
        'Kyiv': [
            {'name': 'Софійський собор', 'cat': 'culture', 'rating': '4.9/5', 'desc': 'ЮНЕСКО пам\'ятка 11 ст. з унікальними фресками'},
            {'name': 'Андріївський узвіз', 'cat': 'culture', 'rating': '4.8/5', 'desc': 'Історична вулиця мистецтв і сувенірів'},
            {'name': 'Маріїнський парк', 'cat': 'nature', 'rating': '4.7/5', 'desc': 'Мальовничий парк над Дніпром з видом на лівий берег'},
            {'name': 'Ресторан "Канапа"', 'cat': 'food', 'rating': '4.8/5', 'desc': 'Сучасна українська кухня на Андріївському узвозі'},
        ],
        'Київ': [
            {'name': 'Софійський собор', 'cat': 'culture', 'rating': '4.9/5', 'desc': 'ЮНЕСКО пам\'ятка 11 ст. з унікальними фресками'},
            {'name': 'Андріївський узвіз', 'cat': 'culture', 'rating': '4.8/5', 'desc': 'Історична вулиця мистецтв і сувенірів'},
            {'name': 'Маріїнський парк', 'cat': 'nature', 'rating': '4.7/5', 'desc': 'Мальовничий парк над Дніпром з видом на лівий берег'},
            {'name': 'Ресторан "Канапа"', 'cat': 'food', 'rating': '4.8/5', 'desc': 'Сучасна українська кухня на Андріївському узвозі'},
        ],
        'Lviv': [
            {'name': 'Площа Ринок та Ратуша', 'cat': 'culture', 'rating': '4.9/5', 'desc': 'Серце старого міста з оглядовим майданчиком на вежі'},
            {'name': 'Оперний театр ім. Крушельницької', 'cat': 'culture', 'rating': '4.9/5', 'desc': 'Один із найкрасивіших театрів Європи'},
            {'name': 'Парк Високий Замок', 'cat': 'nature', 'rating': '4.6/5', 'desc': 'Найвища точка міста з панорамою Львова'},
            {'name': 'Львівська Копальня Кави', 'cat': 'food', 'rating': '4.8/5', 'desc': 'Культова кав\'ярня з підземеллям і запаяною кавою'},
        ],
        'Львів': [
            {'name': 'Площа Ринок та Ратуша', 'cat': 'culture', 'rating': '4.9/5', 'desc': 'Серце старого міста з оглядовим майданчиком на вежі'},
            {'name': 'Оперний театр ім. Крушельницької', 'cat': 'culture', 'rating': '4.9/5', 'desc': 'Один із найкрасивіших театрів Європи'},
            {'name': 'Парк Високий Замок', 'cat': 'nature', 'rating': '4.6/5', 'desc': 'Найвища точка міста з панорамою Львова'},
            {'name': 'Львівська Копальня Кави', 'cat': 'food', 'rating': '4.8/5', 'desc': 'Культова кав\'ярня з підземеллям і запаяною кавою'},
        ],
        'Odesa': [
            {'name': 'Одеський оперний театр', 'cat': 'culture', 'rating': '4.9/5', 'desc': 'Архітектурний шедевр стилю віденського бароко'},
            {'name': 'Потьомкінські сходи та Приморський бульвар', 'cat': 'culture', 'rating': '4.8/5', 'desc': 'Головна візитівка міста до морського вокзалу'},
            {'name': 'Траса Здоров\'я та парк Шевченка', 'cat': 'nature', 'rating': '4.7/5', 'desc': 'Прибережна смуга для прогулянок та велоспорту'},
            {'name': 'Ресторан "Дача"', 'cat': 'food', 'rating': '4.8/5', 'desc': 'Одеська домашня кухня у затишному саду'},
        ],
        'Одеса': [
            {'name': 'Одеський оперний театр', 'cat': 'culture', 'rating': '4.9/5', 'desc': 'Архітектурний шедевр стилю віденського бароко'},
            {'name': 'Потьомкінські сходи та Приморський бульвар', 'cat': 'culture', 'rating': '4.8/5', 'desc': 'Головна візитівка міста до морського вокзалу'},
            {'name': 'Траса Здоров\'я та парк Шевченка', 'cat': 'nature', 'rating': '4.7/5', 'desc': 'Прибережна смуга для прогулянок та велоспорту'},
            {'name': 'Ресторан "Дача"', 'cat': 'food', 'rating': '4.8/5', 'desc': 'Одеська домашня кухня у затишному саду'},
        ],
    }

    locations = attractions_db.get(normalized_city)
    if not locations:
        return f"Для міста '{normalized_city}' не знайдено детального каталогу пам'яток. Рекомендовано відвідати центральну історичну площу та місцеві парки."

    filtered = [
        item for item in locations
        if category_norm == 'all' or item['cat'] == category_norm
    ]

    if not filtered:
        return f"У м. {normalized_city} не знайдено локацій за категорією '{category}'. Доступні інші категорії у цьому місті."

    result_items = [
        f"• {loc['name']} ({loc['rating']}) [{loc['cat']}]: {loc['desc']}"
        for loc in filtered
    ]
    return f"Визначні локації м. {normalized_city} ({category_norm}):\n" + "\n".join(result_items)


# ═══════════════════════════════════════════════════════════════════
# 3. Інструмент: Розрахунок бюджету (calculate_budget)
# ═══════════════════════════════════════════════════════════════════

class BudgetInput(BaseModel):
    """Схема вхідних параметрів для оцінки вартості подорожі."""
    model_config = ConfigDict(str_strip_whitespace=True)

    days: int = Field(
        description='Тривалість подорожі у днях (від 1 до 30)'
    )
    travelers_count: int = Field(
        default=1,
        description='Кількість мандрівників (від 1 до 10)'
    )
    travel_class: str = Field(
        default='standard',
        description='Клас витрат: "budget" (економ), "standard" (середній), "luxury" (преміум)'
    )

    @field_validator('days')
    @classmethod
    def validate_days(cls, v: int) -> int:
        if not 1 <= v <= 30:
            raise ValueError('Тривалість поїздки має бути від 1 до 30 днів.')
        return v

    @field_validator('travelers_count')
    @classmethod
    def validate_travelers(cls, v: int) -> int:
        if not 1 <= v <= 10:
            raise ValueError('Кількість мандрівників має бути від 1 до 10 осіб.')
        return v

    @field_validator('travel_class')
    @classmethod
    def validate_travel_class(cls, v: str) -> str:
        valid_classes = {'budget', 'standard', 'luxury'}
        norm = v.lower()
        if norm not in valid_classes:
            raise ValueError(
                f"Невідомий клас подорожі '{v}'. Оберіть з: {', '.join(sorted(valid_classes))}."
            )
        return norm


@tool(args_schema=BudgetInput)
def calculate_budget(days: int, travelers_count: int = 1, travel_class: str = 'standard') -> str:
    """Розрахувати орієнтовний бюджет подорожі (проживання, їжа, активності, локальний транспорт).

    Використовуйте цей інструмент, коли користувач цікавиться вартістю поїздки,
    фінансовими витратами, бюджетом на людину або загальною ціною туру.

    Args:
        days: Кількість днів подорожі (1-30).
        travelers_count: Кількість мандрівників (1-10).
        travel_class: Клас комфорту ("budget", "standard", "luxury").

    Returns:
        Деталізований фінансовий розрахунок у гривнях (UAH).
    """
    travel_class_norm = travel_class.strip().lower()

    rates_per_day = {
        'budget': {'hotel': 900, 'food': 500, 'activities': 250, 'transport': 150},
        'standard': {'hotel': 2200, 'food': 1100, 'activities': 600, 'transport': 350},
        'luxury': {'hotel': 5500, 'food': 2800, 'activities': 1500, 'transport': 1000},
    }

    rates = rates_per_day[travel_class_norm]

    # Розрахунок категорій
    total_hotel = rates['hotel'] * days * ((travelers_count + 1) // 2) # номери на 2 осіб
    total_food = rates['food'] * days * travelers_count
    total_activities = rates['activities'] * days * travelers_count
    total_transport = rates['transport'] * days * travelers_count

    total_sum = total_hotel + total_food + total_activities + total_transport
    per_person = int(total_sum / travelers_count)

    return (
        f"Орієнтовний бюджет ({travel_class_norm} клас, {days} дн., {travelers_count} ос.):\n"
        f"• Проживання: {total_hotel:,} грн\n"
        f"• Харчування: {total_food:,} грн\n"
        f"• Розваги/Екскурсії: {total_activities:,} грн\n"
        f"• Локальний транспорт: {total_transport:,} грн\n"
        f"► ЗАГАЛЬНИЙ БЮДЖЕТ: {total_sum:,} грн (близько {per_person:,} грн/особу)."
    )


# ═══════════════════════════════════════════════════════════════════
# 4. Інструмент: Пошук транспорту (find_transport)
# ═══════════════════════════════════════════════════════════════════

class TransportInput(BaseModel):
    """Схема вхідних параметрів для пошуку міжміського транспорту."""
    model_config = ConfigDict(str_strip_whitespace=True)

    origin: str = Field(
        description='Місто відправлення (наприклад: "Kyiv")'
    )
    destination: str = Field(
        description='Місто прибуття (наприклад: "Lviv")'
    )
    transport_type: str = Field(
        default='any',
        description='Тип транспорту: "train" (потяг), "bus" (автобус), "flight" (літак) або "any"'
    )

    @field_validator('origin', 'destination')
    @classmethod
    def validate_city_name(cls, v: str) -> str:
        if not v or len(v) < 2:
            raise ValueError('Назва міста повинна містити щонайменше 2 символи.')
        if any(char.isdigit() for char in v):
            raise ValueError('Назва міста не може містити цифри.')
        return v.title()

    @field_validator('destination')
    @classmethod
    def validate_different_cities(cls, v: str, info) -> str:
        origin = info.data.get('origin')
        if TRANSPORT_CITY_ALIASES.get(origin, origin) == TRANSPORT_CITY_ALIASES.get(v, v):
            raise ValueError('Місто відправлення та місто прибуття не можуть співпадати.')
        return v

    @field_validator('transport_type')
    @classmethod
    def validate_type(cls, v: str) -> str:
        valid_types = {'train', 'bus', 'flight', 'any'}
        norm = v.lower()
        if norm not in valid_types:
            raise ValueError(
                f"Невідомий тип транспорту '{v}'. Допустимі: {', '.join(sorted(valid_types))}."
            )
        return norm


@tool(args_schema=TransportInput)
def find_transport(origin: str, destination: str, transport_type: str = 'any') -> str:
    """Знайти міжміські маршрути у демонстраційній базі (потяги Інтерсіті, автобуси).

    Використовуйте цей інструмент, коли користувач запитує як дістатися з одного міста
    в інше, шукає квитки, розклад, тривалість поїздки або вартість переїзду.

    Args:
        origin: Місто відправлення.
        destination: Місто прибуття.
        transport_type: "train", "bus", "flight" або "any".

    Returns:
        Перелік доступних рейсів з часом у дорозі та орієнтовною ціною.
    """
    orig_norm = origin.strip().title()
    dest_norm = destination.strip().title()
    t_type = transport_type.strip().lower()

    # Маршрутна мережа
    routes_db = {
        ('Kyiv', 'Lviv'): [
            {'type': 'train', 'name': 'Інтерсіті+ 743К', 'time': '5 год 15 хв', 'price': '520 - 950 грн'},
            {'type': 'train', 'name': 'Нічний експрес 091К', 'time': '7 год 30 хв', 'price': '650 - 1800 грн'},
            {'type': 'bus', 'name': 'Еколайнс Автолюкс', 'time': '8 год 00 хв', 'price': '480 - 650 грн'},
        ],
        ('Kyiv', 'Odesa'): [
            {'type': 'train', 'name': 'Чорноморець 105К', 'time': '8 год 40 хв', 'price': '700 - 1900 грн'},
            {'type': 'train', 'name': 'Інтерсіті 763Д', 'time': '7 год 10 хв', 'price': '580 - 1100 грн'},
            {'type': 'bus', 'name': 'Гюнсел Експрес', 'time': '6 год 30 хв', 'price': '550 - 750 грн'},
        ],
        ('Lviv', 'Odesa'): [
            {'type': 'train', 'name': 'Нічний швидкий 026Ш', 'time': '11 год 20 хв', 'price': '620 - 1450 грн'},
            {'type': 'bus', 'name': 'Busfor Direct', 'time': '12 год 00 хв', 'price': '700 - 900 грн'},
        ],
    }

    route = (TRANSPORT_CITY_ALIASES.get(orig_norm, orig_norm), TRANSPORT_CITY_ALIASES.get(dest_norm, dest_norm))
    options = routes_db.get(route)
    if not options:
        return f"Демонстраційна база не містить маршруту {orig_norm} → {dest_norm}."

    filtered = [
        opt for opt in options
        if t_type == 'any' or opt['type'] == t_type
    ]

    if not filtered:
        return f"Між {orig_norm} та {dest_norm} не знайдено рейсів типу '{t_type}'. Спробуйте 'any' або потяг."

    lines = [
        f"• [{opt['type'].upper()}] {opt['name']}: у дорозі {opt['time']}, вартість: {opt['price']}"
        for opt in filtered
    ]
    return f"Демонстраційні рейси {orig_norm} → {dest_norm}:\n" + "\n".join(lines)


# Список усіх доступних інструментів
ALL_TOOLS = [get_weather, get_attractions, calculate_budget, find_transport]
