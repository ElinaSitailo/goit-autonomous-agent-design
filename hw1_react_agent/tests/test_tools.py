"""Тести для інструментів (tools.py) та валідації Pydantic v2.

Перевіряється:
1. Коректне виконання функцій з валідними даними.
2. Відхилення невалідних даних Pydantic-валідатором з інформативними повідомленнями.
3. Інтеграція викликів через LangChain Tool.invoke().
"""

import pytest
from pydantic import ValidationError
from tools import (
    WeatherInput,
    get_weather,
    AttractionsInput,
    get_attractions,
    BudgetInput,
    calculate_budget,
    TransportInput,
    find_transport,
    ALL_TOOLS,
)


class TestWeatherTool:
    """Тестування інструменту прогнозу погоди."""

    def test_valid_weather_input(self):
        data = WeatherInput(city="Kyiv", days=3)
        assert data.city == "Kyiv"
        assert data.days == 3

    def test_city_whitespace_strip(self):
        data = WeatherInput(city="  Lviv  ", days=1)
        assert data.city == "Lviv"

    def test_invalid_city_too_short(self):
        with pytest.raises(ValidationError) as exc_info:
            WeatherInput(city="A", days=1)
        assert "мінімум 2 символи" in str(exc_info.value)

    def test_invalid_city_with_digits(self):
        with pytest.raises(ValidationError) as exc_info:
            WeatherInput(city="Kyiv2", days=1)
        assert "не може містити цифри" in str(exc_info.value)

    def test_invalid_days_out_of_range(self):
        with pytest.raises(ValidationError) as exc_info:
            WeatherInput(city="Kyiv", days=10)
        assert "від 1 до 7" in str(exc_info.value)

    def test_tool_invoke_success(self):
        result = get_weather.invoke({"city": "Kyiv", "days": 2})
        assert "Kyiv" in result or "Київ" in result
        assert "День 1" in result
        assert "День 2" in result


class TestAttractionsTool:
    """Тестування інструменту пошуку пам'яток."""

    def test_valid_attractions_input(self):
        data = AttractionsInput(city="Lviv", category="culture")
        assert data.city == "Lviv"
        assert data.category == "culture"

    def test_invalid_category(self):
        with pytest.raises(ValidationError) as exc_info:
            AttractionsInput(city="Lviv", category="space_flights")
        assert "Невідома категорія" in str(exc_info.value)

    def test_tool_invoke_success(self):
        result = get_attractions.invoke({"city": "Lviv", "category": "culture"})
        assert "Площа Ринок" in result
        assert "культура" in result.lower() or "culture" in result.lower()


class TestBudgetTool:
    """Тестування інструменту розрахунку бюджету."""

    def test_valid_budget_input(self):
        data = BudgetInput(days=5, travelers_count=2, travel_class="standard")
        assert data.days == 5
        assert data.travelers_count == 2
        assert data.travel_class == "standard"

    def test_invalid_days(self):
        with pytest.raises(ValidationError) as exc_info:
            BudgetInput(days=0, travelers_count=1)
        assert "від 1 до 30" in str(exc_info.value)

    def test_invalid_travelers_count(self):
        with pytest.raises(ValidationError) as exc_info:
            BudgetInput(days=3, travelers_count=25)
        assert "від 1 до 10" in str(exc_info.value)

    def test_invalid_travel_class(self):
        with pytest.raises(ValidationError) as exc_info:
            BudgetInput(days=3, travelers_count=1, travel_class="vip_presidential")
        assert "Невідомий клас подорожі" in str(exc_info.value)

    def test_tool_invoke_success(self):
        result = calculate_budget.invoke({"days": 3, "travelers_count": 2, "travel_class": "budget"})
        assert "ЗАГАЛЬНИЙ БЮДЖЕТ" in result
        assert "грн" in result


class TestTransportTool:
    """Тестування інструменту пошуку транспорту."""

    def test_valid_transport_input(self):
        data = TransportInput(origin="Kyiv", destination="Lviv", transport_type="train")
        assert data.origin == "Kyiv"
        assert data.destination == "Lviv"
        assert data.transport_type == "train"

    def test_same_origin_and_destination(self):
        with pytest.raises(ValidationError) as exc_info:
            TransportInput(origin="Kyiv", destination="Kyiv")
        assert "не можуть співпадати" in str(exc_info.value)

    def test_invalid_transport_type(self):
        with pytest.raises(ValidationError) as exc_info:
            TransportInput(origin="Kyiv", destination="Odesa", transport_type="teleport")
        assert "Невідомий тип транспорту" in str(exc_info.value)

    def test_tool_invoke_success(self):
        result = find_transport.invoke({"origin": "Kyiv", "destination": "Lviv", "transport_type": "train"})
        assert "Інтерсіті" in result or "потяг" in result.lower()
        assert "Kyiv" in result or "Київ" in result


def test_all_tools_count_and_schema():
    """Перевірка, що всі інструменти зареєстровані та мають схеми."""
    assert len(ALL_TOOLS) == 4
    for t in ALL_TOOLS:
        assert hasattr(t, "args_schema")
        assert t.args_schema is not None
