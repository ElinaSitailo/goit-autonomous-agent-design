"""Тести інструментів: Pydantic-валідація, розрахунки, реєстр бронювань і безпечний виклик."""

import pytest
from pydantic import ValidationError

from tools import (
    BOOKING_LEDGER,
    book_hotel,
    calculate_budget,
    check_tool_args,
    find_transport,
    get_attractions,
    get_weather,
    run_tool_call,
)


# ── Погода ──

def test_weather_normalizes_ukrainian_city_and_builds_forecast():
    out = get_weather.invoke({"city": "Київ", "days": 2})
    assert "Kyiv" in out
    assert "День 2" in out


def test_weather_rejects_more_than_seven_days():
    with pytest.raises(ValidationError):
        get_weather.invoke({"city": "Lviv", "days": 9})


def test_weather_rejects_city_with_digits():
    with pytest.raises(ValidationError):
        get_weather.invoke({"city": "Lviv2", "days": 1})


# ── Пам'ятки ──

def test_attractions_filters_by_category():
    out = get_attractions.invoke({"city": "Paris", "category": "culture"})
    assert "Лувр" in out
    assert "Люксембурзький сад" not in out


def test_attractions_rejects_unknown_category():
    with pytest.raises(ValidationError):
        get_attractions.invoke({"city": "Lviv", "category": "shopping"})


# ── Бюджет ──

def test_budget_formula_for_two_travelers_budget_class():
    # 2 дні, 2 особи, budget: проживання 900*2*1, харчування 500*2*2, розваги 250*2*2, транспорт 150*2*2
    out = calculate_budget.invoke({"days": 2, "travelers_count": 2, "travel_class": "budget"})
    assert "ЗАГАЛЬНИЙ БЮДЖЕТ: 5,400 грн" in out


def test_budget_rejects_more_than_thirty_days():
    with pytest.raises(ValidationError):
        calculate_budget.invoke({"days": 31})


# ── Транспорт ──

def test_transport_finds_route_in_reverse_direction():
    out = find_transport.invoke({"origin": "Львів", "destination": "Київ", "transport_type": "train"})
    assert "Інтерсіті+ 743К" in out


def test_transport_rejects_same_origin_and_destination():
    with pytest.raises(ValidationError):
        find_transport.invoke({"origin": "Kyiv", "destination": "Київ"})


# ── Ризикове бронювання ──

def _booking_args(**overrides):
    args = {"hotel_name": "Hotel Paris Centre", "check_in": "2027-03-10", "nights": 3, "total_cost_eur": 240.0}
    args.update(overrides)
    return args


def test_booking_rejects_zero_nights():
    with pytest.raises(ValidationError):
        book_hotel.invoke(_booking_args(nights=0))


def test_booking_rejects_negative_cost():
    with pytest.raises(ValidationError):
        book_hotel.invoke(_booking_args(total_cost_eur=-5))


def test_booking_rejects_invalid_date():
    with pytest.raises(ValidationError):
        book_hotel.invoke(_booking_args(check_in="10 березня"))


def test_booking_appends_to_ledger_when_called():
    out = book_hotel.invoke(_booking_args())
    assert len(BOOKING_LEDGER) == 1
    assert BOOKING_LEDGER[0]["booking_id"] == "BK-0001"
    assert "BK-0001" in out


# ── Безпечний виклик tool call ──

def test_run_tool_call_returns_validation_error_as_text():
    registry = {"get_weather": get_weather}
    out = run_tool_call({"name": "get_weather", "args": {"city": "Lviv", "days": 9}}, registry)
    assert out.startswith("Помилка валідації аргументів get_weather")


def test_run_tool_call_reports_unknown_tool():
    out = run_tool_call({"name": "launch_rocket", "args": {}}, {"get_weather": get_weather})
    assert "не знайдено" in out


# ── Перевірка аргументів без виконання ──

def test_check_tool_args_accepts_valid_booking_and_does_not_execute():
    registry = {"book_hotel": book_hotel}
    assert check_tool_args("book_hotel", _booking_args(), registry) is None
    assert BOOKING_LEDGER == []  # перевірка не має побічних ефектів


def test_check_tool_args_reports_invalid_booking_without_execution():
    registry = {"book_hotel": book_hotel}
    error = check_tool_args("book_hotel", _booking_args(nights=40), registry)
    assert error.startswith("Помилка валідації аргументів book_hotel")
    assert "nights" in error
    assert BOOKING_LEDGER == []
