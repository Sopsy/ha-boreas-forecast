"""Test the sensor values and attributes derived from the model."""

from datetime import timedelta
from types import SimpleNamespace

import pytest

from custom_components.boreas_forecast.const import Mode
from custom_components.boreas_forecast.coordinator import (
    BoreasCoordinator,
    BoreasData,
)
from custom_components.boreas_forecast.model import (
    CopCurve,
    HeatingForecast,
    ModelSummary,
    Row,
    Thermal,
)
from custom_components.boreas_forecast.sensor import (
    _balance,
    _balance_attributes,
    _cop_attributes,
    _delay_attributes,
    _expected_cop,
    _forecast_attributes,
    _per_degree_attributes,
)
from tests.common import NOW

FLAT = CopCurve(((0.0, 3.0),), 0.0)


def data(
    cop: CopCurve | None, water: CopCurve | None, temperature: float | None
) -> BoreasData:
    summary = ModelSummary(Thermal(), None, None, 12, cop, water)
    return BoreasData(
        HeatingForecast({}, {}, {}, temperature, summary), None, None, None
    )


def test_cop_sensor_waits_for_a_cop_and_a_temperature() -> None:
    assert _expected_cop(data(None, None, 0.0)) is None
    assert _expected_cop(data(FLAT, None, None)) is None
    assert _expected_cop(data(FLAT, None, 0.0)) == 3.0
    assert _cop_attributes(data(None, None, 0.0)) is None
    assert _cop_attributes(data(FLAT, None, None)) == {
        "at_minus_15_c": 3.0,
        "at_minus_7_c": 3.0,
        "at_2_c": 3.0,
        "at_7_c": 3.0,
        "data_days": 12,
    }
    water = CopCurve(((0.0, 2.0),), 0.0)
    assert _cop_attributes(data(FLAT, water, 0.0))["hot_water"] == 2.0


def test_hot_water_electricity_follows_the_learned_cops() -> None:
    rates = {
        "heating_energy": SimpleNamespace(rate=lambda _now: 3.0),
        "heat_energy": SimpleNamespace(rate=lambda _now: 6.0),
        "hot_water_energy": SimpleNamespace(rate=lambda _now: 2.0),
    }
    coordinator = SimpleNamespace(mode=Mode.HEAT, _rates=rates)
    forecast = data(FLAT, CopCurve(((0.0, 2.0),), 0.0), 0.0).forecast

    power, heat = BoreasCoordinator._measured(coordinator, NOW, forecast)

    # Space heating needs 6/3 = 2 kW and hot water 2/2 = 1 kW of the 3 kW.
    assert power == pytest.approx(2.0)
    assert heat == 6.0
    # Without a hot water COP, the electricity is split by heat output.
    forecast = data(FLAT, None, 0.0).forecast
    later = NOW + timedelta(minutes=5)
    assert BoreasCoordinator._measured(coordinator, later, forecast) == (
        pytest.approx(2.25),
        6.0,
    )


def test_balance_point_estimated_from_heat_output_is_shown_as_such() -> None:
    def balance(thermal: Thermal) -> BoreasData:
        summary = ModelSummary(thermal, None, None, 12, None, None)
        return BoreasData(HeatingForecast({}, {}, {}, None, summary), None, None, None)

    guessed = balance(Thermal(learned=True))
    estimated = balance(Thermal(15.0, learned=True, balance_estimated=True))
    assert _balance(guessed) is None
    assert _balance(estimated) == 15.0
    assert _balance_attributes(estimated) == {
        "validated": False,
        "data_days": 12,
        "estimated": True,
    }


def test_solar_gains_are_listed_by_wall_and_sun_elevation() -> None:
    gains = ((0.0,) * 7, (0.1,) * 7, (0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0))
    summary = ModelSummary(
        Thermal(),
        150.0,
        0.0,
        12,
        None,
        None,
        mean_wind=4.0,
        solar_gains=gains,
        stored_gains=(0.2, 0.0, 1.5, 0.8),
    )
    data = BoreasData(HeatingForecast({}, {}, {}, None, summary), None, None, None)

    attributes = _per_degree_attributes(data, cold=False)

    assert attributes is not None
    assert attributes["solar_gain"]["south"]["45"] == 100
    assert attributes["solar_gain"]["west"] == {
        "0": 0,
        "5": 0,
        "10": 500,
        "15": 1000,
        "20": 1000,
        "30": 1000,
        "45": 1000,
    }
    # The roof and walls release theirs later.
    assert attributes["stored_solar_gain"] == {
        "roof": 200,
        "east": 0,
        "south": 1500,
        "west": 800,
    }
    assert list(attributes)[-1] == "data_days"


def test_thermal_delay_lists_the_sun_delay_once_learned() -> None:
    def delay(thermal: Thermal) -> BoreasData:
        summary = ModelSummary(thermal, 100.0, 100.0, 12, None, None)
        return BoreasData(HeatingForecast({}, {}, {}, None, summary), None, None, None)

    assert "sun_delay" not in _delay_attributes(delay(Thermal()))
    attributes = _delay_attributes(delay(Thermal(15.0, 24, 10, learned=True)))
    assert attributes == {
        "validated": False,
        "data_days": 12,
        "delayed_share": 50.0,
        "average_lag": 12.0,
        "sun_delay": 10,
    }


def test_an_empty_forecast_has_no_attribute() -> None:
    assert _forecast_attributes({}) is None
    assert _forecast_attributes({NOW: 1.0})["forecast"][0]["watts"] == 1000.0


def test_learned_quarters_are_scored_as_the_published_heating_power() -> None:
    start = NOW.timestamp()
    electricity = SimpleNamespace(mode=Mode.ELECTRICITY)
    assert BoreasCoordinator._published(electricity, Row(start, 3.0)) == 3.0

    rates = {"heating_energy": None, "heat_energy": None, "hot_water_energy": None}
    heat = SimpleNamespace(mode=Mode.HEAT, _rates=rates, data_or_none=None)
    row = Row(start, 3.0, 0.0, heat=6.0, water=2.0)
    # Before the first forecast there is no COP to split the electricity with.
    assert BoreasCoordinator._published(heat, row) is None
    heat.data_or_none = data(FLAT, CopCurve(((0.0, 2.0),), 0.0), None)
    assert BoreasCoordinator._published(heat, row) == pytest.approx(2.0)
    assert BoreasCoordinator._published(heat, row._replace(water=None)) is None
    # Without a hot water meter, all of the electricity heats the house.
    del rates["hot_water_energy"]
    assert BoreasCoordinator._published(heat, row._replace(water=None)) == 3.0
