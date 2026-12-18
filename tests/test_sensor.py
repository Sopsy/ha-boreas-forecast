"""Test the sensor values and attributes derived from the model."""

import json
from collections.abc import Mapping
from datetime import date, timedelta
from math import copysign, inf
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from homeassistant.util import dt as dt_util

from custom_components.boreas_forecast import sensor
from custom_components.boreas_forecast.const import QUARTER, FireplacePlan, Mode
from custom_components.boreas_forecast.coordinator import COP_DAYS, BoreasData
from custom_components.boreas_forecast.heat_source import HeaterOutlook
from custom_components.boreas_forecast.model import (
    CopCurve,
    DesignLoad,
    HeatingForecast,
    ModelSummary,
    PowerForecast,
    Thermal,
)
from custom_components.boreas_forecast.sensor import (
    _DESIGN_HEAT_LOAD,
    _DESIGN_TEMPERATURE,
    _EFFECTIVE_TEMPERATURE,
    _ENERGY_TODAY,
    _ENERGY_TOMORROW,
    _FORECAST_BIAS,
    _FORECAST_DEVIATION,
    _FORECAST_ERROR,
    _FORECAST_SKILL,
    _MEASURED_COP,
    _PEAK_POWER,
    _SOLAR_SAVING,
    _SOLAR_TODAY,
    _SUN_DELAY,
    _THERMAL_LAG,
    _TIME_CONSTANT,
    LEARNING_STATUSES,
    BoreasSensor,
    _balance,
    _balance_attributes,
    _cop_attributes,
    _expected_cop,
    _external_attributes,
    _forecast_attributes,
    _learning_status,
    _per_degree,
    _per_degree_attributes,
    _power,
    async_setup_entry,
)
from custom_components.boreas_forecast.spread import ForecastDeviation, ForecastErrors
from tests.common import NOW, boreas_data

pytestmark = pytest.mark.usefixtures("helsinki")

FLAT = CopCurve(((0.0, 3.0),), 0.0)
_STRINGS = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "custom_components"
        / "boreas_forecast"
        / "translations"
        / "en.json"
    ).read_text(encoding="utf-8")
)


def summary(
    thermal: Thermal | None = None,
    immediate_w_per_k: float | None = None,
    delayed_w_per_k: float | None = None,
    days: int = 12,
    **learned: Any,
) -> ModelSummary:
    """A summary with nothing learned but what is given."""
    return ModelSummary(
        thermal=Thermal() if thermal is None else thermal,
        immediate_w_per_k=immediate_w_per_k,
        delayed_w_per_k=delayed_w_per_k,
        days=days,
        **{"cop": None, "water_cop": None} | learned,
    )


def heating(
    learned: ModelSummary | None = None,
    temperature: float | None = None,
    *,
    power: PowerForecast | None = None,
    heat: PowerForecast | None = None,
    external: PowerForecast | None = None,
    **fields: Any,
) -> HeatingForecast:
    """A forecast without quarters but those given."""
    return HeatingForecast(
        power={} if power is None else power,
        heat={} if heat is None else heat,
        external={} if external is None else external,
        temperature=temperature,
        summary=summary() if learned is None else learned,
        **fields,
    )


def summarized(
    thermal: Thermal,
    temperature: float | None = None,
    smoothed: float | None = None,
    design: DesignLoad | None = None,
    error: float | None = 10.0,
    days: int = 14,
    immediate: float = 100.0,
) -> BoreasData:
    """200 W/K over two weeks, with a standard error that may be too large."""
    learned = summary(thermal, immediate, 100.0, days, w_per_k_error=error)
    return boreas_data(heating(learned, temperature, smoothed=smoothed, design=design))


def cops(
    cop: CopCurve | None, water: CopCurve | None, temperature: float | None
) -> BoreasData:
    return boreas_data(heating(summary(cop=cop, water_cop=water), temperature))


def outlook() -> HeaterOutlook:
    """A heater fired 5 times, holding 40 kWh and sure to be fired today."""
    tomorrow = NOW.date() + timedelta(days=1)
    return HeaterOutlook(
        0.1,
        5,
        2.5,
        18.25,
        0.5,
        4.0,
        4.0,
        11.0,
        40.04,
        NOW + timedelta(hours=4),
        ((NOW.date(), 1.0), (tomorrow, 1 / 3)),
        FireplacePlan.AUTO,
    )


def external_heat() -> BoreasData:
    """The heater, whose heat saves 0.8 kW per kW, 75 % of it later."""
    thermal = Thermal(fire_delay=5, learned=True)
    learned = summary(thermal, 100.0, 100.0, fire_gains=(0.2, 0.6))
    return boreas_data(heating(learned, external={NOW: 1.5}, heater=outlook()))


def solar_gains() -> BoreasData:
    gains = ((0.0,) * 7, (0.1,) * 7, (0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0))
    learned = summary(
        Thermal(),
        150.0,
        0.0,
        mean_wind=4.0,
        solar_gains=gains,
        stored_gains=(0.2, 0.0, 1.5, 0.8),
    )
    return boreas_data(heating(learned))


def scored() -> BoreasData:
    errors = ForecastErrors(
        (None, 10.0, 12.0, 15.0, 18.0, 20.04, 25.0),
        5.0,
        2.04,
        3,
        hours=72,
        measured_kwh=80.004,
        forecast_kwh=78.404,
        mean_absolute_error_kw=0.2222,
        daily_bias_kwh=0.533,
        skill=41.26,
        baseline_hours=70,
        baseline_mean_absolute_error_kw=0.38,
    )
    deviation = ForecastDeviation((NOW - QUARTER).timestamp(), 1.45, 1.2)
    return boreas_data(errors=errors, deviation=deviation)


def populated() -> BoreasData:
    """Everything learned, measured, and forecast for two days from NOW."""
    learned = summary(
        Thermal(15.0, 24, 10, 5, learned=True, balance_learned=True),
        100.0,
        100.0,
        14,
        cop=FLAT,
        water_cop=CopCurve(((0.0, 2.0),), 0.0),
        mean_wind=4.0,
        solar_gains=((0.1,) * 7,) * 3,
        stored_gains=(0.2, 0.0, 1.5, 0.8),
        fire_gains=(0.2, 0.6),
        w_per_k_error=10.0,
    )
    quarters = dict.fromkeys((NOW + i * QUARTER for i in range(2 * 96)), 1.0)
    forecast = heating(
        learned,
        -10.0,
        power=quarters,
        heat=quarters,
        external=quarters,
        smoothed=-2.0,
        solar=quarters,
        stored_solar=quarters,
        design=DesignLoad(-26.0, 4.0, 5.2, 1.6, 2.5),
        heater=outlook(),
    )
    return boreas_data(
        forecast,
        power_kw=1.0,
        heat_kw=3.0,
        power_measured=True,
        heat_measured=True,
        measured_today=5.0,
        measured_cop=dict.fromkeys(COP_DAYS, 3.0),
        errors=scored().errors,
        deviation=scored().deviation,
        coldest=(-24.31, 0.0),
    )


def test_external_heat_shows_the_heater_and_what_it_saves() -> None:
    assert _external_attributes(external_heat(), attribute=True) == {
        "stored_heat": 40.0,
        "plan": "auto",
        "next_firing": "2026-01-20T18:00:00+02:00",
        "firing_chance": {"2026-01-20": 100, "2026-01-21": 33},
        "firings_per_week": 2.5,
        "usual_firing_time": "18:15",
        "firing_time_spread": 0.5,
        "usual_peak": 4000.0,
        "time_to_peak": 4.0,
        "half_cooling_time": 11.0,
        "cold_reading": 100.0,
        "room_heat_delay": 5,
        "saving_per_kw": 0.8,
        "fire_delayed_share": 75.0,
        "forecast": [{"datetime": "2026-01-20T14:00:00+02:00", "watts": 1500.0}],
    }
    assert _external_attributes(boreas_data(), attribute=True) is None
    # When live external heat is unavailable, learned heater metadata stays visible.
    unavailable = HeaterOutlook(
        0.1, 5, 2.5, 18.25, 0.5, 4.0, 4.0, 11.0, None, None, (), FireplacePlan.AUTO
    )
    attrs = _external_attributes(
        boreas_data(heating(heater=unavailable)), attribute=False
    )
    assert attrs is not None
    assert attrs["stored_heat"] is None
    assert attrs["usual_firing_time"] == "18:15"
    assert attrs["firing_chance"] == {}


@pytest.mark.parametrize(("gains", "saving"), [((0.0, 0.0), 0.0), ((0.2, -0.4), -0.2)])
def test_external_heat_that_saves_nothing_has_no_fire_delayed_share(
    gains: tuple[float, float], saving: float
) -> None:
    data = boreas_data(heating(summary(fire_gains=gains)))
    assert _external_attributes(data, attribute=False) == {
        "saving_per_kw": saving,
        "fire_delayed_share": None,
    }


def test_cop_sensor_waits_for_a_cop_and_a_temperature() -> None:
    assert _expected_cop(cops(None, None, 0.0)) is None
    assert _expected_cop(cops(FLAT, None, None)) is None
    assert _expected_cop(cops(FLAT, None, 0.0)) == 3.0
    assert _cop_attributes(cops(None, None, 0.0)) is None
    assert _cop_attributes(cops(FLAT, None, None)) == {
        "at_minus_15_c": 3.0,
        "at_minus_7_c": 3.0,
        "at_2_c": 3.0,
        "at_7_c": 3.0,
        "data_days": 12,
    }
    water = CopCurve(((0.0, 2.0),), 0.0)
    assert _cop_attributes(cops(FLAT, water, 0.0)) == {
        "at_minus_15_c": 3.0,
        "at_minus_7_c": 3.0,
        "at_2_c": 3.0,
        "at_7_c": 3.0,
        "hot_water": 2.0,
        "data_days": 12,
    }


def test_balance_point_estimated_from_heat_output_is_shown_as_such() -> None:
    guessed = boreas_data(heating(summary(Thermal(learned=True))))
    thermal = Thermal(15.0, learned=True, balance_estimated=True)
    estimated = boreas_data(heating(summary(thermal)))
    assert _balance(guessed) is None
    assert _balance(estimated) == 15.0
    assert _balance_attributes(estimated) == {
        "validated": False,
        "data_days": 12,
        "estimated": True,
    }


def test_solar_gains_are_listed_by_wall_and_sun_elevation() -> None:
    attributes = _per_degree_attributes(solar_gains(), cold=False)

    assert attributes is not None
    assert attributes["solar_gain"] == {
        "east": dict.fromkeys(("0", "5", "10", "15", "20", "30", "45"), 0),
        "south": dict.fromkeys(("0", "5", "10", "15", "20", "30", "45"), 100),
        "west": {
            "0": 0,
            "5": 0,
            "10": 500,
            "15": 1000,
            "20": 1000,
            "30": 1000,
            "45": 1000,
        },
    }
    # The roof and walls release theirs later.
    assert attributes["stored_solar_gain"] == {
        "roof": 200,
        "east": 0,
        "south": 1500,
        "west": 800,
    }
    assert list(attributes)[-1] == "data_days"

    # Southern Hemisphere flips the equator-facing wall from south to north.
    south_summary = summary(
        Thermal(),
        150.0,
        0.0,
        solar_gains=((0.0,) * 7, (0.2,) * 7, (0.0,) * 7),
        stored_gains=(0.2, 0.0, 1.5, 0.8),
        southern=True,
    )
    south_attrs = _per_degree_attributes(
        boreas_data(heating(south_summary)), cold=False
    )
    assert south_attrs is not None
    solar_gain = south_attrs["solar_gain"]
    stored_gain = south_attrs["stored_solar_gain"]
    assert isinstance(solar_gain, dict)
    assert isinstance(stored_gain, dict)
    assert list(solar_gain) == ["east", "north", "west"]
    assert list(stored_gain) == ["roof", "east", "north", "west"]


def test_heat_loss_waits_until_its_standard_error_is_small() -> None:
    # 200 W/K is learned with a standard error of up to 20 W/K.
    learned = summarized(Thermal(), error=20.0)
    assert _per_degree(learned) == 200.0
    attributes = _per_degree_attributes(learned, cold=False)
    assert attributes is not None
    assert attributes["standard_error"] == 20.0
    unsure = summarized(Thermal(), error=20.1)
    assert _per_degree(unsure) is None
    attributes = _per_degree_attributes(unsure, cold=False)
    assert attributes is not None
    assert attributes["immediate_w_per_k"] == 100.0
    # A history too short to tell has no error at all.
    unknown = summarized(Thermal(), error=inf)
    assert _per_degree(unknown) is None
    attributes = _per_degree_attributes(unknown, cold=False)
    assert attributes is not None
    assert "standard_error" not in attributes


def test_heat_loss_waits_for_two_weeks_of_rising_heating() -> None:
    assert _per_degree(summarized(Thermal(), error=1.0, immediate=-150.0)) is None
    assert _per_degree(summarized(Thermal(), error=1.0, days=13)) is None


def test_thermal_lag_time_constant_and_sun_delay_wait_for_the_search() -> None:
    unknown = summarized(Thermal())
    for description in (_THERMAL_LAG, _TIME_CONSTANT, _SUN_DELAY):
        assert description.value_fn(unknown) is None
    assert _THERMAL_LAG.attr_fn(unknown) == {"validated": False, "data_days": 14}

    learned = summarized(Thermal(15.0, 24, 10, learned=True))
    # Half of the heating follows a 24-hour time constant: 12 hours behind.
    assert _THERMAL_LAG.value_fn(learned) == 12.0
    assert _THERMAL_LAG.attr_fn(learned) == {
        "validated": False,
        "data_days": 14,
        "delayed_share": 50.0,
    }
    assert _TIME_CONSTANT.value_fn(learned) == 24
    assert _SUN_DELAY.value_fn(learned) == 10


def test_effective_temperature_moves_the_delayed_share_to_its_smoothing() -> None:
    learned = Thermal(15.0, 24, learned=True)
    data = summarized(learned, temperature=-10.0, smoothed=-2.0)
    assert _EFFECTIVE_TEMPERATURE.value_fn(summarized(Thermal(), -10.0)) is None
    assert _EFFECTIVE_TEMPERATURE.attr_fn(summarized(Thermal(), -10.0)) is None
    assert _EFFECTIVE_TEMPERATURE.value_fn(data) == -6.0
    assert _EFFECTIVE_TEMPERATURE.attr_fn(data) == {"outdoor": -10.0, "delayed": -2.0}


def test_daily_energy_peak_and_solar_saving_follow_local_days() -> None:
    # 1 kW for two days, and 3 kW at 19:00 local time.
    power = {NOW + i * QUARTER: 1.0 for i in range(2 * 96)}
    power[NOW + timedelta(hours=5)] = 3.0
    solar = dict.fromkeys(power, 0.0)
    solar.update({NOW - i * QUARTER: 0.4 for i in range(1, 5)})
    solar[NOW] = 0.2
    forecast = heating(
        power=power,
        heat=dict.fromkeys(power, 3.0),
        solar=solar,
        stored_solar={NOW: 0.1},
    )
    data = boreas_data(forecast, measured_today=5.0)

    # 14:00 to midnight is 10 hours at 1 kW, plus 0.5 kWh of the peak.
    assert _ENERGY_TODAY.value_fn(data) == 15.5
    assert _ENERGY_TODAY.attr_fn(data) == {"measured": 5.0}
    assert _ENERGY_TOMORROW.value_fn(data) == 24.0
    assert _ENERGY_TOMORROW.attr_fn(data) == {"heat_demand": 72.0}
    assert _PEAK_POWER.value_fn(data) == 3000.0
    assert _PEAK_POWER.attr_fn(data) == {"at": "2026-01-20T19:00:00+02:00"}
    assert _SOLAR_SAVING.value_fn(data) == 200.0
    assert _SOLAR_SAVING.attr_fn(data) == {"stored": 100.0}
    assert _SOLAR_TODAY.value_fn(data) == 0.45
    assert _SOLAR_TODAY.attr_fn(data) == {"tomorrow": 0.0}

    # A forecast that ends before midnight has no total for the day.
    short = {at: kw for at, kw in power.items() if at < NOW + timedelta(hours=6)}
    cut = boreas_data(heating(power=short), measured_today=5.0)
    assert _ENERGY_TODAY.value_fn(cut) is None
    assert _ENERGY_TOMORROW.value_fn(cut) is None
    assert _ENERGY_TOMORROW.attr_fn(cut) is None
    assert _SOLAR_TODAY.value_fn(cut) is None
    assert _SOLAR_TODAY.attr_fn(cut) is None
    assert _SOLAR_SAVING.value_fn(cut) is None
    # Nothing measured today has no total, and nothing forecast no peak.
    assert _ENERGY_TODAY.value_fn(boreas_data(forecast)) is None
    assert _ENERGY_TODAY.attr_fn(boreas_data(forecast)) is None
    assert _PEAK_POWER.value_fn(boreas_data()) is None
    assert _PEAK_POWER.attr_fn(boreas_data()) is None


@pytest.mark.parametrize(
    ("day", "hours"),
    [(date(2027, 3, 28), 23), (date(2026, 10, 25), 25)],
    ids=["spring_forward", "fall_back"],
)
def test_daily_energy_counts_the_quarters_of_a_clock_change(
    day: date, hours: int
) -> None:
    start = dt_util.as_utc(dt_util.start_of_local_day(day))
    quarters = [start + i * QUARTER for i in range(hours * 4)]
    power = dict.fromkeys(quarters, 1.0)
    forecast = heating(power=power, heat=dict.fromkeys(quarters, 3.0))
    data = boreas_data(forecast, now=start - timedelta(hours=10))

    # 1 kW and 3 kW for each hour of the day, however many it has.
    assert _ENERGY_TOMORROW.value_fn(data) == hours
    assert _ENERGY_TOMORROW.attr_fn(data) == {"heat_demand": 3.0 * hours}
    # A quarter missing in the night leaves the day without a total.
    del power[quarters[12]]
    gap = boreas_data(heating(power=power), now=start - timedelta(hours=10))
    assert _ENERGY_TOMORROW.value_fn(gap) is None


def test_design_load_and_temperature_with_the_expected_cop() -> None:
    design = DesignLoad(-26.0, 4.0, 5.2, 1.6, 2.5)
    data = summarized(Thermal(), design=design)
    assert _DESIGN_HEAT_LOAD.value_fn(data) == 4000.0
    assert _DESIGN_HEAT_LOAD.attr_fn(data) == {
        "design_temperature": -26.0,
        "peak": 5200.0,
        "electricity": 1600.0,
        "cop": 2.5,
    }
    assert _DESIGN_HEAT_LOAD.attr_fn(summarized(Thermal())) is None
    # Until heating per kelvin is learned, neither is the load it extends.
    unsure = summarized(Thermal(), design=design, error=20.1)
    assert _DESIGN_HEAT_LOAD.value_fn(unsure) is None
    assert _DESIGN_HEAT_LOAD.attr_fn(unsure) is None
    record = boreas_data(data.forecast, coldest=(-24.31, 0.0))
    assert _DESIGN_TEMPERATURE.value_fn(record) == -24.3
    assert _DESIGN_TEMPERATURE.attr_fn(record) == {
        "seen_at": "1970-01-01T02:00:00+02:00"
    }
    assert _DESIGN_TEMPERATURE.value_fn(data) is None


def test_learning_status_follows_what_is_learned() -> None:
    status = _learning_status(heat=True)
    waiting = boreas_data(
        heating(summary(days=0)),
        coverage={"complete": 5, "electricity": 7, "heat_output": 6},
    )
    assert status.value_fn(waiting) == "collecting"
    assert status.attr_fn(waiting) == {
        "complete_hours": 5,
        "electricity_hours": 7,
        "heat_output_hours": 6,
        "temperature_hours": 0,
        "external_heat_hours": 0,
        "data_days": 0,
        "statistics_read": False,
        "past_weather_read": False,
    }
    without_heat = _learning_status(heat=False).attr_fn(waiting)
    assert without_heat is not None
    assert "heat_output_hours" not in without_heat
    assert status.value_fn(summarized(Thermal())) == "learning"
    assert status.value_fn(summarized(Thermal(learned=True))) == "learned"
    unsure = summarized(Thermal(learned=True), error=None)
    assert status.value_fn(unsure) == "learning"
    validated = Thermal(learned=True, validated=True)
    assert status.value_fn(summarized(validated)) == "validated"


def test_learning_statuses_are_the_options_and_translated() -> None:
    status = _learning_status(heat=True)
    seen = {
        status.value_fn(data)
        for data in (
            boreas_data(),
            summarized(Thermal()),
            summarized(Thermal(learned=True)),
            summarized(Thermal(learned=True, validated=True)),
        )
    }
    translated = _STRINGS["entity"]["sensor"]["learning_status"]["state"]
    assert seen == set(LEARNING_STATUSES) == set(translated)


def test_learning_status_counts_the_firings_seen() -> None:
    attributes = _learning_status(heat=False).attr_fn(external_heat())
    assert attributes is not None
    assert attributes["firings_seen"] == 5


def test_measured_cop_shows_each_window() -> None:
    measured = boreas_data(measured_cop={1: 3.14159, 7: 3.0, 30: None, 365: 2.8})
    assert _MEASURED_COP.value_fn(measured) == 3.14
    assert _MEASURED_COP.attr_fn(measured) == {
        "last_7_days": 3.0,
        "last_30_days": None,
        "last_365_days": 2.8,
    }
    assert _MEASURED_COP.value_fn(boreas_data()) is None


def test_forecast_accuracy_sensors_show_error_bias_skill_and_deviation() -> None:
    empty = boreas_data()
    for desc in (
        _FORECAST_ERROR,
        _FORECAST_BIAS,
        _FORECAST_SKILL,
        _FORECAST_DEVIATION,
    ):
        assert desc.value_fn(empty) is None
        assert desc.attr_fn(empty) is None

    # Zero scored hours keeps bias and skill attributes None while error shows leads.
    unscored = boreas_data(errors=ForecastErrors((None,) * 7, None, None, 0))
    assert _FORECAST_BIAS.attr_fn(unscored) is None
    assert _FORECAST_SKILL.attr_fn(unscored) is None

    data = scored()
    assert _FORECAST_ERROR.value_fn(data) == 20.0
    assert _FORECAST_ERROR.attr_fn(data) == {
        "daily_error": 5.0,
        "scored_days": 3,
        "hours": 72,
        "measured_kwh": 80.0,
        "forecast_kwh": 78.4,
        "mean_absolute_error_w": 222.2,
        "hourly_error_by_lead": {
            "0 h": None,
            "1 h": 10.0,
            "3 h": 12.0,
            "6 h": 15.0,
            "12 h": 18.0,
            "24 h": 20.0,
            "48 h": 25.0,
        },
    }
    assert _FORECAST_BIAS.value_fn(data) == 2.0
    assert _FORECAST_BIAS.attr_fn(data) == {"hours": 72, "daily_bias_kwh": 0.53}
    assert _FORECAST_SKILL.value_fn(data) == 41.3
    assert _FORECAST_SKILL.attr_fn(data) == {
        "hours": 70,
        "baseline_mean_absolute_error_w": 380.0,
    }
    assert _FORECAST_DEVIATION.value_fn(data) == 250.0
    assert _FORECAST_DEVIATION.attr_fn(data) == {
        "measured_heating_w": 1450.0,
        "forecast_heating_w": 1200.0,
        "window_start": "2026-01-20T13:45:00+02:00",
        "window_end": "2026-01-20T14:00:00+02:00",
    }


@pytest.mark.asyncio
async def test_nested_attributes_are_left_out_of_the_recorder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every sensor of every mode, with all its attributes filled."""
    monkeypatch.setattr(sensor, "async_remove_stale", Mock())
    entities: list[BoreasSensor] = []
    for mode in Mode:
        entry = Mock(entry_id=mode.value, title="Boreas")
        entry.runtime_data.mode = mode
        entry.runtime_data.data = populated()
        entry.runtime_data.settings = {
            "external_heat": "sensor.fireplace",
            "forecast_attribute": True,
        }
        await async_setup_entry(Mock(), entry, Mock(side_effect=entities.extend))
    nested: set[str] = set()
    for entity in entities:
        attributes = entity.extra_state_attributes
        assert attributes is not None, entity.unique_id
        assert None not in attributes.values(), entity.unique_id
        nested.update(
            key
            for key, value in attributes.items()
            if isinstance(value, Mapping | list)
        )

    # Each one, and nothing that no sensor has.
    assert nested == BoreasSensor._unrecorded_attributes


def test_an_empty_forecast_has_no_attribute() -> None:
    assert _forecast_attributes({}) is None
    assert _forecast_attributes({NOW: 1.0}) == {
        "forecast": [{"datetime": "2026-01-20T14:00:00+02:00", "watts": 1000.0}]
    }
    plain = _power(
        "heating_power",
        lambda d: d.power_kw,
        lambda d: d.power_measured,
        lambda d: d.forecast.power,
        attribute=False,
    )
    with_forecast = _power(
        "heating_power",
        lambda d: d.power_kw,
        lambda d: d.power_measured,
        lambda d: d.forecast.power,
        attribute=True,
    )
    assert plain.attr_fn(boreas_data()) is None
    assert with_forecast.attr_fn(boreas_data()) is None
    assert plain.attr_fn(boreas_data(power_kw=1.2, power_measured=False)) == {
        "measured": False
    }
    assert with_forecast.attr_fn(
        boreas_data(heating(power={NOW: 1.0}), power_kw=1.2, power_measured=True)
    ) == {
        "measured": True,
        "forecast": [{"datetime": "2026-01-20T14:00:00+02:00", "watts": 1000.0}],
    }


def test_rounding_never_emits_negative_zero_and_effective_handles_missing_delay() -> (
    None
):
    # Tiny negative values round to +0.0, never -0.0.
    neg_zero_temp = summarized(
        Thermal(15.0, 0, learned=True), temperature=-0.04, smoothed=None
    )
    eff = _EFFECTIVE_TEMPERATURE.value_fn(neg_zero_temp)
    assert eff == 0.0 and isinstance(eff, float) and copysign(1.0, eff) == 1.0
    eff_attrs = _EFFECTIVE_TEMPERATURE.attr_fn(neg_zero_temp)
    assert eff_attrs is not None
    assert copysign(1.0, float(eff_attrs["outdoor"])) == 1.0  # type: ignore[arg-type]
    assert eff_attrs["delayed"] is None

    neg_zero_design = boreas_data(coldest=(-0.01, 0.0))
    dt = _DESIGN_TEMPERATURE.value_fn(neg_zero_design)
    assert dt == 0.0 and isinstance(dt, float) and copysign(1.0, dt) == 1.0

    # Peak tie-breaking keeps the earliest quarter in the 24-hour window.
    power = {NOW + i * QUARTER: 2.0 for i in range(96)}
    power[NOW + 10 * QUARTER] = 4.0
    power[NOW + 20 * QUARTER] = 4.0
    tied = boreas_data(heating(power=power))
    assert _PEAK_POWER.value_fn(tied) == 4000.0
    assert _PEAK_POWER.attr_fn(tied) == {"at": "2026-01-20T16:30:00+02:00"}
