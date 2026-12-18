"""Tests for learning from long-term statistics."""

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import numpy as np
import pytest

from custom_components.boreas_forecast import statistics
from custom_components.boreas_forecast.const import Mode, Weather
from custom_components.boreas_forecast.model import Row, sun_heights
from custom_components.boreas_forecast.statistics import (
    async_read_history,
    history_rows,
)

END = datetime(2026, 12, 7, 6, tzinfo=UTC)
HOUR = END.timestamp() - 3600
SETTINGS = {
    "weather": "weather.home",
    "outdoor_temperature": "sensor.outdoor",
    "household_power": "sensor.house",
    "heating_energy": "sensor.heating",
    "heat_energy": "sensor.heat",
    "hot_water_energy": "sensor.water",
    "external_heat": "sensor.fire",
}


def rows(kind: str, values: dict[float, object]) -> list[dict[str, object]]:
    return [{"start": start, kind: value} for start, value in values.items()]


def test_household_rows_need_power_and_temperature_and_read_external_heat() -> None:
    hours = [HOUR - 3600 * i for i in range(3)]
    data = {
        "sensor.outdoor": rows("mean", dict.fromkeys(hours[:2], -5.0)),
        "sensor.house": rows("mean", {hours[0]: -3.0, hours[1]: None, hours[2]: -1.0}),
        # Inverted, and readings within 50 W are idle.
        "sensor.fire": rows("mean", {hours[0]: -0.04}),
    }
    settings = {
        **SETTINGS,
        "invert_household_power": True,
        "invert_external_heat": True,
    }

    assert history_rows(data, settings, Mode.HOUSEHOLD) == [
        Row(hours[0], 3.0, -5.0, fire=0.0)
    ]
    data["sensor.fire"] = rows("mean", {hours[0]: -2.0})
    assert history_rows(data, settings, Mode.HOUSEHOLD)[0].fire == 2.0


def test_heat_pump_rows_need_heat_output_and_skip_meter_resets() -> None:
    hours = [HOUR - 3600 * i for i in range(4)]
    data = {
        "sensor.outdoor": rows("mean", dict.fromkeys(hours, 0.0)),
        "sensor.heating": rows(
            "change", {hours[0]: 1.0, hours[1]: -50.0, hours[2]: 1.0, hours[3]: 1.0}
        ),
        "sensor.heat": rows("change", {hours[0]: 3.0, hours[2]: -1.0, hours[3]: 3.0}),
        "sensor.water": rows("change", {hours[0]: 0.5, hours[3]: float("nan")}),
        "sensor.fire": "not a list",
    }

    assert history_rows(data, SETTINGS, Mode.HEAT) == [
        Row(hours[3], 1.0, 0.0, heat=3.0),
        Row(hours[0], 1.0, 0.0, heat=3.0, water=0.5),
    ]
    data["sensor.water"] = rows("change", {hours[0]: -0.5})
    assert [row.start for row in history_rows(data, SETTINGS, Mode.HEAT)] == [hours[3]]


def test_sunshine_comes_from_irradiance_then_solar_power_then_past_weather() -> None:
    hours = [HOUR - 3600 * i for i in range(3)]
    data = {
        "sensor.outdoor": rows("mean", dict.fromkeys(hours, 0.0)),
        "sensor.heating": rows("change", dict.fromkeys(hours, 1.0)),
        "sensor.irradiance": rows("mean", {hours[0]: 500.0}),
        "sensor.pv": rows("mean", {hours[0]: -9.0, hours[1]: -2.0}),
    }
    settings = {
        **SETTINGS,
        "solar_irradiance": "sensor.irradiance",
        "pv_power": "sensor.pv",
        "invert_pv_power": True,
    }
    weather = {hours[2]: Weather(5.0, 0.1, 3.0), hours[1]: Weather(5.0, 0.3, 4.0)}

    # The sensor's temperature wins over the past weather's.
    assert history_rows(data, settings, Mode.ELECTRICITY, weather, 0.2) == [
        Row(hours[2], 1.0, 0.0, 0.1, 3.0),
        Row(hours[1], 1.0, 0.0, 0.4, 4.0),
        Row(hours[0], 1.0, 0.0, 0.5),
    ]
    # Without a sensor, the past weather's temperature stands in.
    del settings["outdoor_temperature"]
    assert history_rows(data, settings, Mode.ELECTRICITY, weather) == [
        Row(hours[2], 1.0, 5.0, 0.1, 3.0),
        Row(hours[1], 1.0, 5.0, 0.3, 4.0),
    ]


def test_solar_power_without_a_calibration_matches_the_clearest_hours() -> None:
    location = (60.2, 25.0)
    # Spring, when the sun climbs high enough to place a clear sky.
    spring = datetime(2026, 4, 1, tzinfo=UTC).timestamp()
    starts = spring - 3600 * np.arange(20 * 24)
    heights = sun_heights(starts + 1800, location)
    clear = np.random.default_rng(1).choice([0.3, 0.6, 1.0], len(starts))
    pv = 4 * clear * np.maximum(0, heights)
    data = {
        "sensor.outdoor": rows("mean", dict.fromkeys(starts.tolist(), 0.0)),
        "sensor.heating": rows("change", dict.fromkeys(starts.tolist(), 1.0)),
        "sensor.pv": rows("mean", dict(zip(starts.tolist(), pv.tolist(), strict=True))),
    }
    settings = {**SETTINGS, "pv_power": "sensor.pv"}

    learned = history_rows(data, settings, Mode.ELECTRICITY, location=location)

    sunshine = np.array([row.sunshine for row in learned])
    expected = (clear * np.maximum(0, heights))[::-1]
    assert sunshine == pytest.approx(expected, abs=0.002)
    # A few hours of sun place no clear sky, so the past weather stands in.
    few = {**data, "sensor.pv": rows("mean", {spring: 2.0})}
    weather = {spring: Weather(0.0, 0.2)}
    late = history_rows(few, settings, Mode.ELECTRICITY, weather, location=location)
    assert late[-1].sunshine == 0.2


def test_rows_must_be_mappings_with_numbers() -> None:
    data = {
        "sensor.outdoor": ["bad", {"start": "x", "mean": 1.0}, {"start": HOUR}],
        "sensor.heating": rows("change", {HOUR: 1.0}),
    }

    assert history_rows(data, SETTINGS, Mode.ELECTRICITY) == []


@pytest.mark.asyncio
async def test_reads_hourly_statistics_through_the_recorder(monkeypatch) -> None:
    hass = Mock()
    hass.config.components = {"recorder"}
    calls = []

    async def run(function):
        return function()

    def read(*args, **kwargs):
        calls.append((args, kwargs))
        return {
            "sensor.outdoor": rows("mean", {HOUR: 0.0}),
            "sensor.heating": rows("change", {HOUR: 1.0}),
        }

    monkeypatch.setattr(
        statistics, "get_instance", lambda _hass: Mock(async_add_executor_job=run)
    )
    monkeypatch.setattr(statistics, "statistics_during_period", read)

    settings = {**SETTINGS, "pv_power": "sensor.pv"}
    samples = await async_read_history(
        hass, settings, Mode.ELECTRICITY, END, {HOUR: Weather(5.0, 0.3, 2.0)}
    )

    assert samples == [Row(HOUR, 1.0, 0.0, 0.3, 2.0)]
    ((args, kwargs),) = calls
    assert args == (hass,)
    assert kwargs == {
        "start_time": END - timedelta(days=730),
        "end_time": END,
        "statistic_ids": {
            "sensor.outdoor",
            "sensor.fire",
            "sensor.heating",
            "sensor.heat",
            "sensor.water",
            "sensor.pv",
        },
        "period": "hour",
        "units": {"energy": "kWh", "power": "kW", "temperature": "°C"},
        "types": {"mean", "change"},
    }
    await async_read_history(hass, SETTINGS, Mode.HOUSEHOLD, END)
    assert calls[1][1]["statistic_ids"] == {
        "sensor.outdoor",
        "sensor.fire",
        "sensor.house",
    }


@pytest.mark.asyncio
async def test_without_recorder_or_database_nothing_is_read(
    monkeypatch, caplog
) -> None:
    hass = Mock()
    hass.config.components = set()
    assert await async_read_history(hass, SETTINGS, Mode.HEAT, END) is None

    async def fail(*_args):
        raise RuntimeError("database is locked")

    hass.config.components = {"recorder"}
    monkeypatch.setattr(
        statistics, "get_instance", lambda _hass: Mock(async_add_executor_job=fail)
    )
    assert await async_read_history(hass, SETTINGS, Mode.HEAT, END) is None
    assert "Could not read long-term statistics" in caplog.text
