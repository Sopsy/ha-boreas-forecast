"""Tests for diagnostics without raw readings."""

import json
from datetime import timedelta
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import State

from custom_components.boreas_forecast.const import FireplacePlan, Mode
from custom_components.boreas_forecast.coordinator import BoreasConfigEntry
from custom_components.boreas_forecast.diagnostics import (
    BoreasDiagnostics,
    async_get_config_entry_diagnostics,
)
from custom_components.boreas_forecast.heat_source import HeaterOutlook
from custom_components.boreas_forecast.model import (
    CopCurve,
    HeatingForecast,
    ModelSummary,
    Thermal,
)
from tests.common import NOW


async def diagnose(hass: Mock, entry: SimpleNamespace) -> BoreasDiagnostics:
    """Diagnostics of an entry stand-in with only what they read."""
    return await async_get_config_entry_diagnostics(
        hass, cast("BoreasConfigEntry", entry)
    )


@pytest.mark.asyncio
async def test_input_statuses_and_update_states() -> None:
    states = {
        "sensor.house": State("sensor.house", "unavailable"),
        "sensor.wind": State("sensor.wind", "unknown"),
        "weather.local": State("weather.local", "cloudy"),
    }
    hass = Mock()
    hass.states.get = states.get
    entry = SimpleNamespace(
        data={
            "weather": "weather.local",
            "household_power": "sensor.house",
            "wind_speed": "sensor.wind",
            "outdoor_temperature": "not an entity",
            "heating_energy": "sensor.missing",
        },
        state=ConfigEntryState.SETUP_RETRY,
    )

    diagnostics = await diagnose(hass, entry)

    assert diagnostics["update_status"] == "not_started"
    assert diagnostics["mode"] is None
    assert diagnostics["input_state_availability"] == {
        "weather": "available",
        "outdoor_temperature": "invalid_reference",
        "wind_speed": "unavailable",
        "heating_energy": "missing_state",
        "household_power": "unavailable",
        "heat_energy": "not_configured",
        "hot_water_energy": "not_configured",
        "external_heat": "not_configured",
        "solar_irradiance": "not_configured",
        "pv_power": "not_configured",
    }

    coordinator = SimpleNamespace(
        mode=Mode.HOUSEHOLD,
        profile=SimpleNamespace(hours=[1, 2], quarters=[3]),
        data_or_none=None,
        last_update_success=False,
        spread=None,
        statistics_read=False,
        past_weather_read=False,
    )
    entry.runtime_data = coordinator
    failed = await diagnose(hass, entry)
    assert (failed["update_status"], failed["mode"]) == ("failed", "household")
    assert (failed["stored_hours"], failed["stored_quarters"]) == (2, 1)
    # No update counted the history yet.
    assert failed["history_hours"] == {}
    assert not failed["statistics_read"]
    assert not failed["past_weather_read"]
    assert failed["scored_forecasts"] == []
    assert not failed["forecast_attribute"]

    # A failed refresh after an earlier success still preserves history_hours.
    coordinator.data_or_none = SimpleNamespace(coverage={"complete": 12})
    coordinator.statistics_read = True
    failed_after = await diagnose(hass, entry)
    assert failed_after["update_status"] == "failed"
    assert failed_after["history_hours"] == {"complete": 12}
    assert failed_after["statistics_read"]
    coordinator.data_or_none = None
    coordinator.statistics_read = False

    coordinator.last_update_success = True
    coordinator.spread = SimpleNamespace(scored=[3, 2, 0, 0, 0, 0, 0])
    entry.data["forecast_attribute"] = True
    pending = await diagnose(hass, entry)
    assert pending["update_status"] == "pending"
    assert pending["forecast_quarters"] == pending["history_days"] == 0
    assert pending["scored_forecasts"] == [3, 2, 0, 0, 0, 0, 0]
    assert pending["forecast_attribute"]


@pytest.mark.asyncio
async def test_a_finished_update_reports_what_the_model_learned() -> None:
    hass = Mock()
    hass.states.get = {"weather.local": State("weather.local", "cloudy")}.get
    thermal = Thermal(
        delay=12,
        sun_delay=6,
        fire_delay=4,
        learned=True,
        validated=True,
        balance_learned=True,
    )
    summary = ModelSummary(
        thermal,
        100.0,
        50.0,
        21,
        CopCurve(((0.0, 3.0),), 0.0),
        None,
        solar_gains=((0.5,),),
    )
    heater = HeaterOutlook(
        0.1, 7, 2.5, 18.0, 0.5, 4.0, 4.0, 11.0, 20.0, None, (), FireplacePlan.AUTO
    )
    quarters = {NOW + index * timedelta(minutes=15): 1.0 for index in range(3)}
    forecast = HeatingForecast(quarters, {}, {}, -5.0, summary, heater=heater)
    coverage = {"electricity": 30, "temperature": 40, "complete": 20}
    entry = SimpleNamespace(
        data={
            "weather": "weather.local",
            "heating_energy": "sensor.energy",
            "external_heat": "sensor.fire",
        },
        state=ConfigEntryState.LOADED,
        runtime_data=SimpleNamespace(
            mode=Mode.ELECTRICITY,
            profile=SimpleNamespace(hours=[], quarters=[]),
            data_or_none=SimpleNamespace(
                forecast=forecast,
                coverage=coverage,
            ),
            last_update_success=True,
            spread=None,
            fireplace_plan=FireplacePlan.OFF,
            statistics_read=True,
            past_weather_read=False,
        ),
    )

    diagnostics = await diagnose(hass, entry)

    assert diagnostics["entry_state"] == "loaded"
    assert diagnostics["update_status"] == "succeeded"
    assert diagnostics["mode"] == "electricity"
    assert diagnostics["forecast_quarters"] == 3
    assert diagnostics["history_days"] == 21
    assert diagnostics["balance_point_learned"]
    assert not diagnostics["balance_point_estimated"]
    assert diagnostics["balance_point_validated"]
    assert diagnostics["solar_gain_learned"]
    assert not diagnostics["stored_solar_gain_learned"]
    assert (diagnostics["sun_delay"], diagnostics["fire_delay"]) == (6, 4)
    assert diagnostics["firings_seen"] == 7
    assert diagnostics["fireplace_plan"] == "off"
    assert diagnostics["cop_learned"]
    assert diagnostics["history_hours"] == coverage
    # Statistics were learned, but the weather archive did not fill them in.
    assert diagnostics["statistics_read"]
    assert not diagnostics["past_weather_read"]
    assert diagnostics["input_state_availability"]["external_heat"] == "missing_state"
    # Serialized JSON never leaks any configured entity IDs.
    dumped = json.dumps(diagnostics)
    for entity_id in ("weather.local", "sensor.energy", "sensor.fire"):
        assert entity_id not in dumped
    # Without a heater outlook, firings_seen reports 0 cleanly.
    entry.runtime_data.data_or_none.forecast = HeatingForecast(
        quarters, {}, {}, -5.0, summary, heater=None
    )
    assert (await diagnose(hass, entry))["firings_seen"] == 0
