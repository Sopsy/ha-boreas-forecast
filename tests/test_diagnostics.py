"""Tests for diagnostics without raw readings."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import State

from custom_components.boreas_forecast.const import Mode
from custom_components.boreas_forecast.diagnostics import (
    async_get_config_entry_diagnostics,
)


@pytest.mark.asyncio
async def test_input_statuses_and_update_states() -> None:
    states = {
        "sensor.house": State("sensor.house", "unavailable"),
        "weather.local": State("weather.local", "cloudy"),
    }
    hass = Mock()
    hass.states.get = states.get
    entry = SimpleNamespace(
        data={
            "weather": "weather.local",
            "household_power": "sensor.house",
            "outdoor_temperature": "not an entity",
            "heating_energy": "sensor.missing",
        },
        state=ConfigEntryState.SETUP_RETRY,
    )

    diagnostics = await async_get_config_entry_diagnostics(hass, entry)

    assert diagnostics["update_status"] == "not_started"
    assert diagnostics["mode"] is None
    assert diagnostics["input_state_availability"] == {
        "weather": "available",
        "outdoor_temperature": "invalid_reference",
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
        imported={"kw": []},
        data_or_none=None,
        last_update_success=False,
        spread=None,
    )
    entry.runtime_data = coordinator
    failed = await async_get_config_entry_diagnostics(hass, entry)
    assert (failed["update_status"], failed["mode"]) == ("failed", "household")
    assert (failed["stored_hours"], failed["stored_quarters"]) == (2, 1)
    assert failed["statistics_read"]
    assert failed["scored_forecasts"] == []
    assert not failed["forecast_attribute"]

    coordinator.last_update_success = True
    coordinator.spread = SimpleNamespace(scored=[3, 2, 0, 0, 0, 0, 0])
    entry.data["forecast_attribute"] = True
    pending = await async_get_config_entry_diagnostics(hass, entry)
    assert pending["update_status"] == "pending"
    assert pending["forecast_quarters"] == pending["history_days"] == 0
    assert pending["scored_forecasts"] == [3, 2, 0, 0, 0, 0, 0]
    assert pending["forecast_attribute"]
