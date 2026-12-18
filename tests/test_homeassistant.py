"""Smoke-test the custom integration on Home Assistant 2026.12 Core."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copytree, ignore_patterns
from unittest.mock import Mock

import numpy as np
import pytest
from homeassistant import bootstrap, loader
from homeassistant.config_entries import ConfigEntries, ConfigEntryState
from homeassistant.core import HomeAssistant, ServiceCall, SupportsResponse
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util

from custom_components.boreas_forecast import coordinator as coordinator_module
from custom_components.boreas_forecast.const import DOMAIN, Mode, entry_mode
from custom_components.boreas_forecast.coordinator import history_scope
from custom_components.boreas_forecast.diagnostics import (
    async_get_config_entry_diagnostics,
)
from custom_components.boreas_forecast.model import Row
from custom_components.boreas_forecast.storage import entry_store
from custom_components.boreas_forecast.weather import NO_OFFSET, TemperatureOffset
from tests.common import (
    ENTRY_ID,
    async_write_stores,
    config_entry,
    history,
    profile,
    temperatures,
)

FIRST = datetime(2026, 12, 7, 6, tzinfo=UTC)
WEATHER = "weather.local"
OUTDOOR = "sensor.outdoor_temperature"
HEATING = "sensor.heating_electricity"
HEAT = "sensor.heat_output"
WATER = "sensor.hot_water_output"
FIRE = "sensor.fireplace"
HOUSE = "sensor.house_power"
PV = "sensor.pv"
IRRADIANCE = "sensor.irradiance"
POWER = "sensor.boreas_forecast_heating_power"
HEAT_DEMAND = "sensor.boreas_forecast_heat_demand"
BALANCE = "sensor.boreas_forecast_heating_balance_point"
HEAT_LOSS = "sensor.boreas_forecast_heat_loss_per_degree"
ELECTRICITY_PER_DEGREE = "sensor.boreas_forecast_heating_electricity_per_degree"
DELAY = "sensor.boreas_forecast_thermal_delay"
COP = "sensor.boreas_forecast_expected_cop"
EXTERNAL = "sensor.boreas_forecast_external_heat_forecast"
# The local sensor has read 2 K warmer than the forecast at every hour.
WARMER: TemperatureOffset = ((20.0, 10.0),) * 24


class Clock:
    """A settable replacement for dt_util.utcnow."""

    def __init__(self) -> None:
        self.now = FIRST

    def __call__(self) -> datetime:
        return self.now


async def async_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    copytree(
        Path("custom_components"),
        tmp_path / "custom_components",
        ignore=ignore_patterns("__pycache__"),
    )
    hass = HomeAssistant(str(tmp_path))
    loader.async_setup(hass)
    hass.config.skip_pip = True
    await hass.config.async_set_time_zone("Europe/Helsinki")
    # Helsinki, where the sun is still down in these December mornings.
    hass.config.latitude, hass.config.longitude = 60.17, 24.94
    hass.config_entries = ConfigEntries(hass, {})
    assert await bootstrap.async_load_base_functionality(hass)
    await hass.async_start()
    clock = Clock()
    monkeypatch.setattr(dt_util, "utcnow", clock)
    monkeypatch.setattr(
        coordinator_module,
        "async_track_utc_time_change",
        Mock(return_value=lambda: None),
    )

    async def weather(_call: ServiceCall):
        return {
            WEATHER: {
                "forecast": [
                    {
                        "datetime": (FIRST + timedelta(hours=i)).isoformat(),
                        "temperature": 23,
                        "condition": "cloudy",
                    }
                    for i in range(48)
                ]
            }
        }

    hass.services.async_register(
        "weather", "get_forecasts", weather, supports_response=SupportsResponse.ONLY
    )
    hass.states.async_set(
        WEATHER, "cloudy", {"temperature": 23, "temperature_unit": "°F"}
    )
    hass.states.async_set(OUTDOOR, "-5", {"unit_of_measurement": "°C"})
    return hass, clock


def publish(hass: HomeAssistant, entity_id: str, value: float, unit: str) -> None:
    hass.states.async_set(
        entity_id,
        str(value),
        {"unit_of_measurement": unit},
        timestamp=dt_util.utcnow().timestamp(),
    )


async def store_history(
    hass: HomeAssistant,
    settings: Mapping[str, object],
    *,
    hours: Sequence[Row] = (),
    quarters: Sequence[Row] = (),
    offset: TemperatureOffset = NO_OFFSET,
) -> None:
    await entry_store(hass, ENTRY_ID).async_save(
        {
            "scope": history_scope(settings, entry_mode(settings)),
            "imported": None,
            "sun_calibration": [0, 0, 0, 0],
            "temperature_offset": offset,
            "hours": hours,
            "quarters": quarters,
            "spread": None,
        }
    )


def registered(hass: HomeAssistant) -> set[str]:
    registry = er.async_get(hass)
    return {
        entity.entity_id
        for entity in er.async_entries_for_config_entry(registry, ENTRY_ID)
    }


@pytest.mark.asyncio
async def test_heat_pump_learns_quarters_forecasts_and_changes_mode(
    tmp_path, monkeypatch
) -> None:
    hass, clock = await async_start(tmp_path, monkeypatch)
    data = {
        "weather": WEATHER,
        "outdoor_temperature": OUTDOOR,
        "heating_energy": HEATING,
        "heat_energy": HEAT,
        "hot_water_energy": WATER,
        "external_heat": FIRE,
        "forecast_attribute": True,
    }
    hours = 150 * 24
    temps = temperatures(hours, seed=7)
    cop = np.clip(2.6 + 0.07 * temps, 1.5, 4.5)
    # Over a day of hours is warmer than 13 °C, enough to place it.
    heat = 0.3 * np.maximum(0, 13 - temps)
    learned = profile(
        Mode.HEAT, history(heat / cop, temps, heat=heat, end=FIRST), FIRST
    )
    await store_history(
        hass, data, hours=learned.hours, quarters=learned.quarters, offset=WARMER
    )

    def meters(step: int) -> None:
        publish(hass, HEATING, 100 + 0.25 * step, "kWh")
        publish(hass, HEAT, 300 + 0.75 * step, "kWh")
        publish(hass, WATER, 50_000 + 250 * step, "Wh")

    clock.now = FIRST + timedelta(minutes=1)
    meters(0)
    publish(hass, FIRE, 0, "W")
    entry = config_entry(data)
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done()
    coordinator = entry.runtime_data
    assert len(coordinator.profile.hours) == len(learned.hours)
    for step in range(1, 8):
        clock.now = FIRST + timedelta(minutes=5 * step)
        meters(step)
        await hass.async_block_till_done()
        await coordinator.async_refresh()

    # Dark, with no wind reported.
    assert coordinator.profile.quarters[-1] == Row(
        (FIRST + timedelta(minutes=15)).timestamp(), 3.0, -5.0, 0.0, None, 0.0, 9.0, 3.0
    )
    # Hot water's share of the electricity is left to the household.
    assert hass.states.get(POWER).state == "2250.0"
    assert hass.states.get(HEAT_DEMAND).state == "9000.0"
    rows = hass.states.get(POWER).attributes["forecast"]
    assert len(rows) == 4 * 48 - 2
    assert rows[0]["datetime"] == "2026-12-07T08:30:00+02:00"
    assert hass.states.get(HEAT_DEMAND).attributes["forecast"][0]["watts"] > 0
    assert float(hass.states.get(BALANCE).state) == pytest.approx(13, abs=0.5)
    assert hass.states.get(BALANCE).attributes == {
        "validated": True,
        "data_days": pytest.approx(150, abs=1),
        "estimated": False,
        "unit_of_measurement": "°C",
        "device_class": "temperature",
        "state_class": "measurement",
        "friendly_name": "Boreas Forecast Heating balance point",
    }
    assert float(hass.states.get(HEAT_LOSS).state) == pytest.approx(300, abs=20)
    assert hass.states.get(DELAY).state == "0"
    expected = float(hass.states.get(COP).state)
    assert expected == pytest.approx(2.6 - 0.35, abs=0.2)
    assert hass.states.get(COP).attributes["at_minus_7_c"] < expected
    assert hass.states.get(EXTERNAL).state == "0.0"
    # The new quarters, read 0 K apart, pull the overall offset down a little.
    assert coordinator.weather.offsets()[12] == pytest.approx(2, abs=0.05)
    assert not ir.async_get(hass).issues
    # The quarter forecast as it began was scored once it was learned.
    assert coordinator.spread.scored == [1, 0, 0, 0, 0, 0, 0]

    response = await hass.services.async_call(
        DOMAIN,
        "get_forecast",
        {"config_entry_id": ENTRY_ID},
        blocking=True,
        return_response=True,
    )
    # The range waits for two weeks of scored forecasts.
    assert response["forecast"][0] == rows[0] | {
        "p10": None,
        "p90": None,
        "heat_watts": hass.states.get(HEAT_DEMAND).attributes["forecast"][0]["watts"],
        "external_watts": 0.0,
    }
    diagnostics = await async_get_config_entry_diagnostics(hass, entry)
    assert diagnostics["mode"] == "heat"
    assert diagnostics["update_status"] == "succeeded"
    assert diagnostics["balance_point_learned"] and diagnostics["cop_learned"]
    assert not diagnostics["statistics_read"]
    assert diagnostics["input_state_availability"]["household_power"] == (
        "not_configured"
    )

    await hass.config_entries.async_unload(entry.entry_id)
    assert entry.state is ConfigEntryState.NOT_LOADED
    stored = await entry_store(hass, ENTRY_ID).async_load()
    assert stored is not None
    assert stored["quarters"][-1][0] == (FIRST + timedelta(minutes=15)).timestamp()
    assert stored["temperature_offset"] == [
        list(pair) for pair in coordinator.weather.offset
    ]
    assert [len(errors) for errors in stored["spread"]["errors"]] == [1] + [0] * 6

    # Without the heat meter, the heat pump sensors go and the history stays.
    electricity = {
        key: value
        for key, value in data.items()
        if key not in ("heat_energy", "hot_water_energy")
    }
    hass.config_entries.async_update_entry(entry, data=electricity)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    restored = entry.runtime_data.profile
    assert restored.quarters[-1] == Row(
        (FIRST + timedelta(minutes=15)).timestamp(), 3.0, -5.0, 0.0, None, 0.0
    )
    assert len(restored.hours) == len(learned.hours)
    assert registered(hass) == {POWER, BALANCE, ELECTRICITY_PER_DEGREE, DELAY, EXTERNAL}
    # Errors of the heat pump's space heating share do not apply to all of it.
    assert entry.runtime_data.spread.scored == [0] * 7

    await hass.config_entries.async_remove(entry.entry_id)
    assert await entry_store(hass, ENTRY_ID).async_load() is None
    await hass.async_stop(force=True)


@pytest.mark.asyncio
async def test_household_reads_statistics_once_and_restores_matching_columns(
    tmp_path, monkeypatch, caplog, weather_archive
) -> None:
    caplog.set_level("INFO")
    hass, clock = await async_start(tmp_path, monkeypatch)
    data = {
        "weather": WEATHER,
        "outdoor_temperature": OUTDOOR,
        "household_power": HOUSE,
        "invert_household_power": True,
    }
    start = FIRST.timestamp()
    await store_history(
        hass,
        {**data, "outdoor_temperature": "sensor.old_temperature"},
        quarters=[Row(start - 900, 2.0, -3.0, 0.5)],
        offset=WARMER,
    )
    read = []
    statistics: list[Row] = []

    async def read_history(*args):
        read.append(args)
        return statistics

    monkeypatch.setattr(coordinator_module, "async_read_history", read_history)
    publish(hass, HOUSE, -2000, "W")
    entry = config_entry(data)
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done()
    coordinator = entry.runtime_data

    # Without statistics, a repair explains why learning takes longer.
    assert len(read) == 1
    assert ir.async_get(hass).async_get_issue(DOMAIN, "no_statistics")
    assert coordinator.imported is None
    # The old temperature sensor's readings and offset no longer apply.
    assert coordinator.profile.quarters == [Row(start - 900, 2.0, None, 0.5)]
    assert coordinator.weather.offset == NO_OFFSET

    temps = temperatures(60 * 24, seed=9)
    kw = 1 + 0.15 * np.maximum(0, 17 - temps)
    statistics.extend(history(kw, temps, end=FIRST - timedelta(hours=1)))
    await coordinator._async_import_history()
    await hass.async_block_till_done()
    assert "Learned from 1440 hours" in caplog.text
    assert not ir.async_get(hass).async_get_issue(DOMAIN, "no_statistics")
    assert coordinator.imported is not None
    # Statistics are read once for these inputs.
    await coordinator._async_import_history()
    assert len(read) == 2
    # Past weather is asked for the same two years, on the sunshine scale of
    # the weather entity, as there is no irradiance sensor.
    _hass, start_time, end_time, irradiance = weather_archive[0]
    assert end_time - start_time == timedelta(days=730)
    assert irradiance is False
    assert read[1][4] == {}

    async def unreachable(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(coordinator_module, "async_read_weather", unreachable)
    coordinator.imported = None
    await coordinator._async_import_history()
    # Without the archive, statistics are read again at the next start.
    assert len(read) == 3
    assert coordinator.imported is None
    # Without a sensor either, nothing has a past temperature.
    del coordinator.settings["outdoor_temperature"]
    await coordinator._async_import_history()
    assert len(read) == 3
    coordinator.settings["outdoor_temperature"] = OUTDOOR

    assert coordinator.profile.quarters[-1] == Row(start - 900, 2.0, None, 0.5)
    assert hass.states.get(HEAT_DEMAND) is None
    assert hass.states.get(COP) is None
    per_degree = hass.states.get(ELECTRICITY_PER_DEGREE)
    assert float(per_degree.state) == pytest.approx(150, abs=20)
    heating = float(hass.states.get(POWER).state)
    assert heating == pytest.approx(0.15 * 22 * 1000, rel=0.15)

    for minutes in (5, 10, 15, 20, 25, 30):
        clock.now = FIRST + timedelta(minutes=minutes)
        await coordinator.async_refresh()
    learned = coordinator.profile.quarters[-1]
    assert learned[:3] == ((FIRST + timedelta(minutes=15)).timestamp(), 2.0, -5)

    await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_stop(force=True)


@pytest.mark.asyncio
async def test_electricity_meter_state_repairs_and_restore(
    tmp_path, monkeypatch
) -> None:
    hass, clock = await async_start(tmp_path, monkeypatch)
    assert await async_setup_component(hass, DOMAIN, {})
    with pytest.raises(ServiceValidationError):
        await hass.services.async_call(
            DOMAIN, "get_forecast", blocking=True, return_response=True
        )
    data = {
        "weather": WEATHER,
        "heating_energy": HEATING,
        "solar_irradiance": IRRADIANCE,
        "pv_power": PV,
    }
    await store_history(
        hass,
        {**data, "heating_energy": "sensor.old_meter"},
        quarters=[Row(FIRST.timestamp() - 900, 2.0)],
    )
    publish(hass, PV, 0, "W")
    publish(hass, IRRADIANCE, 0, "W/m²")
    publish(hass, HEATING, 10, "kWh")
    entry = config_entry(data)
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done()
    coordinator = entry.runtime_data

    # A history from another heating meter is not restored.
    assert coordinator.profile.quarters == []
    assert hass.states.get(POWER).state == "unknown"
    # Refreshes run on five-minute boundaries.
    track = coordinator_module.async_track_utc_time_change
    (_, refresh), schedule = track.call_args
    assert schedule == {"minute": range(0, 60, 5), "second": 0}
    for minutes in range(5, 25, 5):
        clock.now = FIRST + timedelta(minutes=minutes)
        publish(hass, HEATING, 10 + minutes / 60, "kWh")
        await hass.async_block_till_done()
        await refresh(clock.now)
    assert hass.states.get(POWER).state == "1000.0"
    # Measured darkness, rather than the weather entity's estimate.
    assert coordinator.profile.quarters[-1].sunshine == 0.0
    assert hass.states.get(BALANCE).state == "unknown"
    assert hass.states.get(ELECTRICITY_PER_DEGREE).state == "unknown"

    # Until the weather response is learned, the meter's routine is the forecast.
    response = await hass.services.async_call(
        DOMAIN, "get_forecast", blocking=True, return_response=True
    )
    assert {row["watts"] for row in response["forecast"]} == {1000.0}
    assert "external_watts" not in response["forecast"][0]
    # Planners use the action; the attribute is only published when enabled.
    assert "forecast" not in hass.states.get(POWER).attributes
    with pytest.raises(ServiceValidationError):
        await hass.services.async_call(
            DOMAIN,
            "get_forecast",
            {"config_entry_id": "missing"},
            blocking=True,
            return_response=True,
        )

    # A removed input raises a repair until it is back.
    issues = ir.async_get(hass)
    hass.states.async_remove(PV)
    await coordinator.async_refresh()
    issue = issues.async_get_issue(DOMAIN, "missing_pv_power")
    assert issue is not None
    assert issue.translation_placeholders == {"entity_id": PV}
    publish(hass, PV, 0, "W")
    await coordinator.async_refresh()
    assert issues.async_get_issue(DOMAIN, "missing_pv_power") is None

    quarters = list(coordinator.profile.quarters)
    issued = coordinator.spread.stored()["issued"]
    assert quarters
    assert issued
    await async_write_stores(hass)
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.runtime_data.profile.quarters == quarters
    # Forecasts waiting for their quarter are kept over a restart.
    assert entry.runtime_data.spread.stored()["issued"] == issued
    await hass.async_stop(force=True)
