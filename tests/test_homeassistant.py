"""Smoke-test the custom integration on Home Assistant 2026.12 Core."""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple, cast
from unittest.mock import Mock

import numpy as np
import pytest
import pytest_asyncio
from homeassistant import bootstrap, loader
from homeassistant.config_entries import ConfigEntries, ConfigEntry, ConfigEntryState
from homeassistant.core import HomeAssistant, ServiceCall, SupportsResponse
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import entity_registry as er, issue_registry as ir, service
from homeassistant.helpers.storage import Store
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
from homeassistant.util.yaml import load_yaml

from custom_components.boreas_forecast import coordinator as coordinator_module
from custom_components.boreas_forecast.const import (
    DOMAIN,
    ROUTINE_HISTORY,
    BoreasSettings,
    FireplacePlan,
    Mode,
    Weather,
    entry_mode,
    quarter_start,
)
from custom_components.boreas_forecast.coordinator import (
    HistoryStorage,
    history_scope,
)
from custom_components.boreas_forecast.diagnostics import (
    async_get_config_entry_diagnostics,
)
from custom_components.boreas_forecast.model import Row
from custom_components.boreas_forecast.spread import LEADS
from custom_components.boreas_forecast.statistics import HistoryResult
from custom_components.boreas_forecast.storage import entry_store
from custom_components.boreas_forecast.weather import (
    NO_OFFSET,
    NO_WIND_CALIBRATION,
    SunCalibration,
    TemperatureOffset,
    WindCalibration,
)
from tests.common import (
    ENTRY_ID,
    async_write_stores,
    config_entry,
    history,
    profile,
    temperatures,
)

# The integration, wherever the tests run from.
INTEGRATION = Path(__file__).resolve().parents[1] / "custom_components"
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
DELAY = "sensor.boreas_forecast_thermal_time_constant"
COP = "sensor.boreas_forecast_expected_cop"
EXTERNAL = "sensor.boreas_forecast_external_heat_forecast"
DESIGN_LOAD = "sensor.boreas_forecast_design_heat_load"
DESIGN_TEMPERATURE = "sensor.boreas_forecast_design_temperature"
STATUS = "sensor.boreas_forecast_learning_status"
MEASURED_COP = "sensor.boreas_forecast_measured_cop"
FIREPLACE_PLAN = "select.boreas_forecast_fireplace_plan"
# Without heat output, and with external heat and its fireplace plan.
ELECTRICITY_SENSORS = {
    FIREPLACE_PLAN,
    *(
        f"sensor.boreas_forecast_{name}"
        for name in (
            "heating_power",
            "external_heat_forecast",
            "heating_energy_today",
            "heating_energy_tomorrow",
            "peak_heating_power_next_24_h",
            "solar_saving",
            "solar_saving_today",
            "effective_outdoor_temperature",
            "heating_balance_point",
            "heating_electricity_per_degree",
            "thermal_lag",
            "thermal_time_constant",
            "sun_heat_delay",
            "design_heating_power",
            "design_temperature",
            "learning_status",
            "forecast_error",
            "forecast_bias",
            "forecast_skill",
            "forecast_deviation",
        )
    ),
}
HEAT_PUMP: dict[str, object] = {
    "weather": WEATHER,
    "outdoor_temperature": OUTDOOR,
    "heating_energy": HEATING,
    "heat_energy": HEAT,
    "hot_water_energy": WATER,
    "external_heat": FIRE,
    "forecast_attribute": True,
}
HOUSEHOLD: dict[str, object] = {
    "weather": WEATHER,
    "outdoor_temperature": OUTDOOR,
    "household_power": HOUSE,
    "invert_household_power": True,
}
# The local sensor has read 2 K warmer than the forecast at every hour.
WARMER: TemperatureOffset = ((20.0, 10.0),) * 24


class Clock:
    """A settable replacement for dt_util.utcnow."""

    def __init__(self) -> None:
        self.now = FIRST

    def __call__(self) -> datetime:
        return self.now


class HeatPump(NamedTuple):
    """A heat pump's learned history of 150 days, and its hourly temperatures."""

    temps: np.ndarray
    hours: tuple[Row, ...]
    quarters: tuple[Row, ...]


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def timer() -> Mock:
    """Stands in for the five-minute refresh timer, which tests call instead."""
    return Mock(return_value=lambda: None)


@pytest_asyncio.fixture
async def hass(
    hass: HomeAssistant, clock: Clock, timer: Mock, monkeypatch: pytest.MonkeyPatch
) -> HomeAssistant:
    """Home Assistant started with the integration, a weather entity, and a clock.

    The shared fixture stops it after the test, even when the test fails.
    """
    loader.async_setup(hass)
    hass.config.skip_pip = True
    await hass.config.async_set_time_zone("Europe/Helsinki")
    # Helsinki, where the sun is still down in these December mornings.
    hass.config.latitude, hass.config.longitude = 60.17, 24.94
    hass.config_entries = ConfigEntries(hass, {})
    assert await bootstrap.async_load_base_functionality(hass)
    await hass.async_start()
    monkeypatch.setattr(dt_util, "utcnow", clock)
    monkeypatch.setattr(coordinator_module, "async_track_utc_time_change", timer)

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
    return hass


@pytest.fixture(scope="module")
def heat_pump() -> HeatPump:
    """Shared by the module's tests, so none of it can be changed."""
    temps = temperatures(150 * 24, seed=7)
    temps.flags.writeable = False
    cop = np.clip(2.6 + 0.07 * temps, 1.5, 4.5)
    # Over a day of hours is warmer than 13 °C, enough to place it.
    heat = 0.3 * np.maximum(0, 13 - temps)
    learned = profile(
        Mode.HEAT, history(heat / cop, temps, heat=heat, end=FIRST), FIRST
    )
    return HeatPump(temps, tuple(learned.hours), tuple(learned.quarters))


async def unreachable(*_args: object, **_kwargs: object) -> None:
    """A weather archive that does not answer."""


async def answering(*_args: object, **_kwargs: object) -> dict[float, Weather]:
    """A weather archive that answers, without past weather to give."""
    return {}


def learned_hours(statistics: list[Row]) -> list[float]:
    """Starts of the statistics kept as hours at FIRST: those before eight weeks."""
    line = (FIRST - ROUTINE_HISTORY).timestamp()
    return [row.start for row in statistics if row.start < line]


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
    sun: SunCalibration = (0, 0, 0, 0),
    wind: WindCalibration = NO_WIND_CALIBRATION,
) -> None:
    """Save a history as the integration does."""
    store: Store[HistoryStorage] = entry_store(hass, ENTRY_ID)
    await store.async_save(
        {
            "scope": history_scope(
                cast("BoreasSettings", settings),
                entry_mode(settings),
                (hass.config.latitude, hass.config.longitude),
            ),
            "imported": None,
            "sun_calibration": sun,
            "temperature_offset": offset,
            "wind_calibration": wind,
            "hours": hours,
            "quarters": quarters,
            "spread": None,
            "coldest": None,
            "coldest_since": 0.0,
            "design_temperature": None,
            "coldest_from_now": False,
            "fireplace_plan": FireplacePlan.AUTO.value,
            "planned_firings": (),
        }
    )


async def async_stored(hass: HomeAssistant) -> dict[str, Any] | None:
    """The saved history, as JSON."""
    store: Store[dict[str, Any]] = entry_store(hass, ENTRY_ID)
    return await store.async_load()


def registered(hass: HomeAssistant) -> set[str]:
    registry = er.async_get(hass)
    return {
        entity.entity_id
        for entity in er.async_entries_for_config_entry(registry, ENTRY_ID)
    }


def heat_pump_meters(hass: HomeAssistant, step: int) -> None:
    """3 kW of electricity, 9 kW of heat, and 3 kW of hot water, by 5 minutes."""
    publish(hass, HEATING, 100 + 0.25 * step, "kWh")
    publish(hass, HEAT, 300 + 0.75 * step, "kWh")
    publish(hass, WATER, 50_000 + 250 * step, "Wh")


async def async_add_heat_pump(
    hass: HomeAssistant,
    clock: Clock,
    heat_pump: HeatPump,
    data: Mapping[str, object] = HEAT_PUMP,
) -> ConfigEntry[Any]:
    """Set the heat pump up on its stored history, a minute after FIRST."""
    await store_history(
        hass,
        HEAT_PUMP,
        hours=heat_pump.hours,
        quarters=heat_pump.quarters,
        offset=WARMER,
    )
    clock.now = FIRST + timedelta(minutes=1)
    heat_pump_meters(hass, 0)
    publish(hass, FIRE, 0, "W")
    entry = config_entry(data)
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done()
    return entry


async def async_meter_two_quarters(
    hass: HomeAssistant, clock: Clock, entry: ConfigEntry[Any]
) -> None:
    """Meter the heat pump and refresh every five minutes until 06:35."""
    for step in range(1, 8):
        clock.now = FIRST + timedelta(minutes=5 * step)
        heat_pump_meters(hass, step)
        await hass.async_block_till_done()
        await entry.runtime_data.async_refresh()


def tonight(clock: Clock) -> datetime:
    return dt_util.as_local(clock.now).replace(hour=19, minute=0)


@pytest.mark.asyncio
async def test_heat_pump_learns_quarters_and_forecasts(hass, clock, heat_pump) -> None:
    temps = heat_pump.temps
    entry = await async_add_heat_pump(hass, clock, heat_pump)
    coordinator = entry.runtime_data
    assert len(coordinator.profile.hours) == len(heat_pump.hours)
    await async_meter_two_quarters(hass, clock, entry)

    # Dark, with no wind reported.
    assert coordinator.profile.quarters[-1] == Row(
        (FIRST + timedelta(minutes=15)).timestamp(), 3.0, -5.0, 0.0, None, 0.0, 9.0, 3.0
    )
    # Hot water's share of the electricity is left to the household.
    assert hass.states.get(POWER).state == "2250.0"
    assert hass.states.get(POWER).attributes["measured"] is True
    assert hass.states.get(HEAT_DEMAND).state == "9000.0"
    assert hass.states.get(HEAT_DEMAND).attributes["measured"] is True
    rows = hass.states.get(POWER).attributes["forecast"]
    assert len(rows) == 4 * 48 - 2
    assert rows[0]["datetime"] == "2026-12-07T08:30:00+02:00"
    # At the sensor's -5 °C, 18 K below the balance point, at 300 W per kelvin.
    heat_watts = hass.states.get(HEAT_DEMAND).attributes["forecast"][0]["watts"]
    assert heat_watts == pytest.approx(300 * 18, rel=0.1)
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
    # The design heat load is taken at the coldest hour of the history.
    coldest = float(hass.states.get(DESIGN_TEMPERATURE).state)
    assert coldest == pytest.approx(min(temps), abs=0.05)
    design = float(hass.states.get(DESIGN_LOAD).state)
    assert design == pytest.approx(300 * (13 - coldest), rel=0.1)
    assert hass.states.get(DESIGN_LOAD).attributes["design_temperature"] == coldest
    assert hass.states.get(STATUS).state == "validated"
    # The new quarter metered hot water, so older hours without it are left out.
    assert hass.states.get(MEASURED_COP).state == "4.0"
    # The new quarters, read 0 K apart, pull the overall offset down a little.
    assert coordinator.weather.offsets()[12] == pytest.approx(2, abs=0.05)
    assert not ir.async_get(hass).issues
    # The quarter forecast as it began was scored once it was learned.
    assert coordinator.spread.scored == [1, 0, 0, 0, 0, 0, 0]
    deviation = hass.states.get("sensor.boreas_forecast_forecast_deviation")
    assert deviation is not None
    assert deviation.attributes["measured_heating_w"] == 2250.0
    assert deviation.attributes["window_start"] == "2026-12-07T08:15:00+02:00"
    assert deviation.attributes["window_end"] == "2026-12-07T08:30:00+02:00"
    assert float(deviation.state) == pytest.approx(
        2250.0 - deviation.attributes["forecast_heating_w"], abs=0.1
    )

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
        "heat_watts": heat_watts,
        "external_watts": 0.0,
    }
    # The heater was never seen firing, so none is expected yet.
    external = hass.states.get(EXTERNAL).attributes
    assert external["stored_heat"] == 0.0
    assert external["plan"] == "auto"
    assert external["next_firing"] is None
    assert external["usual_firing_time"] is None
    assert set(external["firing_chance"].values()) == {0}
    assert hass.states.get(STATUS).attributes["firings_seen"] == 0


@pytest.mark.asyncio
async def test_fireplace_plan_and_planned_firings_are_saved_at_once(
    hass, clock, heat_pump
) -> None:
    entry = await async_add_heat_pump(hass, clock, heat_pump)
    assert hass.states.get(FIREPLACE_PLAN).state == "auto"
    await hass.services.async_call(
        "select",
        "select_option",
        {"entity_id": FIREPLACE_PLAN, "option": "daily"},
        blocking=True,
    )
    assert hass.states.get(FIREPLACE_PLAN).state == "daily"
    evening = tonight(clock)
    for start, size in ((evening, 100), (evening + timedelta(hours=1), 50)):
        await hass.services.async_call(
            DOMAIN,
            "plan_firing",
            {"start": start.replace(tzinfo=None).isoformat(), "size": size},
            blocking=True,
        )
    # The later plan for the same day replaced the first.
    later = (evening + timedelta(hours=1)).timestamp()
    assert entry.runtime_data.firing_plan.planned == ((later, 0.5),)
    stored = await async_stored(hass)
    assert stored is not None
    assert stored["fireplace_plan"] == "daily"
    assert stored["planned_firings"] == [[later, 0.5]]
    # Firings can be planned from today through the calendar date seven days ahead,
    # including the evening of day +7 even when called in the morning.
    day_seven = evening + timedelta(days=7)
    await hass.services.async_call(
        DOMAIN,
        "plan_firing",
        {"start": day_seven.isoformat(), "size": 100},
        blocking=True,
    )
    assert (day_seven.timestamp(), 1.0) in entry.runtime_data.firing_plan.planned
    for start in (evening - timedelta(days=1), evening + timedelta(days=8)):
        with pytest.raises(ServiceValidationError) as exc_info:
            await hass.services.async_call(
                DOMAIN, "plan_firing", {"start": start.isoformat()}, blocking=True
            )
        assert exc_info.value.translation_key == "firing_out_of_range"
    assert entry.runtime_data.firing_plan.planned == (
        (later, 0.5),
        (day_seven.timestamp(), 1.0),
    )


@pytest.mark.asyncio
async def test_diagnostics_report_what_the_heat_pump_learned(
    hass, clock, heat_pump
) -> None:
    entry = await async_add_heat_pump(hass, clock, heat_pump)

    diagnostics = await async_get_config_entry_diagnostics(hass, entry)

    assert diagnostics["entry_state"] == "loaded"
    assert diagnostics["update_status"] == "succeeded"
    assert diagnostics["mode"] == "heat"
    assert diagnostics["stored_hours"] == len(heat_pump.hours)
    assert diagnostics["stored_quarters"] == len(heat_pump.quarters)
    assert diagnostics["fireplace_plan"] == "auto"
    assert diagnostics["firings_seen"] == 0
    assert diagnostics["balance_point_learned"]
    assert diagnostics["cop_learned"]
    assert diagnostics["forecast_attribute"]
    assert not diagnostics["statistics_read"]
    assert diagnostics["input_state_availability"]["household_power"] == (
        "not_configured"
    )


@pytest.mark.asyncio
async def test_unloading_saves_the_history_another_meter_setup_keeps(
    hass, clock, heat_pump
) -> None:
    entry = await async_add_heat_pump(hass, clock, heat_pump)
    coordinator = entry.runtime_data
    await async_meter_two_quarters(hass, clock, entry)
    coldest = float(hass.states.get(DESIGN_TEMPERATURE).state)
    await hass.services.async_call(
        "select",
        "select_option",
        {"entity_id": FIREPLACE_PLAN, "option": "daily"},
        blocking=True,
    )
    evening = tonight(clock)
    await hass.services.async_call(
        DOMAIN, "plan_firing", {"start": evening.isoformat(), "size": 50}, blocking=True
    )
    planned = ((evening.timestamp(), 0.5),)

    await hass.config_entries.async_unload(entry.entry_id)
    assert entry.state is ConfigEntryState.NOT_LOADED
    stored = await async_stored(hass)
    assert stored is not None
    assert stored["quarters"][-1][0] == (FIRST + timedelta(minutes=15)).timestamp()
    assert stored["temperature_offset"] == [
        list(pair) for pair in coordinator.weather.offset
    ]
    assert [len(errors) for errors in stored["spread"]["errors"]] == [1] + [0] * 6
    # The coldest hour of the generated history, which no other hour ties.
    hours_before = len(heat_pump.temps) - int(np.argmin(heat_pump.temps))
    assert coldest == round(float(heat_pump.temps.min()), 1)
    assert stored["coldest"] == [
        coldest,
        (FIRST - timedelta(hours=hours_before)).timestamp(),
    ]

    # Without the heat meter, the heat pump sensors go and the history stays.
    # A design temperature starts the coldest hour seen from it.
    electricity = {
        key: value
        for key, value in HEAT_PUMP.items()
        if key not in ("heat_energy", "hot_water_energy")
    }
    hass.config_entries.async_update_entry(
        entry, data={**electricity, "design_temperature": -30.0}
    )
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    restored = entry.runtime_data.profile
    assert restored.quarters[-1] == Row(
        (FIRST + timedelta(minutes=15)).timestamp(), 3.0, -5.0, 0.0, None, 0.0
    )
    assert len(restored.hours) == len(heat_pump.hours)
    assert registered(hass) == ELECTRICITY_SENSORS
    assert hass.states.get(DESIGN_TEMPERATURE).state == "-30.0"
    # The plan is kept with the history.
    assert hass.states.get(FIREPLACE_PLAN).state == "daily"
    assert entry.runtime_data.firing_plan.planned == planned
    # Errors of the heat pump's space heating share do not apply to all of it.
    assert entry.runtime_data.spread.scored == [0] * 7


@pytest.mark.asyncio
async def test_clearing_the_design_temperature_and_removing_the_entry(
    hass, clock, heat_pump
) -> None:
    entry = await async_add_heat_pump(
        hass, clock, heat_pump, {**HEAT_PUMP, "design_temperature": -30.0}
    )
    assert hass.states.get(DESIGN_TEMPERATURE).state == "-30.0"

    # Clearing it starts the coldest hour seen from the current temperature.
    # Without external heat, the fireplace plan goes, and firings can't be planned.
    await hass.config_entries.async_unload(entry.entry_id)
    without_fire = {
        key: value for key, value in HEAT_PUMP.items() if key != "external_heat"
    }
    hass.config_entries.async_update_entry(entry, data=without_fire)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert hass.states.get(DESIGN_TEMPERATURE).state == "-5.0"
    assert float(hass.states.get(DESIGN_LOAD).state) == pytest.approx(
        300 * (13 - (-5.0)), rel=0.1
    )
    assert FIREPLACE_PLAN not in registered(hass)
    with pytest.raises(ServiceValidationError) as exc_info:
        await hass.services.async_call(
            DOMAIN, "plan_firing", {"start": tonight(clock).isoformat()}, blocking=True
        )
    assert exc_info.value.translation_key == "no_external_heat"

    # Switching from metered electricity mode to household mode removes metered-only sensors.
    await hass.config_entries.async_unload(entry.entry_id)
    hass.config_entries.async_update_entry(entry, data=HOUSEHOLD)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    household_entities = registered(hass)
    assert "sensor.boreas_forecast_heating_energy_today" not in household_entities
    assert "sensor.boreas_forecast_forecast_error" not in household_entities
    assert "sensor.boreas_forecast_forecast_bias" not in household_entities
    assert "sensor.boreas_forecast_forecast_skill" not in household_entities
    assert "sensor.boreas_forecast_forecast_deviation" not in household_entities

    await hass.config_entries.async_remove(entry.entry_id)
    assert await async_stored(hass) is None


@pytest.mark.asyncio
async def test_change_only_heat_meters_leave_heating_power_to_the_electricity(
    hass, clock, heat_pump
) -> None:
    data = {
        "weather": WEATHER,
        "outdoor_temperature": OUTDOOR,
        "heating_energy": HEATING,
        "heat_energy": HEAT,
        "hot_water_energy": WATER,
    }
    await store_history(hass, data, hours=heat_pump.hours, quarters=heat_pump.quarters)
    clock.now = FIRST + timedelta(minutes=1)
    publish(hass, HEATING, 100, "kWh")
    publish(hass, HEAT, 300, "kWh")
    # Hot water stays unchanged, and is never reported again.
    publish(hass, WATER, 50, "kWh")
    entry = config_entry(data)
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done()
    coordinator = entry.runtime_data

    for minute in range(5, 130, 5):
        clock.now = FIRST + timedelta(minutes=minute)
        # 1 kW of electricity, and whole kWh of heat at 2.4 kW.
        publish(hass, HEATING, 100 + minute / 60, "kWh")
        if (total := 300 + minute // 25) != float(hass.states.get(HEAT).state):
            publish(hass, HEAT, total, "kWh")
        await hass.async_block_till_done()
        await coordinator.async_refresh()
        if minute == 60:
            # Hot water was not observed for long enough to tell it is idle.
            current = quarter_start(clock.now)
            forecast = coordinator.data.forecast
            assert coordinator.data.power_kw == forecast.power[current] > 1.5
            assert coordinator.data.heat_kw == forecast.heat[current]
            assert hass.states.get(POWER).attributes["measured"] is False
            assert hass.states.get(HEAT_DEMAND).attributes["measured"] is False

    assert hass.states.get(POWER).state == "1000.0"
    assert hass.states.get(POWER).attributes["measured"] is True
    # Two steps over the 50 minutes since the one at 75.
    assert hass.states.get(HEAT_DEMAND).state == "2400.0"
    assert hass.states.get(HEAT_DEMAND).attributes["measured"] is True
    # Quarters waited for the silent meter, which used nothing.
    last = coordinator.profile.quarters[-1]
    assert last.start == (FIRST + timedelta(minutes=105)).timestamp()
    assert (last.kw, last.heat, last.water) == (
        pytest.approx(1),
        pytest.approx(2.4),
        0.0,
    )

    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.asyncio
async def test_a_new_heating_meter_keeps_the_weather_calibrations(hass) -> None:
    data = {"weather": WEATHER, "heating_energy": HEATING, "pv_power": PV}
    sun: SunCalibration = (1.0, 2.0, 3.0, 4.0)
    wind: WindCalibration = (500.0, 400.0)
    await store_history(
        hass,
        {**data, "heating_energy": "sensor.old_meter"},
        quarters=[Row(FIRST.timestamp() - 900, 2.0)],
        offset=WARMER,
        sun=sun,
        wind=wind,
    )
    publish(hass, HEATING, 10, "kWh")
    publish(hass, PV, 0, "W")
    entry = config_entry(data)
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done()
    weather = entry.runtime_data.weather

    # The old meter's history goes, but the weather is measured as before.
    assert entry.runtime_data.profile.quarters == []
    assert weather.calibration == sun
    assert weather.wind_calibration == wind
    assert weather.offset == WARMER

    # Another PV meter and a wind sensor are calibrated anew; the offset stays.
    await hass.config_entries.async_unload(entry.entry_id)
    publish(hass, "sensor.other_pv", 0, "W")
    publish(hass, "sensor.wind", 3, "m/s")
    hass.config_entries.async_update_entry(
        entry,
        data={**data, "pv_power": "sensor.other_pv", "wind_speed": "sensor.wind"},
    )
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    weather = entry.runtime_data.weather
    assert weather.calibration == (0, 0, 0, 0)
    assert weather.wind_calibration == NO_WIND_CALIBRATION
    assert weather.offset == WARMER

    # Switching weather providers with a local wind sensor keeps the sensor's
    # wind history and resets only the weather-to-sensor wind calibration.
    await hass.config_entries.async_unload(entry.entry_id)
    await store_history(
        hass,
        {**data, "wind_speed": "sensor.wind"},
        quarters=[Row(FIRST.timestamp() - 900, 2.0, -3.0, 0.2, 4.5)],
        wind=(500.0, 300.0),
    )
    hass.states.async_set(
        "weather.other", "cloudy", {"temperature": 0, "temperature_unit": "°C"}
    )
    hass.config_entries.async_update_entry(
        entry,
        data={**data, "weather": "weather.other", "wind_speed": "sensor.wind"},
    )
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.runtime_data.profile.quarters[0].wind == 4.5
    assert entry.runtime_data.weather.wind_calibration == NO_WIND_CALIBRATION

    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.asyncio
async def test_household_reads_statistics_once_and_restores_matching_columns(
    hass, clock, monkeypatch, caplog, weather_archive
) -> None:
    caplog.set_level("INFO")
    hass.config.components.add("recorder")
    start = FIRST.timestamp()
    await store_history(
        hass,
        {**HOUSEHOLD, "outdoor_temperature": "sensor.old_temperature"},
        quarters=[Row(start - 900, 2.0, -3.0, 0.5)],
        offset=WARMER,
    )
    read = []
    statistics: list[Row] = []

    async def read_history(*args, **_kwargs):
        read.append(args)
        return HistoryResult(list(statistics))

    async def read_recent(*_args, **_kwargs):
        return HistoryResult([])

    monkeypatch.setattr(coordinator_module, "async_read_history", read_history)
    monkeypatch.setattr(coordinator_module, "async_read_recent", read_recent)
    publish(hass, HOUSE, -2000, "W")
    entry = config_entry(HOUSEHOLD)
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done(wait_background_tasks=True)
    coordinator = entry.runtime_data

    # Without statistics, a repair explains why learning takes longer.
    assert len(read) == 1
    assert ir.async_get(hass).async_get_issue(DOMAIN, "no_statistics")
    assert coordinator.imported is None
    # The old temperature sensor's readings and offset no longer apply.
    assert coordinator.profile.quarters == [Row(start - 900, 2.0, None, 0.5)]
    assert coordinator.weather.offset == NO_OFFSET

    # Statistics are read again on the next start.
    temps = temperatures(60 * 24, seed=9)
    kw = 1 + 0.15 * np.maximum(0, 17 - temps)
    statistics.extend(history(kw, temps, end=FIRST - timedelta(hours=1)))
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    coordinator = entry.runtime_data
    assert len(read) == 2
    assert "Learned from 1440 hours" in caplog.text
    assert not ir.async_get(hass).async_get_issue(DOMAIN, "no_statistics")
    assert coordinator.imported is not None
    # They are read once for these inputs, so the start after finds them read.
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    coordinator = entry.runtime_data
    assert len(read) == 2
    assert len(weather_archive) == 2
    # Past weather is asked for the same two years, on the sunshine scale of
    # the weather entity, as there is no irradiance sensor.
    _hass, start_time, end_time, irradiance = weather_archive[0]
    assert end_time - start_time == timedelta(days=730)
    assert irradiance is False
    assert read[1][4] == {}
    assert coordinator.past_weather_read

    assert coordinator.profile.quarters[-1] == Row(start - 900, 2.0, None, 0.5)
    # Statistics older than eight weeks stay hours, newer ones fill quarters.
    older = learned_hours(statistics)
    assert [row.start for row in coordinator.profile.hours] == older
    newer = len(statistics) - len(older)
    assert len(coordinator.profile.quarters) == 4 * newer + 1
    assert hass.states.get(HEAT_DEMAND) is None
    assert hass.states.get(COP) is None
    per_degree = hass.states.get(ELECTRICITY_PER_DEGREE)
    assert float(per_degree.state) == pytest.approx(150, abs=20)
    heating = float(hass.states.get(POWER).state)
    assert heating == pytest.approx(0.15 * 22 * 1000, rel=0.15)
    assert hass.states.get(POWER).attributes["measured"] is False

    for minutes in (5, 10, 15, 20, 25, 30):
        clock.now = FIRST + timedelta(minutes=minutes)
        await coordinator.async_refresh()
    learned = coordinator.profile.quarters[-1]
    assert learned[:3] == ((FIRST + timedelta(minutes=15)).timestamp(), 2.0, -5)

    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.asyncio
async def test_blocked_archive_still_learns_statistics_and_is_retried(
    hass, clock, monkeypatch, retries
) -> None:
    hass.config.components.add("recorder")
    monkeypatch.setattr(coordinator_module, "async_read_weather", unreachable)
    temps = temperatures(60 * 24, seed=9)
    kw = 1 + 0.15 * np.maximum(0, 17 - temps)
    statistics = history(kw, temps, end=FIRST - timedelta(hours=1))
    read = []
    reported = []

    async def read_history(*args, report_missing, **_kwargs):
        read.append(args)
        reported.append(report_missing)
        return HistoryResult(statistics)

    async def read_recent(*_args, **_kwargs):
        return HistoryResult([])

    monkeypatch.setattr(coordinator_module, "async_read_history", read_history)
    monkeypatch.setattr(coordinator_module, "async_read_recent", read_recent)
    publish(hass, HOUSE, -2000, "W")
    entry = config_entry(HOUSEHOLD)
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done(wait_background_tasks=True)
    coordinator = entry.runtime_data

    # A blocked archive doesn't stop the statistics from being learned, but a
    # repair says the past sunshine and wind are missing.
    assert len(read) == 1
    assert read[0][4] is None
    older = learned_hours(statistics)
    assert [row.start for row in coordinator.profile.hours] == older
    assert len(coordinator.profile.quarters) == 4 * (len(statistics) - len(older))
    assert coordinator.imported is not None
    assert not coordinator.past_weather_read
    assert ir.async_get(hass).async_get_issue(DOMAIN, "no_past_weather")
    # While the archive stays unreachable, retries wait for it without
    # re-querying recorder, waiting longer after each failure, then daily.
    for _ in range(3):
        retries[-1][1](clock.now)
        await hass.async_block_till_done(wait_background_tasks=True)
        assert len(read) == 1
    assert [delay / timedelta(hours=1) for delay, _ in retries] == [1, 6, 24, 24]

    # Once the archive answers, recorder is queried again, the import is
    # complete, and missing statistics were reported by the first attempt only.
    monkeypatch.setattr(coordinator_module, "async_read_weather", answering)
    retries[-1][1](clock.now)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert len(read) == 2
    assert reported == [True, False]
    assert coordinator.past_weather_read
    assert not ir.async_get(hass).async_get_issue(DOMAIN, "no_past_weather")
    assert len(retries) == 4

    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.asyncio
async def test_without_a_temperature_sensor_a_blocked_archive_leaves_nothing(
    hass, clock, monkeypatch, retries
) -> None:
    hass.config.components.add("recorder")
    monkeypatch.setattr(coordinator_module, "async_read_weather", unreachable)
    read = []

    async def read_history(*args, **_kwargs):
        read.append(args)
        return HistoryResult([])

    monkeypatch.setattr(coordinator_module, "async_read_history", read_history)
    publish(hass, HOUSE, -2000, "W")
    entry = config_entry({"weather": WEATHER, "household_power": HOUSE})
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done(wait_background_tasks=True)

    # Weather entities have no statistics, so nothing has a past temperature,
    # and statistics are not read until the archive answers.
    issues = ir.async_get(hass)
    assert read == []
    assert entry.runtime_data.imported is None
    assert issues.async_get_issue(DOMAIN, "no_past_weather")
    assert not issues.async_get_issue(DOMAIN, "no_statistics")
    assert [delay for delay, _ in retries] == [timedelta(hours=1)]
    retries[0][1](clock.now)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert read == []
    assert [delay for delay, _ in retries] == [timedelta(hours=1), timedelta(hours=6)]

    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.asyncio
async def test_three_days_of_recent_states_give_all_but_the_thermal_search(
    hass, monkeypatch, caplog, weather_archive
) -> None:
    caplog.set_level("INFO")
    hass.config.components.add("recorder")
    data = {
        "weather": WEATHER,
        "outdoor_temperature": OUTDOOR,
        "heating_energy": HEATING,
        "heat_energy": HEAT,
    }
    # Meters without long-term statistics, three days old.
    temps = np.repeat(temperatures(72, seed=5), 4)
    heat = 0.3 * np.maximum(0, 17 - temps)
    start = FIRST.timestamp() - len(temps) * 900
    states = [
        Row(start + 900 * i, kw / 2.5, temp, heat=kw)
        for i, (temp, kw) in enumerate(zip(temps.tolist(), heat.tolist(), strict=True))
    ]
    reads = []

    async def read_recent(*args, **_kwargs):
        reads.append(args)
        return HistoryResult(states)

    async def read_history(*_args, **_kwargs):
        # Hourly statistics only fill what the quarters lack.
        return HistoryResult([Row(start, 9.0, 9.0, 0.4, heat=9.0)])

    monkeypatch.setattr(coordinator_module, "async_read_recent", read_recent)
    monkeypatch.setattr(coordinator_module, "async_read_history", read_history)
    publish(hass, HEATING, 100, "kWh")
    publish(hass, HEAT, 300, "kWh")
    entry = config_entry(data)
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done(wait_background_tasks=True)
    coordinator = entry.runtime_data

    assert reads[0][3] == FIRST
    assert "Learned from 288 quarters of recent states" in caplog.text
    first = coordinator.profile.quarters[0]
    assert (first.kw, first.temperature, first.sunshine) == (
        pytest.approx(heat[0] / 2.5, abs=1e-3),
        pytest.approx(temps[0], abs=0.05),
        0.4,
    )
    assert coordinator.imported is not None
    # Heating per kelvin waits for two weeks; its attributes hold the estimate.
    loss = hass.states.get(HEAT_LOSS)
    assert loss.state == "unknown"
    estimate = sum(
        loss.attributes[part]
        for part in ("immediate_w_per_k", "delayed_w_per_k", "wind_w_per_k")
    )
    assert estimate == pytest.approx(300, rel=0.2)
    assert loss.attributes["standard_error"] > 0
    assert hass.states.get(DESIGN_LOAD).state == "unknown"
    assert hass.states.get(STATUS).state == "learning"
    assert float(hass.states.get(COP).state) == pytest.approx(2.5, abs=0.05)
    # 0.3 kW per kelvin below 17 °C at the sensor's -5 °C, at a COP of 2.5.
    heat_demand = float(hass.states.get(HEAT_DEMAND).state)
    assert heat_demand == pytest.approx(0.3 * 22 * 1000, rel=0.2)
    power = float(hass.states.get(POWER).state)
    assert power == pytest.approx(heat_demand / 2.5, rel=0.05)
    # A slow house and a fast one look alike for the first week.
    assert hass.states.get(BALANCE).state == "unknown"
    assert hass.states.get(DELAY).state == "unknown"
    diagnostics = await async_get_config_entry_diagnostics(hass, entry)
    assert diagnostics["history_hours"] == {
        "electricity": 72,
        "heat_output": 72,
        "temperature": 72,
        "complete": 72,
        "external_heat": 0,
    }

    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.asyncio
async def test_electricity_meter_state_repairs_and_restore(hass, clock, timer) -> None:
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
    (_, refresh), schedule = timer.call_args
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

    # The first quarter, metered at 1 kW, is learned, and the forecasts made
    # as the next one began wait for their quarters.
    quarters = list(coordinator.profile.quarters)
    assert [(row.start, row.kw) for row in quarters] == [(FIRST.timestamp(), 1.0)]
    issued = coordinator.spread.stored()["issued"]
    following = (FIRST + timedelta(minutes=15)).timestamp()
    # The weather forecast ends after two days, so the two-day lead has none.
    assert issued == [
        (following + ahead * 900, lead, 1.0) for lead, ahead in enumerate(LEADS[:-1])
    ]
    await async_write_stores(hass)
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.runtime_data.profile.quarters == quarters
    # Forecasts waiting for their quarter are kept over a restart.
    assert entry.runtime_data.spread.stored()["issued"] == issued


@pytest.mark.asyncio
async def test_plan_firing_sizes_extended_horizon_and_unavailable_fire(
    hass, clock, heat_pump
) -> None:
    async def long_weather(_call: ServiceCall):
        return {
            WEATHER: {
                "forecast": [
                    {
                        "datetime": (FIRST + timedelta(hours=i)).isoformat(),
                        "temperature": 23,
                        "condition": "cloudy",
                    }
                    for i in range(7 * 24)
                ]
            }
        }

    hass.services.async_register(
        "weather",
        "get_forecasts",
        long_weather,
        supports_response=SupportsResponse.ONLY,
    )
    entry = await async_add_heat_pump(hass, clock, heat_pump)

    # A 7-day weather forecast extends the heating forecast past 4 days.
    response = await hass.services.async_call(
        DOMAIN,
        "get_forecast",
        {"config_entry_id": ENTRY_ID},
        blocking=True,
        return_response=True,
    )
    assert len(response["forecast"]) == 7 * 96

    # Default size (100%) and size=0 both apply immediately without debounce.
    evening = tonight(clock)
    tomorrow = evening + timedelta(days=1)
    await hass.services.async_call(
        "select",
        "select_option",
        {"entity_id": FIREPLACE_PLAN, "option": "off"},
        blocking=True,
    )
    await hass.services.async_call(
        DOMAIN, "plan_firing", {"start": evening.isoformat()}, blocking=True
    )
    await hass.services.async_call(
        DOMAIN,
        "plan_firing",
        {"start": tomorrow.isoformat(), "size": 0},
        blocking=True,
    )
    assert entry.runtime_data.firing_plan.planned == (
        (evening.timestamp(), 1.0),
        (tomorrow.timestamp(), 0.0),
    )

    # Meter two quarters so the heater has recorded history, then make the
    # sensor momentarily unavailable: learned heater metadata stays visible.
    await async_meter_two_quarters(hass, clock, entry)
    hass.states.async_set(FIRE, "unavailable")
    await entry.runtime_data.async_refresh()
    external = hass.states.get(EXTERNAL)
    assert external.state == "unknown"
    assert external.attributes["stored_heat"] is None
    assert external.attributes["plan"] == "off"
    assert hass.states.get(STATUS).attributes["firings_seen"] == 0

    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.asyncio
async def test_failed_first_refresh_does_not_leak_runtime_data(
    hass, monkeypatch
) -> None:
    async def boom(*_args, **_kwargs) -> None:
        raise RuntimeError("refresh failed")

    monkeypatch.setattr(
        coordinator_module.BoreasCoordinator, "_async_update_data", boom
    )
    entry = config_entry(HOUSEHOLD)
    await hass.config_entries.async_add(entry)
    await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.SETUP_RETRY
    assert not hasattr(entry, "runtime_data")


def test_metadata_files_match_ha_schemas_and_keys() -> None:
    root = INTEGRATION / DOMAIN
    translations = json.loads((root / "translations" / "en.json").read_text("utf-8"))
    icons = json.loads((root / "icons.json").read_text("utf-8"))
    services = load_yaml(str(root / "services.yaml"))
    assert isinstance(services, dict)

    # services.yaml conforms to Home Assistant's own service schema validator.
    service._SERVICES_SCHEMA(services)
    assert set(services) == set(translations["services"])
    for name, spec in services.items():
        assert set(spec["fields"]) == set(translations["services"][name]["fields"])
    # Every translated sensor and select entity has a matching icon definition.
    for platform in ("sensor", "select"):
        assert set(icons["entity"][platform]) == set(translations["entity"][platform])
