"""Test Boreas Forecast's config flows with Home Assistant's flow manager."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import probatio
import pytest
import pytest_asyncio
from homeassistant import data_entry_flow, loader
from homeassistant.components.weather import WeatherEntityFeature
from homeassistant.config_entries import (
    SOURCE_RECONFIGURE,
    SOURCE_USER,
    ConfigEntries,
    ConfigFlowResult,
)
from homeassistant.const import ATTR_SUPPORTED_FEATURES
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import config_validation as cv, entity_registry as er
from homeassistant.util.unit_conversion import EnergyConverter

from custom_components.boreas_forecast.const import DOMAIN, ENTITY_INPUTS
from tests.common import async_add_entry, config_entry

pytestmark = pytest.mark.asyncio

_INTEGRATION_DIR = Path(__file__).resolve().parents[1] / "custom_components" / DOMAIN
_STRINGS = json.loads(
    (_INTEGRATION_DIR / "translations" / "en.json").read_text(encoding="utf-8")
)["config"]
_SECTIONS = ("heating", "heat_pump", "other_inputs")
_WEATHER = {"weather": "weather.home"}
_HOUSEHOLD_INPUT = {**_WEATHER, "heating": {"household_power": "sensor.house_power"}}
_HOUSEHOLD = {**_WEATHER, "household_power": "sensor.house_power"}
_HEAT_PUMP = {"heating_energy": "sensor.heating", "heat_energy": "sensor.heat"}
_ERRORS = {
    "heating_source_missing": [
        {**_WEATHER, "other_inputs": {"external_heat": "sensor.fireplace"}}
    ],
    "heat_without_electricity": [
        {**_HOUSEHOLD_INPUT, "heat_pump": {"heat_energy": "sensor.heat"}}
    ],
    "same_meter": [
        {
            **_WEATHER,
            "heating": {"heating_energy": "sensor.heating"},
            "heat_pump": {"heat_energy": "sensor.heating"},
        },
        {
            **_WEATHER,
            "heating": {"heating_energy": "sensor.heating"},
            "heat_pump": {
                "heat_energy": "sensor.heat",
                "hot_water_energy": "sensor.heat",
            },
        },
    ],
}


@pytest_asyncio.fixture
async def hass(hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch) -> HomeAssistant:
    """Set up the HA flow infrastructure without starting integration platforms."""
    loader.async_setup(hass)
    hass.config.skip_pip = True
    hass.config_entries = ConfigEntries(hass, {})
    monkeypatch.setattr(
        hass.config_entries, "async_setup", AsyncMock(return_value=True)
    )
    for entity_id, features in (
        ("weather.home", WeatherEntityFeature.FORECAST_HOURLY),
        ("weather.other", WeatherEntityFeature.FORECAST_HOURLY),
        ("weather.daily", WeatherEntityFeature.FORECAST_DAILY),
    ):
        hass.states.async_set(entity_id, "sunny", {ATTR_SUPPORTED_FEATURES: features})
    return hass


@pytest.fixture
def reload_entry(hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch) -> Mock:
    reload_entry = Mock()
    monkeypatch.setattr(hass.config_entries, "async_schedule_reload", reload_entry)
    return reload_entry


def _assert_form(
    result: ConfigFlowResult, step: str, errors: dict[str, str] | None = None
) -> str:
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == step
    assert result["errors"] == (errors or {})
    return result["flow_id"]


def _suggested(result: ConfigFlowResult) -> dict[str, object]:
    schema = result["data_schema"]
    assert schema is not None
    suggested = {}
    for key, val in schema.schema.items():
        fields = (
            val.schema.schema if isinstance(val, data_entry_flow.section) else [key]
        )
        for field in fields:
            if field.description and "suggested_value" in field.description:
                suggested[str(field)] = field.description["suggested_value"]
    return suggested


def _collapsed(result: ConfigFlowResult) -> dict[str, bool]:
    schema = result["data_schema"]
    assert schema is not None
    return {
        str(key): val.options["collapsed"]
        for key, val in schema.schema.items()
        if isinstance(val, data_entry_flow.section)
    }


def _flat(user_input: Mapping[str, Any]) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for key, value in user_input.items():
        data.update(value if key in _SECTIONS else {key: value})
    return data


async def test_user_flow_flattens_sections_into_a_single_entry(
    hass: HomeAssistant,
) -> None:
    manager = hass.config_entries.flow
    result = await manager.async_init(DOMAIN, context={"source": SOURCE_USER})
    flow_id = _assert_form(result, "user")
    assert _suggested(result) == {}
    # Heating sources are required, so only that section starts open.
    assert _collapsed(result) == {
        "heating": False,
        "heat_pump": True,
        "other_inputs": True,
    }

    sections: dict[str, dict[str, Any]] = {
        "heating": {
            "heating_energy": "sensor.heating",
            "household_power": "sensor.house_power",
            "invert_household_power": True,
        },
        "heat_pump": {
            "heat_energy": "sensor.heat",
            "hot_water_energy": "sensor.hot_water",
        },
        "other_inputs": {
            "external_heat": "sensor.fireplace",
            "invert_external_heat": True,
            "solar_irradiance": "sensor.irradiance",
            "pv_power": "sensor.pv",
            "invert_pv_power": False,
        },
    }
    result = await manager.async_configure(
        flow_id, {**_WEATHER, "outdoor_temperature": "sensor.outdoor", **sections}
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    entry = result["result"]
    assert entry.title == "Boreas Forecast"
    assert entry.unique_id is None  # Singleton, enforced by the integration manifest.
    # Hidden fields (household_power and its invert toggle when heating_energy
    # is chosen) are stripped automatically by HA visibility conditions.
    assert entry.data == {
        **_WEATHER,
        "outdoor_temperature": "sensor.outdoor",
        **_HEAT_PUMP,
        "hot_water_energy": "sensor.hot_water",
        **sections["other_inputs"],
    }
    assert entry.options == {}

    result = await manager.async_init(DOMAIN, context={"source": SOURCE_USER})
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "single_instance_allowed"
    assert len(hass.config_entries.async_entries(DOMAIN)) == 1


async def test_hidden_fields_and_serialized_visibility_conditions(
    hass: HomeAssistant,
) -> None:
    manager = hass.config_entries.flow
    result = await manager.async_init(DOMAIN, context={"source": SOURCE_USER})
    flow_id = _assert_form(result, "user")
    schema = result["data_schema"]
    assert schema is not None
    serialized = probatio.to_field_list(schema, custom_serializer=cv.custom_serializer)
    assert isinstance(serialized, list)
    data_entry_flow.add_visible_conditions_to_serialized_schema(schema, serialized)
    by_section = {
        section["name"]: {field["name"]: field for field in section["schema"]}
        for section in serialized
        if "schema" in section
    }
    assert by_section["heating"]["household_power"]["visible"] == {
        "field": "heating_energy",
        "operator": "not_exists",
    }
    assert by_section["heating"]["invert_household_power"]["visible"] == {
        "field": "household_power",
        "operator": "exists",
    }
    assert by_section["heat_pump"]["hot_water_energy"]["visible"] == {
        "field": "heat_energy",
        "operator": "exists",
    }
    # Without heat_energy, hot_water_energy is hidden and stripped instead of saved.
    created = await manager.async_configure(
        flow_id,
        {
            **_WEATHER,
            "heating": {"heating_energy": "sensor.heating"},
            "heat_pump": {"hot_water_energy": "sensor.hot_water"},
        },
    )
    assert created["type"] is FlowResultType.CREATE_ENTRY
    assert created["result"].data == {
        **_WEATHER,
        "heating_energy": "sensor.heating",
    }


@pytest.mark.parametrize(
    ("error", "user_input"),
    [
        pytest.param(error, user_input, id=f"{error}-{i}")
        for error, inputs in _ERRORS.items()
        for i, user_input in enumerate(inputs)
    ],
)
async def test_invalid_inputs_keep_the_form_and_its_values(
    hass: HomeAssistant, error: str, user_input: dict[str, Any]
) -> None:
    manager = hass.config_entries.flow
    result = await manager.async_init(DOMAIN, context={"source": SOURCE_USER})
    flow_id = _assert_form(result, "user")
    result = await manager.async_configure(flow_id, user_input)
    _assert_form(result, "user", {"base": error})
    assert _suggested(result) == _flat(user_input)
    assert _collapsed(result) == {
        name: name != "heating" and name not in user_input for name in _SECTIONS
    }
    assert not hass.config_entries.async_entries(DOMAIN)

    result = await manager.async_configure(flow_id, _HOUSEHOLD_INPUT)
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["result"].data == _HOUSEHOLD


@pytest.mark.parametrize(
    "weather", ["weather.daily", "weather.missing", "weather.none"]
)
async def test_weather_needs_an_hourly_forecast(
    hass: HomeAssistant, weather: str
) -> None:
    hass.states.async_set("weather.none", "cloudy", {"supported_features": None})
    manager = hass.config_entries.flow
    result = await manager.async_init(DOMAIN, context={"source": SOURCE_USER})
    flow_id = _assert_form(result, "user")
    result = await manager.async_configure(
        flow_id, {**_HOUSEHOLD_INPUT, "weather": weather}
    )
    _assert_form(result, "user", {"weather": "no_hourly_forecast"})
    assert _suggested(result) == {**_HOUSEHOLD, "weather": weather}
    # The selector offers only weather entities with an hourly forecast.
    schema = result["data_schema"]
    assert schema is not None
    selector = schema.schema["weather"]
    assert selector.config["filter"] == [
        {"domain": ["weather"], "supported_features": [2]}
    ]


async def test_meters_may_report_in_any_energy_unit_kwh_first(
    hass: HomeAssistant,
) -> None:
    manager = hass.config_entries.flow
    result = await manager.async_init(DOMAIN, context={"source": SOURCE_USER})
    schema = result["data_schema"]
    assert schema is not None
    every = sorted(unit for unit in EnergyConverter.VALID_UNITS if unit is not None)
    # The field descriptions promise MJ and GJ besides watt-hours.
    for name, key in (
        ("heating", "heating_energy"),
        ("heat_pump", "heat_energy"),
        ("heat_pump", "hot_water_energy"),
    ):
        (meters,) = schema.schema[name].schema.schema[key].config["filter"]
        assert meters["domain"] == ["sensor"]
        units = meters["unit_of_measurement"]
        assert units[:5] == ["kWh", "Wh", "MWh", "MJ", "GJ"]
        assert sorted(units) == every


async def test_reconfigure_shows_saved_inputs_and_replaces_them(
    hass: HomeAssistant, reload_entry: Mock
) -> None:
    saved = {
        **_WEATHER,
        "heating_energy": "sensor.heating",
        "external_heat": "sensor.fireplace",
        "invert_external_heat": True,
    }
    entry = await async_add_entry(hass, config_entry(saved))
    manager = hass.config_entries.flow
    result = await manager.async_init(
        DOMAIN, context={"source": SOURCE_RECONFIGURE, "entry_id": entry.entry_id}
    )
    flow_id = _assert_form(result, "reconfigure")
    assert _suggested(result) == saved
    assert _collapsed(result) == {
        "heating": False,
        "heat_pump": True,
        "other_inputs": False,
    }

    duplicate = _ERRORS["same_meter"][0]
    result = await manager.async_configure(flow_id, duplicate)
    _assert_form(result, "reconfigure", {"base": "same_meter"})
    assert _suggested(result) == _flat(duplicate)
    assert entry.data == saved
    reload_entry.assert_not_called()

    # Cleared inputs are left out of the submitted form, so they are removed,
    # and with them their invert toggles.
    result = await manager.async_configure(
        flow_id,
        {
            "weather": "weather.other",
            "outdoor_temperature": "sensor.outdoor",
            "heating": {"heating_energy": "sensor.heating"},
            "heat_pump": {"heat_energy": "sensor.heat"},
            "other_inputs": {"invert_external_heat": True},
            "design_temperature": -26.0,
            "forecast_attribute": True,
        },
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert entry.data == {
        "weather": "weather.other",
        "outdoor_temperature": "sensor.outdoor",
        **_HEAT_PUMP,
        "design_temperature": -26.0,
        "forecast_attribute": True,
    }
    assert entry.title == "Boreas Forecast"
    reload_entry.assert_called_once_with(entry.entry_id)

    # Reconfiguring without changing any inputs does not reload the entry.
    reload_entry.reset_mock()
    same = await manager.async_init(
        DOMAIN, context={"source": SOURCE_RECONFIGURE, "entry_id": entry.entry_id}
    )
    same_flow = _assert_form(same, "reconfigure")
    unchanged = await manager.async_configure(
        same_flow,
        {
            "weather": "weather.other",
            "outdoor_temperature": "sensor.outdoor",
            "heating": {"heating_energy": "sensor.heating"},
            "heat_pump": {"heat_energy": "sensor.heat"},
            "design_temperature": -26.0,
            "forecast_attribute": True,
        },
    )
    assert unchanged["type"] is FlowResultType.ABORT
    assert unchanged["reason"] == "reconfigure_successful"
    reload_entry.assert_not_called()


async def test_every_form_field_section_and_message_is_translated(
    hass: HomeAssistant,
) -> None:
    manager = hass.config_entries.flow
    user = await manager.async_init(DOMAIN, context={"source": SOURCE_USER})
    entry = await async_add_entry(hass, config_entry(_HOUSEHOLD))
    reconfigure = await manager.async_init(
        DOMAIN, context={"source": SOURCE_RECONFIGURE, "entry_id": entry.entry_id}
    )
    assert list(_STRINGS["step"]) == ["user", "reconfigure"]
    for result in (user, reconfigure):
        strings = _STRINGS["step"][result["step_id"]]
        assert strings["title"]
        assert strings["description"]
        fields = probatio.to_field_list(
            result["data_schema"], custom_serializer=cv.custom_serializer
        )
        assert isinstance(fields, list)
        top_level = {field["name"] for field in fields if "schema" not in field}
        assert set(strings["data"]) == set(strings["data_description"]) == top_level
        sections = {
            field["name"]: {inner["name"] for inner in field["schema"]}
            for field in fields
            if "schema" in field
        }
        assert list(strings["sections"]) == list(sections) == list(_SECTIONS)
        for name, keys in sections.items():
            texts = strings["sections"][name]
            assert texts["name"]
            assert texts["description"]
            assert set(texts["data"]) == set(texts["data_description"]) == keys
        configurable = top_level.union(*sections.values()) - {
            "forecast_attribute",
            "design_temperature",
        }
        assert {key for key in configurable if not key.startswith("invert_")} == set(
            ENTITY_INPUTS
        )
    assert set(_STRINGS["error"]) == {*_ERRORS, "no_hourly_forecast"}
    # Home Assistant words single_instance_allowed itself.
    assert set(_STRINGS["abort"]) == {"reconfigure_successful"}


async def test_forecast_and_planner_sensors_are_excluded_and_rejected(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_entries = {
        "sensor.roof_pv": Mock(
            entity_id="sensor.roof_pv", domain="sensor", platform="helios_forecast"
        ),
        "sensor.planned_load": Mock(
            entity_id="sensor.planned_load", domain="sensor", platform="metis_planner"
        ),
        "sensor.inverter_pv": Mock(
            entity_id="sensor.inverter_pv", domain="sensor", platform="shelly"
        ),
    }
    monkeypatch.setattr(er, "async_get", lambda _hass: Mock(entities=fake_entries))
    hass.states.async_set(
        "sensor.helios_forecast_power_now", "500", {"unit_of_measurement": "W"}
    )
    hass.states.async_set(
        "sensor.boreas_forecast_heating_power", "1200", {"unit_of_measurement": "W"}
    )
    hass.states.async_set("sensor.real_pv", "800", {"unit_of_measurement": "W"})

    manager = hass.config_entries.flow
    result = await manager.async_init(DOMAIN, context={"source": SOURCE_USER})
    flow_id = _assert_form(result, "user")
    schema = result["data_schema"]
    assert schema is not None
    pv_selector = schema.schema["other_inputs"].schema.schema["pv_power"]
    excluded = set(pv_selector.config["exclude_entities"])
    assert excluded == {
        "sensor.roof_pv",
        "sensor.planned_load",
        "sensor.boreas_forecast_heating_power",
        "sensor.helios_forecast_power_now",
    }
    assert "sensor.inverter_pv" not in excluded
    assert "sensor.real_pv" not in excluded

    for forbidden in ("sensor.roof_pv", "sensor.helios_forecast_power_now"):
        with pytest.raises(probatio.Invalid):
            await manager.async_configure(
                flow_id,
                {
                    **_HOUSEHOLD_INPUT,
                    "other_inputs": {"pv_power": forbidden},
                },
            )
