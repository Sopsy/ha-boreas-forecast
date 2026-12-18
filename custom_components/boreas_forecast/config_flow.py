"""Configure Boreas Forecast and its inputs through the UI."""

from collections.abc import Mapping
from typing import Any, override

import probatio
from homeassistant import data_entry_flow
from homeassistant.components.sensor import SensorDeviceClass
from homeassistant.components.weather import WeatherEntityFeature
from homeassistant.config_entries import (
    SOURCE_RECONFIGURE,
    ConfigFlow,
    ConfigFlowResult,
)
from homeassistant.const import (
    ATTR_SUPPORTED_FEATURES,
    UnitOfEnergy,
    UnitOfIrradiance,
    UnitOfPower,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers import selector
from homeassistant.helpers.field_visibility import ConditionOperator

from .const import DOMAIN

_TITLE = "Boreas Forecast"
_INVERT = selector.BooleanSelector()


def _sensor(
    *,
    unit: list[str] | None = None,
    device_class: SensorDeviceClass | None = None,
) -> selector.EntitySelector:
    flt: selector.EntityWithDeviceFilterSelectorConfig = {"domain": "sensor"}
    if unit is not None:
        flt["unit_of_measurement"] = unit
    if device_class is not None:
        flt["device_class"] = device_class
    return selector.EntitySelector(selector.EntitySelectorConfig(filter=flt))


_POWER_SENSOR = _sensor(unit=[UnitOfPower.WATT, UnitOfPower.KILO_WATT])
_ENERGY_SENSOR = _sensor(
    unit=[
        UnitOfEnergy.WATT_HOUR,
        UnitOfEnergy.KILO_WATT_HOUR,
        UnitOfEnergy.MEGA_WATT_HOUR,
    ]
)


def _invert_option(field: str) -> data_entry_flow.Optional:
    return data_entry_flow.Optional(
        f"invert_{field}",
        visible={"field": field, "operator": ConditionOperator.EXISTS},
    )


_WEATHER = {
    probatio.Required("weather"): selector.EntitySelector(
        {
            "filter": {
                "domain": "weather",
                "supported_features": ["weather.WeatherEntityFeature.FORECAST_HOURLY"],
            }
        }
    ),
    probatio.Optional("outdoor_temperature"): _sensor(
        device_class=SensorDeviceClass.TEMPERATURE
    ),
}
_SECTIONS: dict[str, dict[Any, Any]] = {
    "heating": {
        probatio.Optional("heating_energy"): _ENERGY_SENSOR,
        probatio.Optional("household_power"): _POWER_SENSOR,
        _invert_option("household_power"): _INVERT,
    },
    "heat_pump": {
        probatio.Optional("heat_energy"): _ENERGY_SENSOR,
        probatio.Optional("hot_water_energy"): _ENERGY_SENSOR,
    },
    "other_inputs": {
        probatio.Optional("external_heat"): _POWER_SENSOR,
        _invert_option("external_heat"): _INVERT,
        probatio.Optional("solar_irradiance"): _sensor(
            unit=[UnitOfIrradiance.WATTS_PER_SQUARE_METER, "W/m2"]
        ),
        probatio.Optional("pv_power"): _POWER_SENSOR,
        _invert_option("pv_power"): _INVERT,
    },
}
_SECTION_KEYS = {
    name: tuple(str(key.schema) for key in fields) for name, fields in _SECTIONS.items()
}
# Planners use the action; the attribute is for dashboard cards.
_OPTIONS = {probatio.Optional("forecast_attribute"): selector.BooleanSelector()}
_TOP_LEVEL = ("weather", "outdoor_temperature", "forecast_attribute")
_METERS = ("heating_energy", "heat_energy", "hot_water_energy")


def _errors(hass: HomeAssistant, data: Mapping[str, Any]) -> dict[str, str]:
    weather = hass.states.get(data["weather"])
    features = weather.attributes.get(ATTR_SUPPORTED_FEATURES, 0) if weather else 0
    if not features & WeatherEntityFeature.FORECAST_HOURLY:
        return {"weather": "no_hourly_forecast"}
    if not data.get("heating_energy") and not data.get("household_power"):
        return {"base": "heating_source_missing"}
    if data.get("heat_energy") and not data.get("heating_energy"):
        return {"base": "heat_without_electricity"}
    if data.get("hot_water_energy") and not data.get("heat_energy"):
        return {"base": "hot_water_without_heat"}
    meters = [meter for key in _METERS if (meter := data.get(key))]
    if len(set(meters)) != len(meters):
        return {"base": "same_meter"}
    return {}


class BoreasForecastConfigFlow(ConfigFlow, domain=DOMAIN):
    """Collect the weather and heating inputs."""

    @override
    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Collect the inputs for a new entry."""
        return self._async_inputs("user", user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Change the inputs of the existing entry."""
        return self._async_inputs("reconfigure", user_input)

    def _async_inputs(
        self, step: str, user_input: dict[str, Any] | None
    ) -> ConfigFlowResult:
        reconfigure = self.source == SOURCE_RECONFIGURE
        if user_input is None:
            saved = self._get_reconfigure_entry().data if reconfigure else {}
            return self._show(step, saved)
        data = {
            key: value
            for key, value in user_input.items()
            if key not in _SECTIONS and value not in (None, "")
        }
        for name in _SECTIONS:
            data.update(user_input.get(name, {}))
        if errors := _errors(self.hass, data):
            return self._show(step, data, errors)
        if reconfigure:
            # Our own message, which tells what happens to the history.
            return self.async_update_reload_and_abort(
                self._get_reconfigure_entry(),
                data=data,
                reason="reconfigure_successful",
            )
        return self.async_create_entry(title=_TITLE, data=data)

    def _show(
        self,
        step: str,
        values: Mapping[str, Any],
        errors: dict[str, str] | None = None,
    ) -> ConfigFlowResult:
        grouped: dict[str, Any] = {
            key: values[key] for key in _TOP_LEVEL if key in values
        }
        sections = {
            name: {key: values[key] for key in keys if key in values}
            for name, keys in _SECTION_KEYS.items()
        }
        grouped.update(sections)
        schema = probatio.Schema(
            {
                **_WEATHER,
                **{
                    probatio.Optional(name): data_entry_flow.section(
                        probatio.Schema(fields),
                        # Heating sources are required, so keep them open.
                        {"collapsed": name != "heating" and not sections[name]},
                    )
                    for name, fields in _SECTIONS.items()
                },
                **_OPTIONS,
            }
        )
        return self.async_show_form(
            step_id=step,
            data_schema=self.add_suggested_values_to_schema(schema, grouped),
            errors=errors or {},
        )
