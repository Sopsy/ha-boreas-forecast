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
    UnitOfPower,
    UnitOfTemperature,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers import selector
from homeassistant.helpers.field_visibility import ConditionOperator
from homeassistant.util.unit_conversion import EnergyConverter

from .const import DOMAIN, IRRADIANCE_UNITS, METER_INPUTS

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
# Meters are read in any unit that converts to kWh, the usual ones first.
_USUAL_ENERGY = (
    UnitOfEnergy.KILO_WATT_HOUR,
    UnitOfEnergy.WATT_HOUR,
    UnitOfEnergy.MEGA_WATT_HOUR,
    UnitOfEnergy.MEGA_JOULE,
    UnitOfEnergy.GIGA_JOULE,
)
_ENERGY_SENSOR = _sensor(
    unit=[
        *_USUAL_ENERGY,
        *sorted(
            unit
            for unit in EnergyConverter.VALID_UNITS
            if unit is not None and unit not in _USUAL_ENERGY
        ),
    ]
)


def _invert_option(field: str) -> data_entry_flow.Optional:
    return data_entry_flow.Optional(
        f"invert_{field}",
        visible={"field": field, "operator": ConditionOperator.EXISTS},
    )


_WEATHER = {
    probatio.Required("weather"): selector.EntitySelector(
        selector.EntitySelectorConfig(
            filter={
                "domain": "weather",
                "supported_features": ["weather.WeatherEntityFeature.FORECAST_HOURLY"],
            }
        )
    ),
    probatio.Optional("outdoor_temperature"): _sensor(
        device_class=SensorDeviceClass.TEMPERATURE
    ),
    probatio.Optional("wind_speed"): _sensor(device_class=SensorDeviceClass.WIND_SPEED),
}
_SECTIONS: dict[str, dict[Any, Any]] = {
    "heating": {
        probatio.Optional("heating_energy"): _ENERGY_SENSOR,
        data_entry_flow.Optional(
            "household_power",
            visible={
                "field": "heating_energy",
                "operator": ConditionOperator.NOT_EXISTS,
            },
        ): _POWER_SENSOR,
        _invert_option("household_power"): _INVERT,
    },
    "heat_pump": {
        probatio.Optional("heat_energy"): _ENERGY_SENSOR,
        data_entry_flow.Optional(
            "hot_water_energy",
            visible={
                "field": "heat_energy",
                "operator": ConditionOperator.EXISTS,
            },
        ): _ENERGY_SENSOR,
    },
    "other_inputs": {
        probatio.Optional("external_heat"): _POWER_SENSOR,
        _invert_option("external_heat"): _INVERT,
        probatio.Optional("solar_irradiance"): _sensor(unit=list(IRRADIANCE_UNITS)),
        probatio.Optional("pv_power"): _POWER_SENSOR,
        _invert_option("pv_power"): _INVERT,
    },
}
_SECTION_SCHEMAS = {name: probatio.Schema(fields) for name, fields in _SECTIONS.items()}
# Planners use the action; the attribute is for dashboard cards. Setting the
# design temperature resets the coldest hour seen to it.
_OPTIONS = {
    probatio.Optional("design_temperature"): selector.NumberSelector(
        selector.NumberSelectorConfig(
            min=-60,
            max=20,
            step=0.5,
            unit_of_measurement=UnitOfTemperature.CELSIUS,
            mode=selector.NumberSelectorMode.BOX,
        )
    ),
    probatio.Optional("forecast_attribute"): selector.BooleanSelector(),
}


def _errors(hass: HomeAssistant, data: Mapping[str, Any]) -> dict[str, str]:
    weather = hass.states.get(data["weather"])
    features = weather.attributes.get(ATTR_SUPPORTED_FEATURES) if weather else None
    if (
        not isinstance(features, int)
        or not features & WeatherEntityFeature.FORECAST_HOURLY
    ):
        return {"weather": "no_hourly_forecast"}
    if not data.get("heating_energy") and not data.get("household_power"):
        return {"base": "heating_source_missing"}
    if data.get("heat_energy") and not data.get("heating_energy"):
        return {"base": "heat_without_electricity"}
    meters = [meter for key in METER_INPUTS if (meter := data.get(key))]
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
        return self._inputs(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Change the inputs of the existing entry."""
        return self._inputs(user_input)

    def _inputs(self, user_input: dict[str, Any] | None) -> ConfigFlowResult:
        reconfigure = self.source == SOURCE_RECONFIGURE
        step = "reconfigure" if reconfigure else "user"
        if user_input is None:
            saved = self._get_reconfigure_entry().data if reconfigure else {}
            return self._show(step, saved)
        # The schema rejects empty inputs, and cleared ones are left out, as are
        # hidden fields such as the invert toggle of a sensor not chosen.
        data = {key: value for key, value in user_input.items() if key not in _SECTIONS}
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
                reload_even_if_entry_is_unchanged=False,
            )
        return self.async_create_entry(title=_TITLE, data=data)

    def _show(
        self,
        step: str,
        values: Mapping[str, Any],
        errors: dict[str, str] | None = None,
    ) -> ConfigFlowResult:
        grouped: dict[str, Any] = {**values, **dict.fromkeys(_SECTIONS, values)}
        schema = probatio.Schema(
            {
                **_WEATHER,
                **{
                    probatio.Optional(name): data_entry_flow.section(
                        _SECTION_SCHEMAS[name],
                        # Heating sources are required, so keep them open.
                        {
                            "collapsed": name != "heating"
                            and not any(str(key.schema) in values for key in fields)
                        },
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
