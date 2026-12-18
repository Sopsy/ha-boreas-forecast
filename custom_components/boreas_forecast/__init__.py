"""Home Assistant integration for Boreas Forecast."""

from datetime import timedelta
from typing import cast

import probatio
from homeassistant.const import ATTR_CONFIG_ENTRY_ID, Platform
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
    callback,
)
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import config_validation as cv, service
from homeassistant.helpers.selector import ConfigEntrySelector
from homeassistant.helpers.typing import ConfigType
from homeassistant.util import dt as dt_util
from homeassistant.util.json import JsonValueType

from .const import DOMAIN
from .coordinator import BoreasConfigEntry, BoreasCoordinator
from .model import forecast_rows
from .storage import entry_store

PLATFORMS = (Platform.SELECT, Platform.SENSOR)
CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)
_ENTRY = {
    probatio.Optional(ATTR_CONFIG_ENTRY_ID): ConfigEntrySelector(
        {"integration": DOMAIN}
    )
}
_GET_FORECAST_SCHEMA = probatio.Schema(_ENTRY)
# A firing's size is a percentage of the usual one; 0 plans none that day.
_PLAN_FIRING_SCHEMA = probatio.Schema(
    {
        **_ENTRY,
        probatio.Required("start"): cv.datetime,
        probatio.Optional("size", default=100): probatio.All(
            probatio.Coerce(float), probatio.Range(min=0, max=200)
        ),
    }
)
# Firings can be planned this far ahead.
_PLAN_AHEAD = timedelta(days=7)


def _entry(hass: HomeAssistant, call: ServiceCall) -> BoreasConfigEntry:
    return cast(
        "BoreasConfigEntry",
        service.async_get_config_entry(
            hass, DOMAIN, call.data.get(ATTR_CONFIG_ENTRY_ID)
        ),
    )


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Register the forecast and firing plan actions."""

    @callback
    def get_forecast(call: ServiceCall) -> ServiceResponse:
        data = _entry(hass, call).runtime_data.data
        forecast = data.forecast
        rows = forecast_rows(
            forecast.power,
            dt_util.get_default_time_zone(),
            data.bounds,
            {"heat_watts": forecast.heat, "external_watts": forecast.external},
            forecast.power_range,
        )
        return {"forecast": cast("list[JsonValueType]", rows)}

    async def plan_firing(call: ServiceCall) -> None:
        coordinator = _entry(hass, call).runtime_data
        if not coordinator.settings.get("external_heat"):
            raise ServiceValidationError(
                translation_domain=DOMAIN, translation_key="no_external_heat"
            )
        start = dt_util.as_local(call.data["start"])
        today = dt_util.as_local(dt_util.utcnow()).date()
        if not (today <= start.date() <= today + _PLAN_AHEAD):
            raise ServiceValidationError(
                translation_domain=DOMAIN, translation_key="firing_out_of_range"
            )
        await coordinator.async_plan_firing(start, call.data["size"] / 100)

    hass.services.async_register(
        DOMAIN,
        "get_forecast",
        get_forecast,
        schema=_GET_FORECAST_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN, "plan_firing", plan_firing, schema=_PLAN_FIRING_SCHEMA
    )
    return True


async def async_setup_entry(hass: HomeAssistant, entry: BoreasConfigEntry) -> None:
    """Learn from the inputs and expose the sensors."""
    coordinator = BoreasCoordinator(hass, entry)
    await coordinator.async_config_entry_first_refresh()
    entry.runtime_data = coordinator
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    coordinator.async_start_listeners()


async def async_unload_entry(hass: HomeAssistant, entry: BoreasConfigEntry) -> None:
    """Unload the sensors and listeners."""
    await hass.config_entries.async_unload_platforms_or_raise(entry, PLATFORMS)


async def async_remove_entry(hass: HomeAssistant, entry: BoreasConfigEntry) -> None:
    """Remove the learned history when the entry is deleted."""
    await entry_store(hass, entry.entry_id).async_remove()
