"""Home Assistant integration for Boreas Forecast."""

from typing import cast

import probatio
from homeassistant.const import ATTR_CONFIG_ENTRY_ID, Platform
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
)
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import service
from homeassistant.helpers.selector import ConfigEntrySelector
from homeassistant.helpers.typing import ConfigType
from homeassistant.util import dt as dt_util
from homeassistant.util.json import JsonValueType

from .const import DOMAIN
from .coordinator import BoreasConfigEntry, BoreasCoordinator
from .model import forecast_rows
from .storage import entry_store

PLATFORMS = (Platform.SENSOR,)
CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)
_GET_FORECAST_SCHEMA = probatio.Schema(
    {
        probatio.Optional(ATTR_CONFIG_ENTRY_ID): ConfigEntrySelector(
            {"integration": DOMAIN}
        )
    }
)


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Register the forecast action."""

    async def get_forecast(call: ServiceCall) -> ServiceResponse:
        entry = cast(
            "BoreasConfigEntry",
            service.async_get_config_entry(
                hass, DOMAIN, call.data.get(ATTR_CONFIG_ENTRY_ID)
            ),
        )
        data = entry.runtime_data.data
        forecast = data.forecast
        rows = forecast_rows(
            forecast.power,
            dt_util.get_default_time_zone(),
            data.bounds,
            {"heat_watts": forecast.heat, "external_watts": forecast.external},
        )
        return {"forecast": cast("list[JsonValueType]", rows)}

    hass.services.async_register(
        DOMAIN,
        "get_forecast",
        get_forecast,
        schema=_GET_FORECAST_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    return True


async def async_setup_entry(hass: HomeAssistant, entry: BoreasConfigEntry) -> None:
    """Learn from the inputs and expose the sensors."""
    coordinator = entry.runtime_data = BoreasCoordinator(hass, entry)
    await coordinator.async_config_entry_first_refresh()
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    coordinator.async_start_listeners()


async def async_unload_entry(hass: HomeAssistant, entry: BoreasConfigEntry) -> None:
    """Unload the sensors and listeners."""
    await hass.config_entries.async_unload_platforms_or_raise(entry, PLATFORMS)


async def async_remove_entry(hass: HomeAssistant, entry: BoreasConfigEntry) -> None:
    """Remove the learned history when the entry is deleted."""
    await entry_store(hass, entry.entry_id).async_remove()
