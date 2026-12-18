"""Shared entity identity and service device info for Boreas Forecast."""

from collections.abc import Container

from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity import EntityDescription
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import DOMAIN
from .coordinator import BoreasConfigEntry, BoreasCoordinator


@callback
def async_remove_stale(
    hass: HomeAssistant,
    entry: BoreasConfigEntry,
    domain: str,
    keep: Container[str | None] = (),
) -> None:
    """Remove the entry's entities of a platform, except those it still adds."""
    registry = er.async_get(hass)
    for registered in er.async_entries_for_config_entry(registry, entry.entry_id):
        if registered.domain == domain and registered.unique_id not in keep:
            registry.async_remove(registered.entity_id)


class BoreasEntity(CoordinatorEntity[BoreasCoordinator]):
    """Group entities under the Boreas Forecast service using HA entity naming."""

    _attr_has_entity_name = True

    def __init__(
        self, entry: BoreasConfigEntry, description: EntityDescription
    ) -> None:
        """Bind the coordinator and assign service registry identity."""
        super().__init__(entry.runtime_data)
        self.entity_description = description
        self._attr_translation_key = description.key
        self._attr_unique_id = f"{entry.entry_id}_{description.key}"
        self._attr_device_info = DeviceInfo(
            entry_type=DeviceEntryType.SERVICE,
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
        )
