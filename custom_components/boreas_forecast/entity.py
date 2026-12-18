"""Shared entity identity and service device info for Boreas Forecast."""

from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity import EntityDescription
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import DOMAIN
from .coordinator import BoreasConfigEntry, BoreasCoordinator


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
