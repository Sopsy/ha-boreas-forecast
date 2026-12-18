"""Choose how the forecast expects fireplace firings to come."""

from typing import override

from homeassistant.components.select import (
    DOMAIN as SELECT_DOMAIN,
    SelectEntity,
    SelectEntityDescription,
)
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import FireplacePlan
from .coordinator import BoreasConfigEntry
from .entity import BoreasEntity, async_remove_stale

PARALLEL_UPDATES = 0

_FIREPLACE_PLAN = SelectEntityDescription(
    key="fireplace_plan",
    entity_category=EntityCategory.CONFIG,
    options=[plan.value for plan in FireplacePlan],
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BoreasConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add the fireplace plan with external heat, and remove it without."""
    if entry.runtime_data.settings.get("external_heat"):
        async_add_entities([FireplacePlanSelect(entry, _FIREPLACE_PLAN)])
        return
    async_remove_stale(hass, entry, SELECT_DOMAIN)


class FireplacePlanSelect(BoreasEntity, SelectEntity):
    """Expect firings by the learned habit, every day, or only when planned."""

    @property
    @override
    def current_option(self) -> str:
        return self.coordinator.fireplace_plan.value

    @override
    async def async_select_option(self, option: str) -> None:
        await self.coordinator.async_set_fireplace_plan(FireplacePlan(option))
