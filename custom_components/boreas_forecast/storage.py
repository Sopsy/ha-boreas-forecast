"""Persistent storage for Boreas Forecast."""

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_FINAL_WRITE
from homeassistant.core import CALLBACK_TYPE, Event, HomeAssistant, callback
from homeassistant.helpers.event import async_call_later
from homeassistant.helpers.storage import Store

from .const import DOMAIN


def entry_store[DataT: Mapping[str, Any]](
    hass: HomeAssistant, entry_id: str
) -> Store[DataT]:
    """Return the store of a config entry, which serializes in a thread."""
    return Store(
        hass,
        1,
        f"{DOMAIN}.{entry_id}",
        atomic_writes=True,
        serialize_in_event_loop=False,
    )


class DelayedStore[DataT: Mapping[str, Any]]:
    """Coalesce writes, and flush pending changes on unload and shutdown.

    The snapshot is taken on the event loop and must not change afterwards,
    as it is serialized in a thread.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        entry: ConfigEntry,
        snapshot: Callable[[], DataT],
        delay: float,
    ) -> None:
        """Bind the entry's store and flush it on unload and shutdown."""
        self.store: Store[DataT] = entry_store(hass, entry.entry_id)
        self._hass = hass
        self._snapshot = snapshot
        self._delay = delay
        self._cancel: CALLBACK_TYPE | None = None
        entry.async_on_unload(self.async_flush)
        entry.async_on_unload(
            hass.bus.async_listen(EVENT_HOMEASSISTANT_FINAL_WRITE, self._final_write)
        )

    async def async_load(self) -> DataT | None:
        """Load persisted data from disk."""
        return await self.store.async_load()

    @callback
    def schedule(self) -> None:
        """Write after the delay; changes until then share the write."""
        if self._cancel is None:
            self._cancel = async_call_later(self._hass, self._delay, self._write)

    async def _write(self, _now: datetime) -> None:
        self._cancel = None
        await self.store.async_save(self._snapshot())

    async def _final_write(self, _event: Event) -> None:
        await self.async_flush()

    async def async_flush(self) -> None:
        """Write pending changes now."""
        if self._cancel is not None:
            self._cancel()
            self._cancel = None
            await self.store.async_save(self._snapshot())
