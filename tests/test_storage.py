"""Test delayed store writes."""

import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from custom_components.boreas_forecast.const import DOMAIN
from custom_components.boreas_forecast.storage import DelayedStore, entry_store
from tests.common import ENTRY_ID, async_write_stores, config_entry

DELAY = 60.0


async def saved(tmp_path: Path) -> object:
    return await entry_store(HomeAssistant(str(tmp_path)), ENTRY_ID).async_load()


@pytest.mark.asyncio
async def test_changes_share_one_delayed_write_that_unload_flushes(
    tmp_path: Path,
) -> None:
    hass = HomeAssistant(str(tmp_path))
    data = {"value": 1}
    store = DelayedStore(hass, config_entry({}), data.copy, DELAY)
    assert store.store.key == f"{DOMAIN}.{ENTRY_ID}"

    with patch("custom_components.boreas_forecast.storage.async_call_later") as arm:
        store.schedule()
        data["value"] = 2
        store.schedule()
        # Arming the timer again on every change would keep postponing the write.
        arm.assert_called_once()
        _, delay, write = arm.call_args.args
        assert delay == DELAY
        await write(dt_util.utcnow())
    assert await saved(tmp_path) == {"value": 2}

    data["value"] = 3
    store.schedule()
    await store.async_flush()
    assert await saved(tmp_path) == {"value": 3}
    # Nothing is pending, so neither unload nor shutdown writes again.
    data["value"] = 4
    await store.async_flush()
    await async_write_stores(hass)
    assert await saved(tmp_path) == {"value": 3}


@pytest.mark.asyncio
async def test_shutdown_writes_the_snapshot_in_a_thread(tmp_path: Path) -> None:
    hass = HomeAssistant(str(tmp_path))
    threads: dict[str, threading.Thread] = {}

    def data() -> dict[str, int]:
        threads["snapshot"] = threading.current_thread()
        return {"value": 1}

    store = DelayedStore(hass, config_entry({}), data, DELAY)
    prepare = Store._prepare_data

    def serialize(self: Store[object], data: dict) -> tuple[str, str | bytes]:
        threads["serialize"] = threading.current_thread()
        return prepare(self, data)

    with patch.object(Store, "_prepare_data", serialize):
        store.schedule()
        await async_write_stores(hass)
    assert threads["snapshot"] is threading.main_thread()
    assert threads["serialize"] is not threading.main_thread()
    assert await saved(tmp_path) == {"value": 1}
