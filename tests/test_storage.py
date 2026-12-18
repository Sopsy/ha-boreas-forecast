"""Test delayed store writes."""

import asyncio
import json
import threading
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util
from homeassistant.util.file import WriteError

from custom_components.boreas_forecast.const import DOMAIN
from custom_components.boreas_forecast.storage import DelayedStore, entry_store
from tests.common import ENTRY_ID, async_write_stores, config_entry

DELAY = 60.0


async def saved(hass: HomeAssistant) -> dict[str, int] | None:
    """What the entry's store holds on disk."""
    store: Store[dict[str, int]] = entry_store(hass, ENTRY_ID)
    return await store.async_load()


def read_key(hass: HomeAssistant) -> object:
    """The data in the storage file named after the entry."""
    path = Path(hass.config.path(".storage", f"{DOMAIN}.{ENTRY_ID}"))
    return json.loads(path.read_text(encoding="utf-8"))["data"]


@pytest.mark.asyncio
async def test_changes_share_one_delayed_write_that_a_flush_writes_at_once(
    hass: HomeAssistant,
) -> None:
    data = {"value": 1}
    store = DelayedStore(hass, config_entry({}), data.copy, DELAY)

    with patch("custom_components.boreas_forecast.storage.async_call_later") as arm:
        store.schedule()
        data["value"] = 2
        store.schedule()
        # Arming the timer again on every change would keep postponing the write.
        arm.assert_called_once()
        _, delay, write = arm.call_args.args
        assert delay == DELAY
        await write(dt_util.utcnow())
    # Written under the entry's key, where removing the entry finds it.
    assert (await hass.async_add_executor_job(read_key, hass)) == {"value": 2}
    assert await saved(hass) == {"value": 2}

    data["value"] = 3
    store.schedule()
    await store.async_flush()
    assert await saved(hass) == {"value": 3}
    # Nothing is pending, so neither a flush nor shutdown writes again.
    data["value"] = 4
    await store.async_flush()
    await async_write_stores(hass)
    assert await saved(hass) == {"value": 3}


@pytest.mark.asyncio
async def test_disk_write_error_does_not_crash_delayed_store(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    store = DelayedStore(hass, config_entry({}), lambda: {"value": 1}, DELAY)

    with patch("custom_components.boreas_forecast.storage.async_call_later") as arm:
        store.schedule()
        with patch(
            "homeassistant.helpers.storage.write_utf8_file_atomic",
            side_effect=WriteError("disk full"),
        ):
            await arm.call_args.args[2](dt_util.utcnow())
        assert "Error writing config" in caplog.text
        # A subsequent scheduled write still persists cleanly once disk recovers.
        store.schedule()
        await arm.call_args.args[2](dt_util.utcnow())
    assert await saved(hass) == {"value": 1}


@pytest.mark.asyncio
async def test_saving_now_replaces_the_pending_write(hass: HomeAssistant) -> None:
    data = {"value": 1}
    store = DelayedStore(hass, config_entry({}), data.copy, DELAY)
    cancel = Mock()

    with patch(
        "custom_components.boreas_forecast.storage.async_call_later",
        return_value=cancel,
    ):
        store.schedule()
        data["value"] = 2
        await store.async_save_now()
    cancel.assert_called_once()
    assert await saved(hass) == {"value": 2}
    # Nothing is pending, so shutdown does not write again.
    data["value"] = 3
    await async_write_stores(hass)
    assert await saved(hass) == {"value": 2}
    # Without a pending write it writes too.
    await store.async_save_now()
    assert await saved(hass) == {"value": 3}


@pytest.mark.asyncio
async def test_unload_flushes_and_nothing_is_written_after_it(
    hass: HomeAssistant,
) -> None:
    data = {"value": 1}
    entry = config_entry({})
    store = DelayedStore(hass, entry, data.copy, DELAY)
    store.schedule()

    await entry._async_process_on_unload(hass)

    assert await saved(hass) == {"value": 1}
    # A reloaded entry writes the same file, so a late change or save_now is ignored.
    with patch("custom_components.boreas_forecast.storage.async_call_later") as arm:
        data["value"] = 2
        store.schedule()
        await store.async_save_now()
    arm.assert_not_called()
    assert await saved(hass) == {"value": 1}


@pytest.mark.asyncio
async def test_shutdown_writes_the_snapshot_in_a_thread(hass: HomeAssistant) -> None:
    threads: dict[str, threading.Thread] = {}

    def data() -> dict[str, int]:
        threads["snapshot"] = threading.current_thread()
        return {"value": 1}

    store = DelayedStore(hass, config_entry({}), data, DELAY)
    prepare = Store._prepare_data

    def serialize(
        self: Store[dict[str, int]], data: dict[str, int]
    ) -> tuple[str, str | bytes]:
        threads["serialize"] = threading.current_thread()
        return prepare(self, data)

    with patch.object(Store, "_prepare_data", serialize):
        store.schedule()
        await async_write_stores(hass)
    assert threads["snapshot"] is threading.main_thread()
    assert threads["serialize"] is not threading.main_thread()
    assert await saved(hass) == {"value": 1}


@pytest.mark.asyncio
async def test_flush_waits_for_an_in_flight_write_before_unload_returns(
    hass: HomeAssistant,
) -> None:
    started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original_save = Store.async_save

    async def slow_save(self: Store[dict[str, int]], data: dict[str, int]) -> None:
        started.set()
        await release.wait()
        await original_save(self, data)
        finished.set()

    entry = config_entry({})
    store = DelayedStore(hass, entry, lambda: {"value": 9}, DELAY)
    with (
        patch("custom_components.boreas_forecast.storage.async_call_later") as arm,
        patch.object(Store, "async_save", slow_save),
    ):
        store.schedule()
        in_flight = hass.async_create_task(arm.call_args.args[2](dt_util.utcnow()))
        await started.wait()
        unload = hass.async_create_task(entry._async_process_on_unload(hass))
        await asyncio.sleep(0)
        assert not unload.done()
        release.set()
        await asyncio.gather(in_flight, unload)
    assert finished.is_set()
    assert await saved(hass) == {"value": 9}


@pytest.mark.asyncio
async def test_unload_flushes_changes_scheduled_during_in_flight_write_and_closes_on_cancel(
    hass: HomeAssistant,
) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    original_save = Store.async_save
    calls = 0

    async def slow_save(self: Store[dict[str, int]], data: dict[str, int]) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
        await original_save(self, data)

    data = {"value": 1}
    entry = config_entry({})
    store = DelayedStore(hass, entry, data.copy, DELAY)
    with (
        patch("custom_components.boreas_forecast.storage.async_call_later") as arm,
        patch.object(Store, "async_save", slow_save),
    ):
        store.schedule()
        in_flight = hass.async_create_task(arm.call_args.args[2](dt_util.utcnow()))
        await started.wait()
        # A new change arrives while the first write is still in flight.
        data["value"] = 2
        store.schedule()
        unload = hass.async_create_task(entry._async_process_on_unload(hass))
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(in_flight, unload)
    assert await saved(hass) == {"value": 2}

    # Even if unload is cancelled while waiting on the lock, the store closes.
    started2, release2 = asyncio.Event(), asyncio.Event()

    async def blocked_save(
        self: Store[dict[str, int]], payload: dict[str, int]
    ) -> None:
        started2.set()
        await release2.wait()
        await original_save(self, payload)

    entry2 = config_entry({})
    store2 = DelayedStore(hass, entry2, lambda: {"value": 7}, DELAY)
    with patch.object(Store, "async_save", blocked_save):
        in_flight2 = hass.async_create_task(store2.async_save_now())
        await started2.wait()
        unload2 = hass.async_create_task(store2._async_unload())
        await asyncio.sleep(0)
        unload2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await unload2
        release2.set()
        await in_flight2
    # After cancelled unload, no later save writes to disk.
    store2._snapshot = lambda: {"value": 99}
    await store2.async_save_now()
    assert await saved(hass) == {"value": 7}
