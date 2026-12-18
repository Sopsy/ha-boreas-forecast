"""Keep the tests off the network, and share a Home Assistant instance."""

from collections.abc import AsyncIterator, Callable, Iterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import pytest_asyncio
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from custom_components.boreas_forecast import coordinator
from custom_components.boreas_forecast.const import Weather
from tests.common import ZONE

type Retries = list[tuple[timedelta, Callable[[datetime], None]]]


@pytest.fixture
def retries(monkeypatch: pytest.MonkeyPatch) -> Retries:
    """Imports scheduled to be tried again, with their delays."""
    scheduled: Retries = []

    def call_later(
        _hass: HomeAssistant, delay: timedelta, action: Callable[[datetime], None]
    ) -> Callable[[], None]:
        scheduled.append((delay, action))
        return lambda: None

    monkeypatch.setattr(coordinator, "async_call_later", call_later)
    return scheduled


@pytest.fixture
def helsinki() -> Iterator[None]:
    """Local days start at 22:00 UTC in winter and 21:00 UTC in summer."""
    previous_tz = dt_util.get_default_time_zone()
    dt_util.set_default_time_zone(ZONE)
    yield
    dt_util.set_default_time_zone(previous_tz)


@pytest.fixture(autouse=True)
def weather_archive(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, ...]]:
    """An empty weather archive; tests replace it to fill or fail it."""
    calls: list[tuple[object, ...]] = []

    async def read(*args: object, **kwargs: object) -> dict[float, Weather]:
        calls.append((*args, *kwargs.values()))
        return {}

    monkeypatch.setattr(coordinator, "async_read_weather", read)
    return calls


@pytest_asyncio.fixture
async def hass(tmp_path: Path) -> AsyncIterator[HomeAssistant]:
    """A bare Home Assistant, stopped after the test even when it fails.

    Modules that need more set up override this fixture and request it.
    """
    previous_tz = dt_util.get_default_time_zone()
    hass = HomeAssistant(str(tmp_path))
    try:
        yield hass
    finally:
        await hass.async_stop(force=True)
        dt_util.set_default_time_zone(previous_tz)
