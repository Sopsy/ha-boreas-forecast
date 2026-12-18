"""Keep the tests off the network."""

import pytest

from custom_components.boreas_forecast import coordinator
from custom_components.boreas_forecast.const import Weather


@pytest.fixture(autouse=True)
def weather_archive(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, ...]]:
    """An empty weather archive; tests replace it to fill or fail it."""
    calls: list[tuple[object, ...]] = []

    async def read(*args: object, **kwargs: object) -> dict[float, Weather]:
        calls.append((*args, *kwargs.values()))
        return {}

    monkeypatch.setattr(coordinator, "async_read_weather", read)
    return calls
