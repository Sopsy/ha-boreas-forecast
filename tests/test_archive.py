"""Tests for backfilling past weather from the Open-Meteo archive."""

from datetime import UTC, datetime
from unittest.mock import Mock

import numpy as np
import pytest
from aiohttp import ClientError

from custom_components.boreas_forecast import archive
from custom_components.boreas_forecast.archive import async_read_weather, weather_rows
from custom_components.boreas_forecast.const import Weather
from custom_components.boreas_forecast.model import sun_heights

LOCATION = (60.17, 24.94)
# Noon in Helsinki in mid-March, with the sun about 25° up.
NOON = datetime(2026, 3, 15, 10, tzinfo=UTC).timestamp()
HOURLY = {
    "time": [NOON, NOON + 3600, NOON + 7200, NOON + 14400],
    "temperature_2m": [1.0, 3.0, 5.0, 7.0],
    "wind_speed_10m": [2.0, 4.0, None, 6.0],
    "shortwave_radiation": [0.0, 400.0, 500.0, 600.0],
}


def test_hours_average_their_bounds_and_take_the_radiation_after_them() -> None:
    rows = weather_rows({"hourly": HOURLY}, LOCATION, irradiance=True)

    # The hour before a gap has no end, so it is left out.
    assert rows == {
        NOON: Weather(2.0, 0.4, 3.0),
        NOON + 3600: Weather(4.0, 0.5, None),
    }


def test_without_an_irradiance_sensor_sunshine_is_clear_sky_times_height() -> None:
    rows = weather_rows({"hourly": HOURLY}, LOCATION, irradiance=False)

    middle = np.array([NOON + 1800])
    height = float(sun_heights(middle, LOCATION)[0])
    clear = 400 / float(archive._clear_sky(np.array([height]))[0])
    assert 0.3 < height < 0.5
    assert rows[NOON].sunshine == pytest.approx(clear * height, abs=0.001)
    # Clear skies at night stay dark, and brighter than clear stays clear.
    night = datetime(2026, 3, 15, 22, tzinfo=UTC).timestamp()
    dark = {
        "time": [night, night + 3600, NOON, NOON + 3600],
        "shortwave_radiation": [5.0, 5.0, 0.0, 2000.0],
    }
    rows = weather_rows({"hourly": dark}, LOCATION, irradiance=False)
    assert rows[night] == Weather(None, 0.0, None)
    assert rows[NOON].sunshine == pytest.approx(height, abs=0.001)


def test_malformed_responses_give_nothing() -> None:
    assert weather_rows(None, LOCATION, irradiance=True) == {}
    assert weather_rows({"hourly": []}, LOCATION, irradiance=True) == {}
    assert weather_rows({"hourly": {"time": [NOON]}}, LOCATION, irradiance=True) == {}
    hours = {"time": ["noon", NOON + 3600]}
    assert weather_rows({"hourly": hours}, LOCATION, irradiance=True) == {}
    # Hours without any value are left out.
    empty = {"time": [NOON, NOON + 3600], "temperature_2m": [None, True]}
    assert weather_rows({"hourly": empty}, LOCATION, irradiance=True) == {}


class Response:
    def __init__(self, data: object, error: Exception | None = None) -> None:
        self.data = data
        self.error = error

    def raise_for_status(self) -> None:
        if self.error is not None:
            raise self.error

    async def json(self) -> object:
        return self.data


class Session:
    def __init__(self, response: Response) -> None:
        self.response = response
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def get(self, url: str, params: dict[str, object]) -> Response:
        self.calls.append((url, params))
        return self.response


@pytest.mark.asyncio
async def test_reads_two_years_near_home(monkeypatch, caplog) -> None:
    hass = Mock()
    hass.config.latitude, hass.config.longitude = 60.1699, 24.9384
    session = Session(Response({"hourly": HOURLY}))
    monkeypatch.setattr(archive, "async_get_clientsession", lambda _hass: session)
    start = datetime(2024, 12, 19, 21, tzinfo=UTC)
    end = datetime(2026, 12, 19, 21, tzinfo=UTC)

    rows = await async_read_weather(hass, start, end, irradiance=True)

    assert rows == {
        NOON: Weather(2.0, 0.4, 3.0),
        NOON + 3600: Weather(4.0, 0.5, None),
    }
    ((url, params),) = session.calls
    assert url == "https://archive-api.open-meteo.com/v1/archive"
    # The home's location is rounded to about 10 km.
    assert params == {
        "latitude": 60.2,
        "longitude": 24.9,
        "start_date": "2024-12-19",
        "end_date": "2026-12-19",
        "hourly": "temperature_2m,wind_speed_10m,shortwave_radiation",
        "wind_speed_unit": "ms",
        "timeformat": "unixtime",
        "timezone": "GMT",
    }

    session.response = Response(None, ClientError("503 Service Unavailable"))
    assert await async_read_weather(hass, start, end, irradiance=True) is None
    assert "Could not read past weather from Open-Meteo: 503" in caplog.text
