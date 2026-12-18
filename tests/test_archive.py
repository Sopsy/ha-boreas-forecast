"""Tests for backfilling past weather from the Open-Meteo archive."""

from datetime import UTC, datetime, timedelta, timezone
from math import copysign
from unittest.mock import Mock

import numpy as np
import pytest
from aiohttp import ClientError

from custom_components.boreas_forecast import archive
from custom_components.boreas_forecast.archive import async_read_weather, weather_rows
from custom_components.boreas_forecast.const import Weather
from custom_components.boreas_forecast.solar import sun_heights

LOCATION = (60.17, 24.94)
# Noon in Helsinki in mid-March, with the sun about 25° up.
NOON = datetime(2026, 3, 15, 10, tzinfo=UTC).timestamp()
HOURLY = {
    "time": [NOON, NOON + 3600, NOON + 7200, NOON + 14400],
    "temperature_2m": [1.0, 3.0, 5.0, 7.0],
    "wind_speed_10m": [2.0, 4.0, None, 6.0],
    "shortwave_radiation": [0.0, 400.0, 500.0, 600.0],
}
START = datetime(2024, 12, 19, 21, tzinfo=UTC)
END = datetime(2026, 12, 19, 21, tzinfo=UTC)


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
    assert height == pytest.approx(0.466, abs=0.001)
    # A clear sky gives 1098 * 0.466 * exp(-0.057 / 0.466) = 452.9 W/m² (Haurwitz).
    assert rows[NOON].sunshine == pytest.approx(400 / 452.9 * height, abs=0.001)
    # Clear skies at night stay dark (positive zero even with negative noise),
    # and brighter than clear stays clear.
    night = datetime(2026, 3, 15, 22, tzinfo=UTC).timestamp()
    dark = {
        "time": [night, night + 3600, NOON, NOON + 3600],
        "shortwave_radiation": [-5.0, -5.0, 0.0, 2000.0],
    }
    rows = weather_rows({"hourly": dark}, LOCATION, irradiance=False)
    assert rows[night] == Weather(None, 0.0, None)
    night_sun = rows[night].sunshine
    assert night_sun is not None
    assert copysign(1.0, night_sun) == 1.0
    assert rows[NOON].sunshine == pytest.approx(height, abs=0.001)
    # Missing radiation at night stays unknown (None), not 0.0.
    missing_night = {
        "time": [night, night + 3600],
        "temperature_2m": [1.0, 1.0],
        "shortwave_radiation": [None, None],
    }
    assert weather_rows({"hourly": missing_night}, LOCATION, irradiance=False) == {
        night: Weather(1.0, None, None)
    }


def test_malformed_responses_and_non_finite_numbers_give_nothing() -> None:
    assert weather_rows(None, LOCATION, irradiance=True) == {}
    assert weather_rows({"hourly": []}, LOCATION, irradiance=True) == {}
    assert weather_rows({"hourly": {"time": [NOON]}}, LOCATION, irradiance=True) == {}
    hours = {"time": ["noon", NOON + 3600]}
    assert weather_rows({"hourly": hours}, LOCATION, irradiance=True) == {}
    # Hours without any finite value are left out; infinity never crashes round().
    empty = {
        "time": [NOON, NOON + 3600],
        "temperature_2m": [None, True],
        "wind_speed_10m": [float("inf"), float("-inf")],
    }
    assert weather_rows({"hourly": empty}, LOCATION, irradiance=True) == {}


class Response:
    def __init__(
        self,
        data: object,
        error: Exception | None = None,
        *,
        status: int = 200,
        content_type: str = "application/json",
        json_error: Exception | None = None,
    ) -> None:
        self.data = data
        self.error = error
        self.status = status
        self.content_type = content_type
        self.json_error = json_error
        self.closed = False

    async def __aenter__(self) -> Response:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self.closed = True

    def raise_for_status(self) -> None:
        if self.error is not None:
            raise self.error

    async def json(self) -> object:
        if self.json_error is not None:
            raise self.json_error
        return self.data


class Session:
    def __init__(self, response: Response) -> None:
        self.response = response
        self.calls: list[tuple[str, dict[str, object]]] = []

    def get(self, url: str, params: dict[str, object]) -> Response:
        self.calls.append((url, params))
        return self.response


def home(monkeypatch: pytest.MonkeyPatch, response: Response) -> tuple[Mock, Session]:
    """Home Assistant in Helsinki, whose web session gives the response."""
    hass = Mock()
    hass.config.latitude, hass.config.longitude = 60.1699, 24.9384

    async def run(func, *args):
        return func(*args)

    hass.async_add_executor_job = run
    session = Session(response)
    monkeypatch.setattr(archive, "async_get_clientsession", lambda _hass: session)
    return hass, session


@pytest.mark.asyncio
async def test_reads_two_years_near_home_normalized_to_utc(monkeypatch) -> None:
    response = Response({"hourly": HOURLY})
    hass, session = home(monkeypatch, response)
    # Non-UTC timestamps whose local date differs from UTC date.
    tokyo = timezone(timedelta(hours=9))
    rows = await async_read_weather(
        hass, START.astimezone(tokyo), END.astimezone(tokyo), irradiance=True
    )

    assert response.closed
    assert rows == {
        NOON: Weather(2.0, 0.4, 3.0),
        NOON + 3600: Weather(4.0, 0.5, None),
    }
    ((url, params),) = session.calls
    assert url == "https://archive-api.open-meteo.com/v1/archive"
    # The home's location is rounded to about 10 km, and dates are UTC.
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


@pytest.mark.asyncio
async def test_failed_reads_and_answers_without_weather_give_none(
    monkeypatch, caplog
) -> None:
    error = ClientError("503 Service Unavailable")
    first = Response(None, error, status=503, content_type="text/plain")
    hass, session = home(monkeypatch, first)

    assert await async_read_weather(hass, START, END, irradiance=True) is None
    assert first.closed
    assert "Could not read past weather from Open-Meteo: 503" in caplog.text
    # A firewall's or proxy's own answer has no weather, so it is asked again.
    proxy = Response({"error": "blocked"})
    session.response = proxy
    assert await async_read_weather(hass, START, END, irradiance=True) is None
    assert proxy.closed
    assert caplog.records[-1].getMessage() == "Open-Meteo returned no past weather"
    # Open-Meteo returns its own errors with HTTP 400 and a JSON reason.
    reason = "Parameter 'start_date' is out of allowed range"
    bad_request = Response(
        {"error": True, "reason": reason},
        ClientError("400 Bad Request"),
        status=400,
    )
    session.response = bad_request
    assert await async_read_weather(hass, START, END, irradiance=True) is None
    assert bad_request.closed
    assert caplog.records[-1].getMessage() == (
        f"Open-Meteo returned no past weather: {reason}"
    )
    # HTTP 400 with JSON lacking an error reason falls through to raise_for_status.
    plain_400 = Response({"status": "bad"}, ClientError("400 Bad Request"), status=400)
    session.response = plain_400
    assert await async_read_weather(hass, START, END, irradiance=True) is None
    assert plain_400.closed
    assert "400 Bad Request" in caplog.text
    # Also when an HTTP 200 payload carries an error reason.
    ok_error = Response({"error": True, "reason": reason})
    session.response = ok_error
    assert await async_read_weather(hass, START, END, irradiance=True) is None
    assert caplog.records[-1].getMessage() == (
        f"Open-Meteo returned no past weather: {reason}"
    )
    # Timeouts (empty error string) and malformed JSON close cleanly.
    timeout = Response(None, json_error=TimeoutError())
    session.response = timeout
    assert await async_read_weather(hass, START, END, irradiance=True) is None
    assert timeout.closed
    assert "Could not read past weather from Open-Meteo: TimeoutError" in caplog.text
    invalid_json = Response(None, json_error=ValueError("invalid json"))
    session.response = invalid_json
    assert await async_read_weather(hass, START, END, irradiance=True) is None
    assert invalid_json.closed
    assert "invalid json" in caplog.text
    # HTTP 502 with application/json content-type and corrupt body falls through
    # to raise_for_status() instead of hiding the HTTP status.
    bad_gateway = Response(
        None,
        ClientError("502 Bad Gateway"),
        status=502,
        content_type="application/json",
        json_error=ValueError("not json"),
    )
    session.response = bad_gateway
    assert await async_read_weather(hass, START, END, irradiance=True) is None
    assert bad_gateway.closed
    assert "502 Bad Gateway" in caplog.text
