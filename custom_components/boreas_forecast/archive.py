"""Backfill the past weather no sensor kept from the Open-Meteo archive."""

import asyncio
import logging
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime
from math import isfinite, isnan

import numpy as np
from aiohttp import ClientError
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .const import CLEAR_SKY_IRRADIANCE, HOUR_SECONDS, LOW_SUN, Weather
from .solar import sun_heights

_LOGGER = logging.getLogger(__name__)
_URL = "https://archive-api.open-meteo.com/v1/archive"
_TIMEOUT = 60
# About 10 km, finer than the archive's grid, so the home stays private.
ARCHIVE_DIGITS = 1
_VARIABLES = ("temperature_2m", "wind_speed_10m", "shortwave_radiation")

type Location = tuple[float, float]


def _numbers(values: object, size: int) -> np.ndarray:
    """Floats, NaN for non-numbers, or all NaN unless a list of the size."""
    if not isinstance(values, list) or len(values) != size:
        return np.full(size, np.nan)
    return np.array(
        [
            float(value)
            if (type(value) is float or type(value) is int) and isfinite(value)
            else np.nan
            for value in values
        ]
    )


def _clear_sky(height: np.ndarray) -> np.ndarray:
    """Irradiance on flat ground under a clear sky, in W/m² (Haurwitz)."""
    up = np.maximum(height, LOW_SUN)
    return np.asarray(1098 * up * np.exp(-0.057 / up))


def weather_rows(
    data: object, location: Location, irradiance: bool
) -> dict[float, Weather]:
    """Mean weather by hour start, from the archive's hourly values.

    Temperature and wind are given at each hour, so an hour is the mean of
    the two around it; radiation is already the mean of the hour before.
    With an irradiance sensor, sunshine is irradiance per 1000 W/m², as the
    sensor measures it; otherwise the clear-sky fraction times the sine of
    the sun's elevation, as the weather entity's cloud cover gives it.
    """
    hourly = data.get("hourly") if isinstance(data, Mapping) else None
    if not isinstance(hourly, Mapping) or not isinstance(
        times := hourly.get("time"), list
    ):
        return {}
    starts = _numbers(times, len(times))
    if len(starts) < 2:
        return {}
    temperature, wind, radiation = (
        _numbers(hourly.get(name), len(starts)) for name in _VARIABLES
    )
    begin, end = starts[:-1], starts[1:]
    contiguous = end - begin == HOUR_SECONDS
    temperature = (temperature[:-1] + temperature[1:]) / 2
    wind = (wind[:-1] + wind[1:]) / 2
    radiation = radiation[1:]
    if irradiance:
        sunshine = np.clip(radiation / CLEAR_SKY_IRRADIANCE, 0, 1)
    else:
        height = sun_heights(begin + HOUR_SECONDS / 2, location)
        clear = np.clip(radiation / _clear_sky(height), 0, 1)
        sunshine = np.where(
            height > LOW_SUN,
            clear * height,
            np.where(np.isnan(radiation), np.nan, 0.0),
        )
    rows: dict[float, Weather] = {}
    for start, temp, sun, breeze in zip(
        begin[contiguous].tolist(),
        temperature[contiguous].tolist(),
        sunshine[contiguous].tolist(),
        wind[contiguous].tolist(),
        strict=True,
    ):
        t = None if isnan(temp) else round(temp, 3)
        s = None if isnan(sun) else round(sun, 3)
        w = None if isnan(breeze) else round(breeze, 3)
        if t is not None or s is not None or w is not None:
            rows[start] = Weather(t, s, w)
    return rows


async def async_read_weather(
    hass: HomeAssistant, start: datetime, end: datetime, irradiance: bool
) -> dict[float, Weather] | None:
    """Read hourly past weather at home, or None if that failed."""
    location = hass.config.latitude, hass.config.longitude
    params: dict[str, str | float] = {
        "latitude": round(location[0], ARCHIVE_DIGITS),
        "longitude": round(location[1], ARCHIVE_DIGITS),
        "start_date": start.astimezone(UTC).date().isoformat(),
        "end_date": end.astimezone(UTC).date().isoformat(),
        "hourly": ",".join(_VARIABLES),
        "wind_speed_unit": "ms",
        "timeformat": "unixtime",
        "timezone": "GMT",
    }
    try:
        async with (
            asyncio.timeout(_TIMEOUT),
            async_get_clientsession(hass).get(_URL, params=params) as response,
        ):
            if response.status >= 400:
                reason = None
                if response.content_type == "application/json":
                    with suppress(ValueError, ClientError):
                        body = await response.json()
                        if isinstance(body, Mapping) and body.get("error"):
                            reason = body.get("reason")
                if reason:
                    _LOGGER.warning("Open-Meteo returned no past weather: %s", reason)
                    return None
                response.raise_for_status()
            data = await response.json()
    except (ClientError, TimeoutError, ValueError) as err:
        _LOGGER.warning(
            "Could not read past weather from Open-Meteo: %s",
            str(err) or type(err).__name__,
        )
        return None
    if not (
        rows := await hass.async_add_executor_job(
            weather_rows, data, location, irradiance
        )
    ):
        # Such as a filtering proxy's page, or an error Open-Meteo explains;
        # ask again later.
        reason = (
            data.get("reason")
            if isinstance(data, Mapping) and data.get("error")
            else None
        )
        _LOGGER.warning(
            "Open-Meteo returned no past weather%s", f": {reason}" if reason else ""
        )
        return None
    return rows
