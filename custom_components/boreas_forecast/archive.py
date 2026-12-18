"""Backfill the past weather no sensor kept from the Open-Meteo archive."""

import asyncio
import logging
from collections.abc import Mapping
from datetime import datetime

import numpy as np
from aiohttp import ClientError
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .const import Weather
from .model import sun_heights

_LOGGER = logging.getLogger(__name__)
_URL = "https://archive-api.open-meteo.com/v1/archive"
_TIMEOUT = 60
# About 10 km, finer than the archive's grid, so the home stays private.
_DIGITS = 1
_VARIABLES = ("temperature_2m", "wind_speed_10m", "shortwave_radiation")
_HOUR = 3600.0
# Below this sine of the elevation, irradiance says little about the clouds.
_LOW_SUN = 0.02

type Location = tuple[float, float]


def _numbers(values: object, size: int) -> np.ndarray | None:
    if not isinstance(values, list) or len(values) != size:
        return None
    return np.array(
        [
            float(value)
            if isinstance(value, int | float) and not isinstance(value, bool)
            else np.nan
            for value in values
        ]
    )


def _clear_sky(height: np.ndarray) -> np.ndarray:
    """Irradiance on flat ground under a clear sky, in W/m² (Haurwitz)."""
    up = np.maximum(height, _LOW_SUN)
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
    times = hourly.get("time") if isinstance(hourly, Mapping) else None
    if not isinstance(hourly, Mapping) or not isinstance(times, list):
        return {}
    starts = _numbers(times, len(times))
    columns = [_numbers(hourly.get(name), len(times)) for name in _VARIABLES]
    if starts is None or len(starts) < 2:
        return {}
    temperature, wind, radiation = (
        np.full(len(starts), np.nan) if column is None else column for column in columns
    )
    begin, end = starts[:-1], starts[1:]
    contiguous = end - begin == _HOUR
    temperature = (temperature[:-1] + temperature[1:]) / 2
    wind = (wind[:-1] + wind[1:]) / 2
    radiation = radiation[1:]
    if irradiance:
        sunshine = np.clip(radiation / 1000, 0, 1)
    else:
        height = sun_heights(begin + _HOUR / 2, location)
        clear = np.clip(radiation / _clear_sky(height), 0, 1)
        sunshine = np.where(height > _LOW_SUN, clear * height, 0.0 * radiation)
    rows: dict[float, Weather] = {}
    for start, *values in zip(
        begin[contiguous].tolist(),
        temperature[contiguous].tolist(),
        sunshine[contiguous].tolist(),
        wind[contiguous].tolist(),
        strict=True,
    ):
        weather = Weather(
            *(None if np.isnan(value) else round(value, 3) for value in values)
        )
        if weather != Weather():
            rows[start] = weather
    return rows


async def async_read_weather(
    hass: HomeAssistant, start: datetime, end: datetime, irradiance: bool
) -> dict[float, Weather] | None:
    """Read hourly past weather at home, or None if that failed."""
    location = hass.config.latitude, hass.config.longitude
    params: dict[str, str | float] = {
        "latitude": round(location[0], _DIGITS),
        "longitude": round(location[1], _DIGITS),
        "start_date": start.date().isoformat(),
        "end_date": end.date().isoformat(),
        "hourly": ",".join(_VARIABLES),
        "wind_speed_unit": "ms",
        "timeformat": "unixtime",
        "timezone": "GMT",
    }
    try:
        async with asyncio.timeout(_TIMEOUT):
            response = await async_get_clientsession(hass).get(_URL, params=params)
            response.raise_for_status()
            data = await response.json()
    except (ClientError, TimeoutError, ValueError) as err:
        _LOGGER.warning(
            "Could not read past weather from Open-Meteo: %s",
            str(err) or type(err).__name__,
        )
        return None
    return weather_rows(data, location, irradiance)
