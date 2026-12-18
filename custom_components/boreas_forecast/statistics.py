"""Learn from the hourly long-term statistics Home Assistant already keeps."""

import logging
from collections.abc import Mapping
from datetime import datetime
from functools import partial
from math import isfinite
from typing import Any

import numpy as np
from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.statistics import statistics_during_period
from homeassistant.const import UnitOfEnergy, UnitOfPower, UnitOfTemperature
from homeassistant.core import HomeAssistant

from .const import WEATHER_HISTORY, BoreasSettings, EntityInput, Mode, Weather
from .meter import idle_kw
from .model import Row, sun_heights

_LOGGER = logging.getLogger(__name__)
_HOUR = 3600.0
# PV hours with the sun this high place the clear sky, at the share of hours
# that are clear.
_PV_HEIGHT = 0.2
_PV_CLEAR = 0.95
_PV_HOURS = 24
_UNITS: dict[str, str] = {
    "energy": UnitOfEnergy.KILO_WATT_HOUR,
    "power": UnitOfPower.KILO_WATT,
    "temperature": UnitOfTemperature.CELSIUS,
}


def _hourly(rows: object, kind: str, sign: float = 1.0) -> dict[float, float]:
    result: dict[float, float] = {}
    if not isinstance(rows, list):
        return result
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        start, value = row.get("start"), row.get(kind)
        if (
            isinstance(start, int | float)
            and isinstance(value, int | float)
            and isfinite(value)
        ):
            result[float(start)] = sign * float(value)
    return result


def _pv_scale(pv: Mapping[float, float], location: tuple[float, float]) -> float | None:
    """Sunshine per PV kW, where the clearest hours reach the sun's height.

    Under a clear sky, sunshine is the sine of the sun's elevation.
    """
    if not pv:
        return None
    starts, kw = np.array(list(pv.items())).T
    heights = sun_heights(starts + _HOUR / 2, location)
    use = (heights > _PV_HEIGHT) & (kw > 0.05)
    if np.count_nonzero(use) < _PV_HOURS:
        return None
    return 1 / float(np.quantile(kw[use] / heights[use], _PV_CLEAR))


def _share(value: float | None) -> float | None:
    return None if value is None else min(1.0, max(0.0, value))


def history_rows(
    statistics: Mapping[str, Any],
    settings: BoreasSettings,
    mode: Mode,
    weather: Mapping[float, Weather] | None = None,
    pv_scale: float | None = None,
    location: tuple[float, float] | None = None,
) -> list[Row]:
    """Turn hourly statistics into rows, skipping hours without the essentials.

    Sunshine comes from an irradiance sensor, then PV power, then the past
    weather, which also gives the wind and, without a sensor, temperature.
    PV power is scaled as the weather inputs learned it, or else so its
    clearest hours match a clear sky.
    """

    def series(key: EntityInput, kind: str, invert: bool = False) -> dict[float, float]:
        entity_id = settings.get(key)
        rows = statistics.get(entity_id) if entity_id else None
        return _hourly(rows, kind, -1.0 if invert else 1.0)

    past = weather or {}
    sensor = bool(settings.get("outdoor_temperature"))
    temperature = series("outdoor_temperature", "mean")
    irradiance = series("solar_irradiance", "mean")
    pv = series("pv_power", "mean", settings.get("invert_pv_power", False))
    if pv_scale is None and location is not None:
        pv_scale = _pv_scale(pv, location)
    if mode is Mode.HOUSEHOLD:
        invert = settings.get("invert_household_power", False)
        target = series("household_power", "mean", invert)
    else:
        target = series("heating_energy", "change")
    heat = series("heat_energy", "change")
    water = series("hot_water_energy", "change")
    fire = series("external_heat", "mean", settings.get("invert_external_heat", False))
    rows: list[Row] = []
    for start, kw in sorted(target.items()):
        space, hot_water = heat.get(start), water.get(start)
        known = past.get(start, Weather())
        temp = temperature.get(start) if sensor else known.temperature
        # A replaced meter can leave a large negative hour.
        if (
            temp is None
            or kw < 0
            or (mode is Mode.HEAT and (space is None or space < 0))
            or (hot_water is not None and hot_water < 0)
        ):
            continue
        sunshine = known.sunshine
        if (measured := irradiance.get(start)) is not None:
            sunshine = _share(measured / 1000)
        elif pv_scale is not None and (pv_kw := pv.get(start)) is not None:
            sunshine = _share(pv_kw * pv_scale)
        rows.append(
            Row(
                start,
                kw,
                temp,
                sunshine,
                known.wind,
                idle_kw(fire.get(start)),
                space,
                hot_water,
            )
        )
    return rows


async def async_read_history(
    hass: HomeAssistant,
    settings: BoreasSettings,
    mode: Mode,
    end: datetime,
    weather: Mapping[float, Weather] | None = None,
    pv_scale: float | None = None,
) -> list[Row] | None:
    """Read up to two years of hourly statistics, or None if that failed."""
    if "recorder" not in hass.config.components:
        return None
    keys: list[EntityInput] = [
        "outdoor_temperature",
        "external_heat",
        "solar_irradiance",
        "pv_power",
    ]
    if mode is Mode.HOUSEHOLD:
        keys.append("household_power")
    else:
        keys.extend(("heating_energy", "heat_energy", "hot_water_energy"))
    ids = {entity_id for key in keys if (entity_id := settings.get(key))}
    try:
        statistics = await get_instance(hass).async_add_executor_job(
            partial(
                statistics_during_period,
                hass,
                start_time=end - WEATHER_HISTORY,
                end_time=end,
                statistic_ids=ids,
                period="hour",
                units=_UNITS,
                types={"mean", "change"},
            )
        )
    except Exception:  # The recorder raises database errors of its own.
        _LOGGER.warning("Could not read long-term statistics", exc_info=True)
        return None
    location = hass.config.latitude, hass.config.longitude
    return history_rows(statistics, settings, mode, weather, pv_scale, location)
