"""Shared helpers for the Boreas Forecast tests."""

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import numpy as np
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_FINAL_WRITE
from homeassistant.core import HomeAssistant

from custom_components.boreas_forecast.const import DOMAIN, HOUR_SECONDS, Mode, Weather
from custom_components.boreas_forecast.coordinator import BoreasData
from custom_components.boreas_forecast.model import (
    HeatingForecast,
    HeatingProfile,
    ModelSummary,
    Row,
    Thermal,
)
from custom_components.boreas_forecast.spread import ForecastDeviation, ForecastErrors

ENTRY_ID = "boreas"
ZONE = ZoneInfo("Europe/Helsinki")
NOW = datetime(2026, 1, 20, 12, tzinfo=UTC)


class Constant:
    """The same weather at every time."""

    def __init__(
        self,
        temperature: float | None,
        sunshine: float | None = None,
        wind: float | None = None,
    ) -> None:
        self.weather = Weather(temperature, sunshine, wind)

    def __call__(self, _at: datetime) -> Weather:
        return self.weather

    def temperature(self, _at: datetime) -> float | None:
        return self.weather.temperature


def config_entry(data: Mapping[str, object]) -> ConfigEntry:
    """Build a config entry without adding it to Home Assistant."""
    return ConfigEntry(
        entry_id=ENTRY_ID,
        domain=DOMAIN,
        title="Boreas Forecast",
        source="user",
        data=data,
        options=None,
        unique_id=None,
        disabled_by=None,
        version=1,
        minor_version=1,
        discovery_keys=MappingProxyType({}),
        subentries_data=None,
    )


async def async_add_entry[T](
    hass: HomeAssistant, entry: ConfigEntry[T]
) -> ConfigEntry[T]:
    """Register a config entry without setting up its integration."""
    with patch.object(hass.config_entries, "async_setup", new_callable=AsyncMock):
        await hass.config_entries.async_add(entry)
    return entry


async def async_write_stores(hass: HomeAssistant) -> None:
    """Write delayed saves to disk, as Home Assistant does when it shuts down."""
    hass.bus.async_fire(EVENT_HOMEASSISTANT_FINAL_WRITE)
    await hass.async_block_till_done()


def temperatures(hours: int, seed: int = 3) -> np.ndarray:
    """Hourly winter-to-spring temperatures with weather swings and a daily cycle."""
    rng = np.random.default_rng(seed)
    days = hours // 24 + 1
    swing = np.zeros(days)
    noise = rng.normal(0, 3.5, days)
    for day in range(1, days):
        swing[day] = 0.8 * swing[day - 1] + noise[day]
    hour = np.arange(hours)
    values: np.ndarray = (
        -2
        + 8 * np.sin(2 * np.pi * hour / (24 * 365))
        + swing[hour // 24]
        + 3 * np.sin(2 * np.pi * (hour % 24 - 9) / 24)
    )
    return values


def _value(values: np.ndarray | None, i: int) -> float | None:
    return None if values is None else float(values[i])


def history(
    kw: np.ndarray,
    temps: np.ndarray,
    *,
    sun: np.ndarray | None = None,
    wind: np.ndarray | None = None,
    fire: np.ndarray | None = None,
    heat: np.ndarray | None = None,
    water: np.ndarray | None = None,
    end: datetime = NOW,
) -> list[Row]:
    """Hourly rows ending at end, as long-term statistics give them."""
    start = end - timedelta(hours=len(kw))
    return [
        Row(
            (start + timedelta(hours=i)).timestamp(),
            float(kw[i]),
            float(temps[i]),
            _value(sun, i),
            _value(wind, i),
            _value(fire, i),
            _value(heat, i),
            _value(water, i),
        )
        for i in range(len(kw))
    ]


def local_hours(rows: list[Row]) -> np.ndarray:
    """The local hour of day of each row."""
    return np.array([datetime.fromtimestamp(row.start, ZONE).hour for row in rows])


def profile(mode: Mode, rows: list[Row], now: datetime = NOW) -> HeatingProfile:
    """A profile that learned the rows: hours before eight weeks, quarters after."""
    learned = HeatingProfile(ZONE, mode)
    learned.merge(rows, now, HOUR_SECONDS)
    return learned


def boreas_data(
    forecast: HeatingForecast | None = None,
    *,
    now: datetime = NOW,
    power_kw: float | None = None,
    heat_kw: float | None = None,
    power_measured: bool = False,
    heat_measured: bool = False,
    measured_today: float | None = None,
    coverage: Mapping[str, int] | None = None,
    measured_cop: Mapping[int, float | None] | None = None,
    errors: ForecastErrors | None = None,
    deviation: ForecastDeviation | None = None,
    coldest: tuple[float, float] | None = None,
) -> BoreasData:
    """Coordinator data with nothing measured or read but what is given."""
    return BoreasData(
        forecast=HeatingForecast(
            {}, {}, {}, None, ModelSummary(Thermal(), None, None, 12, None, None)
        )
        if forecast is None
        else forecast,
        power_kw=power_kw,
        heat_kw=heat_kw,
        external_kw=None,
        bounds=(),
        now=now,
        measured_today=measured_today,
        coverage={} if coverage is None else coverage,
        measured_cop={} if measured_cop is None else measured_cop,
        errors=errors,
        deviation=deviation,
        coldest=coldest,
        statistics_read=False,
        past_weather_read=False,
        power_measured=power_measured,
        heat_measured=heat_measured,
    )


def remember_thermal(learned: HeatingProfile, thermal: Thermal) -> None:
    """Make a profile's next search start from thermal parameters it had before.

    Its key matches no day, so the search runs, and keeps them unless others
    are clearly better.
    """
    learned._fits.thermal = (0, 0), thermal
