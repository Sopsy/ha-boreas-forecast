"""Constants for Boreas Forecast."""

from collections.abc import Mapping
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Literal, NamedTuple, Required, TypedDict

DOMAIN = "boreas_forecast"
QUARTER = timedelta(minutes=15)
HOUR = timedelta(hours=1)
# Quarter-hours are kept this long, and hourly means for the whole history.
ROUTINE_HISTORY = timedelta(weeks=8)
WEATHER_HISTORY = timedelta(days=730)
# Energy reported after a longer pause, up to this, is spread evenly over it.
MAX_SPREAD = timedelta(hours=3)

type EntityInput = Literal[
    "weather",
    "outdoor_temperature",
    "heating_energy",
    "household_power",
    "heat_energy",
    "hot_water_energy",
    "external_heat",
    "solar_irradiance",
    "pv_power",
]
ENTITY_INPUTS: tuple[EntityInput, ...] = (
    "weather",
    "outdoor_temperature",
    "heating_energy",
    "household_power",
    "heat_energy",
    "hot_water_energy",
    "external_heat",
    "solar_irradiance",
    "pv_power",
)


class BoreasSettings(TypedDict, total=False):
    """The inputs and options saved in the config entry."""

    weather: Required[str]
    outdoor_temperature: str
    heating_energy: str
    household_power: str
    invert_household_power: bool
    heat_energy: str
    hot_water_energy: str
    external_heat: str
    invert_external_heat: bool
    solar_irradiance: str
    pv_power: str
    invert_pv_power: bool
    forecast_attribute: bool


class Weather(NamedTuple):
    """Outdoor °C, sunshine (0–1), and wind in m/s, any of which may be unknown."""

    temperature: float | None = None
    sunshine: float | None = None
    wind: float | None = None


class Mode(StrEnum):
    """What the heating model learns from."""

    # Whole-house power; heating is the part that follows the weather.
    HOUSEHOLD = "household"
    # A meter for the electricity used by heating.
    ELECTRICITY = "electricity"
    # Heat output and heating electricity meters, as many heat pumps provide.
    HEAT = "heat"


def quarter_start(at: datetime) -> datetime:
    """Round a timestamp down to its quarter-hour."""
    return at.replace(minute=at.minute // 15 * 15, second=0, microsecond=0)


def entry_mode(settings: Mapping[str, object]) -> Mode:
    """Pick the most direct measurement of heating that is configured."""
    if not settings.get("heating_energy"):
        return Mode.HOUSEHOLD
    return Mode.HEAT if settings.get("heat_energy") else Mode.ELECTRICITY
