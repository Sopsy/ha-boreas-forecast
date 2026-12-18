"""Constants for Boreas Forecast."""

from collections.abc import Mapping
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Literal, NamedTuple, Required, TypedDict, get_args

DOMAIN = "boreas_forecast"
QUARTER = timedelta(minutes=15)
HOUR = timedelta(hours=1)
# The same in seconds, for Unix timestamps, and a quarter in hours, for kWh.
QUARTER_SECONDS = QUARTER.total_seconds()
HOUR_SECONDS = HOUR.total_seconds()
DAY_SECONDS = 86400.0
QUARTER_HOURS = QUARTER / HOUR
# Recent weeks count most, so the routine and the fireplace habit follow the
# season.
RECENT_HALF_LIFE = 21 * DAY_SECONDS
# Irradiance of full sun on flat ground in W/m², and the sine of the sun's
# elevation below which it says little about the clouds or shines through no
# windows.
CLEAR_SKY_IRRADIANCE = 1000.0
LOW_SUN = 0.02
# Irradiance sensors report W/m², some with a plain 2.
IRRADIANCE_UNITS = ("W/m²", "W/m2")
# Quarter-hours are kept this long, and hourly means for the whole history.
ROUTINE_HISTORY = timedelta(weeks=8)
WEATHER_HISTORY = timedelta(days=730)
# Energy reported after a longer pause, up to this, is spread evenly over it.
MAX_SPREAD = timedelta(hours=3)
# Wind sensor m/s per forecast or archive m/s is clamped to this range.
WIND_SCALE_BOUNDS = (0.1, 3.0)

type EntityInput = Literal[
    "weather",
    "outdoor_temperature",
    "wind_speed",
    "heating_energy",
    "household_power",
    "heat_energy",
    "hot_water_energy",
    "external_heat",
    "solar_irradiance",
    "pv_power",
]
ENTITY_INPUTS: tuple[EntityInput, ...] = get_args(EntityInput.__value__)
# The cumulative energy meters.
METER_INPUTS: tuple[EntityInput, ...] = (
    "heating_energy",
    "heat_energy",
    "hot_water_energy",
)


class BoreasSettings(TypedDict, total=False):
    """The inputs and options saved in the config entry."""

    weather: Required[str]
    outdoor_temperature: str
    wind_speed: str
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
    # Resets the coldest hour seen, which the design heat load is taken at.
    design_temperature: float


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


class FireplacePlan(StrEnum):
    """How firings to come are expected, besides those planned for their day."""

    # The learned habit: how likely a firing is each day, and when.
    AUTO = "auto"
    # Every day at the usual time.
    DAILY = "daily"
    # None, so only the heat already in the heater is released.
    OFF = "off"


def quarter_start(at: datetime) -> datetime:
    """Round a timestamp down to its quarter-hour."""
    return at.replace(minute=at.minute // 15 * 15, second=0, microsecond=0)


def entry_mode(settings: Mapping[str, object]) -> Mode:
    """Pick the most direct measurement of heating that is configured."""
    if not settings.get("heating_energy"):
        return Mode.HOUSEHOLD
    return Mode.HEAT if settings.get("heat_energy") else Mode.ELECTRICITY
