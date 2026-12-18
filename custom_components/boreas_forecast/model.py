"""Learn heating power from outdoor temperature, sunshine, wind, and external heat."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from functools import cache, lru_cache, partial
from itertools import count
from math import ceil, exp, inf, isnan
from operator import itemgetter
from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray

from .const import (
    QUARTER,
    ROUTINE_HISTORY,
    WEATHER_HISTORY,
    Mode,
    Weather,
    quarter_start,
)
from .heat_source import (
    HeatHistory,
    HeatRow,
    fit_heat,
    heat_features,
    heating_reduction,
    predict_burn,
)
from .spread import Bounds, spread_at

type Array = NDArray[np.float64]
type Mask = NDArray[np.bool_] | NDArray[np.intp] | slice


class Row(NamedTuple):
    """Mean values over a learned quarter-hour or hour."""

    # Start in Unix seconds, and heating electricity or household power in kW.
    start: float
    kw: float
    # Outdoor °C, sunshine (0–1), and wind in m/s.
    temperature: float | None = None
    sunshine: float | None = None
    wind: float | None = None
    # External heat, space heating output, and hot water output in kW.
    fire: float | None = None
    heat: float | None = None
    water: float | None = None

    def cleared(self, fields: Collection[str]) -> Row:
        """Forget the values measured with inputs that changed."""
        return Row._make(
            None if field in fields else value
            for field, value in zip(Row._fields, self, strict=True)
        )


_START, _KW, _TEMPERATURE, _SUNSHINE, _WIND, _FIRE, _HEAT, _WATER = range(8)
# Stored precision: 1 W, 0.1 °C, 0.1% sunshine, and 0.1 m/s.
_DIGITS = (None, 3, 1, 3, 1, 3, 3, 3)
_BY_START = itemgetter(0)
_QUARTER = QUARTER.total_seconds()
_HOUR = 3600.0
_DAY = 86400.0
_SLOTS = 96
_ROUTINE = ROUTINE_HISTORY.total_seconds()
_ROUTINE_HALF_LIFE = 21 * _DAY
_WEATHER = WEATHER_HISTORY.total_seconds()
_WEATHER_HALF_LIFE = 180 * _DAY
_HOLDOUT = 14 * _DAY
DEFAULT_BALANCE = 18.0
_COOLING_START = 22.0
_BALANCE_POINTS = tuple(8 + 0.5 * step for step in range(25))
# Time constants from light timber houses to heavy concrete ones, in hours.
# The best is then narrowed down to the hour between its neighbours.
_DELAYS = (0, 2, 4, 6, 9, 12, 18, 24, 36, 48, 72, 96, 120, 168)
_SEARCH_HOURS = 14 * 24
_HOLDOUT_HOURS = 48
_WEATHER_HOURS = 8
# A new balance point and delay must explain the history this much better.
_THERMAL_MARGIN = 0.01
# Choices this close are ties the history cannot settle; the one nearest the
# default wins.
_THERMAL_TIE = 0.001
# The recent weeks reject a choice only when the default forecasts them this
# much better, as weeks of mild weather or noisy household power often favour
# either by chance.
_VALIDATION_MARGIN = 0.05
# Hours warmer and colder than a balance point before the history can place it.
_BALANCE_HOURS = 24
# Smoothing bridges gaps in hourly temperatures up to this, and restarts after.
_RESTART_GAP = 24 * _HOUR
# Windows facing east, south, and west; one between them gets some of both.
SOLAR_FACADES = ("east", "south", "west")
_FACADES = np.radians([90.0, 180.0, 270.0])
# Sun elevations in degrees where the gain through each facade's windows is
# learned, linear between them, as trees and buildings shade the low sun and
# eaves the high sun.
SOLAR_ELEVATIONS = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0)
_WINDOW = 7
_WINDOWS = range(_WINDOW, _WINDOW + len(_FACADES) * len(SOLAR_ELEVATIONS))
# Sun on the roof and walls warms their mass, which passes the heat to the
# rooms hours later, while sun through windows warms them at once.
SOLAR_SURFACES = ("roof", *SOLAR_FACADES)
_STORES = slice(_WINDOWS.stop, _WINDOWS.stop + len(SOLAR_SURFACES))
# Mean hours that sun heat takes to reach the rooms, from a light facade to a
# dark concrete one, where none learns no stored sun heat. The best is then
# narrowed down to the hour between its neighbours.
_SUN_DELAYS = (0, 2, 4, 6, 9, 12, 18, 24, 36, 48)
# Assumed while the balance point and delay are searched, so stored sun heat
# is not taken for a slower house.
_SUN_DELAY = 12
# Hours of sunshine the history needs before stored sun heat is learned.
_SUN_HOURS = 100
# Features: immediate and delayed heating, cooling, sunshine while heating and
# while cooling, wind while heating, the falling COP of a heat pump in the cold,
# sunshine through windows while heating by facade and sun elevation, and sun
# heat released later through the roof and walls while heating.
# Immediate heating is barely shrunk, so the terms that resemble it only take
# what it cannot explain.
_RIDGE = np.array(
    [
        0.01,
        8.0,
        8.0,
        4.0,
        4.0,
        4.0,
        8.0,
        *[0.1] * len(_WINDOWS),
        *[0.1] * len(SOLAR_SURFACES),
    ]
)
_DELAYED, _WIND_TERM, _COLD = 1, 5, 6
# Each facade's gains are also pulled towards those at the neighbouring
# elevations, so elevations the history lacks follow the nearest it has.
_SMOOTHING = 1.0
# Tens of kelvins below the balance point where the falling COP starts to show.
# Starting it nearer lets the curve blur where heating starts, and further
# leaves too little of the curve to learn.
_COLD_START = 1.0
# Colder or windier weather never reduces heating, and sun never adds to it.
_NON_NEGATIVE = (0, 1, 5, 6)
_NON_POSITIVE = (*_WINDOWS, *range(_STORES.start, _STORES.stop))
# Learned only within the temperatures seen: cooling and sunshine.
_CLAMPED = [2, 3, 4, *_NON_POSITIVE]
_SUN_SCALE = 0.3
# Solar gain offsets heating fully once it is 3 K below the balance point.
_SUN_GATE = 0.3
_WIND_SCALE = 5.0
# Below this sine of the elevation, the sun is too low to shine through windows.
_LOW_SUN = 0.02
# 2000-01-01 12:00 UTC, the epoch of the solar position formulas.
_J2000 = 946728000.0
_COP_BAND = 2.0
_COP_HOURS = 8
# Recent hours count most, so the COP follows changes such as a new heat curve.
# Within a band only: bands without recent hours keep their older ones.
_COP_HALF_LIFE = 7 * _DAY
# Hours of data the line through all bands is worth in each band, so a band
# follows its own hours from the first one.
_COP_PRIOR = 1.0
_REVISIONS = count()


class WeatherLookup(Protocol):
    """The weather at a time, and its temperature alone, which is cheaper."""

    def __call__(self, at: datetime, /) -> Weather:
        """Return the weather at a time."""

    def temperature(self, at: datetime, /) -> float | None:
        """Return the outdoor temperature at a time."""


type PowerForecast = dict[datetime, float]
# Sine of the sun's elevation, and its azimuth in radians east of north.
type SunPosition = tuple[Array, Array]


class WeatherResponse(NamedTuple):
    """Coefficients per feature, and the temperature range they were learned in."""

    coefficients: tuple[float, ...]
    minimum: float
    maximum: float
    # Mean wind in heating weather, used where the wind is unknown.
    wind: float | None = None


@dataclass(frozen=True, slots=True)
class Thermal:
    """Where heating starts and how slowly the house follows outdoor temperature.

    The delay is the time constant of the delayed part of heating, and the sun
    delay the mean hours that sun on the roof and walls takes to reach the rooms.
    """

    balance: float = DEFAULT_BALANCE
    delay: int = 0
    sun_delay: int = 0
    learned: bool = False
    validated: bool = False
    # Whether the history has enough hours on both sides of the balance point
    # to place it; otherwise the default is used.
    balance_learned: bool = False
    # Whether it was instead found where heat output would fade to nothing.
    balance_estimated: bool = False


@dataclass(frozen=True, slots=True)
class CopCurve:
    """Learned heat pump COP by outdoor temperature."""

    points: tuple[tuple[float, float], ...]
    # COP lost per kelvin below the coldest band.
    slope: float

    def at(self, temperature: float) -> float:
        """Interpolate between bands, extend into the cold, and never go below 1."""
        temps = [point[0] for point in self.points]
        cops = [point[1] for point in self.points]
        if temperature <= temps[0]:
            cop = cops[0] - self.slope * (temps[0] - temperature)
        else:
            cop = float(np.interp(temperature, temps, cops))
        return max(1.0, cop)


@dataclass(frozen=True, slots=True)
class ModelSummary:
    """Learned building and heating parameters for the model sensors."""

    thermal: Thermal
    # Heat (or electricity) per kelvin below the balance point in calm weather,
    # in W/K.
    immediate_w_per_k: float | None
    delayed_w_per_k: float | None
    days: int
    cop: CopCurve | None
    water_cop: CopCurve | None
    # Added per kelvin by the mean wind of heating weather and, for heating
    # electricity, by the COP falling in the cold, over the heating season.
    wind_w_per_k: float = 0.0
    cold_w_per_k: float = 0.0
    mean_wind: float | None = None
    # kW the sun saves through each of SOLAR_FACADES at each of
    # SOLAR_ELEVATIONS, in full sun on that wall.
    solar_gains: tuple[tuple[float, ...], ...] = ()
    # kW saved by full sun on each of SOLAR_SURFACES, released after the sun
    # delay: an hour of it saves that many kWh over the following hours.
    stored_gains: tuple[float, ...] = ()

    @property
    def w_per_k(self) -> float | None:
        """Heating per kelvin below the balance point, in the usual weather."""
        if self.immediate_w_per_k is None:
            return None
        return (
            self.immediate_w_per_k
            + (self.delayed_w_per_k or 0.0)
            + self.wind_w_per_k
            + self.cold_w_per_k
        )

    @property
    def delayed_share(self) -> float | None:
        """The part of heating that follows the smoothed temperature."""
        total = self.w_per_k
        if not total or total <= 0 or self.delayed_w_per_k is None:
            return None
        return self.delayed_w_per_k / total

    @property
    def average_lag(self) -> float | None:
        """Hours heating lags the outdoor temperature on average."""
        share = self.delayed_share
        return None if share is None else share * self.thermal.delay


@dataclass(frozen=True, slots=True)
class HeatingForecast:
    """Quarter-hour heating electricity, heat demand, and external heat in kW."""

    power: PowerForecast
    heat: PowerForecast
    external: PowerForecast
    temperature: float | None
    summary: ModelSummary


def watts(kw: float) -> float:
    """Round kW to the published 0.1 W."""
    return round(kw * 1000, 1) + 0.0


def forecast_rows(
    power: PowerForecast,
    zone: tzinfo,
    bounds: Bounds | None = None,
    other: Mapping[str, PowerForecast] | None = None,
) -> list[dict[str, str | float | None]]:
    """Publish quarters as local timestamps with watts.

    With bounds, rows also get the 10th and 90th percentile, null until known.
    Other forecasts are added under their keys where they cover the quarter.
    """
    rows: list[dict[str, str | float | None]] = []
    for lead, (start, kw) in enumerate(power.items()):
        row: dict[str, str | float | None] = {
            "datetime": start.astimezone(zone).isoformat(),
            "watts": watts(kw),
        }
        if bounds is not None:
            spread = spread_at(bounds, lead, kw) or (None, None)
            row["p10"], row["p90"] = (
                None if error is None else watts(max(0.0, kw + error))
                for error in spread
            )
        for key, forecast in (other or {}).items():
            if (other_kw := forecast.get(start)) is not None:
                row[key] = watts(other_kw)
        rows.append(row)
    return rows


def _rounded(row: Sequence[float | None]) -> Row:
    return Row._make(
        value if digits is None or value is None else round(value, digits)
        for value, digits in zip(row, _DIGITS, strict=True)
    )


def _filled(row: Row, other: Row) -> Row:
    """Fill the unknown values of a row from another."""
    return Row._make(
        theirs if mine is None else mine
        for mine, theirs in zip(row, other, strict=True)
    )


def _array(rows: Sequence[Row]) -> Array:
    return np.array(rows, dtype=np.float64).reshape(-1, len(Row._fields))


def _rows(array: Array) -> list[Row]:
    return [
        Row._make(None if isnan(value) else value for value in values)
        for values in array.tolist()
    ]


def _hourly(quarters: Array) -> Array:
    """Average hours with three quarters; values need three readings, fire one."""
    hours, index, counts = np.unique(
        quarters[:, _START] // _HOUR, return_inverse=True, return_counts=True
    )
    known = np.isfinite(quarters)
    totals = np.zeros((len(hours), quarters.shape[1]))
    readings = np.zeros_like(totals)
    np.add.at(totals, index, np.where(known, quarters, 0.0))
    np.add.at(readings, index, known)
    needed = np.full(quarters.shape[1], 3.0)
    # Any burning quarter marks the hour, so it is kept out of the weather fit.
    needed[_FIRE] = 1
    means = np.where(readings >= needed, totals / np.maximum(readings, 1), np.nan)
    means[:, _START] = hours * _HOUR
    return means[counts >= 3]


def _burning(hours: Array) -> NDArray[np.bool_]:
    """Hours with external heat, or right after it, while heating still reacts."""
    starts = hours[:, _START]
    burning = hours[:, _FIRE] > 0
    after = np.zeros_like(burning)
    after[1:] = burning[:-1] & (np.diff(starts) == _HOUR)
    return burning | after


def _smooth(starts: Array, temperatures: Array, delay: int) -> tuple[Array, Array]:
    """Exponentially smooth hourly temperatures, restarting after long gaps.

    Shorter gaps are bridged along a straight line between the readings.
    Returns the smoothed temperature and the hours since the restart, with
    NaN where the temperature is unknown.
    """
    keep = exp(-1 / delay) if delay else 0.0
    smooth = np.full(len(starts), np.nan)
    since = np.zeros(len(starts))
    value = begin = previous = last = -inf
    for i, (start, temperature) in enumerate(
        zip(starts.tolist(), temperatures.tolist(), strict=True)
    ):
        if isnan(temperature):
            continue
        gap = start - previous
        if gap > _RESTART_GAP:
            value, begin = temperature, start
        elif gap > _HOUR and keep:
            steps = round(gap / _HOUR)
            for step in range(1, steps + 1):
                between = last + (temperature - last) * step / steps
                value = between + (value - between) * keep
        else:
            value = temperature + (value - temperature) * keep ** (gap / _HOUR)
        previous, last = start, temperature
        smooth[i] = value
        since[i] = (start - begin) / _HOUR
    return smooth, since


def _sun_position(times: Array, location: tuple[float, float]) -> SunPosition:
    """Where the sun is at Unix times, from the almanac's formulas."""
    latitude, longitude = np.radians(location)
    days = (times - _J2000) / _DAY
    anomaly = np.radians(357.528 + 0.9856003 * days)
    ecliptic = np.radians(
        280.460
        + 0.9856474 * days
        + 1.915 * np.sin(anomaly)
        + 0.020 * np.sin(2 * anomaly)
    )
    obliquity = np.radians(23.439 - 4e-7 * days)
    declination = np.arcsin(np.sin(obliquity) * np.sin(ecliptic))
    ascension = np.arctan2(np.cos(obliquity) * np.sin(ecliptic), np.cos(ecliptic))
    sidereal = np.radians(280.46061837 + 360.98564736629 * days)
    hour_angle = sidereal + longitude - ascension
    height: Array = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(
        declination
    ) * np.cos(hour_angle)
    azimuth: Array = np.pi + np.arctan2(
        np.sin(hour_angle),
        np.cos(hour_angle) * np.sin(latitude) - np.tan(declination) * np.cos(latitude),
    )
    return height, azimuth


def sun_heights(times: Array, location: tuple[float, float]) -> Array:
    """Sine of the sun's elevation at Unix times."""
    return _sun_position(times, location)[0]


def _elevation_shares(height: Array) -> Array:
    """How much each of SOLAR_ELEVATIONS stands for the sun's, linear between."""
    degrees = np.degrees(np.arcsin(np.clip(height, -1, 1)))
    knots = np.eye(len(SOLAR_ELEVATIONS))
    return np.column_stack(
        [np.interp(degrees, SOLAR_ELEVATIONS, knot) for knot in knots]
    )


def _walls(sunshine: Array, sun: SunPosition | None) -> Array:
    """Sunshine on walls facing east, south, and west, per full sun overhead.

    Low winter sun gives walls more than the flat ground the sunshine
    describes, once the longer path through the air is accounted for.
    """
    if sun is None:
        return np.zeros((len(sunshine), len(_FACADES)))
    height, azimuth = sun
    up = height > _LOW_SUN
    clear = np.minimum(1, sunshine / np.where(up, height, 1.0))
    beam = 0.7 ** (1 / np.maximum(height, _LOW_SUN)) ** 0.678
    facing = clear * beam * np.sqrt(1 - np.minimum(1, height**2))
    walls = facing[:, None] * np.maximum(0, np.cos(azimuth[:, None] - _FACADES))
    return np.where(up[:, None], walls, 0.0 * sunshine[:, None])


def _windows(sunshine: Array, sun: SunPosition | None) -> Array:
    """Sunshine on walls facing east, south, and west, by the sun's elevation.

    Each column is a facade at one of SOLAR_ELEVATIONS.
    """
    size = len(_FACADES) * len(SOLAR_ELEVATIONS)
    if sun is None:
        return np.zeros((len(sunshine), size))
    shares = _elevation_shares(sun[0])
    return (_walls(sunshine, sun)[:, :, None] * shares[:, None, :]).reshape(-1, size)


def _surfaces(sunshine: Array, sun: SunPosition | None) -> Array:
    """Sunshine on each of SOLAR_SURFACES: the roof gets the flat ground's."""
    return np.column_stack([sunshine, _walls(sunshine, sun)])


def _released(starts: Array, sunshine: Array, delay: int, step: float) -> Array:
    """Sun heat that the roof and walls release a mean of delay hours later.

    It passes two exponential stages in a row, as through a heavy wall: little
    arrives at once, most hours later, and the rest fades over a day or more.
    Takes rows every step seconds, with gaps and NaN where unknown; each
    release is the mean of the known sunshine it weighs, and unknown where
    that is less than half of it.
    """
    surfaces = sunshine.shape[1]
    if not len(starts):
        return np.empty((0, surfaces))
    index = np.rint((starts - starts[0]) / step).astype(np.int64)
    size = int(index[-1]) + 1
    keep = exp(-2 * step / (delay * _HOUR))
    lags = np.arange(min(size, ceil(5 * delay * _HOUR / step) + 1))
    kernel = (1 - keep) ** 2 * (lags + 1) * keep**lags
    known = np.isfinite(sunshine)
    grid = np.zeros((size, 2 * surfaces))
    grid[index, :surfaces] = np.where(known, sunshine, 0.0)
    grid[index, surfaces:] = known
    # Convolved through the frequencies, as the history is long.
    length = 1 << (size + len(kernel)).bit_length()
    spectrum = np.fft.rfft(grid, length, axis=0) * np.fft.rfft(kernel, length)[:, None]
    weighed = np.fft.irfft(spectrum, length, axis=0)[index]
    totals, weights = weighed[:, :surfaces], weighed[:, surfaces:]
    enough = weights >= 0.5 * kernel.sum()
    return np.where(enough, totals / np.where(enough, weights, 1.0), np.nan)


def _design(
    temperature: Array,
    smooth: Array,
    sunshine: Array,
    wind: Array,
    sun: SunPosition | None,
    balance: float,
    delayed: bool,
    curved: bool,
    stored: Array | None = None,
    windows: Array | None = None,
) -> Array:
    """Features in the order of _RIDGE, NaN where sunshine or wind is unknown.

    Stored is the sun heat the roof and walls release, from _released, and
    windows the sunshine on them from _windows, if already known.
    """
    heating = np.maximum(0, balance - temperature) / 10
    cooling = np.maximum(0, temperature - _COOLING_START) / 10
    shine = sunshine / _SUN_SCALE
    gate = np.minimum(1, heating / _SUN_GATE)
    zeros = np.zeros_like(heating)
    return np.column_stack(
        [
            heating,
            _delayed(smooth, balance) if delayed else zeros,
            cooling,
            shine * gate,
            shine * np.minimum(1, cooling / _SUN_GATE),
            heating * wind / _WIND_SCALE,
            # Electricity per heat rises as a heat pump's COP falls in the cold.
            _cold(heating) if curved else zeros,
            (_windows(sunshine, sun) if windows is None else windows)
            / _SUN_SCALE
            * gate[:, None],
            _stored(stored, temperature, balance),
        ]
    )


def _delayed(smooth: Array, balance: float) -> Array:
    return np.maximum(0, balance - smooth) / 10


def _stored(stored: Array | None, temperature: Array, balance: float) -> Array:
    """Released sun heat offsets heating while the house needs it then."""
    if stored is None:
        return np.zeros((len(temperature), len(SOLAR_SURFACES)))
    gate = np.minimum(1, np.maximum(0, balance - temperature) / 10 / _SUN_GATE)
    return stored / _SUN_SCALE * gate[:, None]


def _cold(heating: Array) -> Array:
    """Extra electricity as the COP falls, from _COLD_START below the balance point.

    Heating just below the balance point stays a straight line, so the kink
    where heating starts still places the balance point.
    """
    return heating * np.maximum(0, heating - _COLD_START)


def _cold_beyond(seen: Array, heating: Array) -> Array:
    """The cold feature continued along its tangent beyond the heating seen."""
    slope = np.where(seen > _COLD_START, 2 * seen - _COLD_START, 0.0)
    return _cold(seen) + slope * (heating - seen)


def _mean_wind(rows: Array) -> float | None:
    """Mean wind in heating weather, which stands in where it is unknown."""
    wind = rows[:, _WIND]
    known = np.isfinite(wind) & (rows[:, _TEMPERATURE] < DEFAULT_BALANCE)
    return float(wind[known].mean()) if known.any() else None


def _heating_degrees(hours: Array, stamp: float, balance: float) -> float:
    """Mean kelvins below the balance point, weighted by the heating they need."""
    degrees = np.maximum(0, balance - hours[:, _TEMPERATURE])
    weights = 2 ** ((hours[:, _START] - stamp) / _WEATHER_HALF_LIFE) * degrees
    total = float(weights.sum())
    return float(weights @ degrees) / total if total > 0 else 0.0


def _with_wind(rows: Array, wind: float | None) -> Array:
    """Fill unknown wind, so history without it learns the same response."""
    if wind is None or not np.isnan(rows[:, _WIND]).any():
        return rows
    rows = rows.copy()
    rows[:, _WIND] = np.where(np.isnan(rows[:, _WIND]), wind, rows[:, _WIND])
    return rows


class _Groups:
    """Weighted means within groups, so only changes within a group are learned."""

    def __init__(self, groups: NDArray[np.int64], weights: Array) -> None:
        self.groups = groups
        self.weights = weights
        self.scale = np.sqrt(weights)
        self.size = int(groups.max()) + 1 if len(groups) else 0

    def centered(self, values: Array) -> Array:
        """Scaled changes from the group means, zero where unknown."""
        if values.ndim == 2:
            return self._centered_columns(values)
        valid = np.isfinite(values)
        known = self.groups[valid]
        weights = self.weights[valid]
        counts = np.bincount(known, weights=weights, minlength=self.size)
        sums = np.bincount(known, weights=weights * values[valid], minlength=self.size)
        result = np.zeros_like(values)
        result[valid] = (values[valid] - sums[known] / counts[known]) * self.scale[
            valid
        ]
        return result

    def _centered_columns(self, columns: Array) -> Array:
        """Each column centered at once, as one count over all of them."""
        width = columns.shape[1]
        valid = np.isfinite(columns)
        known = np.where(valid, columns, 0.0)
        weights = np.where(valid, self.weights[:, None], 0.0)
        keys = (self.groups[:, None] * width + np.arange(width)).ravel()
        size = self.size * width
        counts = np.bincount(keys, weights.ravel(), size)
        sums = np.bincount(keys, (weights * known).ravel(), size)
        means = np.divide(sums, counts, out=np.zeros(size), where=counts > 0)
        changes = known - means.reshape(self.size, width)[self.groups]
        return np.where(valid, changes * self.scale[:, None], 0.0)

    def level(self, values: Array) -> float:
        """The weighted mean of the known values, as if over all weights."""
        valid = np.isfinite(values)
        if not valid.any():
            return 0.0
        mean = np.average(values[valid], weights=self.weights[valid])
        return float(mean * np.sqrt(self.weights.sum()))


def _penalty() -> Array:
    """The ridge, and the smoothing of window gains across elevations."""
    penalty = np.diag(_RIDGE)
    knots = len(SOLAR_ELEVATIONS)
    for first in range(_WINDOW, _WINDOWS.stop, knots):
        for low in range(first, first + knots - 1):
            step = np.zeros(len(_RIDGE))
            step[low], step[low + 1] = -1.0, 1.0
            penalty += _SMOOTHING * np.outer(step, step)
    return penalty


_PENALTY = _penalty()


def _solve(gram: Array, moments: Array, active: NDArray[np.bool_]) -> Array:
    """Shrink weakly supported coefficients, and keep the signs physical.

    Takes the design's products with itself and with the target.
    """
    active = active.copy()
    while True:
        columns = np.flatnonzero(active)
        coefficients = np.zeros(len(active))
        block = np.ix_(columns, columns)
        coefficients[columns] = np.linalg.solve(
            gram[block] + _PENALTY[block], moments[columns]
        )
        wrong = [i for i in _NON_NEGATIVE if active[i] and coefficients[i] < 0]
        wrong += [i for i in _NON_POSITIVE if active[i] and coefficients[i] > 0]
        if not wrong:
            return coefficients
        active[max(wrong, key=lambda i: abs(coefficients[i]))] = False


class _Problem:
    """Weighted least squares on the changes within groups of hours.

    With a level, the groups' own means must also average to the history's,
    so the features explain its level, not only the changes.
    """

    def __init__(
        self,
        groups: NDArray[np.int64],
        weights: Array,
        hours: Array,
        target: int,
        smooth: Callable[[int], Array],
        released: Callable[[int], Array],
        sun: SunPosition | None,
        curved: bool,
        level: bool = False,
    ) -> None:
        self._groups = _Groups(groups, weights)
        self._level = level
        self._target = self._column(hours[:, target])
        self._hours = hours
        self._smooth = smooth
        self._released = released
        self._sun = sun
        # The same for every balance point, unlike the gate it passes.
        self._window_sun = _windows(hours[:, _SUNSHINE], sun)
        self._curved = curved
        # The columns of the last balance point without the delayed and stored
        # ones, and their products, as searches try every delay.
        self._columns: tuple[float, Array, Array, Array] | None = None
        # The stored columns of the last balance point and sun delay, and their
        # products with those columns and with the target.
        self._stores: tuple[tuple[float, int], Array, Array, Array] | None = None

    def _column(self, values: Array) -> Array:
        centered = self._groups.centered(values)
        if not self._level:
            return centered
        return np.append(centered, self._groups.level(values))

    def _matrix(self, columns: Array) -> Array:
        """_column of each column at once."""
        centered = self._groups.centered(columns)
        if not self._level:
            return centered
        levels = [self._groups.level(column) for column in columns.T]
        return np.vstack([centered, levels])

    def _base(self, balance: float) -> tuple[Array, Array, Array]:
        if self._columns is None or self._columns[0] != balance:
            hours = self._hours
            temperature = hours[:, _TEMPERATURE]
            raw = _design(
                temperature,
                temperature,
                hours[:, _SUNSHINE],
                hours[:, _WIND],
                self._sun,
                balance,
                delayed=False,
                curved=self._curved,
                windows=self._window_sun,
            )
            design = self._matrix(raw)
            self._columns = (
                balance,
                design,
                design.T @ design,
                design.T @ self._target,
            )
        return self._columns[1:]

    def _delayed(self, balance: float, delay: int) -> Array:
        return self._column(_delayed(self._smooth(delay), balance))

    def _stored(self, balance: float, sun_delay: int) -> tuple[Array, Array, Array]:
        if self._stores is None or self._stores[0] != (balance, sun_delay):
            design = self._base(balance)[0]
            raw = _stored(
                self._released(sun_delay), self._hours[:, _TEMPERATURE], balance
            )
            columns = self._matrix(raw)
            products = design.T @ columns
            products[_STORES] = columns.T @ columns
            self._stores = (
                (balance, sun_delay),
                columns,
                products,
                columns.T @ self._target,
            )
        return self._stores[1:]

    def _design(self, balance: float, delay: int, sun_delay: int) -> Array:
        design = self._base(balance)[0].copy()
        if delay:
            design[:, _DELAYED] = self._delayed(balance, delay)
        if sun_delay:
            design[:, _STORES] = self._stored(balance, sun_delay)[0]
        return design

    def _normal(
        self, balance: float, delay: int, sun_delay: int
    ) -> tuple[Array, Array]:
        """The design's products with itself and with the target."""
        design, gram, moments = self._base(balance)
        if not delay and not sun_delay:
            return gram, moments
        gram, moments = gram.copy(), moments.copy()
        if sun_delay:
            stored, products, toward = self._stored(balance, sun_delay)
            gram[:, _STORES] = products
            gram[_STORES, :] = products.T
            moments[_STORES] = toward
        if delay:
            column = self._delayed(balance, delay)
            products = design.T @ column
            products[_DELAYED] = column @ column
            if sun_delay:
                products[_STORES] = stored.T @ column
            gram[_DELAYED, :] = gram[:, _DELAYED] = products
            moments[_DELAYED] = column @ self._target
        return gram, moments

    def _active(self, delay: int, sun_delay: int) -> NDArray[np.bool_]:
        active = np.ones(len(_RIDGE), dtype=bool)
        active[_DELAYED] = delay > 0
        active[_COLD] = self._curved
        active[_WINDOWS] = self._sun is not None
        # Without the sun's position, only the roof's sunshine is known.
        active[_STORES] = sun_delay > 0 and self._sun is not None
        active[_STORES.start] = sun_delay > 0
        return active

    def fit(self, balance: float, delay: int, sun_delay: int = 0) -> Array:
        return _solve(
            *self._normal(balance, delay, sun_delay), self._active(delay, sun_delay)
        )

    def error(
        self,
        balance: float,
        delay: int,
        sun_delay: int = 0,
        coefficients: Array | None = None,
    ) -> float:
        if coefficients is None:
            # The squared residuals of its own fit, from the products alone.
            gram, moments = self._normal(balance, delay, sun_delay)
            fitted = _solve(gram, moments, self._active(delay, sun_delay))
            target = self._target
            return float(
                target @ target - 2 * fitted @ moments + fitted @ gram @ fitted
            )
        design = self._design(balance, delay, sun_delay)
        return float(np.sum((self._target - design @ coefficients) ** 2))


def _tied_best(errors: Mapping[tuple[float, int], float]) -> tuple[float, int]:
    """The best balance point and delay, nearest the default among ties."""
    best = min(errors.values())
    return min(
        (pair for pair, error in errors.items() if error <= best * (1 + _THERMAL_TIE)),
        key=lambda pair: (abs(pair[0] - DEFAULT_BALANCE), pair[1]),
    )


def _refine(
    error: Callable[[int], float],
    delays: Sequence[int],
    delay: int,
    margin: float = _THERMAL_MARGIN,
) -> int:
    """Narrow a delay down to the hour between its neighbours on the grid.

    None is shorter than the grid's first after zero, as hourly history
    cannot tell it from heating without delay. A delay must explain the
    history clearly better than none, by the margin, or its delayed part is
    too small to matter.
    """
    shortest = delays[1] if len(delays) > 1 else 0
    index = delays.index(delay)
    low, high = delays[max(index - 1, 0)], delays[min(index + 1, len(delays) - 1)]
    while trial := {
        hours
        for hours in ((low + delay) // 2, (delay + high + 1) // 2)
        if hours >= shortest
    } - {low, delay, high}:
        points = sorted({low, delay, high, *trial})
        delay = min(points, key=lambda hours: (error(hours), hours))
        index = points.index(delay)
        low, high = points[max(index - 1, 0)], points[min(index + 1, len(points) - 1)]
    if delay and error(0) <= error(delay) * (1 + margin):
        return 0
    return delay


type InversePrior = tuple[float, float | None]


def _inverse_cops(
    space: Array,
    water: Array,
    electricity: Array,
    weights: Array,
    prior: InversePrior | None = None,
) -> tuple[float, float | None]:
    """Electricity per heat for space heating and hot water, None without it.

    Weights count relative to their mean, so old hours still count as hours.
    Without hot water this is the ratio of the sums; with it, least squares
    separates the two. A prior, by default their combined ratio, is worth
    _COP_PRIOR mean hours of each input, and decides what the hours cannot.
    """
    weights = weights / weights.mean()
    hours = len(weights)
    used = float(weights @ electricity)
    if not water.any():
        heat = float(weights @ space)
        if prior is None:
            return used / heat, None
        strength = _COP_PRIOR * heat / hours
        return (used + strength * prior[0]) / (heat + strength), prior[1]
    ratio = used / float(weights @ (space + water))
    target = np.array(
        [ratio, ratio]
        if prior is None
        else [prior[0], ratio if prior[1] is None else prior[1]]
    )
    inputs = np.column_stack([space, water])
    gram = inputs.T @ (inputs * weights[:, None])
    # Hours of hot water alone leave the space heating ratio to its prior.
    strengths = _COP_PRIOR * np.diag(gram) / hours + 1e-9
    space_inverse, water_inverse = np.linalg.solve(
        gram + np.diag(strengths),
        inputs.T @ (weights * electricity) + strengths * target,
    )
    return float(space_inverse), float(water_inverse)


def _plausible(inverse: float) -> bool:
    # A ratio no heat pump reaches says more about the meters.
    return 1 / 8 <= inverse <= 1 / 0.8


def _cop_line(points: Sequence[tuple[float, float, int]]) -> tuple[float, float] | None:
    """COP at 0 °C and its rise per kelvin, through the COPs of the bands."""
    if not points:
        return None
    temps, cops, counts = np.asarray(points).T
    weights = np.sqrt(counts)
    if np.ptp(temps) > 0:
        slope, intercept = np.polyfit(temps, cops, 1, w=weights).tolist()
        # A heat pump's COP never rises in the cold.
        if slope >= 0:
            return intercept, slope
    return float(np.average(cops, weights=weights)), 0.0


def _inverse_at(line: tuple[float, float], temperature: float) -> float:
    intercept, slope = line
    # Resistive backup keeps a system's COP at 1 or more.
    return 1 / min(8.0, max(1.0, intercept + slope * temperature))


def _cop_curves(hours: Array, stamp: float) -> tuple[CopCurve | None, CopCurve | None]:
    """Space heating and hot water COP by outdoor temperature.

    Each 2 K band of outdoor temperature has a COP from its first hour on,
    pulled towards the line through all bands until its own hours outweigh
    it. So the curve follows new temperatures and recent changes, such as a
    new heat curve, at once, and the line's slope extends it into the cold.
    """
    temperature, electricity, space = hours[:, [_TEMPERATURE, _KW, _HEAT]].T
    water = np.nan_to_num(hours[:, _WATER])
    use = (
        np.isfinite(temperature)
        & (electricity >= 0.05)
        & (space >= 0)
        & (space + water > 0)
    )
    if np.count_nonzero(use) < _COP_HOURS:
        return None, None
    temperature, electricity = temperature[use], electricity[use]
    space, water = space[use], water[use]
    weights = 2 ** ((hours[use, _START] - stamp) / _COP_HALF_LIFE)
    bands = np.floor(temperature / _COP_BAND)
    groups = [bands == band for band in np.unique(bands).tolist()]
    # Each band's COP applies at the mean temperature of its hours.
    middles = [
        float(np.average(temperature[rows], weights=weights[rows])) for rows in groups
    ]

    def inverses(
        rows: NDArray[np.bool_], prior: InversePrior | None = None
    ) -> tuple[float, float | None]:
        return _inverse_cops(
            space[rows], water[rows], electricity[rows], weights[rows], prior
        )

    own = [inverses(rows) for rows in groups]
    overall = inverses(np.ones(len(bands), dtype=bool))
    lines: list[tuple[float, float] | None] = []
    for which in range(2):
        known: list[tuple[float, float, int]] = []
        for rows, middle, band in zip(groups, middles, own, strict=True):
            if (inverse := band[which]) is not None and _plausible(inverse):
                known.append((middle, 1 / inverse, int(np.count_nonzero(rows))))
        line = _cop_line(known)
        if line is None and (inverse := overall[which]) is not None:
            line = (1 / inverse, 0.0) if _plausible(inverse) else None
        lines.append(line)
    space_line, water_line = lines
    if space_line is None:
        return None, None
    points: tuple[list[tuple[float, float]], list[tuple[float, float]]] = ([], [])
    for rows, middle in zip(groups, middles, strict=True):
        prior = (
            _inverse_at(space_line, middle),
            None if water_line is None else _inverse_at(water_line, middle),
        )
        for curve, shrunk in zip(points, inverses(rows, prior), strict=True):
            if shrunk is not None and _plausible(shrunk):
                curve.append((middle, 1 / shrunk))
    if not points[0]:
        return None, None
    water_curve = None
    if water_line is not None and points[1]:
        water_curve = CopCurve(tuple(points[1]), water_line[1])
    return CopCurve(tuple(points[0]), space_line[1]), water_curve


@lru_cache(maxsize=1 << 15)
def _local(quarter: int, zone: tzinfo) -> tuple[int, bool]:
    # Per quarter, as some daylight saving changes fall on :30 UTC.
    local = datetime.fromtimestamp(quarter * _QUARTER, zone)
    return local.hour * 4 + local.minute // 15, local.weekday() < 5


def _calendar(
    starts: Iterable[float], zone: tzinfo
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Local quarter slot of each start, and whether it falls on a workday."""
    local = [_local(int(start // _QUARTER), zone) for start in starts]
    slots = np.array([slot for slot, _ in local], dtype=np.int64)
    workdays = np.array([workday for _, workday in local], dtype=bool)
    return slots, workdays


def _means(keys: NDArray[np.int64], weights: Array, values: Array, size: int) -> Array:
    """Weighted mean of the known values per key, NaN for keys without any."""
    known = np.isfinite(values)
    weights = np.where(known, weights, 0.0)
    totals = np.bincount(keys, weights, size)
    sums = np.bincount(keys, weights * np.where(known, values, 0.0), size)
    means = np.full(size, np.nan)
    np.divide(sums, totals, out=means, where=totals > 0)
    return means


@dataclass(frozen=True, slots=True)
class _Routine:
    """Recent mean heating per local slot and day type, and the weather it saw."""

    kw: Array
    # Over the quarters with a temperature, and the mean of each feature.
    base: Array
    features: Array

    @classmethod
    def fit(
        cls,
        keys: NDArray[np.int64],
        weights: Array,
        target: Array,
        features: Array,
    ) -> _Routine:
        size = 2 * _SLOTS
        # Weather corrections must start from the quarters they were measured in.
        measured = np.where(np.isfinite(features[:, 0]), target, np.nan)
        return cls(
            _means(keys, weights, target, size),
            _means(keys, weights, measured, size),
            np.column_stack(
                [_means(keys, weights, column, size) for column in features.T]
            ),
        )

    def power(
        self,
        keys: NDArray[np.int64],
        features: Array | None,
        response: WeatherResponse | None,
    ) -> Array:
        """Move each slot's mean from the weather it saw to the target weather."""
        if not np.isfinite(self.kw).any():
            return np.full(len(keys), np.nan)
        # Without a slot of that day type, use the other one, then the median.
        keys = np.where(np.isfinite(self.kw[keys]), keys, (keys + _SLOTS) % 192)
        kw = self.kw[keys]
        if response is not None and features is not None:
            change = np.asarray(response.coefficients) * (
                features - self.features[keys]
            )
            corrected = self.base[keys] + np.nansum(change, axis=1)
            kw = np.where(np.isfinite(self.base[keys]), corrected, kw)
        return np.where(np.isfinite(kw), kw, np.nanmedian(self.kw))


@dataclass(frozen=True, slots=True)
class _FittedModel:
    thermal: Thermal
    history: HeatHistory
    heat_response: tuple[float, float]
    routine: _Routine | None
    response: WeatherResponse | None
    cop: CopCurve | None
    water_cop: CopCurve | None
    # Last smoothed hourly temperature: hour start and value.
    smooth: tuple[float, float] | None
    days: int
    # Recent mean sunshine per local slot, for forecasts without clouds.
    sunshine: Array
    # Mean kelvins below the balance point, weighted by the heating they need.
    degrees: float = 0.0
    # The last quarters' starts and sunshine on SOLAR_SURFACES, whose heat the
    # roof and walls still release during the forecast.
    shone: tuple[Array, Array] | None = None

    def summary(self) -> ModelSummary:
        if self.response is None:
            return ModelSummary(
                self.thermal, None, None, self.days, self.cop, self.water_cop
            )
        coefficients = self.response.coefficients
        wind, degrees = self.response.wind, self.degrees
        return ModelSummary(
            self.thermal,
            coefficients[0] * 100,
            coefficients[_DELAYED] * 100,
            self.days,
            self.cop,
            self.water_cop,
            # The wind term adds per kelvin in proportion to the wind, and the
            # falling COP in proportion to the kelvins.
            0.0
            if wind is None
            else coefficients[_WIND_TERM] * wind / _WIND_SCALE * 100,
            coefficients[_COLD] * degrees * 10,
            wind,
            _solar_gains(coefficients),
            _stored_gains(coefficients),
        )


def _solar_gains(coefficients: Sequence[float]) -> tuple[tuple[float, ...], ...]:
    """kW saved per facade and elevation in full sun on the wall, if learned."""
    gains = -np.asarray(coefficients[_WINDOWS.start : _WINDOWS.stop]) / _SUN_SCALE
    if not gains.any():
        return ()
    rows = gains.reshape(len(SOLAR_FACADES), len(SOLAR_ELEVATIONS)) + 0.0
    return tuple(tuple(row) for row in rows.tolist())


def _stored_gains(coefficients: Sequence[float]) -> tuple[float, ...]:
    """kW released later per surface for full sun on it, if learned."""
    gains = -np.asarray(coefficients[_STORES]) / _SUN_SCALE + 0.0
    return tuple(gains.tolist()) if gains.any() else ()


class _Fits:
    """Recent fits and thermal parameters, shared with snapshots in the executor."""

    __slots__ = ("models", "thermal")

    def __init__(self) -> None:
        # Replaced rather than mutated, so a snapshot can update them from a thread.
        self.models: tuple[tuple[tuple[float, int, Thermal], _FittedModel], ...] = ()
        self.thermal: tuple[tuple[int, int], Thermal] | None = None


class HeatingProfile:
    """Learn from quarter-hours of the last eight weeks and older hourly means.

    Both tables are kept in time order, and every hour is older than every
    quarter.
    """

    def __init__(
        self,
        zone: tzinfo,
        mode: Mode,
        hours: Iterable[Sequence[float | None]] = (),
        quarters: Iterable[Sequence[float | None]] = (),
        location: tuple[float, float] | None = None,
    ) -> None:
        self.zone = zone
        self.mode = mode
        # Latitude and longitude, for the sun's elevation on windows.
        self.location = location
        self.hours = sorted(map(_rounded, hours), key=_BY_START)
        self.quarters = sorted(map(_rounded, quarters), key=_BY_START)
        self._revision = next(_REVISIONS)
        # Changes when older history arrives, so thermal parameters are relearned.
        self._generation = next(_REVISIONS)
        self._fits = _Fits()

    @property
    def _target(self) -> int:
        """The column the routine and weather response describe."""
        return _HEAT if self.mode is Mode.HEAT else _KW

    @property
    def _curved(self) -> bool:
        """Whether electricity is modelled, which a heat pump's COP curves."""
        return self.mode is not Mode.HEAT

    def _sun(self, starts: Array, middle: float) -> SunPosition | None:
        """Where the sun is in the middle of each period, if known."""
        if self.location is None:
            return None
        return _sun_position(starts + middle, self.location)

    def add(self, quarter: Row) -> None:
        """Learn a complete quarter; after a clock step back it replaces later ones."""
        quarters = self.quarters
        while quarters and quarters[-1].start >= quarter.start:
            quarters.pop()
        quarters.append(_rounded(quarter))
        self._revision = next(_REVISIONS)

    def merge(self, rows: Iterable[Row], now: datetime) -> int:
        """Fill unknown values from hourly rows, such as long-term statistics.

        Within the quarter window an hour fills its four quarters. Returns the
        number of hours that added anything.
        """
        self.prune(now)
        line = self._line(now.timestamp())
        hours = {row.start: row for row in self.hours}
        quarters = {row.start: row for row in self.quarters}
        used = 0
        for row in map(_rounded, rows):
            if row.start < line:
                table, starts = hours, [row.start]
            else:
                table, starts = quarters, [row.start + i * _QUARTER for i in range(4)]
            changed = False
            for start in starts:
                old = table.get(start)
                new = row._replace(start=start) if old is None else _filled(old, row)
                if new != old:
                    table[start] = new
                    changed = True
            used += changed
        if used:
            self.hours = sorted(hours.values(), key=_BY_START)
            self.quarters = sorted(quarters.values(), key=_BY_START)
            self._revision = self._generation = next(_REVISIONS)
        return used

    @staticmethod
    def _line(stamp: float) -> float:
        """Where quarters become hours: the hour eight weeks ago."""
        line = stamp - _ROUTINE
        return line - line % _HOUR

    def prune(self, now: datetime) -> bool:
        """Drop future rows, average old quarters into hours, and expire hours."""
        stamp = now.timestamp()
        changed = False
        for table in (self.hours, self.quarters):
            if (future := bisect_right(table, stamp, key=_BY_START)) < len(table):
                del table[future:]
                changed = True
        if old := bisect_left(self.quarters, self._line(stamp), key=_BY_START):
            self.hours.extend(_rows(_hourly(_array(self.quarters[:old]))))
            del self.quarters[:old]
            changed = True
        if expired := bisect_right(self.hours, stamp - _WEATHER, key=_BY_START):
            del self.hours[:expired]
            changed = True
        if changed:
            self._revision = next(_REVISIONS)
        return changed

    def snapshot(self) -> HeatingProfile:
        """Copy the observations for the executor, sharing the fitted models."""
        profile = copy(self)
        # Same revision, so the snapshot finds the fits cached for this history.
        profile.hours = self.hours.copy()
        profile.quarters = self.quarters.copy()
        return profile

    @staticmethod
    def _window(rows: list[Row], stamp: float, history: float) -> list[Row]:
        first = bisect_right(rows, stamp - history, key=_BY_START)
        return rows[first : bisect_left(rows, stamp, first, key=_BY_START)]

    def _problem(
        self,
        hours: Array,
        stamp: float,
        smooth: Callable[[int], Array],
        released: Callable[[int], Array],
        part: Mask,
        level: bool = False,
    ) -> _Problem:
        """Learn within each local hour, day type, and 8-week block."""
        hours = hours[part]
        age = stamp - hours[:, _START]
        slots, workdays = _calendar(hours[:, _START].tolist(), self.zone)
        groups = slots // 4 + 24 * ~workdays + 48 * (age // _ROUTINE).astype(np.int64)
        return _Problem(
            groups,
            2 ** (-age / _WEATHER_HALF_LIFE),
            hours,
            self._target,
            lambda delay: smooth(delay)[part],
            lambda sun_delay: released(sun_delay)[part],
            self._sun(hours[:, _START], _HOUR / 2),
            self._curved,
            level,
        )

    def _shone(self, rows: Array, middle: float) -> Array:
        """Sunshine on each of SOLAR_SURFACES in the middle of each period."""
        return _surfaces(rows[:, _SUNSHINE], self._sun(rows[:, _START], middle))

    def _usable(self, hours: Array, since: Array, warmup: int) -> NDArray[np.intp]:
        """Hours with heating, a temperature, a warm smoothing, and no fire."""
        return np.flatnonzero(
            np.isfinite(hours[:, self._target])
            & np.isfinite(hours[:, _TEMPERATURE])
            & (since >= warmup)
            & ~_burning(hours)
        )

    def _search(self, hours: Array, stamp: float, previous: Thermal | None) -> Thermal:
        """Pick the balance point, delay, and sun delay that explain the history best.

        They are chosen without the last two weeks, and rejected if heating
        from 18 °C without delay forecasts them clearly better; they are
        validated if they forecast them at least as well. A balance point needs
        hours on both sides of it, or the default stands in. The previous ones
        stay unless others are clearly better.
        """
        hours = _with_wind(hours, _mean_wind(hours))
        starts, temperatures = hours[:, _START], hours[:, _TEMPERATURE]
        since = _smooth(starts, temperatures, 0)[1]
        # Compare every delay on the same hours: those after the longest
        # warm-up, which a short history limits.
        for longest in reversed(_DELAYS):
            usable = self._usable(hours, since, longest)
            if len(usable) >= _SEARCH_HOURS:
                break
        else:
            return Thermal()
        delays = [delay for delay in _DELAYS if delay <= longest]
        shone = self._shone(hours, _HOUR / 2)

        @cache
        def smoothed(delay: int) -> Array:
            return _smooth(starts, temperatures, delay)[0][usable]

        @cache
        def released(sun_delay: int) -> Array:
            return _released(starts, shone, sun_delay, _HOUR)[usable]

        hours = hours[usable]
        # Sun heat stored in the roof and walls, released at a typical delay,
        # is kept apart while the house's own delay is searched.
        sunny = np.count_nonzero(hours[:, _SUNSHINE] > 0) >= _SUN_HOURS
        assumed = _SUN_DELAY if sunny else 0
        recent = stamp - hours[:, _START] < _HOLDOUT
        holdout = (
            np.count_nonzero(recent) >= _HOLDOUT_HOURS
            and np.count_nonzero(~recent) >= _SEARCH_HOURS - _HOLDOUT_HOURS
        )
        chooser = self._problem(
            hours, stamp, smoothed, released, ~recent if holdout else slice(None)
        )
        errors: dict[tuple[float, int, int], float] = {}

        def error(balance: float, delay: int, sun_delay: int = assumed) -> float:
            if (key := (balance, delay, sun_delay)) not in errors:
                errors[key] = chooser.error(balance, delay, sun_delay)
            return errors[key]

        seen = hours[:, _TEMPERATURE]

        def placed(balance: float) -> bool:
            return bool(
                min(np.count_nonzero(seen > balance), np.count_nonzero(seen < balance))
                >= _BALANCE_HOURS
            )

        balances = [balance for balance in _BALANCE_POINTS if placed(balance)]
        grid = {
            (balance, delay): error(balance, delay)
            for balance in _BALANCE_POINTS
            for delay in delays
        }
        balance, delay = _tied_best(grid)
        learned = bool(placed(balance))
        # Heating continues beyond the temperatures seen, so where it starts
        # is unknown. Heat output still fades towards it, though: with the
        # routine only moving heat between hours, the heat the weather
        # explains must reach zero there.
        estimated = bool(
            not learned
            and self.mode is Mode.HEAT
            and np.count_nonzero(seen > balance) < _BALANCE_HOURS
        )
        score = error
        if estimated:
            leveled = self._problem(
                hours,
                stamp,
                smoothed,
                released,
                ~recent if holdout else slice(None),
                level=True,
            )
            scores: dict[tuple[float, int, int], float] = {}

            def score(balance: float, delay: int, sun_delay: int = assumed) -> float:
                if (key := (balance, delay, sun_delay)) not in scores:
                    scores[key] = leveled.error(balance, delay, sun_delay)
                return scores[key]

            balance, delay = _tied_best(
                {(b, d): score(b, d) for b in _BALANCE_POINTS for d in delays}
            )
        elif not learned:
            balance = DEFAULT_BALANCE
            delay = _tied_best({(balance, d): error(balance, d) for d in delays})[1]
        delay = _refine(lambda d: score(balance, d), delays, delay)
        if learned or estimated:
            candidates = balances if learned else _BALANCE_POINTS
            balance = _tied_best({(b, delay): score(b, delay) for b in candidates})[0]
        choice = balance, delay
        if (
            previous is not None
            and previous.learned
            and previous.balance_learned == learned
            and previous.balance_estimated == estimated
            and (
                placed(previous.balance)
                if learned
                else estimated or previous.balance == balance
            )
            and previous.delay <= longest
        ):
            kept = previous.balance, previous.delay
            if score(*kept) <= score(*choice) * (1 + _THERMAL_MARGIN):
                choice = kept
        sun_delay = 0
        if sunny:
            trial = partial(score, *choice)
            best = min(_SUN_DELAYS, key=lambda lag: (trial(lag), lag))
            # Like the delay, it must explain the history clearly better than
            # none: an imperfect fit of the sun through windows often leaves a
            # little for it.
            sun_delay = _refine(trial, _SUN_DELAYS, best)
            if (
                previous is not None
                and previous.sun_delay
                and trial(previous.sun_delay)
                <= trial(sun_delay) * (1 + _THERMAL_MARGIN)
            ):
                sun_delay = previous.sun_delay
            # The delay was searched with sun heat released at a typical delay;
            # at the house's own, it may no longer explain enough to matter.
            balance, delay = choice
            delay = _refine(
                lambda d: score(balance, d, sun_delay), sorted({*delays, delay}), delay
            )
            choice = balance, delay
        thermal = (*choice, sun_delay)
        if not holdout:
            return Thermal(
                *thermal,
                learned=True,
                balance_learned=learned,
                balance_estimated=estimated,
            )
        validation = self._problem(hours, stamp, smoothed, released, recent)
        default = DEFAULT_BALANCE, 0, 0
        chosen = validation.error(*thermal, chooser.fit(*thermal))
        baseline = validation.error(*default, chooser.fit(*default))
        if chosen > baseline * (1 + _VALIDATION_MARGIN):
            return Thermal()
        return Thermal(
            *thermal,
            learned=True,
            validated=chosen <= baseline,
            balance_learned=learned,
            balance_estimated=estimated,
        )

    def _thermal(self, stamp: float, hours: Callable[[], Array]) -> Thermal:
        """Search once a day, or again when older history arrived."""
        key = int(stamp // _DAY), self._generation
        known = self._fits.thermal
        if known is not None and known[0] == key:
            return known[1]
        thermal = self._search(hours(), stamp, known[1] if known else None)
        self._fits.thermal = key, thermal
        return thermal

    def _fit(
        self, stamp: float, thermal: Thermal, quarters: Array, hours: Array
    ) -> _FittedModel:
        """Fit the weather response, COP, routine, and heat models to the history."""
        wind = _mean_wind(hours)
        hours, quarters = _with_wind(hours, wind), _with_wind(quarters, wind)
        starts = hours[:, _START]
        smooth, since = _smooth(starts, hours[:, _TEMPERATURE], thermal.delay)
        usable = self._usable(hours, since, thermal.delay)
        sun_delay = thermal.sun_delay
        response = None
        degrees = 0.0
        if len(usable) >= _WEATHER_HOURS:
            hourly_sun = self._shone(hours, _HOUR / 2)
            problem = self._problem(
                hours,
                stamp,
                lambda _delay: smooth,
                lambda lag: _released(starts, hourly_sun, lag, _HOUR),
                usable,
            )
            seen = hours[usable, _TEMPERATURE]
            response = WeatherResponse(
                tuple(problem.fit(thermal.balance, thermal.delay, sun_delay).tolist()),
                float(seen.min()) - 5,
                float(seen.max()) + 5,
                wind,
            )
            degrees = _heating_degrees(hours[usable], stamp, thermal.balance)
        cop, water_cop = (
            _cop_curves(hours, stamp) if self.mode is Mode.HEAT else (None, None)
        )
        known = np.flatnonzero(np.isfinite(smooth))
        by_hour = dict(zip(starts[known].tolist(), smooth[known].tolist(), strict=True))

        slots, workdays = _calendar(quarters[:, _START].tolist(), self.zone)
        history, heat_rows = self._heat_history(quarters, stamp, slots, workdays)
        heat_response = fit_heat(history, heat_rows)
        moments = quarters[:, _START]
        sunlit = self._shone(quarters, _QUARTER / 2) if sun_delay else None
        routine = None
        if self.mode is not Mode.HOUSEHOLD:
            routine = self._routine(
                quarters,
                stamp,
                thermal,
                slots,
                workdays,
                by_hour,
                history,
                heat_response,
                None
                if sunlit is None
                else _released(moments, sunlit, sun_delay, _QUARTER),
            )
        shone = None
        if sunlit is not None:
            # The heat of sunshine this long ago has been released by now.
            last = moments >= stamp - 5 * sun_delay * _HOUR
            shone = moments[last], sunlit[last]
        sunshine = quarters[:, _SUNSHINE]
        return _FittedModel(
            thermal,
            history,
            heat_response,
            routine,
            response,
            cop,
            water_cop,
            (starts[known[-1]], smooth[known[-1]]) if len(known) else None,
            len(np.unique(starts[usable] // _DAY)) if response else 0,
            _means(slots, np.ones(len(slots)), sunshine, _SLOTS),
            degrees,
            shone,
        )

    def _heat_history(
        self,
        quarters: Array,
        stamp: float,
        slots: NDArray[np.int64],
        workdays: NDArray[np.bool_],
    ) -> tuple[HeatHistory, list[HeatRow]]:
        history: HeatHistory = {}
        rows: list[HeatRow] = []
        columns = quarters[:, [_START, _TEMPERATURE, _SUNSHINE, _FIRE, self._target]]
        for (start, temp, sun, fire, target), slot, workday in zip(
            columns.tolist(), slots.tolist(), workdays.tolist(), strict=True
        ):
            if isnan(fire) or isnan(target):
                continue
            history[start] = fire
            group = (
                slot,
                workday,
                None if isnan(temp) else int(temp // 4),
                None if isnan(sun) else int(sun // 0.25),
            )
            rows.append(
                (start, group, 2 ** ((start - stamp) / _ROUTINE_HALF_LIFE), target)
            )
        return history, rows

    def _routine(
        self,
        quarters: Array,
        stamp: float,
        thermal: Thermal,
        slots: NDArray[np.int64],
        workdays: NDArray[np.bool_],
        smooth: dict[float, float],
        history: HeatHistory,
        heat_response: tuple[float, float],
        stored: Array | None,
    ) -> _Routine:
        starts = quarters[:, _START]
        target = quarters[:, self._target].copy()
        if any(heat_response):
            # Build the routine as if the external heat had been off.
            direct, delayed = heat_response
            for i, start in enumerate(starts.tolist()):
                if (burn := heat_features(history, start)) is not None:
                    target[i] += direct * burn[0] + delayed * burn[1]
        temperature = quarters[:, _TEMPERATURE]
        hourly = np.array(
            [
                smooth.get(start - start % _HOUR, temp)
                for start, temp in zip(
                    starts.tolist(), temperature.tolist(), strict=True
                )
            ]
        )
        features = _design(
            temperature,
            hourly,
            quarters[:, _SUNSHINE],
            quarters[:, _WIND],
            self._sun(starts, _QUARTER / 2),
            thermal.balance,
            thermal.delay > 0,
            self._curved,
            stored,
        )
        return _Routine.fit(
            slots + _SLOTS * ~workdays,
            2 ** ((starts - stamp) / _ROUTINE_HALF_LIFE),
            target,
            features,
        )

    def _model(
        self, stamp: float, thermal: Thermal, data: Callable[[], tuple[Array, Array]]
    ) -> _FittedModel:
        """Reuse a fit while its quarter and the history stay the same."""
        key = stamp, self._revision, thermal
        models = self._fits.models
        for fitted, model in models:
            if fitted == key:
                return model
        model = self._fit(stamp, thermal, *data())
        self._fits.models = (*models[-1:], (key, model))
        return model

    def forecast(
        self,
        now: datetime,
        end: datetime,
        weather: WeatherLookup,
        fire_kw: float | None = None,
    ) -> HeatingForecast:
        """Forecast heating while the weather forecast lasts.

        Fits are reused until the quarter or the history changes.
        """
        current = quarter_start(now)
        stamp = current.timestamp()

        @cache
        def data() -> tuple[Array, Array]:
            quarters = _array(self._window(self.quarters, stamp, _ROUTINE))
            hours = _array(self._window(self.hours, stamp, _WEATHER))
            return quarters, np.concatenate([hours, _hourly(quarters)])

        thermal = self._thermal(stamp, lambda: data()[1])
        model = self._model(stamp, thermal, data)
        steps = (end - current - datetime.resolution) // QUARTER
        curve: list[float] = []
        if fire_kw is not None and steps >= 0:
            curve = (
                [fire_kw, *predict_burn(model.history, stamp, fire_kw, steps)]
                if fire_kw > 0
                else [0.0] * (steps + 1)
            )
        external = {current + i * QUARTER: kw for i, kw in enumerate(curve)}
        reduction = heating_reduction(
            model.history, stamp, curve, model.heat_response, steps
        )
        times, conditions = self._conditions(current, end, weather, model)
        summary = model.summary()
        temperature = float(conditions[0, 0]) if times else None
        values = self._values(model, times, conditions)
        if values is None:
            return HeatingForecast({}, {}, external, temperature, summary)
        values = np.maximum(
            0.0,
            values - [reduction.get(start.timestamp(), 0.0) for start in times],
        ).tolist()
        if self.mode is not Mode.HEAT:
            return HeatingForecast(
                dict(zip(times, values, strict=True)),
                {},
                external,
                temperature,
                summary,
            )
        cop = model.cop
        if cop is None:
            return HeatingForecast({}, {}, external, temperature, summary)
        power = [
            heat / cop.at(temp)
            for heat, temp in zip(values, conditions[:, 0].tolist(), strict=True)
        ]
        return HeatingForecast(
            dict(zip(times, power, strict=True)),
            dict(zip(times, values, strict=True)),
            external,
            temperature,
            summary,
        )

    def _conditions(
        self,
        start: datetime,
        end: datetime,
        weather: WeatherLookup,
        model: _FittedModel,
    ) -> tuple[list[datetime], Array]:
        """Quarter starts and their temperature, smoothed temperature, sun, and wind."""
        smooth = _Continuation(model.smooth, model.thermal.delay, weather.temperature)
        times: list[datetime] = []
        rows: list[tuple[float, float, float, float]] = []
        while start < end:
            temperature, sunshine, wind = weather(start + QUARTER / 2)
            if temperature is None:
                # The forecast ends where the weather forecast does.
                break
            if sunshine is None:
                slot, _ = _local(int(start.timestamp() // _QUARTER), self.zone)
                sunshine = float(model.sunshine[slot])
            times.append(start)
            rows.append(
                (
                    temperature,
                    smooth.at(start, temperature),
                    sunshine,
                    np.nan if wind is None else wind,
                )
            )
            start += QUARTER
        return times, np.array(rows, dtype=np.float64).reshape(-1, 4)

    def _values(
        self, model: _FittedModel, times: list[datetime], conditions: Array
    ) -> Array | None:
        """Heating in the modelled quantity, or None while it is unknown."""
        response = model.response
        features = None
        if response is not None:
            temperature, smooth, sunshine, wind = conditions.T
            if response.wind is not None:
                wind = np.where(np.isnan(wind), response.wind, wind)
            thermal = model.thermal
            starts = np.array([start.timestamp() for start in times])
            sun = self._sun(starts, _QUARTER / 2)
            stored = None
            if thermal.sun_delay and model.shone is not None:
                # The roof and walls keep releasing the sun of the last days.
                shone, sunlit = model.shone
                stored = _released(
                    np.concatenate([shone, starts]),
                    np.concatenate([sunlit, _surfaces(sunshine, sun)]),
                    thermal.sun_delay,
                    _QUARTER,
                )[len(shone) :]
            design = partial(
                _design,
                smooth=smooth,
                sunshine=sunshine,
                wind=wind,
                sun=sun,
                balance=thermal.balance,
                delayed=thermal.delay > 0,
                curved=self._curved,
                stored=stored,
            )
            features = design(temperature)
            # Heating continues beyond the temperatures seen; cooling and sun do not.
            clamped = np.clip(temperature, response.minimum, response.maximum)
            edge = design(clamped)
            features[:, _CLAMPED] = edge[:, _CLAMPED]
            # Colder than that, the falling COP continues along its tangent.
            colder = temperature < response.minimum
            seen, heating = edge[colder, 0], features[colder, 0]
            features[colder, _COLD] = _cold_beyond(seen, heating) if self._curved else 0
        if model.routine is None:
            # The whole house is measured, so heating is what the weather adds.
            if response is None or features is None:
                return None
            return np.nansum(np.asarray(response.coefficients) * features, axis=1)
        slots, workdays = _calendar((start.timestamp() for start in times), self.zone)
        values = model.routine.power(slots + _SLOTS * ~workdays, features, response)
        return None if np.isnan(values).any() else values


class _Continuation:
    """Continue the smoothed temperature through the forecast hours."""

    def __init__(
        self,
        last: tuple[float, float] | None,
        delay: int,
        temperature: Callable[[datetime], float | None],
    ) -> None:
        self._state = last
        self._keep = exp(-1 / delay) if delay else 0.0
        self._temperature = temperature

    def at(self, start: datetime, temperature: float) -> float:
        if not self._keep:
            return temperature
        hour = start.timestamp() - start.timestamp() % _HOUR
        state = self._state
        if state is None or not 0 <= hour - state[0] <= _RESTART_GAP:
            self._state = hour, temperature
            return temperature
        previous, value = state
        while previous < hour:
            previous += _HOUR
            midpoint = datetime.fromtimestamp(previous + _HOUR / 2, UTC)
            outdoor = self._temperature(midpoint)
            if outdoor is None:
                outdoor = temperature
            value = outdoor + (value - outdoor) * self._keep
        self._state = hour, value
        return value
