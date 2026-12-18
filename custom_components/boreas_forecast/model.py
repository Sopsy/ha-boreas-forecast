"""Learn heating power from outdoor temperature, sunshine, wind, and external heat."""

from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, tzinfo
from functools import cache, partial
from math import exp, inf, isfinite, isnan, nan
from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray

from .const import (
    DAY_SECONDS,
    HOUR_SECONDS,
    QUARTER,
    QUARTER_SECONDS,
    RECENT_HALF_LIFE,
    Mode,
    Weather,
    quarter_start,
)
from .cop import CopCurve, _cop_curves as _learn_cop_curves
from .heat_source import FiringPlan, Heater, HeaterOutlook, learn_heater
from .helpers import (
    Array,
    local_calendar,
    local_day_ordinals,
    recency,
    weighted_quantiles,
)
from .history import (
    _FIRE,
    _FIRE_ON,
    _HEAT,
    _KW,
    _ROUTINE,
    _START,
    _SUNSHINE,
    _TEMPERATURE,
    _WATER,
    _WIND,
    HeatingHistory,
    Row,
    _excess,
    _floor,
)
from .regression import (
    _COLD,
    _DELAYED,
    _FIRE_LATER,
    _FIRE_NOW,
    _FIRE_TERMS,
    _HEATING,
    _RIDGE,
    _SOLAR,
    _STORES,
    _SUN_SCALE,
    _THERMAL_MARGIN,
    _WIND_SCALE,
    _WIND_TERM,
    _WINDOWS,
    DEFAULT_BALANCE,
    _cold,
    _design,
    _gate,
    _lag,
    _near,
    _Problem,
    _refine,
    _tied_best,
)
from .solar import (
    RELEASE_SPAN,
    SOLAR_ELEVATIONS,
    SOLAR_FACADES,
    SOLAR_SURFACES,
    SunPosition,
    _Convolver,
    _lagging,
    _released,
    _sun_position,
    _surfaces,
    _walls,
    _windows,
    is_southern,
    solar_facades,
    solar_surfaces,
    sun_heights,
)
from .spread import Bounds, spread_at

__all__ = [
    "DEFAULT_BALANCE",
    "SOLAR_ELEVATIONS",
    "SOLAR_FACADES",
    "SOLAR_SURFACES",
    "W_PER_K_DAYS",
    "W_PER_K_ERROR",
    "CopCurve",
    "DesignLoad",
    "HeatingForecast",
    "HeatingProfile",
    "ModelSummary",
    "PowerForecast",
    "Row",
    "Thermal",
    "WeatherLookup",
    "WeatherResponse",
    "forecast_rows",
    "is_southern",
    "solar_facades",
    "solar_surfaces",
    "sun_heights",
    "watts",
]

type Mask = NDArray[np.bool_] | NDArray[np.intp] | slice

_SLOTS = 96
# Keys of the local quarter slots on workdays, then on weekends.
_KEYS = 2 * _SLOTS
_WEATHER_HALF_LIFE = 180 * DAY_SECONDS
_HOLDOUT = 14 * DAY_SECONDS
_BALANCE_POINTS = tuple(8 + 0.5 * step for step in range(25))
# Time constants from light timber houses to heavy concrete ones, in hours.
# The best is then narrowed down to the hour between its neighbours.
_DELAYS = (0, 2, 4, 6, 9, 12, 18, 24, 36, 48, 72, 96, 120, 168)
# A week of hours after the warm-up of the longest delay compared, which must
# reach a day, so the search starts after about eight days.
_SEARCH_HOURS = 7 * 24
_SEARCH_WARMUP = 24
# The last two weeks are held out once they hold two days of hours and the
# history before them twelve days to choose with.
_CHOOSING_HOURS = 14 * 24
_HOLDOUT_HOURS = 48
_WEATHER_HOURS = 8
# Heating per kelvin is learned after two weeks, once its standard error is
# within this share of it. The errors of hours within a day are alike.
W_PER_K_DAYS = 14
W_PER_K_ERROR = 0.1
# The recent weeks reject a choice only when the default forecasts them this
# much better, as weeks of mild weather or noisy household power often favour
# either by chance.
_VALIDATION_MARGIN = 0.05
# Hours warmer and colder than a balance point before the history can place it.
_BALANCE_HOURS = 24
# Smoothing bridges gaps in hourly temperatures up to this, and restarts after.
_RESTART_GAP = 24 * HOUR_SECONDS
# Mean hours that sun heat takes to reach the rooms, from a light facade to a
# dark concrete one, where none learns no stored sun heat.
_SUN_DELAYS = (0, 2, 4, 6, 9, 12, 18, 24, 36, 48)
# Assumed while the balance point and delay are searched, so stored sun heat
# is not taken for a slower house.
_SUN_DELAY = 12
# Hours of sunshine the history needs before stored sun heat is learned.
_SUN_HOURS = 100
_FIRE_DELAYS = (0, 2, 4, 6, 9, 12, 18, 24, 36, 48)
# Hours with external heat on the history needs before its lag is learned.
_FIRE_HOURS = 48
# The sun saved in learned quarters this far back, which covers today.
_SAVED = 26 * HOUR_SECONDS


class WeatherLookup(Protocol):
    """The weather at a time, and its forecast temperature alone, which is cheaper.

    For the quarter under way, the weather may use a live reading that the
    temperature leaves out, so the smoothed temperature follows the steadier
    forecast.
    """

    def __call__(self, at: datetime, /) -> Weather:
        """Return the weather at a time."""

    def temperature(self, at: datetime, /) -> float | None:
        """Return the forecast outdoor temperature at a time."""


type PowerForecast = dict[datetime, float]


class WeatherResponse(NamedTuple):
    """Coefficients per feature, and the temperatures seen widened by 5 K."""

    coefficients: tuple[float, ...]
    minimum: float
    maximum: float
    # Mean wind in heating weather, used where the wind is unknown.
    wind: float | None = None

    def apply(self, features: Array) -> Array:
        """Heating per row of features, leaving the unknown ones out."""
        heating: Array = np.nansum(np.asarray(self.coefficients) * features, axis=1)
        return heating


@dataclass(frozen=True, slots=True)
class Thermal:
    """Where heating starts and how slowly the house follows outdoor temperature.

    The delay is the time constant of the delayed part of heating, the sun
    delay the mean hours that sun on the roof and walls takes to reach the
    rooms, and the fire delay the mean hours the external heat's later part
    lags its reading.
    """

    balance: float = DEFAULT_BALANCE
    delay: int = 0
    sun_delay: int = 0
    fire_delay: int = 0
    learned: bool = False
    validated: bool = False
    # Whether the history has enough hours on both sides of the balance point
    # to place it; otherwise the default is used.
    balance_learned: bool = False
    # Whether it was instead found where heat output would fade to nothing.
    balance_estimated: bool = False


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
    # kW saved per kW of external heat reading at once and after the fire
    # delay, if learned.
    fire_gains: tuple[float, ...] = ()
    # The standard error of w_per_k.
    w_per_k_error: float | None = None
    # Whether the location is in the Southern Hemisphere (north-facing wall).
    southern: bool = False

    @property
    def w_per_k_learned(self) -> bool:
        """Whether the history pins heating per kelvin down.

        Days of alike weather teach how much heating there is, but not how
        it follows the weather, so the value counts once its error is small.
        """
        total, error = self.w_per_k, self.w_per_k_error
        return (
            total is not None
            and error is not None
            and self.days >= W_PER_K_DAYS
            and total > 0
            and error <= W_PER_K_ERROR * total
        )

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
class DesignLoad:
    """Heating through a day at the design temperature, without sun, in kW.

    The heat with heat output, else the electricity; the mean of the day and
    its highest quarter.
    """

    temperature: float
    kw: float
    peak: float
    # With heat output, the electricity at the COP expected there.
    power: float | None = None
    cop: float | None = None


@dataclass(frozen=True, slots=True)
class HeatingForecast:
    """Quarter-hour heating electricity, heat demand, and external heat in kW."""

    power: PowerForecast
    heat: PowerForecast
    external: PowerForecast
    temperature: float | None
    summary: ModelSummary
    # The temperature the delayed part of heating follows now.
    smoothed: float | None = None
    # Heating electricity the sun saves, from today's learned quarters on, and
    # the part of it released by the roof and walls.
    solar: PowerForecast = field(default_factory=dict)
    stored_solar: PowerForecast = field(default_factory=dict)
    design: DesignLoad | None = None
    # The 10th and 90th percentile of heating electricity over the firings
    # that may come, where they are uncertain.
    power_range: Mapping[datetime, tuple[float, float]] = field(default_factory=dict)
    heater: HeaterOutlook | None = None


def watts(kw: float) -> float:
    """Round kW to the published 0.1 W."""
    return round(kw * 1000, 1) + 0.0


def forecast_rows(
    power: PowerForecast,
    zone: tzinfo,
    bounds: Bounds | None = None,
    other: Mapping[str, PowerForecast] | None = None,
    ranges: Mapping[datetime, tuple[float, float]] | None = None,
) -> list[dict[str, str | float | None]]:
    """Publish quarters as local timestamps with watts.

    With bounds, rows also get the 10th and 90th percentile, null until known,
    widened to the range of firings that may come. Other forecasts are added
    under their keys where they cover the quarter.
    """
    rows: list[dict[str, str | float | None]] = []
    for lead, (start, kw) in enumerate(power.items()):
        row: dict[str, str | float | None] = {
            "datetime": start.astimezone(zone).isoformat(),
            "watts": watts(kw),
        }
        if bounds is not None:
            spread = spread_at(bounds, lead, kw)
            if spread is None:
                row["p10"] = row["p90"] = None
            else:
                low, high = (max(0.0, kw + error) for error in spread)
                if ranges is not None and (fired := ranges.get(start)) is not None:
                    low, high = min(low, fired[0]), max(high, fired[1])
                row["p10"], row["p90"] = watts(low), watts(high)
        for key, forecast in (other or {}).items():
            if (other_kw := forecast.get(start)) is not None:
                row[key] = watts(other_kw)
        rows.append(row)
    return rows


def _cop_curves(hours: Array, stamp: float) -> tuple[CopCurve | None, CopCurve | None]:
    """Space heating and hot water COP curves from an hourly Row array."""
    return _learn_cop_curves(
        hours[:, _START],
        hours[:, _TEMPERATURE],
        hours[:, _KW],
        hours[:, _HEAT],
        hours[:, _WATER],
        stamp,
    )


def _keep(delay: int) -> float:
    """The share of the smoothed temperature kept over an hour."""
    return exp(-1 / delay) if delay else 0.0


def _since(starts: Array, temperatures: Array) -> Array:
    """Hours since smoothing restarted, zero where the temperature is unknown."""
    known = np.flatnonzero(np.isfinite(temperatures))
    times = starts[known]
    gaps = np.diff(times, prepend=-inf)
    begins = np.where((gaps < 0) | (gaps > _RESTART_GAP), times, -inf)
    since = np.zeros(len(starts))
    since[known] = times - np.maximum.accumulate(begins)
    return since / HOUR_SECONDS


def _smooth(starts: Array, temperatures: Array, delay: int) -> Array:
    """Exponentially smooth hourly temperatures, restarting after long gaps.

    Shorter gaps are bridged along a straight line between the readings.
    NaN where the temperature is unknown.
    """
    if not delay:
        return np.where(np.isfinite(temperatures), temperatures, np.nan)
    keep = _keep(delay)
    one_minus_keep = 1.0 - keep
    out: list[float] = []
    append = out.append
    value = previous = last = -inf
    for start, temperature in zip(starts.tolist(), temperatures.tolist(), strict=True):
        if not isfinite(temperature):
            append(nan)
            continue
        gap = start - previous
        if gap == HOUR_SECONDS:
            value = temperature + (value - temperature) * keep
        elif gap < 0 or gap > _RESTART_GAP:
            value = temperature
        elif gap > HOUR_SECONDS:
            steps = round(gap / HOUR_SECONDS)
            ak = keep**steps
            delta = (temperature - last) / steps
            value = (
                ak * value
                + (1.0 - ak) * temperature
                - delta * (keep * (1.0 - ak) / one_minus_keep - steps * ak)
            )
        else:
            value = temperature + (value - temperature) * keep ** (gap / HOUR_SECONDS)
        previous, last = start, temperature
        append(value)
    return np.array(out, dtype=np.float64)


def _mean_wind(rows: Array, threshold: float = DEFAULT_BALANCE) -> float | None:
    """Mean wind in heating weather, which stands in where it is unknown."""
    wind = rows[:, _WIND]
    known = np.isfinite(wind) & (rows[:, _TEMPERATURE] < threshold)
    return float(wind[known].mean()) if known.any() else None


def _cold_per_kelvin(hours: Array, stamp: float, balance: float) -> float:
    """W per kelvin below the balance point for each unit of the cold coefficient.

    The cold feature's mean over the hours per their mean kelvins, both
    weighted as in the fit.
    """
    kelvins = np.maximum(0, balance - hours[:, _TEMPERATURE])
    weights = recency(hours[:, _START], stamp, _WEATHER_HALF_LIFE)
    total = float(weights @ kelvins)
    return 1000 * float(weights @ _cold(kelvins / 10)) / total if total > 0 else 0.0


def _with_wind(rows: Array, wind: float | None) -> Array:
    """Fill unknown wind, so history without it learns the same response."""
    if wind is None or not np.isnan(rows[:, _WIND]).any():
        return rows
    rows = rows.copy()
    rows[:, _WIND] = np.where(np.isnan(rows[:, _WIND]), wind, rows[:, _WIND])
    return rows


def _calendar(
    starts: Sequence[float] | Array, zone: tzinfo
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Local quarter slot of each start, and whether it falls on a workday."""
    arr = (
        starts
        if isinstance(starts, np.ndarray)
        else np.asarray(starts, dtype=np.float64)
    )
    return local_calendar(arr, zone)


def _keys(slots: NDArray[np.int64], workdays: NDArray[np.bool_]) -> NDArray[np.int64]:
    """The key of each local slot and day type, below _KEYS."""
    keys: NDArray[np.int64] = slots + _SLOTS * ~workdays
    return keys


def _local_days(starts: Array, zone: tzinfo) -> NDArray[np.int64]:
    """The local day of each hour, by its middle for :30 and :45 zones."""
    return local_day_ordinals(starts + HOUR_SECONDS / 2, zone)


def _means(keys: NDArray[np.int64], weights: Array, values: Array, size: int) -> Array:
    """Weighted mean of the known values per key, NaN for keys without any.

    Columns of values each get a column of means.
    """
    table = values[:, None] if values.ndim == 1 else values
    width = table.shape[1]
    known = np.isfinite(table)
    weighed = np.where(known, weights[:, None], 0.0)
    flat = (keys[:, None] * width + np.arange(width)).ravel()
    totals = np.bincount(flat, weighed.ravel(), size * width)
    sums = np.bincount(
        flat, (weighed * np.where(known, table, 0.0)).ravel(), size * width
    )
    means = np.full(size * width, np.nan)
    np.divide(sums, totals, out=means, where=totals > 0)
    return means if values.ndim == 1 else means.reshape(size, width)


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
        # Weather corrections must start from the quarters they were measured
        # in, so the weather is averaged over the same quarters as heating.
        measured = np.where(np.isfinite(features[:, _HEATING]), target, np.nan)
        seen = np.isfinite(measured)
        return cls(
            _means(keys, weights, target, _KEYS),
            _means(keys, weights, measured, _KEYS),
            _means(keys, weights, np.where(seen[:, None], features, np.nan), _KEYS),
        )

    def resolve(self, keys: NDArray[np.int64]) -> NDArray[np.int64]:
        """Fall back to the other day type when a slot has no observations."""
        return np.where(np.isfinite(self.kw[keys]), keys, (keys + _SLOTS) % _KEYS)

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
        keys = self.resolve(keys)
        kw = self.kw[keys]
        if response is not None and features is not None:
            corrected = self.base[keys] + response.apply(features - self.features[keys])
            kw = np.where(np.isfinite(self.base[keys]), corrected, kw)
        return np.where(np.isfinite(kw), kw, np.nanmedian(self.kw))


@dataclass(frozen=True, slots=True)
class _FittedModel:
    thermal: Thermal
    routine: _Routine | None
    response: WeatherResponse | None
    cop: CopCurve | None
    water_cop: CopCurve | None
    # Last smoothed hourly temperature, of the last quarter's hour where it has
    # one: hour start and value.
    smooth: tuple[float, float] | None
    days: int
    # Recent mean sunshine per local slot, for forecasts without clouds.
    sunshine: Array
    # Heating per kelvin for each unit of the cold coefficient, in W/K.
    cold: float
    # The last quarters' starts and sunshine on SOLAR_SURFACES, whose heat the
    # roof and walls still release during the forecast.
    shone: tuple[Array, Array] | None
    # Learned quarters of about the last day: start, what the sun saved in the
    # modelled quantity, the part the roof and walls released, and temperature.
    saved: Array | None
    # The heater behind the external heat, its cold reading, and the last
    # quarters' starts and readings above it, whose lagging part the
    # forecast still releases.
    heater: Heater | None
    floor: float
    fired: tuple[Array, Array] | None
    # The standard error of heating per kelvin, in W/K.
    error: float | None
    southern: bool = False

    def summary(self) -> ModelSummary:
        if self.response is None:
            return ModelSummary(
                self.thermal,
                None,
                None,
                self.days,
                self.cop,
                self.water_cop,
                southern=self.southern,
            )
        coefficients = self.response.coefficients
        wind = self.response.wind
        terms = np.asarray(coefficients) * _per_kelvin(wind, self.cold) + 0.0
        immediate, delayed, windy, cold = terms[
            [_HEATING, _DELAYED, _WIND_TERM, _COLD]
        ].tolist()
        return ModelSummary(
            self.thermal,
            immediate,
            delayed,
            self.days,
            self.cop,
            self.water_cop,
            windy,
            cold,
            wind,
            _solar_gains(coefficients),
            _stored_gains(coefficients),
            _fire_gains(coefficients),
            self.error,
            self.southern,
        )


def _per_kelvin(wind: float | None, cold: float) -> Array:
    """Each coefficient's heating per kelvin in W/K, as ModelSummary adds them.

    The wind term adds in proportion to the mean wind, and the falling COP as
    the cold feature grows per kelvin, from _cold_per_kelvin.
    """
    combination = np.zeros(len(_RIDGE))
    combination[[_HEATING, _DELAYED]] = 100.0
    if wind is not None:
        combination[_WIND_TERM] = wind / _WIND_SCALE * 100
    combination[_COLD] = cold
    return combination


def _quarter_smooth(
    starts: Array, temperature: Array, smooth: Mapping[float, float], delay: int
) -> Array:
    """The smoothed temperature of each quarter's hour.

    An hour without one, such as the current one, continues the last smoothed
    hour before it as _Continuation does, towards the mean known temperature
    of each hour, or of the hour itself where one between has none. NaN where
    the hour has no known temperature.
    """
    unique, at = np.unique(starts - starts % HOUR_SECONDS, return_inverse=True)
    means = _means(at, np.ones(len(at)), temperature, len(unique))
    mean = dict(zip(unique.tolist(), means.tolist(), strict=True))

    def hourly(hour: float, own: float) -> float:
        value = mean.get(hour, nan)
        return own if isnan(value) else value

    hours = sorted(smooth)
    keep = _keep(delay)
    values: list[float] = []
    for hour, own in zip(unique.tolist(), means.tolist(), strict=True):
        value = smooth.get(hour)
        if value is None:
            value = own
            if (before := bisect_left(hours, hour)) and not isnan(own):
                last = hours[before - 1]
                value = _continued(
                    (last, smooth[last]), hour, partial(hourly, own=own), keep
                )
        values.append(value)
    return np.array(values, dtype=np.float64)[at]


def _continued(
    last: tuple[float, float],
    hour: float,
    temperature: Callable[[float], float],
    keep: float,
) -> float:
    """The smoothed temperature of an hour, continued from the last smoothed one.

    Each hour after it moves towards that hour's temperature, as in _smooth;
    after a long gap, it restarts at the hour's own.
    """
    previous, value = last
    gap = hour - previous
    if gap < 0 or gap > _RESTART_GAP:
        return temperature(hour)
    while previous < hour:
        previous += HOUR_SECONDS
        outdoor = temperature(previous)
        value = outdoor + (value - outdoor) * keep
    return value


def _sun_saving(features: Array, coefficients: Sequence[float]) -> tuple[Array, Array]:
    """What the sun saves, and the part the roof and walls release, per row.

    The total can be below zero, as sunshine on the ground may be learned to
    add heating where sunny weather is colder.
    """
    learned = np.asarray(coefficients)
    total = -np.nansum(features[:, _SOLAR] * learned[_SOLAR], axis=1)
    stored = -np.nansum(features[:, _STORES] * learned[_STORES], axis=1)
    return total + 0.0, stored + 0.0


def _saved(quarters: Array, features: Array, response: WeatherResponse) -> Array:
    """What the sun saved in learned quarters, as _FittedModel.saved."""
    total, released = _sun_saving(features, response.coefficients)
    total = np.maximum(0.0, total)
    return np.column_stack(
        [
            quarters[:, _START],
            total,
            np.clip(released, 0.0, total),
            quarters[:, _TEMPERATURE],
        ]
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


def _fire_gains(coefficients: Sequence[float]) -> tuple[float, ...]:
    """kW saved per kW of external heat at once and later, if learned."""
    gains = -np.asarray([coefficients[i] for i in _FIRE_TERMS]) + 0.0
    return tuple(gains.tolist()) if gains.any() else ()


@dataclass(frozen=True, slots=True)
class _HourlyFit:
    """Weather response, COP curves, and hourly smoothing cached across quarters."""

    wind: float | None
    floor: float
    response: WeatherResponse | None
    cold: float
    error: float | None
    days: int
    cop: CopCurve | None
    water_cop: CopCurve | None
    latest: tuple[float, float] | None
    by_hour: Mapping[float, float]
    southern: bool


class _Fits:
    """Recent fits, hourly fit, and thermal parameters shared with snapshots."""

    __slots__ = ("hourly", "models", "thermal")

    def __init__(self) -> None:
        # Replaced rather than mutated, so a snapshot can update them from a thread.
        self.models: tuple[tuple[tuple[float, int, Thermal], _FittedModel], ...] = ()
        self.hourly: (
            tuple[tuple[int, int, tuple[int, float, float], Thermal], _HourlyFit] | None
        ) = None
        self.thermal: tuple[tuple[int, int], Thermal] | None = None


class HeatingProfile(HeatingHistory):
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
        super().__init__(zone, mode, hours, quarters, location)
        self._fits = _Fits()

    @property
    def _curved(self) -> bool:
        """Whether electricity is modelled, which a heat pump's COP curves."""
        return self.mode is not Mode.HEAT

    def _sun(self, starts: Array, middle: float) -> SunPosition | None:
        """Where the sun is in the middle of each period, if known."""
        if self.location is None:
            return None
        return _sun_position(starts + middle, self.location)

    def _problem(
        self,
        hours: Array,
        stamp: float,
        smooth: Callable[[int], Array],
        released: Callable[[int], Array],
        lagged: Callable[[int], Array],
        walls: Array,
        part: Mask,
        level: bool = False,
    ) -> _Problem:
        """Learn within each local hour, day type, and 8-week block.

        Takes the sunshine on the walls in each hour, from _walls.
        """
        hours = hours[part]
        starts = hours[:, _START]
        blocks = ((stamp - starts) // _ROUTINE).astype(np.int64)
        hour = _keys(*_calendar(starts, self.zone)) // 4
        return _Problem(
            hour + _KEYS // 4 * blocks,
            recency(starts, stamp, _WEATHER_HALF_LIFE),
            hours,
            self._target,
            lambda delay: smooth(delay)[part],
            lambda sun_delay: released(sun_delay)[part],
            lambda fire_delay: lagged(fire_delay)[part],
            self._sun(starts, HOUR_SECONDS / 2),
            walls[part],
            self._curved,
            level,
        )

    def _usable(self, hours: Array, since: Array, warmup: int) -> NDArray[np.intp]:
        """Hours with heating, a temperature, a warm smoothing, and no overheating."""
        return np.flatnonzero(
            np.isfinite(hours[:, self._target])
            & np.isfinite(hours[:, _TEMPERATURE])
            & (since >= warmup)
            & ~self._overheated(hours)
        )

    def _search(self, hours: Array, stamp: float, previous: Thermal | None) -> Thermal:
        """Pick the balance point and delays that explain the history best.

        They are chosen without the last two weeks, and rejected if heating
        from 18 °C without delay forecasts them clearly better; they are
        validated if they forecast them at least as well. A balance point needs
        hours on both sides of it, or the default stands in. The previous ones
        stay unless others are clearly better.
        """
        hours = _excess(_with_wind(hours, _mean_wind(hours)), _floor(hours, stamp))
        starts, temperatures = hours[:, _START], hours[:, _TEMPERATURE]
        since = _since(starts, temperatures)
        valid = (
            np.isfinite(hours[:, self._target])
            & np.isfinite(temperatures)
            & ~self._overheated(hours)
        )
        delays = [
            delay
            for delay in _DELAYS
            if np.count_nonzero(valid & (since >= delay)) >= _SEARCH_HOURS
        ]
        if not delays or delays[-1] < _SEARCH_WARMUP:
            return Thermal()
        longest = delays[-1]
        usable = self._usable(hours, since, longest)
        sunshine, fire = hours[:, _SUNSHINE], hours[:, _FIRE]
        southern = is_southern(self.location)
        walls = _walls(sunshine, self._sun(starts, HOUR_SECONDS / 2), southern)
        shone = _surfaces(sunshine, walls)
        # Stored sun heat, at a typical delay while the house's is searched,
        # and external heat at the delay learned before, are kept apart while
        # the house's own delay is searched.
        hours_usable, walls_usable = hours[usable], walls[usable]
        sunny = np.count_nonzero(hours_usable[:, _SUNSHINE] > 0) >= _SUN_HOURS
        assumed = _SUN_DELAY if sunny else 0
        fired = np.count_nonzero(hours_usable[:, _FIRE] > _FIRE_ON) >= _FIRE_HOURS
        lag = previous.fire_delay if fired and previous is not None else 0
        sun_convolver = (
            _Convolver(starts, shone, HOUR_SECONDS, _SUN_DELAYS[-1], 2)
            if sunny
            else None
        )
        fire_convolver = (
            _Convolver(starts, fire[:, None], HOUR_SECONDS, _FIRE_DELAYS[-1], 1)
            if fired
            else None
        )

        @cache
        def smoothed(delay: int) -> Array:
            return _smooth(starts, temperatures, delay)[usable]

        @cache
        def released(sun_delay: int) -> Array:
            assert sun_convolver is not None
            return sun_convolver(sun_delay)[usable]

        @cache
        def lagged(fire_delay: int) -> Array:
            assert fire_convolver is not None
            values: Array = fire_convolver(fire_delay)[usable, 0]
            return values

        hours, walls = hours_usable, walls_usable
        recent = stamp - hours[:, _START] < _HOLDOUT
        holdout = (
            np.count_nonzero(recent) >= _HOLDOUT_HOURS
            and np.count_nonzero(~recent) >= _CHOOSING_HOURS - _HOLDOUT_HOURS
        )
        part = ~recent if holdout else slice(None)
        chooser = self._problem(hours, stamp, smoothed, released, lagged, walls, part)
        errors_by_level: tuple[
            dict[tuple[float, int, int, int], float],
            dict[tuple[float, int, int, int], float],
        ] = ({}, {})

        def make_scorer(level: bool) -> Callable[..., float]:
            cache_map = errors_by_level[int(level)]

            def score_fn(
                balance: float,
                delay: int,
                sun_delay: int = assumed,
                fire_delay: int = lag,
            ) -> float:
                key = balance, delay, sun_delay, fire_delay
                if (val := cache_map.get(key)) is None:
                    val = chooser.error(*key, level=level)
                    cache_map[key] = val
                return val

            return score_fn

        def grid_best(level: bool) -> tuple[float, int]:
            cache_map = errors_by_level[int(level)]
            table: dict[tuple[float, int], float] = {}
            for b in _BALANCE_POINTS:
                batch = chooser.batch_errors(b, delays, assumed, lag, level=level)
                for d, val in batch.items():
                    cache_map[(b, d, assumed, lag)] = val
                    table[(b, d)] = val
            return _tied_best(table)

        error = make_scorer(False)
        seen = hours[part, _TEMPERATURE]

        def placed(balance: float) -> bool:
            return bool(
                min(np.count_nonzero(seen > balance), np.count_nonzero(seen < balance))
                >= _BALANCE_HOURS
            )

        balances = [balance for balance in _BALANCE_POINTS if placed(balance)]
        if not balances and (
            self.mode is not Mode.HEAT
            or np.count_nonzero(seen > _BALANCE_POINTS[0]) < _BALANCE_HOURS
            or np.count_nonzero(seen > _BALANCE_POINTS[-1]) >= _BALANCE_HOURS
        ):
            learned = False
            estimated = bool(
                self.mode is Mode.HEAT
                and np.count_nonzero(seen > _BALANCE_POINTS[0]) < _BALANCE_HOURS
            )
            balance, delay = DEFAULT_BALANCE, 0
        else:
            balance, delay = grid_best(False)
            learned = placed(balance)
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
            score = make_scorer(True)
            balance, delay = grid_best(True)
        elif not learned:
            balance = DEFAULT_BALANCE
            batch = chooser.batch_errors(balance, delays, assumed, lag, level=False)
            for d, val in batch.items():
                errors_by_level[0][(balance, d, assumed, lag)] = val
            delay = _tied_best({(balance, d): val for d, val in batch.items()})[1]
        delay = _refine(lambda d: score(balance, d), delays, delay)
        if learned or estimated:
            candidates = balances if learned else _BALANCE_POINTS
            balance = _tied_best({(b, delay): score(b, delay) for b in candidates})[0]
        choice = balance, delay
        kept = (
            (previous.balance, previous.delay)
            if previous is not None
            and previous.learned
            and previous.balance_learned == learned
            and previous.balance_estimated == estimated
            and (
                placed(previous.balance)
                if learned
                else estimated or previous.balance == balance
            )
            and previous.delay <= longest
            else None
        )
        if kept is not None and _near(score(*kept), score(*choice), _THERMAL_MARGIN):
            choice = kept

        def redelay(sun_delay: int, fire_delay: int) -> tuple[float, int]:
            """Re-pick the coarse best delay and refine it at updated lags."""
            balance, _ = choice
            cache_map = errors_by_level[int(estimated)]
            batch = chooser.batch_errors(
                balance, delays, sun_delay, fire_delay, level=estimated
            )
            for d, val in batch.items():
                cache_map[(balance, d, sun_delay, fire_delay)] = val
            coarse = _tied_best({(balance, d): val for d, val in batch.items()})[1]
            refined = (
                balance,
                _refine(
                    lambda hours: score(balance, hours, sun_delay, fire_delay),
                    delays,
                    coarse,
                ),
            )
            if kept is not None and _near(
                score(*kept, sun_delay, fire_delay),
                score(*refined, sun_delay, fire_delay),
                _THERMAL_MARGIN,
            ):
                return kept
            return refined

        sun_delay = fire_delay = 0
        if sunny:
            sun_delay = _lag(
                partial(score, *choice),
                _SUN_DELAYS,
                previous.sun_delay if previous else 0,
            )
            if sun_delay != assumed:
                # The delay was searched with sun heat released at a typical
                # delay; at the house's own, it may no longer matter.
                choice = redelay(sun_delay, lag)
        if fired:
            fire_delay = _lag(
                partial(score, *choice, sun_delay),
                _FIRE_DELAYS,
                previous.fire_delay if previous else 0,
            )
            if fire_delay != lag:
                # The house's delay was searched with the earlier lag.
                choice = redelay(sun_delay, fire_delay)
        thermal = (*choice, sun_delay, fire_delay)
        if not holdout:
            return Thermal(
                *thermal,
                learned=True,
                balance_learned=learned,
                balance_estimated=estimated,
            )
        validation = self._problem(
            hours, stamp, smoothed, released, lagged, walls, recent
        )
        if not validation.has_variance():
            return Thermal(
                *thermal,
                learned=True,
                balance_learned=learned,
                balance_estimated=estimated,
            )
        default = DEFAULT_BALANCE, 0, 0, 0
        chosen = max(
            validation._exact,
            validation.error(*thermal, chooser.fit(*thermal, level=False)),
        )
        baseline = max(
            validation._exact,
            validation.error(*default, chooser.fit(*default, level=False)),
        )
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
        key = int(stamp // DAY_SECONDS), self._generation
        known = self._fits.thermal
        if known is not None and known[0] == key:
            return known[1]
        thermal = self._search(hours(), stamp, known[1] if known else None)
        self._fits.thermal = key, thermal
        return thermal

    def _fit_hourly(self, stamp: float, thermal: Thermal, hours: Array) -> _HourlyFit:
        """Fit the 2-year hourly weather response and COP, cached across partial hours."""
        span = (
            (len(hours), float(hours[0, _START]), float(hours[-1, _START]))
            if len(hours)
            else (0, 0.0, 0.0)
        )
        key = int(stamp // HOUR_SECONDS), self._hourly_revision, span, thermal
        cached = self._fits.hourly
        if cached is not None and cached[0] == key:
            return cached[1]
        wind = _mean_wind(hours, max(DEFAULT_BALANCE, thermal.balance))
        floor = _floor(hours, stamp)
        hours = _excess(_with_wind(hours, wind), floor)
        starts, temperatures = hours[:, _START], hours[:, _TEMPERATURE]
        smooth = _smooth(starts, temperatures, thermal.delay)
        usable = self._usable(hours, _since(starts, temperatures), thermal.delay)
        sun_delay, fire_delay = thermal.sun_delay, thermal.fire_delay
        response = None
        cold = 0.0
        error = None
        days = 0
        southern = is_southern(self.location)
        if len(usable) >= _WEATHER_HOURS:
            hourly_walls = _walls(
                hours[:, _SUNSHINE], self._sun(starts, HOUR_SECONDS / 2), southern
            )
            # Only called with a lag, so none is worked out without one.
            problem = self._problem(
                hours,
                stamp,
                lambda _delay: smooth,
                lambda lag: _released(
                    starts,
                    _surfaces(hours[:, _SUNSHINE], hourly_walls),
                    lag,
                    HOUR_SECONDS,
                ),
                lambda lag: _lagging(starts, hours[:, _FIRE], lag, HOUR_SECONDS),
                hourly_walls,
                usable,
            )
            seen = hours[usable, _TEMPERATURE]
            fitted = problem.fit(thermal.balance, thermal.delay, sun_delay, fire_delay)
            response = WeatherResponse(
                tuple(fitted.tolist()),
                float(seen.min()) - 5,
                float(seen.max()) + 5,
                wind,
            )
            if self._curved:
                cold = _cold_per_kelvin(hours[usable], stamp, thermal.balance)
            local = _local_days(starts[usable], self.zone)
            days = len(np.unique(local))
            error = problem.deviation(
                thermal.balance,
                thermal.delay,
                sun_delay,
                fire_delay,
                fitted,
                _per_kelvin(wind, cold),
                local,
            )
        cop, water_cop = (
            _cop_curves(hours, stamp) if self.mode is Mode.HEAT else (None, None)
        )
        known = np.flatnonzero(np.isfinite(smooth))
        latest = (
            (float(starts[known[-1]]), float(smooth[known[-1]])) if len(known) else None
        )
        by_hour = (
            dict(zip(starts[known].tolist(), smooth[known].tolist(), strict=True))
            if thermal.delay and len(known)
            else {}
        )
        hourly = _HourlyFit(
            wind,
            floor,
            response,
            cold,
            error,
            days,
            cop,
            water_cop,
            latest,
            by_hour,
            southern,
        )
        self._fits.hourly = key, hourly
        return hourly

    def _fit(
        self, stamp: float, thermal: Thermal, quarters: Array, hours: Array
    ) -> _FittedModel:
        """Fit the weather response, COP, routine, and heater to the history."""
        hourly = self._fit_hourly(stamp, thermal, hours)
        wind, floor = hourly.wind, hourly.floor
        response, cold, error, days = (
            hourly.response,
            hourly.cold,
            hourly.error,
            hourly.days,
        )
        cop, water_cop, latest, southern = (
            hourly.cop,
            hourly.water_cop,
            hourly.latest,
            hourly.southern,
        )
        sun_delay, fire_delay = thermal.sun_delay, thermal.fire_delay
        heater = learn_heater(
            quarters[:, _START],
            quarters[:, _FIRE],
            quarters[:, _TEMPERATURE],
            floor,
            stamp,
            self.zone,
        )
        quarters = _excess(_with_wind(quarters, wind), floor)

        moments, temperature = quarters[:, _START], quarters[:, _TEMPERATURE]
        delayed = temperature
        if thermal.delay:
            delayed = _quarter_smooth(
                moments, temperature, hourly.by_hour, thermal.delay
            )
            finite_delayed = np.flatnonzero(np.isfinite(delayed))
            if len(finite_delayed):
                # The forecast continues the last known quarter's hour as fitted.
                pos = int(finite_delayed[-1])
                hour = moments[pos] - moments[pos] % HOUR_SECONDS
                latest = float(hour), float(delayed[pos])
        sunshine = quarters[:, _SUNSHINE]
        sun = self._sun(moments, QUARTER_SECONDS / 2)
        walls = _walls(sunshine, sun, southern)
        fire = quarters[:, _FIRE]
        # The heat of sunshine and external heat this long ago has been
        # released by now.
        stored = None
        shone = None
        if sun_delay:
            sunlit = _surfaces(sunshine, walls)
            horizon = RELEASE_SPAN * sun_delay * HOUR_SECONDS
            if self.mode is Mode.HOUSEHOLD:
                # Household mode only uses stored solar over _SAVED; avoid FFT
                # over the full 8-week quarter history.
                needed = moments >= stamp - _SAVED - horizon
                stored = np.full((len(moments), sunlit.shape[1]), np.nan)
                if needed.any():
                    stored[needed] = _released(
                        moments[needed], sunlit[needed], sun_delay, QUARTER_SECONDS
                    )
            else:
                stored = _released(moments, sunlit, sun_delay, QUARTER_SECONDS)
            last = moments >= stamp - horizon
            shone = moments[last], sunlit[last]
        later = None
        fired = None
        if fire_delay:
            if self.mode is not Mode.HOUSEHOLD:
                later = _lagging(moments, fire, fire_delay, QUARTER_SECONDS)
            last = moments >= stamp - RELEASE_SPAN * fire_delay * HOUR_SECONDS
            fired = moments[last], fire[last]
        slots, workdays = _calendar(moments, self.zone)
        quarter_weights = recency(moments, stamp, RECENT_HALF_LIFE)
        routine = None
        saved = None
        if self.mode is not Mode.HOUSEHOLD:
            features = _design(
                temperature,
                delayed,
                sunshine,
                quarters[:, _WIND],
                _windows(walls, sun),
                thermal.balance,
                thermal.delay > 0,
                self._curved,
                stored,
                fire=fire,
                fire_later=later,
            )
            routine = self._routine(
                quarters, quarter_weights, _keys(slots, workdays), features
            )
            if response is not None:
                recent = moments >= stamp - _SAVED
                saved = _saved(quarters[recent], features[recent], response)
        elif response is not None:
            recent = moments >= stamp - _SAVED
            recent_sun = None if sun is None else (sun[0][recent], sun[1][recent])
            features = _design(
                temperature[recent],
                delayed[recent],
                sunshine[recent],
                quarters[recent, _WIND],
                _windows(walls[recent], recent_sun),
                thermal.balance,
                thermal.delay > 0,
                self._curved,
                None if stored is None else stored[recent],
            )
            saved = _saved(quarters[recent], features, response)
        return _FittedModel(
            thermal,
            routine,
            response,
            cop,
            water_cop,
            latest,
            days,
            _means(slots, quarter_weights, sunshine, _SLOTS),
            cold,
            shone,
            saved,
            heater,
            floor,
            fired,
            error,
            southern,
        )

    def _routine(
        self,
        quarters: Array,
        weights: Array,
        keys: NDArray[np.int64],
        features: Array,
    ) -> _Routine:
        # External heat is a feature like the weather, so the routine is moved
        # from the heat it saw; quarters it overheated tell nothing.
        target = np.where(self._overheated(quarters), np.nan, quarters[:, self._target])
        return _Routine.fit(keys, weights, target, features)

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
        fire_kw: float | None,
        design_temperature: float | None,
        plan: FiringPlan | None,
    ) -> HeatingForecast:
        """Forecast heating while the weather forecast lasts.

        External heat is forecast to the end from its current reading, over
        the firings that may come, and heating over each combination of them,
        weighted by its chance. With a design temperature, also the heating
        through a day of it. Fits are reused until the quarter or the history
        changes.
        """
        current = quarter_start(now.astimezone(UTC))
        end = end.astimezone(UTC)
        stamp = current.timestamp()

        @cache
        def data() -> tuple[Array, Array]:
            return self._history(stamp)

        thermal = self._thermal(stamp, lambda: data()[1])
        model = self._model(stamp, thermal, data)
        steps = (end - current - datetime.resolution) // QUARTER
        moments = [current + i * QUARTER for i in range(steps + 1)]
        times, conditions = self._conditions(current, end, weather, model)
        summary = model.summary()
        temperature = float(conditions[0, 0]) if times else None
        smoothed = float(conditions[0, 1]) if times else None
        design = (
            None
            if design_temperature is None
            else self._design_load(model, design_temperature)
        )
        external: PowerForecast = {}
        outlook = None
        chances = np.ones(1)
        fires = np.zeros((1, len(times)))
        if fire_kw is not None and moments:
            outdoor = conditions[:, 0].tolist()
            outdoor += [nan] * (len(moments) - len(times))
            scenarios, outlook = (model.heater or Heater(model.floor)).forecast(
                [moment.timestamp() for moment in moments],
                outdoor,
                fire_kw,
                self.zone,
                plan or FiringPlan(),
            )
            chances = np.array([scenario.probability for scenario in scenarios])
            readings = np.vstack([scenario.readings for scenario in scenarios])
            external = dict(zip(moments, (chances @ readings).tolist(), strict=True))
            fires = np.maximum(0.0, readings[:, : len(times)] - model.floor)
        elif model.heater is not None:
            outlook = model.heater.outlook((plan or FiringPlan()).mode)
        raw, solar = self._values(
            model, times, conditions, fires, fire_known=fire_kw is not None
        )
        if raw is None:
            return HeatingForecast(
                {},
                {},
                external,
                temperature,
                summary,
                smoothed,
                design=design,
                heater=outlook,
            )
        heating = np.maximum(0.0, raw)
        values = chances @ heating
        # What the sun saves, as far as the heating without it would reach.
        saving = np.zeros(len(times))
        released = np.zeros(len(times))
        if solar is not None:
            total, stored = solar
            saving = chances @ np.maximum(0.0, np.maximum(0.0, raw + total) - heating)
            released = saving * np.clip(
                np.divide(stored, total, out=np.zeros(len(times)), where=total > 0),
                0.0,
                1.0,
            )
        # Saved in quarters before this one, as the model is fitted for it.
        past = model.saved if model.saved is not None else np.empty((0, 4))
        starts = [
            *(datetime.fromtimestamp(start, UTC) for start in past[:, 0].tolist()),
            *times,
        ]
        temperatures = np.concatenate([past[:, 3], conditions[:, 0]])
        saved = np.concatenate([past[:, 1], saving])
        saved_later = np.concatenate([past[:, 2], released])
        span = _span(heating, chances)
        if self.mode is not Mode.HEAT:
            return HeatingForecast(
                dict(zip(times, values.tolist(), strict=True)),
                {},
                external,
                temperature,
                summary,
                smoothed,
                dict(zip(starts, saved.tolist(), strict=True)),
                dict(zip(starts, saved_later.tolist(), strict=True)),
                design,
                _ranges(times, span),
                outlook,
            )
        heat = dict(zip(times, values.tolist(), strict=True))
        cop = model.cop
        if cop is None:
            # Heat demand needs no COP; heating power waits for hours to learn it.
            return HeatingForecast(
                {},
                heat,
                external,
                temperature,
                summary,
                smoothed,
                design=design,
                heater=outlook,
            )
        # Past quarters of unknown temperature saved nothing, whatever the COP.
        cops = np.nan_to_num(cop.at_array(temperatures), nan=1.0)
        power = values / cops[len(past) :]
        return HeatingForecast(
            dict(zip(times, power.tolist(), strict=True)),
            heat,
            external,
            temperature,
            summary,
            smoothed,
            dict(zip(starts, (saved / cops).tolist(), strict=True)),
            dict(zip(starts, (saved_later / cops).tolist(), strict=True)),
            design,
            _ranges(times, None if span is None else span / cops[len(past) :]),
            outlook,
        )

    def _design_load(
        self, model: _FittedModel, temperature: float
    ) -> DesignLoad | None:
        """Heating through a day at a temperature, in the usual wind without sun.

        The temperature has lasted, so the delayed part has reached it too, and
        workdays and weekends count as often as they come.
        """
        response = model.response
        if response is None or not isfinite(temperature):
            return None
        steady = np.array([temperature])
        row = self._features(
            response,
            model.thermal,
            steady,
            steady,
            np.zeros(1),
            np.array([nan]),
            np.zeros((1, len(_WINDOWS))),
            None,
        )
        if model.routine is None:
            day = np.full(_KEYS, float(response.apply(row)[0]))
        else:
            keys = np.arange(_KEYS)
            day = model.routine.power(
                keys, np.broadcast_to(row, (_KEYS, row.shape[1])), response
            )
        if not np.isfinite(day).all():
            return None
        day = np.maximum(0.0, day)
        kw = float((5 * day[:_SLOTS].mean() + 2 * day[_SLOTS:].mean()) / 7)
        peak = float(day.max())
        if self.mode is not Mode.HEAT or model.cop is None:
            return DesignLoad(temperature, kw, peak)
        cop = model.cop.at(temperature)
        return DesignLoad(temperature, kw, peak, kw / cop, cop)

    def _conditions(
        self,
        start: datetime,
        end: datetime,
        weather: WeatherLookup,
        model: _FittedModel,
    ) -> tuple[list[datetime], Array]:
        """Quarter starts and their temperature, smoothed temperature, sun, and wind."""
        smooth = _Continuation(model.smooth, model.thermal.delay, weather.temperature)
        lookup_range: (
            Callable[[datetime, datetime], tuple[list[datetime], Array, Array, Array]]
            | None
        ) = getattr(weather, "lookup_range", None)
        if lookup_range is not None:
            times, temps, suns, winds = lookup_range(start, end)
            if not times:
                return times, np.empty((0, 4), dtype=np.float64)
            if np.isnan(suns).any():
                starts = np.array([t.timestamp() for t in times], dtype=np.float64)
                slots, _ = _calendar(starts, self.zone)
                suns = np.where(np.isnan(suns), model.sunshine[slots], suns)
            smoothed = (
                temps
                if not model.thermal.delay
                else np.array(
                    [
                        smooth.at(at, temp)
                        for at, temp in zip(times, temps.tolist(), strict=True)
                    ],
                    dtype=np.float64,
                )
            )
            return times, np.column_stack([temps, smoothed, suns, winds])
        times = []
        rows: list[tuple[float, float, float, float]] = []
        missing_sun: list[int] = []
        while start < end:
            temperature, sunshine, wind = weather(start + QUARTER / 2)
            if temperature is None:
                # The forecast ends where the weather forecast does.
                break
            if sunshine is None:
                missing_sun.append(len(times))
                sunshine = nan
            times.append(start)
            rows.append(
                (
                    temperature,
                    smooth.at(start, temperature),
                    sunshine,
                    nan if wind is None else wind,
                )
            )
            start += QUARTER
        conditions = np.array(rows, dtype=np.float64).reshape(-1, 4)
        if missing_sun:
            miss_starts = np.array(
                [times[i].timestamp() for i in missing_sun], dtype=np.float64
            )
            slots, _ = _calendar(miss_starts, self.zone)
            conditions[missing_sun, 2] = model.sunshine[slots]
        return times, conditions

    def _features(
        self,
        response: WeatherResponse,
        thermal: Thermal,
        temperature: Array,
        smooth: Array,
        sunshine: Array,
        wind: Array,
        windows: Array,
        stored: Array | None,
    ) -> Array:
        """Forecast features, continued beyond the weather the history saw."""
        if response.wind is not None:
            wind = np.where(np.isnan(wind), response.wind, wind)
        return _design(
            temperature,
            smooth,
            sunshine,
            wind,
            windows,
            thermal.balance,
            thermal.delay > 0,
            self._curved,
            stored,
            bounds=(response.minimum, response.maximum),
        )

    def _values(
        self,
        model: _FittedModel,
        times: list[datetime],
        conditions: Array,
        fires: Array,
        *,
        fire_known: bool = True,
    ) -> tuple[Array | None, tuple[Array, Array] | None]:
        """Heating in the modelled quantity, or None while it is unknown.

        Takes forecasts of the external heat above a cold heater's (one row
        per scenario), and gives a row of heating for each. Also returns what
        the sun saves and the part the roof and walls release, once the
        response is learned.
        """
        response = model.response
        starts = np.array([start.timestamp() for start in times])
        gate = _gate(conditions[:, 0], model.thermal.balance)
        count = len(fires)
        features = None
        solar = None
        if response is not None:
            temperature, smooth, sunshine, wind = conditions.T
            thermal = model.thermal
            sun = self._sun(starts, QUARTER_SECONDS / 2)
            walls = _walls(sunshine, sun, model.southern)
            stored = None
            if model.shone is not None and len(times):
                # The roof and walls keep releasing the sun of the last days.
                shone, sunlit = model.shone
                stored = _released(
                    np.concatenate([shone, starts]),
                    np.concatenate([sunlit, _surfaces(sunshine, walls)]),
                    thermal.sun_delay,
                    QUARTER_SECONDS,
                )[len(shone) :]
            features = self._features(
                response,
                thermal,
                temperature,
                smooth,
                sunshine,
                wind,
                _windows(walls, sun),
                stored,
            )
            solar = _sun_saving(features, response.coefficients)
        routine = model.routine
        if routine is None:
            if response is None or features is None:
                return None, None
            base = response.apply(features)
        else:
            keys = _keys(*_calendar(starts, self.zone))
            base = routine.power(keys, features, response)
            if np.isnan(base).any():
                return None, solar
        result = np.broadcast_to(base, (count, len(times))).copy()
        if response is not None and len(times):
            c_now = response.coefficients[_FIRE_NOW]
            c_later = response.coefficients[_FIRE_LATER]
            has_later = c_later != 0.0 and model.thermal.fire_delay > 0
            if c_now != 0.0 or has_later:
                if routine is None:
                    valid_now: NDArray[np.bool_] | bool = True
                    valid_later: NDArray[np.bool_] | bool = True
                    r_now: Array | float = 0.0
                    r_later: Array | float = 0.0
                else:
                    resolved = routine.resolve(keys)
                    has_base = np.isfinite(routine.base[resolved])
                    r_now = routine.features[resolved, _FIRE_NOW]
                    valid_now = has_base & np.isfinite(r_now)
                    r_later = routine.features[resolved, _FIRE_LATER]
                    valid_later = has_base & np.isfinite(r_later)
                if not fire_known:
                    # Without a live external-heat reading, keep the routine's
                    # usual fireplace expectation rather than assuming a cold fire.
                    if c_now != 0.0 and routine is not None:
                        result += np.where(valid_now, c_now * r_now, 0.0)
                    if has_later and routine is not None:
                        result += np.where(valid_later, c_later * r_later, 0.0)
                else:
                    if c_now != 0.0:
                        result += np.where(valid_now, c_now * (fires * gate), 0.0)
                    if has_later:
                        later_mat = _fires_later(model, starts, fires)
                        result += np.where(
                            valid_later & np.isfinite(later_mat),
                            c_later * (later_mat * gate),
                            np.where(valid_later, c_later * r_later, 0.0),
                        )
        return result, solar


def _fires_later(model: _FittedModel, starts: Array, fires: Array) -> Array:
    """The lagging part of external heat for all scenarios in one batched FFT."""
    before, readings = model.fired or (np.empty(0), np.empty(0))
    prefix = np.broadcast_to(readings[:, None], (len(before), len(fires)))
    combined = np.vstack([prefix, fires.T])
    return _released(
        np.concatenate([before, starts]),
        combined,
        model.thermal.fire_delay,
        QUARTER_SECONDS,
        1,
    )[len(before) :].T


def _span(values: Array, chances: Array) -> Array | None:
    """The 10th and 90th percentile of each column over rows of these chances."""
    if len(chances) < 2:
        return None
    return weighted_quantiles(values, chances, (0.1, 0.9))


def _ranges(
    times: Sequence[datetime], span: Array | None
) -> dict[datetime, tuple[float, float]]:
    if span is None:
        return {}
    lows, highs = span.tolist()
    return {
        time: (low, high) for time, low, high in zip(times, lows, highs, strict=True)
    }


class _Continuation:
    """Continue the smoothed temperature through the forecast hours.

    As _quarter_smooth does, towards the forecast in the middle of each hour.
    """

    def __init__(
        self,
        last: tuple[float, float] | None,
        delay: int,
        temperature: Callable[[datetime], float | None],
    ) -> None:
        self._state = last
        self._keep = _keep(delay)
        self._temperature = temperature

    def at(self, start: datetime, temperature: float) -> float:
        if not self._keep:
            return temperature
        hour = start.timestamp() - start.timestamp() % HOUR_SECONDS

        def outdoor(hour: float) -> float:
            # Where the forecast has no temperature then, this quarter's.
            midpoint = datetime.fromtimestamp(hour + HOUR_SECONDS / 2, UTC)
            forecast = self._temperature(midpoint)
            return temperature if forecast is None else forecast

        value = _continued(self._state or (-inf, nan), hour, outdoor, self._keep)
        self._state = hour, value
        return value
