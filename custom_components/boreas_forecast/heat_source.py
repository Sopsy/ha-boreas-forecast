"""Learn a fireplace or masonry heater from the reading of its heat output.

The reading follows the heat stored in the heater: a firing charges it, and
it falls as the heat is released, the slower the cooler it gets. A firing is
spotted by a sustained rise. Cooling is learned level by level, the rise from
earlier firings, and the habit from which days had one, so a forecast holds
both the heat still in the heater and the firings to come.
"""

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo
from itertools import compress
from math import exp, isfinite, isnan, log, nan
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .const import (
    DAY_SECONDS,
    HOUR_SECONDS,
    QUARTER_SECONDS,
    RECENT_HALF_LIFE,
    FireplacePlan,
)
from .helpers import (
    clock_hour,
    hat_basis,
    is_weekend,
    local_date,
    local_midnight,
    recency,
    weighted_quantiles,
)

type Array = NDArray[np.float64]

# A firing raises the reading this many kW above its lowest of the two hours
# before, and one of the next two quarters stays as high, so the sensor's
# steps and short blips are no firing.
_FIRING_RISE = 0.5
_RISE_WINDOW = 8
# A firing has peaked once its reading is this many kW below its highest.
_PEAKED = 0.1
# Quarters within which rises belong to the same firing, as when refuelled on
# dying embers.
_REFUEL = 16
# Quarters after its start within which a firing peaks.
_PEAK_WITHIN = 48
# Logarithms of the kW above the cold reading where cooling is learned,
# linear between them, and the quarters of readings each needs.
_LEVELS = np.log([0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0])
_LEVEL_QUARTERS = 4.0
# Readings this close to the cold one teach no cooling.
_COLD = 0.05
# Quiet stretches that stay flat do not teach cooling: a 24 h non-declining
# stretch (such as a drifted cold plateau or long steady burn) or a 6 h steady
# hold at elevated power (such as a pellet stove or boiler).
_PLATEAU_QUARTERS = 96
_HOLD_QUARTERS = 24
_HOLD_EXCESS = 1.0
_HOLD_SPAN = 0.05
_PLATEAU_DROP_SHARE = 0.05
_PLATEAU_DROP_MIN = 0.015
# Drop leading low-level cooling knots whose learned rate collapsed below this
# share of the knot above them, so cool() does not stall on residual drift.
_MIN_RATE_RATIO = 0.25
# Lookback quarters for masking an unconfirmed rise at the end of history.
_TAIL_RISE_QUARTERS = 8
# The hourly rate at which the heat above the cold reading is released until
# learned: 0.1 releases about 9.5% of it an hour.
_DEFAULT_COOLING = 0.1
_DEFAULT_COOL_FACTOR = exp(-_DEFAULT_COOLING / 4)
# How alike two days must be for one to tell the other's chance of a firing:
# in mean outdoor °C, and in the share of a usual firing's rise still in the
# heater at firing time.
_TEMPERATURE_WIDTH = 3.0
_SHARE_WIDTH = 0.2
# The weight of a day of the other type, workday or weekend.
_OTHER_TYPE = 0.5
# Firings of a day type before it has its own usual time.
_TYPE_FIRINGS = 3
# Quarters of readings a day needs to teach the habit.
_HABIT_QUARTERS = 48
# The share of a day's quarters with known outdoor °C its mean needs.
_KNOWN_SHARE = 0.75
# A week of release, for the heat stored now.
_RELEASE_QUARTERS = 7 * 96
# Firings per week are counted over the last four weeks at most.
_COUNTED = 28 * DAY_SECONDS
# Uncertain days branched exhaustively (at most 2**5 = 32 scenarios); further
# uncertain days continue with expected firing size so long forecasts stay fast.
_MAX_UNCERTAIN = 5


class FiringPlan(NamedTuple):
    """How firings to come are expected, and firings planned for their days.

    A planned firing is its Unix start and its size relative to the usual
    firing; a size of 0 plans none that day.
    """

    mode: FireplacePlan = FireplacePlan.AUTO
    planned: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class Firing:
    """The quarter before the reading rose, the reading then, and the peak."""

    start: float
    level: float
    peak: float
    # Quarters from the start to the peak, which may still rise while open.
    rise: int
    open: bool = False


class Scenario(NamedTuple):
    """Readings through a forecast with firings on some days, and its chance."""

    probability: float
    readings: Array
    fired: tuple[date, ...]


@dataclass(frozen=True, slots=True)
class HeaterOutlook:
    """What the heater taught, what it holds now, and what is expected of it."""

    # kW the reading settles at when the heater is cold.
    floor: float
    firings: int
    firings_per_week: float | None
    # The usual local firing time in hours after midnight, and half the span
    # of the middle half of the times.
    usual_time: float | None
    time_spread: float | None
    # The usual peak in kW, hours from the start to it, and hours from it
    # until half of it above the cold reading is left.
    usual_peak: float | None
    time_to_peak: float | None
    half_time: float | None
    # kWh still to be released above the cold reading, on the sensor's scale,
    # or None while the live reading is unavailable.
    stored: float | None
    next_firing: datetime | None
    # The chance of a firing on each local day of the forecast.
    chances: tuple[tuple[date, float], ...]
    mode: FireplacePlan


class _Expected(NamedTuple):
    """A firing that may come: its quarter in the forecast, size, and day.

    Its chance is None when certain, else the day's mean °C, whether it is a
    weekend, and the share of the day's usual firings still to come.
    """

    quarter: int
    size: float
    day: date
    chance: tuple[float, bool, float] | None


type _Rising = tuple[float, float, int, float, float]


def _index(start: float, first: int) -> int:
    """The quarter of a time among quarters from the first on."""
    return round(start / QUARTER_SECONDS) - first


def _median(values: Array, weights: Array) -> float:
    return float(weighted_quantiles(values, weights, (0.5,))[0])


def _at(day: date, hour: float, zone: tzinfo) -> float:
    """The Unix time of local hours after a day's midnight."""
    return (local_midnight(day, zone) + timedelta(hours=hour)).timestamp()


def _local_dates(moments: Sequence[float], zone: tzinfo) -> list[date]:
    """Local date of each contiguous quarter timestamp using midnight boundaries."""
    day = local_date(moments[0], zone)
    next_day = day + timedelta(days=1)
    next_start = local_midnight(next_day, zone).timestamp()
    dates: list[date] = []
    for moment in moments:
        while moment >= next_start:
            day = next_day
            next_day = day + timedelta(days=1)
            next_start = local_midnight(next_day, zone).timestamp()
        dates.append(day)
    return dates


def _mean_for(temperatures: Sequence[float], quarters: float) -> float:
    """The mean of a day's known °C, NaN unless most of its quarters are known."""
    known = [temp for temp in temperatures if not isnan(temp)]
    return sum(known) / len(known) if len(known) >= _KNOWN_SHARE * quarters else nan


def _mean(temperatures: Sequence[float], day: date, zone: tzinfo) -> float:
    """The mean of a day's known °C, NaN unless most of its quarters are known."""
    quarters = (_at(day, 24, zone) - _at(day, 0, zone)) / QUARTER_SECONDS
    return _mean_for(temperatures, quarters)


def _share(level: float, floor: float, peak: float) -> float:
    """The share of a usual firing's rise still in the heater."""
    if peak <= floor:
        return 0.0
    return min(1.5, max(0.0, (level - floor) / (peak - floor)))


def _table(times: Sequence[tuple[float, bool, float]]) -> Array:
    """Firing times as rows of an array."""
    return np.array(times, dtype=np.float64).reshape(-1, 3)


def _hours(times: Array, weekend: bool | None) -> tuple[Array, Array]:
    """Firing hours and weights, of a day type once it has enough."""
    if weekend is not None:
        same = times[times[:, 1] == weekend]
        if len(same) >= _TYPE_FIRINGS:
            times = same
    return times[:, 0], times[:, 2]


def _unwrapped(hours: Array, weights: Array) -> Array:
    """Hours moved by whole days to within 12 of their weighted circular mean,
    so a habit around midnight stays together."""
    angles = hours * (np.pi / 12)
    mean = np.arctan2(weights @ np.sin(angles), weights @ np.cos(angles)) * 12 / np.pi
    return hours - 24 * np.round((hours - mean) / 24)


def _usual(times: Array, weekend: bool | None) -> float:
    """The middle local firing hour, of a day type once it has enough."""
    hours, weights = _hours(times, weekend)
    return _median(_unwrapped(hours, weights), weights) % 24


def _spread(times: Array) -> float | None:
    """Half the span of the middle half of the firing hours."""
    if not len(times):
        return None
    hours, weights = times[:, 0], times[:, 2]
    low, high = weighted_quantiles(_unwrapped(hours, weights), weights, (0.25, 0.75))
    return float(high - low) / 2


@dataclass(frozen=True, slots=True)
class Heater:
    """How the reading cools and rises, and when firings come."""

    floor: float = 0.0
    # Logarithms of kW above the floor, and the hourly rate at which it is
    # released.
    levels: tuple[float, ...] = ()
    cooling: tuple[float, ...] = ()
    # The share of a firing's rise reached each quarter from its start; ends at 1.
    shape: tuple[float, ...] = ()
    peak: float | None = None
    # Each firing's local start hour, whether its day is a weekend, and its
    # weight.
    times: tuple[tuple[float, bool, float], ...] = ()
    # Days that teach the habit: mean °C or NaN, the share of a firing's rise
    # left at firing time, weekend, fired, and weight.
    days: tuple[tuple[float, float, bool, bool, float], ...] = ()
    firings: tuple[Firing, ...] = ()
    # The quarters of the hour before the forecast: start and reading.
    tail: tuple[tuple[float, float], ...] = ()
    per_week: float | None = None
    # The known outdoor °C of the last day: start and value, so today's mean
    # takes in its hours already past.
    earlier: tuple[tuple[float, float], ...] = ()
    # Typical mid-rise drop between batches (e.g. ember troughs with glass
    # radiation), below which an active firing before usual peak stays open.
    dip: float = _PEAKED
    # Derived once: the times and days as arrays, the spread and usual times
    # of the firing hours, the baseline prior, and the half time.
    _time_table: Array = field(init=False, repr=False, compare=False)
    _day_table: Array = field(init=False, repr=False, compare=False)
    _time_spread: float | None = field(init=False, repr=False, compare=False)
    _usual_all: float | None = field(init=False, repr=False, compare=False)
    _usual_by_type: tuple[float, float] | None = field(
        init=False, repr=False, compare=False
    )
    _prior: float = field(init=False, repr=False, compare=False)
    _half_time: float | None = field(init=False, repr=False, compare=False)
    _cool_lo: float = field(init=False, repr=False, compare=False)
    _cool_hi: float = field(init=False, repr=False, compare=False)
    _cool_slopes: tuple[float, ...] = field(init=False, repr=False, compare=False)
    _levels_arr: Array = field(init=False, repr=False, compare=False)
    _cooling_arr: Array = field(init=False, repr=False, compare=False)
    _shape_arr: Array = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        times = _table(self.times)
        days = np.array(self.days, dtype=np.float64).reshape(-1, 5).T
        object.__setattr__(self, "_time_table", times)
        object.__setattr__(self, "_day_table", days)
        object.__setattr__(self, "_time_spread", _spread(times))
        object.__setattr__(
            self, "_usual_all", _usual(times, None) if len(times) else None
        )
        object.__setattr__(
            self,
            "_usual_by_type",
            (_usual(times, False), _usual(times, True)) if len(times) else None,
        )
        prior = (
            float((days[4] @ days[3] + 0.5) / (days[4].sum() + 1)) if self.days else 0.0
        )
        object.__setattr__(self, "_prior", prior)
        if self.levels:
            cool_lo = exp(-self.cooling[0] / 4)
            cool_hi = exp(-self.cooling[-1] / 4)
            slopes = tuple(
                (self.cooling[i] - self.cooling[i - 1])
                / (self.levels[i] - self.levels[i - 1])
                for i in range(1, len(self.levels))
            )
        else:
            cool_lo = cool_hi = _DEFAULT_COOL_FACTOR
            slopes = ()
        object.__setattr__(self, "_cool_lo", cool_lo)
        object.__setattr__(self, "_cool_hi", cool_hi)
        object.__setattr__(self, "_cool_slopes", slopes)
        object.__setattr__(self, "_levels_arr", np.array(self.levels, dtype=np.float64))
        object.__setattr__(
            self, "_cooling_arr", np.array(self.cooling, dtype=np.float64)
        )
        object.__setattr__(self, "_shape_arr", np.array(self.shape, dtype=np.float64))
        object.__setattr__(self, "_half_time", self._halving())

    def outlook(
        self,
        mode: FireplacePlan,
        *,
        stored: float | None = None,
        next_firing: datetime | None = None,
        chances: tuple[tuple[date, float], ...] = (),
    ) -> HeaterOutlook:
        """Learned heater metadata, with optional live stored heat and forecast."""
        return HeaterOutlook(
            self.floor,
            len(self.firings),
            self.per_week,
            self._usual_all,
            self._time_spread,
            self.peak,
            (len(self.shape) - 1) / 4 if self.shape else None,
            self._half_time,
            stored,
            next_firing,
            chances,
            mode,
        )

    def cool(self, level: float) -> float:
        """The reading a quarter later without a firing."""
        excess = level - self.floor
        if not (excess > 0):
            return level
        levels = self.levels
        if not levels:
            return self.floor + excess * _DEFAULT_COOL_FACTOR
        x = log(excess)
        if x <= levels[0]:
            return self.floor + excess * self._cool_lo
        if x >= levels[-1]:
            return self.floor + excess * self._cool_hi
        index = bisect_right(levels, x)
        rate = self.cooling[index - 1] + self._cool_slopes[index - 1] * (
            x - levels[index - 1]
        )
        return self.floor + excess * exp(-rate / 4)

    def _cool_array(self, levels: Array) -> Array:
        """Vectorized cool() across multiple parallel scenarios."""
        excess = levels - self.floor
        pos = excess > 0.0
        if not pos.any():
            return levels
        if not self.levels:
            return np.where(pos, self.floor + excess * _DEFAULT_COOL_FACTOR, levels)
        x = np.log(np.where(pos, excess, 1.0))
        rates = np.interp(x, self._levels_arr, self._cooling_arr)
        return np.where(pos, self.floor + excess * np.exp(-rates / 4.0), levels)

    def _day_chances(
        self, day_weights: Array, levels: Array, remaining: float
    ) -> Array:
        """Vectorized _day_chance() across multiple parallel scenarios."""
        assert self.peak is not None
        _, shares, _, fired, _ = self._day_table
        span = self.peak - self.floor
        level_shares = (
            np.clip((levels - self.floor) / span, 0.0, 1.5)
            if span > 0.0
            else np.zeros_like(levels)
        )
        kernel = day_weights[None, :] * np.exp(
            -0.5 * ((shares[None, :] - level_shares[:, None]) / _SHARE_WIDTH) ** 2
        )
        chances: Array = (kernel @ fired + self._prior) / (kernel.sum(axis=1) + 1.0)
        return chances * remaining / (1.0 - chances * (1.0 - remaining))

    def _later(self, weekend: bool, hour: float) -> tuple[float, float] | None:
        """The share of the usual firings at a local hour or later, and their
        middle."""
        hours, weights = _hours(self._time_table, weekend)
        later = hours >= hour
        if not later.any():
            return None
        share = float(weights[later].sum() / weights.sum())
        return share, _median(hours[later], weights[later])

    def _day_weights(self, temperature: float, weekend: bool) -> Array:
        """Per-history-day weights from outdoor temperature and day type."""
        temps, _, weekends, _, weights = self._day_table
        kernel: Array = weights * np.where(weekends == weekend, 1.0, _OTHER_TYPE)
        if not isnan(temperature):
            known = np.isfinite(temps)
            if known.any():
                diff = np.where(known, temps, temperature) - temperature
                alike = np.exp(-0.5 * (diff / _TEMPERATURE_WIDTH) ** 2)
                kernel *= np.where(known, alike, 0.0)
        return kernel

    def _chance_with(self, day_weights: Array, level: float) -> float:
        assert self.peak is not None
        _, shares, _, fired, _ = self._day_table
        share = _share(level, self.floor, self.peak)
        kernel = day_weights * np.exp(-0.5 * ((shares - share) / _SHARE_WIDTH) ** 2)
        return float((kernel @ fired + self._prior) / (kernel.sum() + 1))

    def chance(self, temperature: float, level: float, weekend: bool) -> float:
        """The chance of a firing on a day, from the days like it.

        Days count by how alike they are in outdoor temperature, in the heat
        left in the heater, and in type; the share of all days with a firing
        stands in for one more such day.
        """
        if not self.days:
            return 0.0
        return self._chance_with(self._day_weights(temperature, weekend), level)

    def _expected_peak(self, low: float, current: float, quarters: int) -> float:
        """The usual peak, scaled by how far the rise is ahead of the usual one."""
        if self.peak is None or not self.shape:
            return current
        rise = max(0.0, self.peak - low)
        reached = self.shape[min(quarters, len(self.shape) - 1)]
        if rise > 0 and reached >= 0.25:
            rise *= min(2.0, max(0.5, (current - low) / (rise * reached)))
        return max(current, low + rise)

    def _progress(self, stamp: float, current: float) -> _Rising | None:
        """A firing under way: the reading at its start, its expected peak, and
        the quarters since its start."""
        if not isfinite(current):
            return None
        last = self.firings[-1] if self.firings else None
        if (
            last is not None
            and last.open
            and stamp - last.start < _PEAK_WITHIN * QUARTER_SECONDS
        ):
            start, low, high = last.start, last.level, last.peak
        else:
            # A rise not yet learned comes at or after the last closed firing's
            # peak, so its rising flank cannot be mistaken for a new firing.
            # Check the last hour first so normal firings anchor at their recent
            # trough; fall back to two hours only for slow lagged rises.
            peak_at = None if last is None else last.start + last.rise * QUARTER_SECONDS
            found: tuple[float, float, float] | None = None
            for window in (HOUR_SECONDS, 2 * HOUR_SECONDS):
                since = stamp - window
                if peak_at is not None and peak_at > since:
                    since = peak_at
                before = [(at, kw) for at, kw in self.tail if at >= since]
                if len(before) < 2:
                    continue
                cand_low = min(kw for _, kw in before)
                cand_start = max(at for at, kw in before if kw == cand_low)
                cand_high = max(kw for at, kw in before if at >= cand_start)
                if current - cand_low >= _FIRING_RISE and (
                    current - cand_low >= 2 * _FIRING_RISE
                    or before[-1][1] - cand_low >= _FIRING_RISE / 2
                ):
                    found = (cand_start, cand_low, cand_high)
                    break
            if found is None:
                return None
            start, low, high = found
        # A firing whose reading has turned down past the typical mid-rise dip
        # (or past _PEAKED once the usual rise duration is reached) has peaked.
        quarters = round((stamp - start) / QUARTER_SECONDS)
        limit = self.dip if self.shape and quarters < len(self.shape) - 1 else _PEAKED
        if current < high - limit:
            return None
        scale_level = max(current, high) if self.dip > _PEAKED else current
        return low, self._expected_peak(low, scale_level, quarters), quarters, 1.0, low

    def _day_chance(self, day_weights: Array, level: float, remaining: float) -> float:
        chance = self._chance_with(day_weights, level)
        # Only the share of the day's usual firings still to come counts.
        return chance * remaining / (1 - chance * (1 - remaining))

    def _step(
        self, level: float, rising: _Rising | None
    ) -> tuple[float, _Rising | None]:
        """Advance the heater one quarter without starting a new firing."""
        shape = self.shape
        if rising is None or not shape:
            return self.cool(level), None
        low, peak, quarters, chance, cold = rising
        quarters += 1
        top = len(shape) - 1
        reached = shape[quarters] if quarters < top else 1.0
        fire = max(low, low + (peak - low) * reached)
        if chance < 1.0:
            cold = self.cool(cold)
            nxt = (1.0 - chance) * cold + chance * fire
        else:
            nxt = max(level, fire)
        if quarters < top:
            return nxt, (low, peak, quarters, chance, cold)
        return nxt, None

    def _start_firing(
        self,
        level: float,
        size: float,
        rising: _Rising | None = None,
        chance: float = 1.0,
    ) -> _Rising | None:
        assert self.peak is not None
        if not self.shape or size <= 0.0 or chance <= 0.0:
            return rising
        target = level + max(0.0, self.peak - level) * size
        if target <= level or (
            rising is not None
            and rising[3] * max(0.0, rising[1] - level) >= chance * (target - level)
        ):
            return rising
        return level, target, 0, chance, level

    def _advance(
        self,
        readings: list[float],
        begin: int,
        stop: int,
        level: float,
        rising: _Rising | None,
        certain: Mapping[int, float],
    ) -> tuple[float, _Rising | None]:
        """Fill readings[begin:stop], applying certain firings."""
        for i in range(begin, stop):
            if i:
                level, rising = self._step(level, rising)
            if certain and (size := certain.get(i)) is not None:
                rising = self._start_firing(level, size, rising)
            readings[i] = level
        return level, rising

    def _expected(
        self,
        moments: Sequence[float],
        temperatures: Sequence[float],
        dates: Sequence[date],
        zone: tzinfo,
        plan: FiringPlan,
        fired_today: bool,
    ) -> list[_Expected]:
        """The firing that may come on each day of the forecast, given the day
        of each moment."""
        if self.peak is None:
            return []
        stamp, today = moments[0], dates[0]
        now = clock_hour(datetime.fromtimestamp(stamp, zone))
        # Today's mean takes in its hours already past, like the habit's days.
        days: dict[date, list[float]] = {
            today: [
                temperature
                for start, temperature in self.earlier
                if local_date(start, zone) == today
            ]
        }
        for day, temperature in zip(dates, temperatures, strict=True):
            days.setdefault(day, []).append(temperature)
        # A firing is planned for its local date.
        planned = {
            local_date(start, zone): (start, size) for start, size in plan.planned
        }
        expected: list[_Expected] = []
        usual_by_type = self._usual_by_type
        for day, temps in days.items():
            if day == today and fired_today:
                continue
            weekend = is_weekend(day)
            remaining: float | None = None
            if day in planned:
                at, size = planned[day]
                if size <= 0:
                    continue
            elif (
                plan.mode is FireplacePlan.OFF
                or usual_by_type is None
                or (plan.mode is FireplacePlan.AUTO and not self.days)
            ):
                continue
            else:
                hour, size = usual_by_type[weekend], 1.0
                if plan.mode is FireplacePlan.AUTO:
                    remaining = 1.0
                    if day == today:
                        # Once some usual firing times have passed today, only
                        # the later firings count, at their middle.
                        later = self._later(weekend, now)
                        if later is None:
                            continue
                        if later[0] < 1:
                            remaining, hour = later
                at = _at(day, hour, zone)
            # Keep every day's firing on that local day even when spring-forward
            # skips 23:00 (e.g. America/Nuuk), preserving monotonic quarter order.
            at = min(
                at,
                local_midnight(day + timedelta(days=1), zone).timestamp()
                - QUARTER_SECONDS,
            )
            index = int((at - stamp) // QUARTER_SECONDS)
            if index < 0 and remaining is None:
                if len(dates) < 2 or dates[1] != day:
                    # The day ends first, and with it the firing it was late for.
                    continue
                # A certain firing that is late is expected in the next quarter.
                index = 1
            if index >= len(moments):
                continue
            expected.append(
                _Expected(
                    # A time in an hour the clocks repeat may fall just before now.
                    max(0, index),
                    size,
                    day,
                    None
                    if remaining is None
                    else (_mean(temps, day, zone), weekend, remaining),
                )
            )
        return expected

    def _advance_leaves(
        self,
        leaves: Sequence[
            tuple[float, _Rising | None, float, tuple[date, ...], list[float]]
        ],
        cursor: int,
        count: int,
        certain: Mapping[int, float],
        dynamic: Mapping[int, tuple[date, Array, float]] | None,
        certain_days: set[date],
        day_order: Mapping[date, int],
        day_totals: dict[date, float],
    ) -> list[Scenario]:
        """Advance all branched scenario leaves together using vectorized NumPy."""
        s_count = len(leaves)
        out = np.empty((s_count, count), dtype=np.float64)
        level = np.empty(s_count, dtype=np.float64)
        probs = np.empty(s_count, dtype=np.float64)
        r_active = np.zeros(s_count, dtype=bool)
        r_low = np.zeros(s_count, dtype=np.float64)
        r_peak = np.zeros(s_count, dtype=np.float64)
        r_quarters = np.zeros(s_count, dtype=np.int64)
        r_chance = np.ones(s_count, dtype=np.float64)
        r_cold = np.zeros(s_count, dtype=np.float64)
        for k, (lv, rising, prob, _, prefix) in enumerate(leaves):
            out[k, :cursor] = prefix
            level[k] = lv
            probs[k] = prob
            if rising is not None:
                r_active[k] = True
                r_low[k], r_peak[k], r_quarters[k], r_chance[k], r_cold[k] = rising
        shape_arr = self._shape_arr
        top = len(shape_arr) - 1
        peak = self.peak

        def start_batch(size: float, chance: float | Array) -> None:
            nonlocal r_active, r_low, r_peak, r_quarters, r_chance, r_cold
            if top <= 0 or size <= 0.0 or peak is None:
                return
            target = level + np.maximum(0.0, peak - level) * size
            existing = np.where(
                r_active, r_chance * np.maximum(0.0, r_peak - level), -1.0
            )
            begin = (
                (chance > 0.0)
                & (target > level)
                & (chance * (target - level) > existing)
            )
            if begin.any():
                r_active = r_active | begin
                r_low = np.where(begin, level, r_low)
                r_peak = np.where(begin, target, r_peak)
                r_quarters = np.where(begin, 0, r_quarters)
                r_chance = np.where(begin, chance, r_chance)
                r_cold = np.where(begin, level, r_cold)

        for i in range(cursor, count):
            if i:
                cooled = self._cool_array(level)
                if top > 0 and r_active.any():
                    r_quarters = np.where(r_active, r_quarters + 1, r_quarters)
                    reached = shape_arr[np.minimum(r_quarters, top)]
                    fire = np.maximum(r_low, r_low + (r_peak - r_low) * reached)
                    blended = r_active & (r_chance < 1.0)
                    if blended.any():
                        r_cold = np.where(blended, self._cool_array(r_cold), r_cold)
                        nxt_rise = np.where(
                            blended,
                            (1.0 - r_chance) * r_cold + r_chance * fire,
                            np.maximum(level, fire),
                        )
                    else:
                        nxt_rise = np.maximum(level, fire)
                    level = np.where(r_active, nxt_rise, cooled)
                    r_active = r_active & (r_quarters < top)
                else:
                    level = cooled
            if certain and (size := certain.get(i)) is not None:
                start_batch(size, 1.0)
            elif dynamic is not None and (info := dynamic.get(i)) is not None:
                day, day_weights, remaining = info
                chances = self._day_chances(day_weights, level, remaining)
                day_totals[day] = day_totals.get(day, 0.0) + float(probs @ chances)
                start_batch(1.0, chances)
            out[:, i] = level
        return [
            Scenario(
                prob,
                out[k],
                tuple(sorted((*certain_days, *fired), key=day_order.__getitem__)),
            )
            for k, (_, _, prob, fired, _) in enumerate(leaves)
        ]

    def forecast(
        self,
        moments: Sequence[float],
        temperatures: Sequence[float],
        current: float,
        zone: tzinfo,
        plan: FiringPlan,
    ) -> tuple[list[Scenario], HeaterOutlook]:
        """Readings in every combination of the uncertain firings, and their chances.

        Takes contiguous quarter starts from the current one, and their
        outdoor temperatures, NaN where unknown. A firing's chance depends on
        the heat left in the heater, so it follows the firings before it.
        """
        stamp = moments[0]
        count = len(moments)
        progress = self._progress(stamp, current)
        dates = _local_dates(moments, zone)
        today = dates[0]
        starts = [firing.start for firing in self.firings]
        if progress is not None:
            # A firing under way counts for the day it started.
            starts.append(stamp - progress[2] * QUARTER_SECONDS)
        fired_today = any(local_date(start, zone) == today for start in starts)
        expected = self._expected(moments, temperatures, dates, zone, plan, fired_today)
        certain = {f.quarter: f.size for f in expected if f.chance is None}
        certain_days = {f.day for f in expected if f.chance is None}
        uncertain = [
            (f, self._day_weights(f.chance[0], f.chance[1]), f.chance[2])
            for f in expected
            if f.chance is not None
        ]
        branched = uncertain[:_MAX_UNCERTAIN]
        dynamic = (
            {
                f.quarter: (f.day, day_weights, remaining)
                for f, day_weights, remaining in uncertain[_MAX_UNCERTAIN:]
            }
            if len(uncertain) > _MAX_UNCERTAIN
            else None
        )
        day_totals: dict[date, float] = {}
        day_order = {f.day: pos for pos, f in enumerate(expected)}
        if not branched:
            readings = [0.0] * count
            self._advance(readings, 0, count, current, progress, certain)
            ordered = tuple(sorted(certain_days, key=day_order.__getitem__))
            scenarios = [Scenario(1.0, np.array(readings, dtype=np.float64), ordered)]
        else:
            leaves: list[
                tuple[float, _Rising | None, float, tuple[date, ...], list[float]]
            ] = []
            leaf_cursor = branched[-1][0].quarter + 1

            def walk(
                branch_idx: int,
                cursor: int,
                level: float,
                rising: _Rising | None,
                probability: float,
                fired: tuple[date, ...],
                prefix: list[float],
            ) -> None:
                if branch_idx == len(branched):
                    leaves.append((level, rising, probability, fired, prefix.copy()))
                    return
                firing, day_weights, remaining = branched[branch_idx]
                target = firing.quarter
                level, rising = self._advance(
                    prefix, cursor, target + 1, level, rising, certain
                )
                chance = self._day_chance(day_weights, level, remaining)
                day_totals[firing.day] = day_totals.get(firing.day, 0.0) + (
                    probability * chance
                )
                walk(
                    branch_idx + 1,
                    target + 1,
                    level,
                    rising,
                    probability * (1.0 - chance),
                    fired,
                    prefix,
                )
                walk(
                    branch_idx + 1,
                    target + 1,
                    level,
                    self._start_firing(level, firing.size, rising),
                    probability * chance,
                    (*fired, firing.day),
                    prefix,
                )

            walk(0, 0, current, progress, 1.0, (), [0.0] * leaf_cursor)
            scenarios = self._advance_leaves(
                leaves,
                leaf_cursor,
                count,
                certain,
                dynamic,
                certain_days,
                day_order,
                day_totals,
            )
        total = sum(scenario.probability for scenario in scenarios)
        scenarios = [
            scenario._replace(probability=scenario.probability / total)
            for scenario in scenarios
        ]
        chances = {
            day: 1.0
            if (day == today and fired_today) or day in certain_days
            else day_totals.get(day, 0.0) / total
            for day in dict.fromkeys(dates)
        }
        next_firing = next(
            (
                datetime.fromtimestamp(moments[firing.quarter], UTC)
                for firing in expected
                if chances[firing.day] >= 0.5
            ),
            None,
        )
        stored = 0.0
        level, rising = current, progress
        for i in range(_RELEASE_QUARTERS):
            if i:
                level, rising = self._step(level, rising)
            excess = level - self.floor
            if excess > 0.0:
                stored += excess
            elif rising is None:
                break
        return scenarios, self.outlook(
            plan.mode,
            stored=stored / 4,
            next_firing=next_firing,
            chances=tuple(chances.items()),
        )

    def _halving(self) -> float | None:
        """Hours from the usual peak until half of it above the floor is left."""
        if self.peak is None or self.peak <= self.floor:
            return None
        half = (self.peak + self.floor) / 2
        level = self.peak
        for quarter in range(1, _RELEASE_QUARTERS + 1):
            level = self.cool(level)
            if level <= half:
                return quarter / 4
        return None


def learn_heater(
    starts: Array,
    readings: Array,
    temperatures: Array,
    floor: float,
    stamp: float,
    zone: tzinfo,
) -> Heater | None:
    """Learn from quarters before a time, with readings NaN where unknown."""
    known = np.isfinite(readings)
    if not known.any():
        return None
    offsets = np.rint(starts[known] / QUARTER_SECONDS).astype(np.int64)
    first = int(offsets[0])
    grid = np.full(int(offsets[-1]) - first + 1, np.nan)
    grid[offsets - first] = readings[known]
    stamp_q = round(stamp / QUARTER_SECONDS)
    firings = _firings(grid, first, stamp_q)
    weights = recency(
        np.array([firing.start for firing in firings], dtype=np.float64),
        stamp,
        RECENT_HALF_LIFE,
    )
    if len(firings) >= 2 and not firings[-1].open:
        prior, prior_w = firings[:-1], weights[:-1]
        prior_dip = _mid_rise_dip(grid, first, prior, prior_w)
        if prior_dip > _PEAKED:
            prior_top = len(_shape(grid, first, prior, prior_w)) - 1
            last_f = firings[-1]
            last_idx = len(grid) - 1
            if (
                stamp_q - (first + _index(last_f.start, first)) < prior_top
                and stamp_q - (first + last_idx) <= 2
                and float(grid[last_idx]) >= last_f.peak - prior_dip
            ):
                firings[-1] = Firing(
                    last_f.start, last_f.level, last_f.peak, last_f.rise, open=True
                )
    closed = np.array([not firing.open for firing in firings], dtype=bool)
    levels, cooling = _cooling(grid, first, firings, floor, stamp)
    times = []
    for firing, weight in zip(firings, weights.tolist(), strict=True):
        local = datetime.fromtimestamp(firing.start, zone)
        times.append((clock_hour(local), is_weekend(local.date()), weight))
    shape: tuple[float, ...] = ()
    peak = None
    dip = _PEAKED
    days: tuple[tuple[float, float, bool, bool, float], ...] = ()
    if closed.any():
        complete = list(compress(firings, closed))
        shape = _shape(grid, first, complete, weights[closed])
        dip = _mid_rise_dip(grid, first, complete, weights[closed])
        peak = _median(np.array([firing.peak for firing in complete]), weights[closed])
        days = _habit(
            grid,
            first,
            starts,
            temperatures,
            firings,
            _table(times),
            floor,
            peak,
            stamp,
            zone,
        )
    counted = min(_COUNTED, stamp - float(starts[known][0]))
    recent = sum(firing.start >= stamp - _COUNTED for firing in firings)
    last = known & (starts >= stamp - 2 * HOUR_SECONDS)
    # A day lasts 25 hours when the clocks are turned back.
    past = np.isfinite(temperatures) & (starts >= stamp - DAY_SECONDS - HOUR_SECONDS)
    return Heater(
        floor,
        levels,
        cooling,
        shape,
        peak,
        tuple(times),
        days,
        tuple(firings),
        tuple(zip(starts[last].tolist(), readings[last].tolist(), strict=True)),
        recent * 7 * DAY_SECONDS / counted if counted >= DAY_SECONDS else None,
        tuple(zip(starts[past].tolist(), temperatures[past].tolist(), strict=True)),
        dip,
    )


def _firings(grid: Array, first: int, stamp_quarter: int) -> list[Firing]:
    """Firings in quarters of readings from the first quarter on, NaN unknown."""
    size = len(grid)
    if size < 4:
        return []
    finite = np.isfinite(grid)
    low_src = np.where(finite, grid, np.inf)
    high_src = np.where(finite, grid, -np.inf)
    low_1h = np.full(size, np.inf)
    low = np.full(size, np.inf)
    count = np.zeros(size, dtype=np.int64)
    for shift in range(1, min(_RISE_WINDOW, size - 1) + 1):
        np.minimum(low[shift:], low_src[: size - shift], out=low[shift:])
        if shift <= 4:
            np.minimum(low_1h[shift:], low_src[: size - shift], out=low_1h[shift:])
        count[shift:] += finite[: size - shift]
    later = np.full(size, -np.inf)
    for shift in (1, 2):
        np.maximum(later[: size - shift], high_src[shift:], out=later[: size - shift])
    with np.errstate(invalid="ignore"):
        rising = (
            (count >= 2) & (grid - low >= _FIRING_RISE) & (later - low >= _FIRING_RISE)
        )
    groups: list[list[int]] = []
    for index in np.flatnonzero(rising).tolist():
        if groups and index - groups[-1][-1] <= _REFUEL:
            groups[-1].append(index)
        else:
            groups.append([index])
    heads: list[tuple[int, float]] = []
    for group in groups:
        idx = group[0]
        # Prefer the 1-hour trough when it already cleared _FIRING_RISE so
        # hourly-expanded statistics do not reach back into an extra cold hour;
        # fall back to the 2-hour trough only for slow lagged rises.
        if (
            grid[idx] - low_1h[idx] >= _FIRING_RISE
            and later[idx] - low_1h[idx] >= _FIRING_RISE
        ):
            level = float(low_1h[idx])
            win = 4
        else:
            level = float(low[idx])
            win = _RISE_WINDOW
        # The last quarter at the lowest reading before the rise.
        start = max(i for i in range(max(0, idx - win), idx) if grid[i] == level)
        heads.append((start, level))
    firings = []
    last = size - 1
    for n, (start, level) in enumerate(heads):
        end = min(start + _PEAK_WITHIN, size)
        if n + 1 < len(heads):
            end = min(end, heads[n + 1][0])
        peak = start + int(np.nanargmax(grid[start:end]))
        firings.append(
            Firing(
                (first + start) * QUARTER_SECONDS,
                level,
                float(grid[peak]),
                peak - start,
                open=(
                    peak >= last - 1
                    and stamp_quarter - (first + start) < _PEAK_WITHIN
                    and stamp_quarter - (first + peak) <= 2
                    and float(grid[last]) >= float(grid[peak]) - _PEAKED
                ),
            )
        )
    return firings


def _mid_rise_dip(
    grid: Array, first: int, firings: Sequence[Firing], weights: Array
) -> float:
    """Typical drop between batches before a firing peaks, at least _PEAKED."""
    dips = []
    for firing in firings:
        start = _index(firing.start, first)
        seg = grid[start : start + firing.rise + 1]
        known = seg[np.isfinite(seg)]
        dips.append(float((np.maximum.accumulate(known) - known).max()))
    return max(_PEAKED, _median(np.array(dips, dtype=np.float64), weights))


def _cover(size: int, starts: NDArray[np.intp], width: int) -> NDArray[np.bool_]:
    """Boolean mask of indices covered by any [s, s + width) window."""
    diff = np.zeros(size + 1, dtype=np.int64)
    np.add.at(diff, starts, 1)
    np.add.at(diff, starts + width, -1)
    return np.cumsum(diff[:-1]) > 0


def _cooling(
    grid: Array, first: int, firings: Sequence[Firing], floor: float, stamp: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The hourly rate at which the heat above the floor is released at each
    learned level.

    Learned from the readings an hour apart outside firings' rises, trailing
    unconfirmed rises, and sustained flat stretches.
    """
    size = len(grid)
    if size <= 4:
        return (), ()
    finite = np.isfinite(grid)
    rising = np.zeros(size, dtype=np.int64)
    rebound_skip = np.zeros(size - 4, dtype=bool)
    peak_end = 0
    for idx_f, firing in enumerate(firings):
        start = _index(firing.start, first)
        if firing.open:
            stop = min(size, start + _PEAK_WITHIN + 1)
            rising[start:stop] = 1
            peak_end = max(peak_end, stop)
            continue
        peak = start + firing.rise
        rising[start:peak] = 1
        end_mask = min(size, peak + 1)
        # Skip cooling pairs contaminated by a sustained post-peak secondary
        # climb within _PEAK_WITHIN (e.g. lagged stone-shell peak after a glass
        # flame spike), while preserving steep flame drops starting above it.
        bound = min(size, start + _PEAK_WITHIN)
        if idx_f + 1 < len(firings):
            bound = min(bound, _index(firings[idx_f + 1].start, first))
        if peak + 2 < bound:
            seg = grid[peak:bound]
            seg_fin = finite[peak:bound]
            run_min = np.minimum.accumulate(np.where(seg_fin, seg, np.inf))
            sustained = np.where(seg_fin, seg - run_min, -np.inf) >= _PEAKED
            if int(np.count_nonzero(sustained)) >= 2:
                rebound_max = float(np.where(sustained, seg, -np.inf).max())
                p2_rel = int(np.flatnonzero(sustained & (seg == rebound_max))[-1])
                trough_val = float(run_min[p2_rel])
                trough_rel = int(np.flatnonzero(seg[: p2_rel + 1] == trough_val)[-1])
                r_lo = peak + trough_rel
                r_hi = peak + p2_rel
                rebound_skip[min(r_lo, size - 4) : min(r_hi, size - 4)] = True
                pre_hi = min(r_lo, size - 4)
                pre_lo = min(max(peak, r_lo - 3), pre_hi)
                rebound_skip[pre_lo:pre_hi] |= grid[pre_lo:pre_hi] <= rebound_max
                end_mask = max(end_mask, r_hi + 1)
        peak_end = max(peak_end, end_mask)
    # Mask a nascent rise at the end of history before _firings() confirms it.
    win_lo = max(peak_end, size - 1 - _TAIL_RISE_QUARTERS)
    if win_lo < size - 1:
        seg = grid[win_lo : size - 1]
        seg_min = float(np.where(finite[win_lo : size - 1], seg, np.inf).min())
        if grid[-1] - seg_min >= _FIRING_RISE / 2:
            rise_start = win_lo + int(np.flatnonzero(seg == seg_min)[-1])
            rising[rise_start:] = 1
    totals = np.empty(size + 1, dtype=np.int64)
    totals[0] = 0
    np.cumsum(rising, out=totals[1:])
    now, later = grid[:-4], grid[4:]
    # rising[j] marks rising step j -> j+1, so [i, i+4] has no rising step iff
    # rising[i : i+4] is all zero.
    quiet = (totals[4:-1] == totals[:-5]) & ~rebound_skip
    excess = now - floor
    use = quiet & np.isfinite(later) & (excess > _COLD)
    if not use.any():
        return (), ()
    flat = np.zeros(size, dtype=bool)
    val_cs = np.concatenate(([0.0], np.cumsum(np.where(finite, grid, 0.0))))
    fin_cs = np.concatenate(([0], np.cumsum(finite, dtype=np.int64)))
    if size >= _PLATEAU_QUARTERS:
        w = _PLATEAU_QUARTERS
        half = w // 2
        q_win = totals[w:] == totals[:-w]
        n1 = fin_cs[half:-half] - fin_cs[:-w]
        n2 = fin_cs[w:] - fin_cs[half:-half]
        ok = q_win & (n1 >= half // 2) & (n2 >= half // 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            m1 = (val_cs[half:-half] - val_cs[:-w]) / np.maximum(n1, 1)
            m2 = (val_cs[w:] - val_cs[half:-half]) / np.maximum(n2, 1)
        win_ex = np.maximum(0.0, 0.5 * (m1 + m2) - floor)
        thresh = np.maximum(_PLATEAU_DROP_SHARE * win_ex, _PLATEAU_DROP_MIN)
        flat |= _cover(size, np.flatnonzero(ok & ((m1 - m2) <= thresh)), w)
    if size >= _HOLD_QUARTERS:
        w = _HOLD_QUARTERS
        q_win = totals[w:] == totals[:-w]
        n_win = fin_cs[w:] - fin_cs[:-w]
        w_min = np.lib.stride_tricks.sliding_window_view(
            np.where(finite, grid, np.inf), w
        ).min(axis=1)
        w_max = np.lib.stride_tricks.sliding_window_view(
            np.where(finite, grid, -np.inf), w
        ).max(axis=1)
        starts_h = np.flatnonzero(
            q_win
            & (n_win >= w - 4)
            & (w_min - floor >= _HOLD_EXCESS)
            & (w_max - w_min <= _HOLD_SPAN)
        )
        flat |= _cover(size, starts_h, w)
    use &= ~flat[:-4]
    indices = np.flatnonzero(use)
    excess = excess[indices]
    drop = now[indices] - later[indices]
    weights = recency(
        (first + indices).astype(np.float64) * QUARTER_SECONDS,
        stamp,
        RECENT_HALF_LIFE,
    )
    shares = hat_basis(np.log(excess), _LEVELS)
    held = (weights * excess) @ shares
    valid = (shares.sum(axis=0) >= _LEVEL_QUARTERS) & (held > 0)
    ratio = np.clip(((weights * drop) @ shares)[valid] / held[valid], 0.0, 0.95)
    rates = np.where(ratio > 0, -np.log1p(-ratio), 0.0)
    pos = rates > 0
    if not pos.any():
        return (), ()
    levels, rates = _LEVELS[valid][pos], rates[pos]
    while len(rates) > 1 and rates[0] < _MIN_RATE_RATIO * rates[1]:
        levels, rates = levels[1:], rates[1:]
    return tuple(levels.tolist()), tuple(rates.tolist())


def _is_hourly_block(grid: Array, first: int, start: int, peak: int) -> bool:
    """Whether every clock hour from start through peak repeats one value."""
    h0 = ((first + start) // 4) * 4 - first
    h1 = ((first + peak) // 4) * 4 - first
    if h0 < 0 or h1 + 4 > len(grid) or h1 <= h0:
        return False
    blocks = grid[h0 : h1 + 4].reshape(-1, 4)
    return bool(np.isfinite(blocks).all() and np.all(blocks == blocks[:, :1]))


def _shape(
    grid: Array, first: int, firings: Sequence[Firing], weights: Array
) -> tuple[float, ...]:
    """The mean share of the rise reached each quarter, over the usual quarters
    to the peak, with each firing stretched to them.

    Firings expanded from hourly statistics repeat each hourly mean across its
    four quarters; sampling once per clock hour restores the midpoint-to-midpoint
    rise instead of a staircase.
    """
    rises: list[int] = []
    hourly_spans: list[tuple[int, int] | None] = []
    for firing in firings:
        start = _index(firing.start, first)
        peak = start + firing.rise
        if _is_hourly_block(grid, first, start, peak):
            h0 = ((first + start) // 4) * 4 - first
            h1 = ((first + peak) // 4) * 4 - first
            hourly_spans.append((h0, h1))
            rises.append(h1 - h0)
        else:
            hourly_spans.append(None)
            rises.append(firing.rise)
    top = max(1, round(_median(np.array(rises, dtype=np.float64), weights)))
    curves = []
    for firing, span in zip(firings, hourly_spans, strict=True):
        if span is not None:
            h0, h1 = span
            sampled = grid[h0 : h1 + 1 : 4]
            steps = np.arange(len(sampled), dtype=np.float64) * 4.0
            reached = (sampled - firing.level) / (firing.peak - firing.level)
            curves.append(
                np.interp(np.linspace(0.0, steps[-1], top + 1), steps, reached)
            )
        else:
            start = _index(firing.start, first)
            segment = grid[start : start + firing.rise + 1]
            steps = np.arange(len(segment), dtype=np.float64)
            known = np.isfinite(segment)
            reached = (segment[known] - firing.level) / (firing.peak - firing.level)
            curves.append(
                np.interp(np.linspace(0, firing.rise, top + 1), steps[known], reached)
            )
    shape = np.clip(np.average(curves, axis=0, weights=weights), 0.0, 1.0)
    shape[0], shape[-1] = 0.0, 1.0
    return tuple(np.maximum.accumulate(shape).tolist())


def _reading_near(grid: Array, first: int, at: float) -> float | None:
    """The known reading nearest a time, within an hour, the earlier of two as
    near."""
    center = _index(at, first)
    for distance in range(5):
        for index in (center - distance, center + distance) if distance else (center,):
            if 0 <= index < len(grid) and not isnan(grid[index]):
                return float(grid[index])
    return None


def _habit(
    grid: Array,
    first: int,
    starts: Array,
    temperatures: Array,
    firings: Sequence[Firing],
    times: Array,
    floor: float,
    peak: float,
    stamp: float,
    zone: tzinfo,
) -> tuple[tuple[float, float, bool, bool, float], ...]:
    """Days before today with enough readings: how they were, and if fired.

    The heat left in the heater is read where the day's first firing started,
    or else at the usual time.
    """
    today = local_date(stamp, zone)
    first_day = local_date(first * QUARTER_SECONDS, zone)
    usual_by_type = (_usual(times, False), _usual(times, True))
    firsts: dict[date, Firing] = {}
    for firing in firings:
        firsts.setdefault(local_date(firing.start, zone), firing)
    start_list = starts.tolist()
    temp_list = temperatures.tolist()
    grid_len = len(grid)
    known_prefix = np.empty(grid_len + 1, dtype=np.int64)
    known_prefix[0] = 0
    np.cumsum(np.isfinite(grid), out=known_prefix[1:])
    days = []
    day = first_day
    day_start = local_midnight(day, zone).timestamp()
    pos = bisect_left(start_list, day_start)
    while day < today:
        next_day = day + timedelta(days=1)
        next_start = local_midnight(next_day, zone).timestamp()
        end_pos = bisect_left(start_list, next_start, pos)
        if end_pos > pos:
            lo = max(0, round(day_start / QUARTER_SECONDS) - first)
            hi = min(grid_len, round(next_start / QUARTER_SECONDS) - first)
            if hi > lo and int(known_prefix[hi] - known_prefix[lo]) >= _HABIT_QUARTERS:
                weekend = is_weekend(day)
                first_firing = firsts.get(day)
                level = (
                    first_firing.level
                    if first_firing is not None
                    else _reading_near(
                        grid,
                        first,
                        min(
                            _at(day, usual_by_type[weekend], zone),
                            next_start - QUARTER_SECONDS,
                        ),
                    )
                )
                if level is not None:
                    quarters = (next_start - day_start) / QUARTER_SECONDS
                    days.append(
                        (
                            _mean_for(temp_list[pos:end_pos], quarters),
                            _share(level, floor, peak),
                            weekend,
                            first_firing is not None,
                            recency(day_start, stamp, RECENT_HALF_LIFE),
                        )
                    )
        pos = end_pos
        day = next_day
        day_start = next_start
    return tuple(days)
