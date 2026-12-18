"""Quarter-hour and hourly heating history storage and aggregation."""

from bisect import bisect_left, bisect_right
from collections.abc import Collection, Iterable, Sequence
from copy import copy
from datetime import datetime, tzinfo
from itertools import count
from math import inf, isnan
from operator import itemgetter
from typing import NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

from .const import (
    DAY_SECONDS,
    HOUR_SECONDS,
    QUARTER_SECONDS,
    ROUTINE_HISTORY,
    WEATHER_HISTORY,
    Mode,
    quarter_start,
)
from .cop import _heat_output
from .helpers import Array, recency, weighted_quantiles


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
_ROUTINE = ROUTINE_HISTORY.total_seconds()
_WEATHER = WEATHER_HISTORY.total_seconds()
# kW above the cold reading where external heat counts as on.
_FIRE_ON = 0.2
# Heating below this many kW stood idle; while external heat was on, the rooms
# may have warmed beyond their need, so such hours and recovery are left out.
_IDLE = 0.05
_SETTLING = 2 * HOUR_SECONDS
# An hour whose quarter temperatures differ by more than this may hold a faulty
# reading and leaves its hourly temperature unknown. Colder hours are faults.
_STEADY = 5.0
_PLAUSIBLE = -70.0
# Cold-reading estimation: sustained flat stretches near the bottom of recent
# readings, so brief dips or 1-LSB chatter do not pin the floor below idle.
_FLOOR_WINDOW = 24
_FLOOR_MIN_HOURS = 18
_FLOOR_AFTER_HOURS = 6
_FLOOR_BAND = 0.15
_FLOOR_DROP = 0.02
_FLOOR_HALF_LIFE = 4 * DAY_SECONDS
_FLOOR_QUANTILE = 0.75
# Heating electricity in kWh before a measured COP is shown.
_MEASURED_KWH = 0.1
_REVISIONS = count()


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


def _row_array(row: Row) -> Array:
    return np.array(
        [np.nan if value is None else value for value in row], dtype=np.float64
    ).reshape(1, len(Row._fields))


def _rows(array: Array) -> list[Row]:
    return [
        Row._make(None if isnan(value) else value for value in values)
        for values in array.tolist()
    ]


def _hourly(quarters: Array) -> Array:
    """Average sorted hours with three quarters; values need three, fire one.

    External heat changes slowly, so one reading describes its hour. Hours
    whose quarter temperatures disagree by more than _STEADY hold a faulty
    sensor spike and leave their hourly temperature unknown.
    """
    if not len(quarters):
        return np.empty((0, quarters.shape[1]), dtype=np.float64)
    hrs = quarters[:, _START] // HOUR_SECONDS
    splits = np.concatenate(([0], np.flatnonzero(np.diff(hrs)) + 1))
    counts = np.diff(np.append(splits, len(hrs)))
    known = np.isfinite(quarters)
    totals = np.add.reduceat(np.where(known, quarters, 0.0), splits, axis=0)
    readings = np.add.reduceat(known.astype(np.float64), splits, axis=0)
    needed = np.full(quarters.shape[1], 3.0)
    needed[_FIRE] = 1.0
    means = np.where(readings >= needed, totals / np.maximum(readings, 1.0), np.nan)
    temp = quarters[:, _TEMPERATURE]
    temp_known = known[:, _TEMPERATURE]
    low = np.minimum.reduceat(np.where(temp_known, temp, inf), splits)
    high = np.maximum.reduceat(np.where(temp_known, temp, -inf), splits)
    means[high - low > _STEADY, _TEMPERATURE] = np.nan
    means[:, _START] = hrs[splits] * HOUR_SECONDS
    return means[counts >= 3]


def _floor(hours: Array, stamp: float) -> float:
    """The external heat reading of a cold heater, from flat idle stretches.

    Finds sustained non-declining stretches near the recent minimum so brief
    dips or 1-LSB chatter do not pin the cold reading below the idle level,
    while rejecting descending cooldown shelves and elevated steady burns.
    Falls back to the minimum when no flat cold stretch has been seen yet.
    """
    fire = hours[:, _FIRE]
    known = np.isfinite(fire)
    if not known.any():
        return 0.0
    recent = known & (hours[:, _START] >= stamp - _ROUTINE)
    use = recent if recent.any() else known
    starts = hours[use, _START]
    vals = fire[use]
    low = float(vals.min())
    offsets = np.rint(starts / HOUR_SECONDS).astype(np.int64)
    first = int(offsets[0])
    size = int(offsets[-1]) - first + 1
    if size < _FLOOR_WINDOW:
        return low
    grid = np.full(size, np.nan)
    grid[offsets - first] = vals
    finite = np.isfinite(grid)
    in_band = finite & (grid <= low + _FLOOR_BAND)
    half = _FLOOR_WINDOW // 2
    fin_cs = np.concatenate(([0], np.cumsum(finite, dtype=np.int64)))
    band_cs = np.concatenate(([0], np.cumsum(in_band, dtype=np.int64)))
    val_cs = np.concatenate(([0.0], np.cumsum(np.where(finite, grid, 0.0))))

    n_win = fin_cs[_FLOOR_WINDOW:] - fin_cs[:-_FLOOR_WINDOW]
    n_band = band_cs[_FLOOR_WINDOW:] - band_cs[:-_FLOOR_WINDOW]
    n_first = fin_cs[half:-half] - fin_cs[:-_FLOOR_WINDOW]
    n_second = fin_cs[_FLOOR_WINDOW:] - fin_cs[half:-half]
    s_first = val_cs[half:-half] - val_cs[:-_FLOOR_WINDOW]
    s_second = val_cs[_FLOOR_WINDOW:] - val_cs[half:-half]

    valid = (
        (n_win >= _FLOOR_MIN_HOURS)
        & (n_band == n_win)
        & (n_first >= _FLOOR_MIN_HOURS // 2)
        & (n_second >= _FLOOR_MIN_HOURS // 2)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        m_win = (val_cs[_FLOOR_WINDOW:] - val_cs[:-_FLOOR_WINDOW]) / np.maximum(
            n_win, 1
        )
        drop = (s_first / np.maximum(n_first, 1)) - (s_second / np.maximum(n_second, 1))
    after_start = np.arange(len(valid)) + _FLOOR_WINDOW
    after_end = np.minimum(after_start + half, size)
    n_after = fin_cs[after_end] - fin_cs[after_start]
    s_after = val_cs[after_end] - val_cs[after_start]
    with np.errstate(invalid="ignore", divide="ignore"):
        m_after = s_after / np.maximum(n_after, 1)
    steady_after = (n_after < _FLOOR_AFTER_HOURS) | ((m_win - m_after) <= _FLOOR_DROP)
    plateaus = np.flatnonzero(valid & (drop <= _FLOOR_DROP) & steady_after)
    if not len(plateaus):
        return low
    diff = np.zeros(size + 1, dtype=np.int64)
    np.add.at(diff, plateaus, 1)
    np.add.at(diff, plateaus + _FLOOR_WINDOW, -1)
    indices = np.flatnonzero((np.cumsum(diff[:-1]) > 0) & finite)
    p_starts = (first + indices).astype(np.float64) * HOUR_SECONDS
    weights = recency(p_starts, float(p_starts[-1]), _FLOOR_HALF_LIFE)
    return float(weighted_quantiles(grid[indices], weights, (_FLOOR_QUANTILE,))[0])


def _excess(rows: Array, floor: float) -> Array:
    """Rows with external heat as the reading above a cold heater's."""
    rows = rows.copy()
    rows[:, _FIRE] = np.maximum(0.0, rows[:, _FIRE] - floor)
    return rows


class _History(NamedTuple):
    """The history before a time as arrays, which are never written to."""

    # The quarters, the stored hours with the quarters' own, and how many of
    # those hours were stored.
    quarters: Array
    hours: Array
    stored: int


class _HistoryCache:
    """Cached read-only arrays shared safely with snapshots across threads."""

    __slots__ = ("history", "quarters", "stored")

    def __init__(self) -> None:
        # Replaced rather than mutated, so snapshots can update them in threads.
        self.stored: tuple[int, Array] | None = None
        self.quarters: tuple[int, Array] | None = None
        self.history: tuple[tuple[float, int], _History] | None = None


class HeatingHistory:
    """Sorted quarter-hours of the last eight weeks and older hourly means.

    Every stored hour is strictly older than every stored quarter. Read-only
    NumPy mirrors are updated incrementally on add() and prune() so steady-state
    operation avoids unpacking thousands of Python Row tuples every quarter/hour.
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
        self.location = location
        self.hours = sorted(map(_rounded, hours), key=_BY_START)
        self.quarters = sorted(map(_rounded, quarters), key=_BY_START)
        self._revision = next(_REVISIONS)
        self._hours_revision = self._revision
        self._hourly_revision = self._revision
        # Changes when older history arrives, so thermal parameters are relearned.
        self._generation = next(_REVISIONS)
        self._cache = _HistoryCache()

    @property
    def revision(self) -> int:
        """A number that changes whenever the history changes."""
        return self._revision

    @property
    def _target(self) -> int:
        """The column the routine and weather response describe."""
        return _HEAT if self.mode is Mode.HEAT else _KW

    def _set_stored_cache(self, arr: Array) -> None:
        arr.flags.writeable = False
        self._cache.stored = self._hours_revision, arr

    def _set_quarters_cache(self, arr: Array) -> None:
        arr.flags.writeable = False
        self._cache.quarters = self._revision, arr

    def add(self, quarter: Row) -> None:
        """Learn a complete quarter; after a clock step back it replaces later ones."""
        rounded = _rounded(quarter)
        hours = self.hours
        hours_popped = 0
        while hours and hours[-1].start + HOUR_SECONDS > rounded.start:
            hours.pop()
            hours_popped += 1
        quarters = self.quarters
        quarters_popped = 0
        while quarters and quarters[-1].start >= rounded.start:
            quarters.pop()
            quarters_popped += 1
        quarters.append(rounded)

        prev_rev = self._revision
        prev_h_rev = self._hours_revision
        self._revision = next(_REVISIONS)
        if hours_popped:
            self._hours_revision = self._revision
            if (h_cached := self._cache.stored) is not None and h_cached[
                0
            ] == prev_h_rev:
                self._set_stored_cache(h_cached[1][: len(hours)])
        if (q_cached := self._cache.quarters) is not None and q_cached[0] == prev_rev:
            base = q_cached[1][: len(quarters) - 1]
            self._set_quarters_cache(np.concatenate([base, _row_array(rounded)]))

        # Hourly aggregates only change once an hour reaches >= 3 quarters, or on
        # backward rewinds that drop earlier quarters/hours.
        hour = rounded.start // HOUR_SECONDS
        same_hour = 0
        for row in reversed(quarters[-4:]):
            if row.start // HOUR_SECONDS == hour:
                same_hour += 1
            else:
                break
        if hours_popped or quarters_popped or same_hour >= 3:
            self._hourly_revision = self._revision

    def merge(
        self,
        rows: Iterable[Row],
        now: datetime,
        period: float,
        *,
        fill_only: bool = False,
    ) -> int:
        """Fill unknown values from rows of hours or quarters, such as statistics.

        Within the quarter window an hour fills its four quarters; older
        quarters are left out, and so is what prune would drop. When fill_only
        is set, only existing rows gain missing optional fields. Returns the
        number of rows that added anything.
        """
        self.prune(now)
        stamp = now.timestamp()
        line = self._line(stamp)
        # Keep stored hours strictly older than the quarter window after a
        # backward clock step so hours and quarters stay disjoint and sorted.
        if self.hours and self.hours[-1].start >= line:
            line = self.hours[-1].start + HOUR_SECONDS
        hours = {row.start: row for row in self.hours}
        quarters = {row.start: row for row in self.quarters}
        used = 0
        hours_changed = False
        quarters_changed = False
        steps = range(round(period / QUARTER_SECONDS))
        for row in map(_rounded, rows):
            if row.start >= line:
                table = quarters
                starts = [row.start + i * QUARTER_SECONDS for i in steps]
                to_hours = False
            elif period == HOUR_SECONDS:
                table, starts, to_hours = hours, [row.start], True
            else:
                continue
            changed = False
            for start in starts:
                if not stamp - _WEATHER < start <= stamp:
                    continue
                old = table.get(start)
                if fill_only and old is None:
                    continue
                new = row._replace(start=start) if old is None else _filled(old, row)
                if new != old:
                    table[start] = new
                    changed = True
            used += changed
            if changed:
                if to_hours:
                    hours_changed = True
                else:
                    quarters_changed = True
        if used:
            if hours_changed:
                self.hours = sorted(hours.values(), key=_BY_START)
            if quarters_changed:
                self.quarters = sorted(quarters.values(), key=_BY_START)
            self._revision = self._hourly_revision = self._generation = next(_REVISIONS)
            if hours_changed:
                self._hours_revision = self._revision
        return used

    @staticmethod
    def _line(stamp: float) -> float:
        """Where quarters become hours: the hour eight weeks ago."""
        line = stamp - _ROUTINE
        return line - line % HOUR_SECONDS

    def prune(self, now: datetime) -> bool:
        """Drop future rows, average old quarters into hours, and expire hours."""
        stamp = now.timestamp()
        changed = False
        hours_changed = False
        hourly_changed = False
        prev_rev = self._revision
        prev_h_rev = self._hours_revision
        h_arr = (
            h_cached[1]
            if (h_cached := self._cache.stored) is not None
            and h_cached[0] == prev_h_rev
            else None
        )
        q_arr = (
            q_cached[1]
            if (q_cached := self._cache.quarters) is not None
            and q_cached[0] == prev_rev
            else None
        )

        if (future := bisect_right(self.hours, stamp, key=_BY_START)) < len(self.hours):
            del self.hours[future:]
            if h_arr is not None:
                h_arr = h_arr[:future]
            changed = hours_changed = hourly_changed = True
        if (future := bisect_right(self.quarters, stamp, key=_BY_START)) < len(
            self.quarters
        ):
            del self.quarters[future:]
            if q_arr is not None:
                q_arr = q_arr[:future]
            changed = hourly_changed = True
        if old := bisect_left(self.quarters, self._line(stamp), key=_BY_START):
            old_arr = q_arr[:old] if q_arr is not None else _array(self.quarters[:old])
            averaged = list(map(_rounded, _rows(_hourly(old_arr))))
            if averaged:
                if self.hours and averaged[0].start <= self.hours[-1].start:
                    # Guard against a >8-week clock step back breaking sort order.
                    merged = {row.start: row for row in self.hours}
                    for row in averaged:
                        merged[row.start] = row
                    self.hours = sorted(merged.values(), key=_BY_START)
                    h_arr = None
                    hourly_changed = True
                else:
                    self.hours.extend(averaged)
                    if h_arr is not None:
                        h_arr = np.concatenate([h_arr, _array(averaged)])
                hours_changed = hourly_changed = True
            del self.quarters[:old]
            if q_arr is not None:
                q_arr = q_arr[old:]
            changed = True
        if expired := bisect_right(self.hours, stamp - _WEATHER, key=_BY_START):
            del self.hours[:expired]
            if h_arr is not None:
                h_arr = h_arr[expired:]
            changed = hours_changed = hourly_changed = True
        if changed:
            self._revision = next(_REVISIONS)
            if hours_changed:
                self._hours_revision = self._revision
            if hourly_changed:
                self._hourly_revision = self._revision
            if h_arr is not None:
                self._set_stored_cache(h_arr)
            if q_arr is not None:
                self._set_quarters_cache(q_arr)
        return changed

    def _stored_hours_array(self) -> Array:
        cached = self._cache.stored
        if cached is not None and cached[0] == self._hours_revision:
            return cached[1]
        arr = _array(self.hours)
        self._set_stored_cache(arr)
        return arr

    def _stored_quarters_array(self) -> Array:
        cached = self._cache.quarters
        if cached is not None and cached[0] == self._revision:
            return cached[1]
        arr = _array(self.quarters)
        self._set_quarters_cache(arr)
        return arr

    def _arrays(self, stamp: float) -> _History:
        """The history before a time, built once per time and revision.

        All quarters count, so none are left out while they wait for prune to
        average them into hours; they never overlap the stored hours. Each
        refresh reads the arrays several times, and snapshots share them
        across threads, so they are read-only.
        """
        key = stamp, self._revision
        cached = self._cache.history
        if cached is not None and cached[0] == key:
            return cached[1]
        all_stored = self._stored_hours_array()
        if len(all_stored):
            starts = all_stored[:, _START]
            lo = int(np.searchsorted(starts, stamp - _WEATHER, side="right"))
            hi = int(np.searchsorted(starts, stamp, side="left"))
            stored = all_stored[lo:hi]
        else:
            stored = all_stored
        all_quarters = self._stored_quarters_array()
        if len(all_quarters):
            q_starts = all_quarters[:, _START]
            q_lo = int(np.searchsorted(q_starts, stamp - _WEATHER, side="right"))
            q_hi = int(np.searchsorted(q_starts, stamp, side="left"))
            quarters = all_quarters[q_lo:q_hi]
        else:
            quarters = all_quarters
        hours = np.concatenate([stored, _hourly(quarters)])
        quarters.flags.writeable = hours.flags.writeable = False
        history = _History(quarters, hours, len(stored))
        self._cache.history = key, history
        return history

    def _history(self, stamp: float) -> tuple[Array, Array]:
        """The quarters before a time, and the stored hours with theirs."""
        quarters, hours, _ = self._arrays(stamp)
        return quarters, hours

    def _overheated(self, rows: Array) -> NDArray[np.bool_]:
        """Rows where heating stood idle while external heat was on, and after.

        The rooms may then have been warmer than needed, so how much heat
        the house needed is unknown. Household power always has some, so
        it cannot tell.
        """
        if self.mode is Mode.HOUSEHOLD:
            return np.zeros(len(rows), dtype=bool)
        with np.errstate(invalid="ignore"):
            idle = (rows[:, _FIRE] > _FIRE_ON) & (rows[:, self._target] < _IDLE)
        starts = rows[:, _START]
        last = np.maximum.accumulate(np.where(idle, starts, -inf))
        return starts - last <= _SETTLING

    def coverage(self, now: datetime) -> dict[str, int]:
        """Hours of history with each input, with all of them, and left out.

        Hours are left out where heating stood idle while external heat was
        on, and while it recovered after.
        """
        stamp = quarter_start(now).timestamp()
        hours = self._history(stamp)[1]
        hours = _excess(hours, _floor(hours, stamp))
        known = np.isfinite(hours)
        complete = known[:, self._target] & known[:, _TEMPERATURE]
        if self.mode is Mode.HEAT:
            complete &= known[:, _KW]
        overheated = complete & self._overheated(hours)
        return {
            "electricity": int(np.count_nonzero(known[:, _KW])),
            "heat_output": int(np.count_nonzero(known[:, _HEAT])),
            "temperature": int(np.count_nonzero(known[:, _TEMPERATURE])),
            "complete": int(np.count_nonzero(complete)),
            "external_heat": int(np.count_nonzero(overheated)),
        }

    def coldest(self, now: datetime, since: float) -> tuple[float, float] | None:
        """The coldest hourly mean outdoor temperature from a time on, and its hour.

        Unsteady hours whose quarter readings disagree by more than _STEADY
        already have NaN temperatures from _hourly.
        """
        _, rows = self._history(quarter_start(now).timestamp())
        temperature = rows[:, _TEMPERATURE]
        use = (
            (rows[:, _START] >= since)
            & np.isfinite(temperature)
            & (temperature >= _PLAUSIBLE)
        )
        if not use.any():
            return None
        coldest = int(np.flatnonzero(use)[np.argmin(temperature[use])])
        return float(temperature[coldest]), float(rows[coldest, _START])

    def measured_cop(
        self, now: datetime, days: Sequence[int]
    ) -> dict[int, float | None]:
        """Heat output per heating electricity over the last days, if measured.

        Hot water counts once any hour has it, as the meter then covers it.
        """
        stamp = quarter_start(now).timestamp()
        history = self._arrays(stamp)
        hours, quarters = history.hours[: history.stored], history.quarters
        rows = np.concatenate([hours, quarters])
        # Energy is power times the hours each row lasts.
        length = np.concatenate([np.ones(len(hours)), np.full(len(quarters), 0.25)])
        kw, heat, raw_water = rows[:, _KW], rows[:, _HEAT], rows[:, _WATER]
        covered, output = _heat_output(heat, raw_water)
        water = np.where(np.isfinite(raw_water), raw_water, 0.0)
        use = (
            np.isfinite(kw)
            & np.isfinite(heat)
            & (kw >= 0)
            & (heat >= 0)
            & (water >= 0)
            & covered
        )
        result: dict[int, float | None] = {}
        for span in days:
            rows_used = use & (rows[:, _START] >= stamp - span * DAY_SECONDS)
            used = float(kw[rows_used] @ length[rows_used])
            result[span] = (
                float(output[rows_used] @ length[rows_used]) / used
                if used >= _MEASURED_KWH
                else None
            )
        return result

    def snapshot(self) -> Self:
        """Copy the observations for the executor, sharing cached arrays."""
        profile = copy(self)
        profile.hours = self.hours.copy()
        profile.quarters = self.quarters.copy()
        return profile
