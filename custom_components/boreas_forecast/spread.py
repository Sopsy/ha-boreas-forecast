"""Learn how far measured heating strays from earlier forecasts."""

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from .const import HOUR_SECONDS, MAX_SPREAD, QUARTER
from .helpers import local_date, local_midnight

# Quarter-hours ahead that are scored; quarters between use the next longer lead.
LEADS = (0, 4, 12, 24, 48, 96, 192)
# Two weeks of quarters at a lead before its range is published.
_WINDOW = 14 * 96
_QUANTILES = (0.1, 0.9)
# A quarter not learned by then never will be scored.
_LATEST = (QUARTER + MAX_SPREAD).total_seconds()
# Keep lead-0 forecasts through a full local day (including DST fall-back) so
# today's energy fallback does not drop mid-day if a quarter was never learned.
_DAY_FALLBACK = 26 * HOUR_SECONDS
# The least kW the errors are scaled by, for forecasts of no heating.
_MIN_SCALE = 0.05
# The lead whose daily error and bias are reported: a day ahead.
DAY_AHEAD = LEADS.index(96)
# Complete hours, and quarters of a local day, before their errors are reported.
_ERROR_HOURS = 24
_DAY_QUARTERS = 88
# Measured kWh below which errors are not reported, as relative ones would mislead.
_ERROR_KWH = 0.5

# Measured minus forecast kW at the 10th and 90th percentile, per kW of the
# forecast plus the mean forecast, and that mean, by lead. So the range grows
# with the forecast in the cold, and keeps some width when it is near zero.
type Bounds = tuple[tuple[float, float, float] | None, ...]
# Measured minus forecast kW, the forecast kW, and the quarter's start.
type Scored = tuple[float, float, float]
type _Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ForecastErrors:
    """How far measured heating strayed from earlier forecasts, in percent.

    The hourly error at each lead, and the daily error and bias a day ahead.
    Errors are absolute and relative to the measured energy; the bias is
    positive when forecasts were too high.
    """

    hourly: tuple[float | None, ...]
    daily: float | None
    bias: float | None
    days: int


class SpreadStorage(TypedDict):
    """Forecasts waiting for their quarter, today's fallback, and scored errors."""

    issued: Sequence[tuple[float, int, float]]
    today: Sequence[tuple[float, float]]
    errors: Sequence[Sequence[Sequence[float]]]


class _Ring:
    """Fixed-capacity numeric ring buffer for scored quarters at one lead."""

    __slots__ = ("_count", "_errors", "_forecasts", "_pos", "_starts")

    def __init__(self) -> None:
        self._errors = np.empty(_WINDOW, dtype=np.float64)
        self._forecasts = np.empty(_WINDOW, dtype=np.float64)
        self._starts = np.empty(_WINDOW, dtype=np.float64)
        self._pos = 0
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def append(self, error: float, forecast: float, start: float) -> None:
        idx = self._pos
        self._errors[idx] = error
        self._forecasts[idx] = forecast
        self._starts[idx] = start
        self._pos = (idx + 1) % _WINDOW
        if self._count < _WINDOW:
            self._count += 1

    def load(self, rows: Sequence[Sequence[float]]) -> None:
        tail = rows[-_WINDOW:]
        n = len(tail)
        if not n:
            return
        data = np.asarray(tail, dtype=np.float64)
        self._errors[:n] = data[:, 0]
        self._forecasts[:n] = data[:, 1]
        self._starts[:n] = data[:, 2]
        self._count = n
        self._pos = n % _WINDOW

    def arrays(self) -> tuple[_Array, _Array, _Array]:
        """Unordered slices of active entries (sufficient for quantiles and sums)."""
        n = self._count
        return self._errors[:n], self._forecasts[:n], self._starts[:n]

    def ordered(self) -> list[Scored]:
        """Entries in chronological insertion order for JSON storage."""
        n = self._count
        if n < _WINDOW or self._pos == 0:
            return list(
                zip(
                    self._errors[:n].tolist(),
                    self._forecasts[:n].tolist(),
                    self._starts[:n].tolist(),
                    strict=True,
                )
            )
        p = self._pos
        errors = self._errors[p:].tolist() + self._errors[:p].tolist()
        forecasts = self._forecasts[p:].tolist() + self._forecasts[:p].tolist()
        starts = self._starts[p:].tolist() + self._starts[:p].tolist()
        return list(zip(errors, forecasts, starts, strict=True))


def _bounds(ring: _Ring) -> tuple[float, float, float]:
    errors, forecasts, _ = ring.arrays()
    scale = max(_MIN_SCALE, float(forecasts.mean()))
    low, high = np.quantile(
        errors / (np.maximum(forecasts, 0.0) + scale), _QUANTILES
    ).tolist()
    return low, high, scale


def spread_at(bounds: Bounds, lead: int, kw: float) -> tuple[float, float] | None:
    """The range of a forecast this many quarters ahead, once known.

    Returns the kW below and above the forecast at the 10th and 90th percentile.
    """
    if not bounds:
        return None
    known = bounds[min(bisect_left(LEADS, lead), len(bounds) - 1)]
    if known is None:
        return None
    low, high, scale = known
    size = max(0.0, kw) + scale
    return low * size, high * size


def _hourly_error(ring: _Ring) -> float | None:
    """The error of hourly energy, over hours with all four quarters scored."""
    if len(ring) < _ERROR_HOURS * 4:
        return None
    errors, forecasts, starts = ring.arrays()
    hours, inv, counts = np.unique(
        starts // HOUR_SECONDS, return_inverse=True, return_counts=True
    )
    complete = counts == 4
    if int(np.count_nonzero(complete)) < _ERROR_HOURS:
        return None
    err_sums = np.bincount(inv, errors, len(hours))[complete]
    meas_sums = np.bincount(inv, errors + forecasts, len(hours))[complete]
    total = float(meas_sums.sum())
    if total < _ERROR_KWH * 4:
        return None
    return float(np.abs(err_sums).sum()) / total * 100


def _forecast_errors(scored: Sequence[_Ring], zone: tzinfo) -> ForecastErrors:
    """The errors at each lead, and a day ahead by the local days they fell on."""
    hourly = tuple(_hourly_error(errors) for errors in scored)
    ahead = scored[DAY_AHEAD]
    errors, forecasts, starts = ahead.arrays()
    # Track per-day [count, err_sum, meas_sum], caching the current local day bounds.
    days: dict[date, list[float]] = {}
    cur_day = date.min
    day_start = day_end = -1.0
    for err, fc, start in zip(
        errors.tolist(), forecasts.tolist(), starts.tolist(), strict=True
    ):
        if not (day_start <= start < day_end):
            cur_day = local_date(start, zone)
            day_start = local_midnight(cur_day, zone).timestamp()
            day_end = local_midnight(cur_day + timedelta(days=1), zone).timestamp()
        if (bucket := days.get(cur_day)) is None:
            days[cur_day] = [1.0, err, err + fc]
        else:
            bucket[0] += 1.0
            bucket[1] += err
            bucket[2] += err + fc
    complete = [bucket for bucket in days.values() if bucket[0] >= _DAY_QUARTERS]
    daily = None
    if complete:
        total = sum(bucket[2] for bucket in complete)
        if total >= _ERROR_KWH * 4:
            daily = sum(abs(bucket[1]) for bucket in complete) / total * 100
    bias = None
    if len(ahead) >= _ERROR_HOURS * 4:
        measured = float((errors + forecasts).sum())
        if measured >= _ERROR_KWH * 4:
            bias = -float(errors.sum()) / measured * 100
    return ForecastErrors(hourly, daily, bias, len(complete))


class ForecastSpread:
    """Score forecasts at a few lead times against the quarters measured later."""

    def __init__(self, stored: SpreadStorage | None = None) -> None:
        """Continue from the stored forecasts and errors."""
        self._issued: dict[float, dict[int, float]] = {}
        self._today_issued: dict[float, float] = {}
        self._errors = tuple(_Ring() for _ in LEADS)
        if stored is not None:
            for start, lead, kw in stored["issued"]:
                self._issued.setdefault(start, {})[lead] = kw
            for start, kw in stored["today"]:
                self._today_issued[start] = kw
            for errors, saved in zip(self._errors, stored["errors"], strict=True):
                errors.load(saved)
        self._bounds: list[tuple[float, float, float] | None] = [None] * len(LEADS)
        self._dirty: set[int] = {
            lead for lead, errors in enumerate(self._errors) if len(errors) >= _WINDOW
        }
        self._cached_bounds: Bounds = tuple(self._bounds)
        # The errors last reported, and the zone they were reported in.
        self._reported: tuple[tzinfo, ForecastErrors] | None = None

    @property
    def bounds(self) -> Bounds:
        """Quantile bounds at each lead, recomputed lazily for leads that changed."""
        if self._dirty:
            for lead in self._dirty:
                self._bounds[lead] = _bounds(self._errors[lead])
            self._dirty.clear()
            self._cached_bounds = tuple(self._bounds)
        return self._cached_bounds

    @property
    def scored(self) -> list[int]:
        """How many forecasts have been scored at each lead."""
        return [len(errors) for errors in self._errors]

    def issue(self, current: datetime, forecast: Mapping[datetime, float]) -> bool:
        """Remember the first forecast made for a quarter at each lead.

        Returns whether the pending forecasts changed.
        """
        stamp = current.timestamp()
        previous_count = len(self._issued)
        previous_today = len(self._today_issued)
        self._issued = {
            start: leads
            for start, leads in self._issued.items()
            if start > stamp - _LATEST
        }
        self._today_issued = {
            start: kw
            for start, kw in self._today_issued.items()
            if start > stamp - _DAY_FALLBACK
        }
        changed = (
            len(self._issued) != previous_count
            or len(self._today_issued) != previous_today
        )
        for lead, ahead in enumerate(LEADS):
            start = current + ahead * QUARTER
            if (kw := forecast.get(start)) is not None:
                rounded = round(kw, 3)
                at = start.timestamp()
                leads = self._issued.setdefault(at, {})
                if lead not in leads:
                    leads[lead] = rounded
                    changed = True
                if lead == 0:
                    self._today_issued.setdefault(at, rounded)
        return changed

    def measured(self, start: float, kw: float) -> None:
        """Score the forecasts made for a quarter that was just learned."""
        self._today_issued.pop(start, None)
        if not (issued := self._issued.pop(start, None)):
            return
        for lead, forecast in issued.items():
            self._errors[lead].append(round(kw - forecast, 3), forecast, start)
            if len(self._errors[lead]) >= _WINDOW:
                self._dirty.add(lead)
        self._reported = None

    def issued_now(self, start: float) -> float | None:
        """The forecast made for a quarter as it began, until it is measured."""
        return self._today_issued.get(start)

    def errors(self, zone: tzinfo) -> ForecastErrors:
        """The errors of the scored forecasts, by the local days they fell on.

        They are kept until a quarter is scored, as each refresh asks for them.
        """
        if self._reported is None or self._reported[0] != zone:
            self._reported = zone, _forecast_errors(self._errors, zone)
        return self._reported[1]

    def stored(self) -> SpreadStorage:
        """Copy the state for storage, which is serialized in a thread."""
        return {
            "issued": [
                (start, lead, kw)
                for start, leads in self._issued.items()
                for lead, kw in leads.items()
            ],
            "today": list(self._today_issued.items()),
            "errors": [errors.ordered() for errors in self._errors],
        }
