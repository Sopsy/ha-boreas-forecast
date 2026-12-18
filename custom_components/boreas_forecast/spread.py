"""Learn how far measured heating strays from earlier forecasts."""

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo
from math import inf, isfinite, isnan
from typing import NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray

from .const import DAY_SECONDS, HOUR_SECONDS, MAX_SPREAD, QUARTER, QUARTER_HOURS
from .helpers import local_date, local_midnight

# Quarter-hours ahead that are scored; quarters between use the next longer lead.
LEADS = (0, 4, 12, 24, 48, 96, 192)
# Two weeks of quarters at a lead before its range is published.
_WINDOW_DAYS = 14
_WINDOW = _WINDOW_DAYS * 96
_WINDOW_SPAN = _WINDOW_DAYS * DAY_SECONDS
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
class ForecastDeviation:
    """Measured and forecast heating power in kW for a completed quarter."""

    start: float
    measured_kw: float
    forecast_kw: float


@dataclass(frozen=True, slots=True)
class ForecastErrors:
    """How far measured heating strayed from earlier forecasts, in percent.

    The hourly error at each lead, and the daily error, bias, and skill a day
    ahead over complete hours (and complete local days for daily error).
    Errors are absolute and relative to the measured energy; bias is positive
    when measured heating exceeded the forecast; skill is the error reduction
    relative to repeating the same local hour a day earlier.
    """

    hourly: tuple[float | None, ...]
    daily: float | None
    bias: float | None
    days: int
    hours: int = 0
    measured_kwh: float | None = None
    forecast_kwh: float | None = None
    mean_absolute_error_kw: float | None = None
    daily_bias_kwh: float | None = None
    skill: float | None = None
    baseline_hours: int = 0
    baseline_mean_absolute_error_kw: float | None = None


class SpreadStorage(TypedDict):
    """Forecasts waiting for their quarter, today's fallback, and scored errors."""

    issued: Sequence[tuple[float, int, float]]
    today: Sequence[tuple[float, float]]
    errors: Sequence[Sequence[Sequence[float]]]
    baselines: NotRequired[Sequence[float | None]]
    deviation: NotRequired[tuple[float, float, float] | None]


def _finite_number(value: object) -> float | None:
    """Return a finite float, or None for invalid or boolean values."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    result = float(value)
    return result if isfinite(result) else None


def _non_negative(value: object) -> float | None:
    """Return a finite non-negative float, or None."""
    result = _finite_number(value)
    return result if result is not None and result >= 0 else None


class _Ring:
    """Fixed-capacity numeric ring buffer for scored quarters at one lead."""

    __slots__ = (
        "_baselines",
        "_count",
        "_errors",
        "_forecasts",
        "_max_start",
        "_pos",
        "_starts",
    )

    def __init__(self, *, track_baseline: bool = False) -> None:
        self._errors = np.empty(_WINDOW, dtype=np.float64)
        self._forecasts = np.empty(_WINDOW, dtype=np.float64)
        self._starts = np.empty(_WINDOW, dtype=np.float64)
        self._baselines: _Array | None = (
            np.full(_WINDOW, np.nan, dtype=np.float64) if track_baseline else None
        )
        self._max_start = -inf
        self._pos = 0
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def append(
        self,
        error: float,
        forecast: float,
        start: float,
        baseline: float | None = None,
    ) -> None:
        # After a backward clock step, overwrite an existing entry for the same quarter
        # so duplicate timestamps never break hourly completeness checks.
        idx = self._pos
        overwrite = False
        if self._count and start <= self._max_start:
            matches = np.flatnonzero(self._starts[: self._count] == start)
            if len(matches):
                idx = int(matches[0])
                overwrite = True
        self._errors[idx] = error
        self._forecasts[idx] = forecast
        self._starts[idx] = start
        self._max_start = max(self._max_start, start)
        if self._baselines is not None:
            self._baselines[idx] = np.nan if baseline is None else baseline
        if not overwrite:
            self._pos = (idx + 1) % _WINDOW
            if self._count < _WINDOW:
                self._count += 1

    def load(
        self,
        rows: Sequence[Sequence[float]],
        baselines: Sequence[float | None] | None = None,
    ) -> None:
        use_baselines = (
            self._baselines is not None
            and baselines is not None
            and len(baselines) == len(rows)
        )
        # Keep the latest entry per quarter start in insertion order.
        deduped: dict[float, tuple[float, float, float, float]] = {}
        for index, row in enumerate(rows):
            err = _finite_number(row[0])
            fc = _finite_number(row[1])
            start = _finite_number(row[2])
            if err is None or fc is None or start is None:
                continue
            base = (
                _non_negative(baselines[index])
                if use_baselines and baselines is not None
                else None
            )
            deduped[start] = (err, fc, start, np.nan if base is None else base)
        tail = list(deduped.values())[-_WINDOW:]
        n = len(tail)
        if not n:
            return
        data = np.asarray(tail, dtype=np.float64)
        self._errors[:n] = data[:, 0]
        self._forecasts[:n] = data[:, 1]
        self._starts[:n] = data[:, 2]
        self._max_start = float(self._starts[:n].max())
        if self._baselines is not None:
            self._baselines[:n] = data[:, 3]
        self._count = n
        self._pos = n % _WINDOW

    def arrays(self) -> tuple[_Array, _Array, _Array]:
        """Unordered slices of active entries (sufficient for quantiles and sums)."""
        n = self._count
        return self._errors[:n], self._forecasts[:n], self._starts[:n]

    def baseline_array(self) -> _Array:
        """Unordered slice of active baseline kW (NaN where unknown)."""
        assert self._baselines is not None
        return self._baselines[: self._count]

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

    def ordered_baselines(self) -> list[float | None]:
        """Baseline kW in chronological insertion order for JSON storage."""
        assert self._baselines is not None
        n = self._count
        if n < _WINDOW or self._pos == 0:
            raw = self._baselines[:n].tolist()
        else:
            p = self._pos
            raw = self._baselines[p:].tolist() + self._baselines[:p].tolist()
        return [None if isnan(value) else value for value in raw]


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


def _hourly_error(ring: _Ring, window_start: float) -> float | None:
    """The error of hourly energy, over hours with all four quarters scored."""
    if len(ring) < _ERROR_HOURS * 4:
        return None
    errors, forecasts, starts = ring.arrays()
    keep = starts >= window_start
    if int(np.count_nonzero(keep)) < _ERROR_HOURS * 4:
        return None
    errors, forecasts, starts = errors[keep], forecasts[keep], starts[keep]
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


def _forecast_errors(
    scored: Sequence[_Ring], zone: tzinfo, now: datetime
) -> ForecastErrors:
    """The errors at each lead, and a day ahead by complete hours and local days."""
    stamp = now.timestamp()
    window_start = stamp - _WINDOW_SPAN
    today = local_date(stamp, zone)
    ahead = scored[DAY_AHEAD]
    errors, forecasts, starts = ahead.arrays()
    baselines = ahead.baseline_array()
    keep = starts >= window_start
    errors, forecasts, starts, baselines = (
        errors[keep],
        forecasts[keep],
        starts[keep],
        baselines[keep],
    )

    complete_hours = 0
    hourly_day_ahead: float | None = None
    bias: float | None = None
    measured_kwh: float | None = None
    forecast_kwh: float | None = None
    mean_absolute_error_kw: float | None = None
    daily_bias_kwh: float | None = None
    skill: float | None = None
    baseline_hours = 0
    baseline_mean_absolute_error_kw: float | None = None

    if len(starts) >= 4:
        hours, inv, counts = np.unique(
            starts // HOUR_SECONDS, return_inverse=True, return_counts=True
        )
        complete = counts == 4
        complete_hours = int(np.count_nonzero(complete))
        if complete_hours:
            err_sums = np.bincount(inv, errors, len(hours))[complete]
            fc_sums = np.bincount(inv, forecasts, len(hours))[complete]
            meas_sums = err_sums + fc_sums
            measured_kwh = float(meas_sums.sum()) * QUARTER_HOURS
            forecast_kwh = float(fc_sums.sum()) * QUARTER_HOURS
            abs_error_kwh = float(np.abs(err_sums).sum()) * QUARTER_HOURS
            mean_absolute_error_kw = abs_error_kwh / complete_hours
            daily_bias_kwh = (measured_kwh - forecast_kwh) / (complete_hours / 24)
            if complete_hours >= _ERROR_HOURS and measured_kwh >= _ERROR_KWH:
                hourly_day_ahead = abs_error_kwh / measured_kwh * 100
                bias = (measured_kwh - forecast_kwh) / measured_kwh * 100

            has_base = np.isfinite(baselines)
            base_counts = np.bincount(inv, has_base.astype(np.intp), len(hours))
            paired = complete & (base_counts == 4)
            baseline_hours = int(np.count_nonzero(paired))
            if baseline_hours:
                base_sums = np.bincount(
                    inv, np.where(has_base, baselines, 0.0), len(hours)
                )[paired]
                paired_meas = np.bincount(inv, errors + forecasts, len(hours))[paired]
                paired_err = np.bincount(inv, errors, len(hours))[paired]
                paired_measured_kwh = float(paired_meas.sum()) * QUARTER_HOURS
                paired_error_kwh = float(np.abs(paired_err).sum()) * QUARTER_HOURS
                baseline_error_kwh = (
                    float(np.abs(paired_meas - base_sums).sum()) * QUARTER_HOURS
                )
                baseline_mean_absolute_error_kw = baseline_error_kwh / baseline_hours
                if (
                    baseline_hours >= _ERROR_HOURS
                    and paired_measured_kwh >= _ERROR_KWH
                    and baseline_error_kwh > 0
                ):
                    skill = (1 - paired_error_kwh / baseline_error_kwh) * 100

    hourly = tuple(
        hourly_day_ahead if lead == DAY_AHEAD else _hourly_error(ring, window_start)
        for lead, ring in enumerate(scored)
    )

    # Track per-day [count, err_sum, meas_sum], excluding the unfinished current day
    # and any oldest day already partially evicted from the rolling window.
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
        if cur_day >= today or day_start < window_start:
            continue
        if (bucket := days.get(cur_day)) is None:
            days[cur_day] = [1.0, err, err + fc]
        else:
            bucket[0] += 1.0
            bucket[1] += err
            bucket[2] += err + fc
    complete_days = [bucket for bucket in days.values() if bucket[0] >= _DAY_QUARTERS]
    daily = None
    if complete_days:
        total = sum(bucket[2] for bucket in complete_days)
        if total >= _ERROR_KWH * 4:
            daily = sum(abs(bucket[1]) for bucket in complete_days) / total * 100

    return ForecastErrors(
        hourly=hourly,
        daily=daily,
        bias=bias,
        days=len(complete_days),
        hours=complete_hours,
        measured_kwh=measured_kwh,
        forecast_kwh=forecast_kwh,
        mean_absolute_error_kw=mean_absolute_error_kw,
        daily_bias_kwh=daily_bias_kwh,
        skill=skill,
        baseline_hours=baseline_hours,
        baseline_mean_absolute_error_kw=baseline_mean_absolute_error_kw,
    )


class ForecastSpread:
    """Score forecasts at a few lead times against the quarters measured later."""

    def __init__(self, stored: SpreadStorage | None = None) -> None:
        """Continue from the stored forecasts and errors."""
        self._issued: dict[float, dict[int, float]] = {}
        self._today_issued: dict[float, float] = {}
        self._errors = tuple(
            _Ring(track_baseline=lead == DAY_AHEAD) for lead in range(len(LEADS))
        )
        self._deviation: ForecastDeviation | None = None
        if stored is not None:
            for start, lead, kw in stored["issued"]:
                self._issued.setdefault(start, {})[lead] = kw
            for start, kw in stored["today"]:
                self._today_issued[start] = kw
            saved_baselines = stored.get("baselines")
            for lead, (errors, saved) in enumerate(
                zip(self._errors, stored["errors"], strict=True)
            ):
                errors.load(saved, saved_baselines if lead == DAY_AHEAD else None)
            if (
                isinstance(saved_dev := stored.get("deviation"), Sequence)
                and len(saved_dev) == 3
            ):
                dev_start = _finite_number(saved_dev[0])
                dev_measured = _non_negative(saved_dev[1])
                dev_forecast = _non_negative(saved_dev[2])
                if (
                    dev_start is not None
                    and dev_measured is not None
                    and dev_forecast is not None
                ):
                    self._deviation = ForecastDeviation(
                        dev_start, dev_measured, dev_forecast
                    )
        self._bounds: list[tuple[float, float, float] | None] = [None] * len(LEADS)
        self._dirty: set[int] = {
            lead for lead, errors in enumerate(self._errors) if len(errors) >= _WINDOW
        }
        self._cached_bounds: Bounds = tuple(self._bounds)
        # The errors last reported, with the zone and quarter they were reported at.
        self._reported: tuple[tzinfo, float, ForecastErrors] | None = None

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
        if self._deviation is not None and not (
            0 <= stamp - self._deviation.start <= _LATEST
        ):
            self._deviation = None
            changed = True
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

    def measured(self, start: float, kw: float, baseline: float | None = None) -> None:
        """Score the forecasts made for a quarter that was just learned."""
        self._today_issued.pop(start, None)
        if not (issued := self._issued.pop(start, None)):
            return
        rounded_baseline = None if baseline is None else round(baseline, 3)
        for lead, forecast in issued.items():
            self._errors[lead].append(
                round(kw - forecast, 3),
                forecast,
                start,
                rounded_baseline if lead == DAY_AHEAD else None,
            )
            if len(self._errors[lead]) >= _WINDOW:
                self._dirty.add(lead)
        if 0 in issued and (self._deviation is None or start >= self._deviation.start):
            self._deviation = ForecastDeviation(start, round(kw, 3), issued[0])
        self._reported = None

    def issued_now(self, start: float) -> float | None:
        """The forecast made for a quarter as it began, until it is measured."""
        return self._today_issued.get(start)

    def deviation(self, current: datetime) -> ForecastDeviation | None:
        """The last completed quarter's deviation, while still fresh."""
        if self._deviation is None or not (
            0 <= current.timestamp() - self._deviation.start <= _LATEST
        ):
            return None
        return self._deviation

    def errors(self, zone: tzinfo, now: datetime) -> ForecastErrors:
        """The errors of scored forecasts within the rolling window, by local day.

        They are kept until a quarter is scored or the clock advances to a new
        quarter, as each refresh asks for them.
        """
        stamp = now.timestamp()
        if (
            self._reported is None
            or self._reported[0] != zone
            or self._reported[1] != stamp
        ):
            self._reported = zone, stamp, _forecast_errors(self._errors, zone, now)
        return self._reported[2]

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
            "baselines": self._errors[DAY_AHEAD].ordered_baselines(),
            "deviation": (
                None
                if self._deviation is None
                else (
                    self._deviation.start,
                    self._deviation.measured_kw,
                    self._deviation.forecast_kw,
                )
            ),
        }
