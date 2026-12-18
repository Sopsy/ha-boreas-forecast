"""Weighting and local-calendar helpers shared by the learning modules."""

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta, tzinfo
from functools import lru_cache
from typing import Any, overload

import numpy as np
from numpy.typing import NDArray

type Array = NDArray[np.float64]

_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
_WEEK_SECONDS = 7 * 86400.0


@overload
def recency(start: float, now: float, half_life: float) -> float: ...


@overload
def recency(start: Array, now: float, half_life: float) -> Array: ...


def recency(start: float | Array, now: float, half_life: float) -> Any:
    """The weight of what started at a time, halving with each half-life before now."""
    if isinstance(start, np.ndarray):
        return np.exp2((start - now) / half_life)
    return float(2.0 ** ((start - now) / half_life))


def hat_basis(values: Array, knots: Array) -> Array:
    """Piecewise-linear hat weights over sorted knots, clamped at the ends.

    Row i sums to 1 across the columns, linearly interpolating between the two
    knots surrounding values[i].
    """
    n = len(values)
    k = len(knots)
    basis = np.zeros((n, k), dtype=np.float64)
    if not n or not k:
        return basis
    if k == 1:
        basis[:, 0] = 1.0
        return basis
    idx = np.clip(np.searchsorted(knots, values, side="right"), 1, k - 1)
    lo = knots[idx - 1]
    hi = knots[idx]
    right = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    rows = np.arange(n)
    basis[rows, idx - 1] = 1.0 - right
    basis[rows, idx] = right
    return basis


def weighted_quantiles(values: Array, weights: Array, shares: Sequence[float]) -> Array:
    """Quantiles of values along the first axis, each row counting by its weight.

    The quantile of a share is the first value whose cumulative weight reaches
    that share of the total. One-dimensional values give one quantile per
    share, columns of values one row of quantiles per share. Without values
    or weight to count, every quantile is NaN.
    """
    table = values[:, None] if values.ndim == 1 else values
    if not shares or not len(table) or not weights.sum() > 0:
        unknown = np.full((len(shares), table.shape[1]), np.nan)
        return unknown[:, 0] if values.ndim == 1 else unknown
    order = np.argsort(table, axis=0, kind="stable")
    ordered = np.take_along_axis(table, order, axis=0)
    reached = np.cumsum(weights[order], axis=0)
    reached /= reached[-1]
    columns = np.arange(table.shape[1])
    quantiles = np.vstack(
        [
            ordered[
                np.argmax(
                    (reached > 0.0) & (reached >= min(1.0, share) - 1e-9),
                    axis=0,
                ),
                columns,
            ]
            for share in shares
        ]
    )
    return quantiles[:, 0] if values.ndim == 1 else quantiles


def local_date(stamp: float, zone: tzinfo) -> date:
    """The local date of a Unix time."""
    return datetime.fromtimestamp(stamp, zone).date()


def local_midnight(day: date, zone: tzinfo) -> datetime:
    """The local start of a day."""
    return datetime(day.year, day.month, day.day, tzinfo=zone)


def previous_local_day(stamp: float, zone: tzinfo) -> float | None:
    """The same local wall-clock time a day earlier, or None in a DST gap."""
    previous = datetime.fromtimestamp(stamp, zone) - timedelta(days=1)
    previous_stamp = previous.timestamp()
    if datetime.fromtimestamp(previous_stamp, zone).replace(
        tzinfo=None
    ) != previous.replace(tzinfo=None):
        return None
    return previous_stamp


def clock_hour(at: datetime) -> float:
    """Hours after midnight on the clock of a time's zone."""
    return at.hour + at.minute / 60 + at.second / 3600


def is_weekend(day: date) -> bool:
    """Whether a day is a Saturday or a Sunday."""
    return day.weekday() >= 5


@lru_cache(maxsize=64)
def _year_offsets(year: int, zone: tzinfo) -> tuple[tuple[float, float, float], ...]:
    """Contiguous (start_ts, end_ts, offset_seconds) segments across a UTC year."""
    start = datetime(year, 1, 1, tzinfo=UTC).timestamp()
    end = datetime(year + 1, 1, 1, tzinfo=UTC).timestamp()

    def offset_at(ts: float) -> float:
        off = datetime.fromtimestamp(ts, zone).utcoffset()
        return 0.0 if off is None else off.total_seconds()

    probes = [
        start + i * _WEEK_SECONDS
        for i in range(int((end - start) // _WEEK_SECONDS) + 1)
    ]
    if probes[-1] < end - 1.0:
        probes.append(end - 1.0)
    segments: list[tuple[float, float, float]] = []
    seg_start = start
    cur_off = offset_at(start)
    for idx in range(1, len(probes)):
        ts = probes[idx]
        off = offset_at(ts)
        if off != cur_off:
            lo, hi = probes[idx - 1], ts
            while hi - lo > 1.0:
                mid = lo + (hi - lo) // 2
                if offset_at(mid) == cur_off:
                    lo = mid
                else:
                    hi = mid
            segments.append((seg_start, hi, cur_off))
            seg_start = hi
            cur_off = off
    segments.append((seg_start, end, cur_off))
    return tuple(segments)


def utc_offsets(stamps: Array, zone: tzinfo) -> Array:
    """UTC offset in seconds at each Unix timestamp."""
    if not len(stamps):
        return np.empty(0, dtype=np.float64)
    lo_year = datetime.fromtimestamp(float(stamps.min()), UTC).year
    hi_year = datetime.fromtimestamp(float(stamps.max()), UTC).year
    segments: list[tuple[float, float, float]] = []
    for year in range(lo_year, hi_year + 1):
        for seg_start, seg_end, off in _year_offsets(year, zone):
            if segments and segments[-1][2] == off:
                segments[-1] = (segments[-1][0], seg_end, off)
            else:
                segments.append((seg_start, seg_end, off))
    if len(segments) == 1:
        return np.full(len(stamps), segments[0][2], dtype=np.float64)
    edges = np.array([seg[1] for seg in segments[:-1]], dtype=np.float64)
    vals = np.array([seg[2] for seg in segments], dtype=np.float64)
    return vals[np.searchsorted(edges, stamps, side="right")]


def local_calendar(
    starts: Array, zone: tzinfo
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Local quarter-hour slot (0..95) and workday flag for Unix timestamps."""
    if not len(starts):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    local = starts + utc_offsets(starts, zone)
    quarters = np.floor(local / 900.0).astype(np.int64)
    slots: NDArray[np.int64] = quarters % 96
    # 1970-01-01 was Thursday (weekday 3): (day + 3) % 7 yields Mon=0..Sun=6.
    workdays: NDArray[np.bool_] = (quarters // 96 + 3) % 7 < 5
    return slots, workdays


def local_day_ordinals(starts: Array, zone: tzinfo) -> NDArray[np.int64]:
    """Local calendar day ordinal for each Unix timestamp."""
    if not len(starts):
        return np.empty(0, dtype=np.int64)
    local = starts + utc_offsets(starts, zone)
    ordinals: NDArray[np.int64] = (
        np.floor(local / 86400.0).astype(np.int64) + _EPOCH_ORDINAL
    )
    return ordinals
