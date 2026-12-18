"""Assemble complete quarter-hours from live sensors and cumulative meters."""

from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from math import inf

from .const import HOUR, MAX_SPREAD, QUARTER, Weather, quarter_start
from .meter import MAX_GAP

_QUARTER_SECONDS = QUARTER.total_seconds()
# Quarter start (Unix seconds) and mean kW, or None when not fully observed.
type QuarterValue = tuple[float, float | None]


def _quarter_spans(
    cursor: datetime, end: datetime
) -> Iterator[tuple[datetime, timedelta, bool]]:
    while cursor < end:
        begin = quarter_start(cursor)
        boundary = begin + QUARTER
        stop = min(end, boundary)
        yield begin, stop - cursor, stop == boundary
        cursor = stop


class LivePower:
    """Time-weight a live power reading across each UTC quarter."""

    def __init__(self) -> None:
        self._reading: tuple[datetime, float | None] | None = None
        self._covered = timedelta()
        self._weighted = 0.0

    def _reset(self) -> None:
        self._covered = timedelta()
        self._weighted = 0.0

    def observe(self, now: datetime, kw: float | None) -> list[QuarterValue]:
        """Record a reading and return the quarters it completed."""
        previous = self._reading
        self._reading = now, kw
        if previous is None or not timedelta() <= now - previous[0] <= MAX_GAP:
            self._reset()
            return []
        cursor, value = previous
        completed: list[QuarterValue] = []
        for start, duration, ends_quarter in _quarter_spans(cursor, now):
            if value is not None:
                self._covered += duration
                self._weighted += value * duration.total_seconds()
            if ends_quarter:
                mean = (
                    self._weighted / _QUARTER_SECONDS
                    if self._covered == QUARTER
                    else None
                )
                completed.append((start.timestamp(), mean))
                self._reset()
        return completed


class QuarterEnergy:
    """Split cumulative energy readings into fully observed UTC quarters.

    Energy between reports up to three hours apart is spread evenly, as
    some meters only report hourly.
    """

    def __init__(self) -> None:
        self._reading: tuple[datetime, float] | None = None
        self._covered = timedelta()
        self._kwh = 0.0

    def observe(self, at: datetime, kwh: float | None) -> list[QuarterValue]:
        """Return completed quarters with their mean kW."""
        previous = self._reading
        self._reading = (at, kwh) if kwh is not None else None
        if previous is not None and kwh is not None:
            cursor, old_kwh = previous
            if at == cursor and kwh == old_kwh:
                return []
            elapsed = at - cursor
            if timedelta() < elapsed <= MAX_SPREAD and kwh >= old_kwh:
                kw = (kwh - old_kwh) / (elapsed / HOUR)
                completed: list[QuarterValue] = []
                for start, duration, ends_quarter in _quarter_spans(cursor, at):
                    self._covered += duration
                    self._kwh += kw * (duration / HOUR)
                    if ends_quarter:
                        if self._covered == QUARTER:
                            completed.append((start.timestamp(), self._kwh * 4))
                        self._covered = timedelta()
                        self._kwh = 0.0
                return completed
        self._covered = timedelta()
        self._kwh = 0.0
        return []


@dataclass(slots=True)
class PendingQuarter:
    """What each source reported for one quarter so far."""

    values: dict[str, float | None] = field(default_factory=dict)
    weather: Weather | None = None


class QuarterCollector:
    """Combine each source's quarter, waiting at most three hours for late meters.

    A source never completes a quarter that ended before its latest reading,
    so such a quarter is missing from that source.
    """

    def __init__(self, sources: Collection[str]) -> None:
        self._reported = dict.fromkeys(sources, -inf)
        self._pending: dict[float, PendingQuarter] = {}
        self._finished = -inf

    def _quarter(self, start: float) -> PendingQuarter | None:
        # A finished quarter is never reopened, so the history stays in time order.
        if start <= self._finished:
            return None
        return self._pending.setdefault(start, PendingQuarter())

    def add(
        self, source: str, quarters: Iterable[QuarterValue], through: datetime
    ) -> None:
        """Record a source's completed quarters up to its latest reading."""
        self._reported[source] = max(self._reported[source], through.timestamp())
        for start, kw in quarters:
            if (pending := self._quarter(start)) is not None:
                pending.values[source] = kw

    def set_weather(self, start: float, weather: Weather) -> None:
        """Record the weather measured during a quarter."""
        if (pending := self._quarter(start)) is not None:
            pending.weather = weather

    def complete(self, now: datetime) -> list[tuple[float, PendingQuarter]]:
        """Return finished quarters in time order."""
        stamp = now.timestamp()
        expired = stamp - (QUARTER + MAX_SPREAD).total_seconds()
        # Weather is recorded as a quarter ends, so earlier ones without it never get it.
        unobserved = quarter_start(now).timestamp() - _QUARTER_SECONDS
        finished = []
        for start in sorted(self._pending):
            pending = self._pending[start]
            end = start + _QUARTER_SECONDS
            waiting = (pending.weather is None and start >= unobserved) or any(
                source not in pending.values and reported < end
                for source, reported in self._reported.items()
            )
            # Later quarters wait, so the history stays in time order.
            if waiting and start > expired:
                break
            finished.append((start, self._pending.pop(start)))
            self._finished = start
        return finished
