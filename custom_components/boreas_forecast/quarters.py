"""Assemble complete quarter-hours from live sensors and cumulative meters."""

from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from math import inf

from .const import (
    HOUR,
    HOUR_SECONDS,
    MAX_SPREAD,
    QUARTER,
    QUARTER_SECONDS,
    Weather,
    quarter_start,
)
from .meter import QUIET, MeterGuard

# Live power must be read at least this often to count as continuous.
MAX_GAP = timedelta(minutes=20)
_MAX_SPREAD_SECONDS = MAX_SPREAD.total_seconds()
# Quarter start (Unix seconds) and mean kW, or None when not fully observed.
type QuarterValue = tuple[float, float | None]


def quarter_spans(begin: float, end: float) -> Iterator[tuple[float, float]]:
    """Split the Unix seconds from begin to end at quarter-hours.

    Yields each quarter's start and how many of its seconds the span covers.
    """
    cursor = begin
    while cursor < end:
        start = cursor - cursor % QUARTER_SECONDS
        stop = min(end, start + QUARTER_SECONDS)
        yield start, stop - cursor
        cursor = stop


class LivePower:
    """Time-weight a live power reading across each UTC quarter."""

    def __init__(self) -> None:
        self._reading: tuple[datetime, float | None] | None = None
        self._covered = 0.0
        self._weighted = 0.0

    def _reset(self) -> None:
        self._covered = 0.0
        self._weighted = 0.0

    def observe(self, now: datetime, kw: float | None) -> list[QuarterValue]:
        """Record a reading and return the quarters it completed."""
        previous = self._reading
        self._reading = now, kw
        if previous is None or not timedelta() <= now - previous[0] <= MAX_GAP:
            self._reset()
            return []
        cursor, value = previous
        begin = cursor.timestamp()
        stamp = now.timestamp()
        start = begin - begin % QUARTER_SECONDS
        # Fast path for intra-quarter live ticks (avoids generator & list work).
        if stamp < start + QUARTER_SECONDS:
            if value is not None:
                seconds = stamp - begin
                self._covered += seconds
                self._weighted += value * seconds
            return []
        completed: list[QuarterValue] = []
        for q_start, seconds in quarter_spans(begin, stamp):
            if value is not None:
                self._covered += seconds
                self._weighted += value * seconds
            if q_start + QUARTER_SECONDS <= stamp:
                mean = (
                    self._weighted / QUARTER_SECONDS
                    if self._covered == QUARTER_SECONDS
                    else None
                )
                completed.append((q_start, mean))
                self._reset()
        return completed


class QuarterEnergy:
    """Split cumulative energy readings into fully observed UTC quarters.

    Energy between changes up to three hours apart is spread evenly, as
    some meters only report hourly or step in whole kWh. A meter unchanged
    for two hours used nothing. A dip reads as the total before it, and a
    drop the meter is back from as it next changes was a glitch.
    """

    def __init__(self) -> None:
        # Where spreading starts: the last change, or the end of a quiet spell.
        self._reading: tuple[datetime, float] | None = None
        self._covered = 0.0
        self._kwh = 0.0
        self._guard: MeterGuard[tuple[tuple[datetime, float], float, float]] = (
            MeterGuard(MAX_SPREAD)
        )

    @property
    def settled(self) -> datetime | None:
        """When the meter's energy is spread up to."""
        return None if self._reading is None else self._reading[0]

    @property
    def through(self) -> datetime | None:
        """When completed quarters from this meter can no longer arrive."""
        if (before := self._guard.before) is not None:
            return before[0][0]
        return self.settled

    def _snapshot(self) -> tuple[tuple[datetime, float], float, float]:
        assert self._reading is not None
        return self._reading, self._covered, self._kwh

    def observe(self, at: datetime, kwh: float | None) -> list[QuarterValue]:
        """Return completed quarters with their mean kW."""
        action, restored = self._guard.step(at, kwh, self._snapshot)
        if action == "gap":
            self._reading = None
            self._covered = 0.0
            self._kwh = 0.0
            return []
        assert kwh is not None
        if action == "restart":
            self._reading = at, kwh
            self._covered = 0.0
            self._kwh = 0.0
            return []
        if action == "recover" and restored is not None:
            self._reading, self._covered, self._kwh = restored
        assert self._reading is not None
        cursor, old_kwh = self._reading
        elapsed = at - cursor
        if kwh <= old_kwh and elapsed < QUIET:
            return []
        if elapsed == timedelta():
            self._reading = at, kwh
            if self._covered > 0:
                self._kwh += kwh - old_kwh
            return []
        # A dip reads as the total before it, even after a > MAX_SPREAD pause.
        kwh = max(kwh, old_kwh)
        if elapsed <= MAX_SPREAD:
            if action == "hold":
                self._guard.clear_before(old_kwh)
            self._reading = at, kwh
            kw = (kwh - old_kwh) / (elapsed / HOUR)
            stamp = at.timestamp()
            completed: list[QuarterValue] = []
            for start, seconds in quarter_spans(cursor.timestamp(), stamp):
                self._covered += seconds
                self._kwh += kw * (seconds / HOUR_SECONDS)
                if start + QUARTER_SECONDS <= stamp:
                    if self._covered == QUARTER_SECONDS:
                        completed.append((start, self._kwh * 4))
                    self._covered = 0.0
                    self._kwh = 0.0
            return completed
        self._reading = at, kwh
        self._covered = 0.0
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

    def start_from(self, current: datetime) -> None:
        """Ignore quarters that already ended before startup."""
        self._finished = max(self._finished, (current - QUARTER).timestamp())

    def rewind(self, current: datetime) -> None:
        """Reset tracking after a backward system clock step."""
        floor = (current - QUARTER).timestamp()
        self._finished = min(self._finished, floor)
        self._reported = dict.fromkeys(self._reported, -inf)
        self._pending.clear()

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

    @property
    def has_pending(self) -> bool:
        """Whether any quarters are waiting to complete."""
        return bool(self._pending)

    def complete(self, now: datetime) -> list[tuple[float, PendingQuarter]]:
        """Return finished quarters in time order."""
        if not self._pending:
            return []
        stamp = now.timestamp()
        expired = stamp - QUARTER_SECONDS - _MAX_SPREAD_SECONDS
        # Weather is recorded as a quarter ends, so earlier ones without it never get it.
        unobserved = quarter_start(now).timestamp() - QUARTER_SECONDS
        finished = []
        for start in sorted(self._pending):
            pending = self._pending[start]
            end = start + QUARTER_SECONDS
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
