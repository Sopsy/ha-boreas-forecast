"""Learn how far measured heating strays from earlier forecasts."""

from bisect import bisect_left
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TypedDict

import numpy as np

from .const import MAX_SPREAD, QUARTER

# Quarter-hours ahead that are scored; quarters between use the next longer lead.
LEADS = (0, 4, 12, 24, 48, 96, 192)
# Two weeks of quarters at a lead before its range is published.
_WINDOW = 14 * 96
_QUANTILES = (0.1, 0.9)
# A quarter not learned by then never will be.
_LATEST = (QUARTER + MAX_SPREAD).total_seconds()
# The least kW the errors are scaled by, for forecasts of no heating.
_MIN_SCALE = 0.05

# Measured minus forecast kW at the 10th and 90th percentile, per kW of the
# forecast plus the mean forecast, and that mean, by lead. So the range grows
# with the forecast in the cold, and keeps some width when it is near zero.
type Bounds = tuple[tuple[float, float, float] | None, ...]
# Measured minus forecast kW, and the forecast kW.
type Scored = tuple[float, float]


class SpreadStorage(TypedDict):
    """Forecasts waiting for their quarter, and the errors scored at each lead."""

    issued: Sequence[tuple[float, int, float]]
    errors: Sequence[Sequence[Sequence[float]]]


def _bounds(scored: deque[Scored]) -> tuple[float, float, float] | None:
    if len(scored) < _WINDOW:
        return None
    errors, forecasts = np.array(scored).T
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


class ForecastSpread:
    """Score forecasts at a few lead times against the quarters measured later."""

    def __init__(self, stored: SpreadStorage | None = None) -> None:
        """Continue from the stored forecasts and errors."""
        self._issued: dict[float, dict[int, float]] = {}
        self._errors = tuple(deque[Scored](maxlen=_WINDOW) for _ in LEADS)
        if stored is not None:
            for start, lead, kw in stored["issued"]:
                self._issued.setdefault(start, {})[lead] = kw
            for errors, saved in zip(self._errors, stored["errors"], strict=True):
                # Earlier versions kept the errors alone, which cannot be scaled.
                errors.extend(
                    (pair[0], pair[1])
                    for pair in saved
                    if isinstance(pair, Sequence) and len(pair) == 2
                )
        self.bounds: Bounds = tuple(_bounds(errors) for errors in self._errors)

    @property
    def scored(self) -> list[int]:
        """How many forecasts have been scored at each lead."""
        return [len(errors) for errors in self._errors]

    def issue(self, current: datetime, forecast: Mapping[datetime, float]) -> None:
        """Remember the first forecast made for a quarter at each lead."""
        stamp = current.timestamp()
        self._issued = {
            start: leads
            for start, leads in self._issued.items()
            if start > stamp - _LATEST
        }
        for lead, ahead in enumerate(LEADS):
            start = current + ahead * QUARTER
            if (kw := forecast.get(start)) is not None:
                self._issued.setdefault(start.timestamp(), {}).setdefault(
                    lead, round(kw, 3)
                )

    def measured(self, start: float, kw: float) -> None:
        """Score the forecasts made for a quarter that was just learned."""
        if not (issued := self._issued.pop(start, None)):
            return
        for lead, forecast in issued.items():
            self._errors[lead].append((round(kw - forecast, 3), forecast))
        self.bounds = tuple(_bounds(errors) for errors in self._errors)

    def stored(self) -> SpreadStorage:
        """Copy the state for storage, which is serialized in a thread."""
        return {
            "issued": [
                (start, lead, kw)
                for start, leads in self._issued.items()
                for lead, kw in leads.items()
            ],
            "errors": [list(errors) for errors in self._errors],
        }
