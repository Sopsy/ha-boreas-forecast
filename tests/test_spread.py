"""Test the range learned from earlier forecasts."""

from datetime import timedelta

import pytest

from custom_components.boreas_forecast.const import QUARTER
from custom_components.boreas_forecast.spread import (
    LEADS,
    ForecastSpread,
    spread_at,
)
from tests.common import NOW

WINDOW = 14 * 96


def test_forecasts_are_scored_once_their_quarter_is_learned() -> None:
    spread = ForecastSpread()
    forecast = {NOW + i * QUARTER: 1.0 + i / 100 for i in range(200)}

    spread.issue(NOW, forecast)
    # Later forecasts in the same quarter keep the first one.
    spread.issue(NOW + timedelta(minutes=5), dict.fromkeys(forecast, 9.0))
    spread.measured(NOW.timestamp(), 1.5)
    spread.measured(NOW.timestamp(), 2.0)
    spread.measured((NOW + 4 * QUARTER).timestamp(), 1.0)

    assert spread.scored == [1, 1, 0, 0, 0, 0, 0]
    # Each error is kept with its forecast, which the range is scaled by.
    assert spread.stored()["errors"][:2] == [[(0.5, 1.0)], [(-0.04, 1.04)]]
    assert spread.bounds == (None,) * len(LEADS)
    # Errors stored alone by earlier versions cannot be scaled, so they are dropped.
    old = ForecastSpread({"issued": [], "errors": [[0.5, 0.2]] + [[]] * 6})
    assert old.scored == [0] * len(LEADS)


def test_quarters_never_learned_are_forgotten() -> None:
    spread = ForecastSpread()
    spread.issue(NOW, {NOW: 1.0, NOW + 4 * QUARTER: 1.0})

    spread.issue(NOW + timedelta(hours=3, minutes=15), {})

    assert spread.stored()["issued"] == [((NOW + 4 * QUARTER).timestamp(), 1, 1.0)]


def test_range_needs_two_weeks_at_a_lead_and_survives_storage() -> None:
    spread = ForecastSpread()
    start = NOW
    for i in range(WINDOW):
        spread.issue(start, {start: 2.0})
        # Errors from -0.5 to 0.5 kW, evenly spread.
        spread.measured(start.timestamp(), 1.5 + (i % 101) / 100)
        start += QUARTER
        if i == WINDOW - 2:
            assert spread.bounds[0] is None

    low, high = spread_at(spread.bounds, 0, 2.0)
    assert low == pytest.approx(-0.4, abs=0.02)
    assert high == pytest.approx(0.4, abs=0.02)
    # The range grows with the forecast, and keeps some width at none.
    assert spread_at(spread.bounds, 0, 6.0) == pytest.approx((-0.8, 0.8), abs=0.04)
    assert spread_at(spread.bounds, 0, 0.0) == pytest.approx((-0.2, 0.2), abs=0.01)
    assert spread.bounds[1:] == (None,) * (len(LEADS) - 1)
    assert spread_at(spread.bounds, 4, 2.0) is None
    assert ForecastSpread(spread.stored()).bounds == spread.bounds


def test_quarters_between_leads_use_the_next_longer_lead() -> None:
    bounds = tuple((-float(lead), float(lead), 1.0) for lead in range(len(LEADS)))

    assert spread_at((), 0, 0.0) is None
    assert spread_at(bounds, 0, 0.0) == (0.0, 0.0)
    assert spread_at(bounds, 1, 0.0) == (-1.0, 1.0)
    assert spread_at(bounds, 4, 0.0) == (-1.0, 1.0)
    assert spread_at(bounds, 100, 0.0) == (-6.0, 6.0)
    assert spread_at(bounds, 1000, 1.0) == (-12.0, 12.0)
