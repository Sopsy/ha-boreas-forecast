"""Test the range learned from earlier forecasts."""

import json
from datetime import UTC, datetime, timedelta, timezone

import pytest

from custom_components.boreas_forecast.const import QUARTER
from custom_components.boreas_forecast.spread import (
    DAY_AHEAD,
    LEADS,
    ForecastSpread,
    spread_at,
)
from tests.common import NOW, ZONE

WINDOW = 14 * 96


def test_forecasts_are_scored_once_their_quarter_is_learned() -> None:
    spread = ForecastSpread()
    forecast = {NOW + i * QUARTER: 1.0 + i / 100 for i in range(200)}

    assert spread.issue(NOW, forecast) is True
    # Later refreshes in the same quarter keep the first forecast made for each lead.
    assert spread.issue(NOW, dict.fromkeys(forecast, 9.0)) is False
    assert spread.issued_now(NOW.timestamp()) == 1.0
    spread.measured(NOW.timestamp(), 1.5)
    assert spread.issued_now(NOW.timestamp()) is None
    spread.measured(NOW.timestamp(), 2.0)
    spread.measured((NOW + 4 * QUARTER).timestamp(), 1.0)

    assert spread.scored == [1, 1, 0, 0, 0, 0, 0]
    # Each error is kept with its forecast, which the range is scaled by, and
    # its quarter.
    later = (NOW + 4 * QUARTER).timestamp()
    assert spread.stored()["errors"][:2] == [
        [(0.5, 1.0, NOW.timestamp())],
        [(-0.04, 1.04, later)],
    ]
    assert spread.bounds == (None,) * len(LEADS)


def test_quarters_never_learned_are_forgotten() -> None:
    spread = ForecastSpread()
    spread.issue(NOW, {NOW: 1.0, NOW + 4 * QUARTER: 1.0})

    spread.issue(NOW + timedelta(hours=3, minutes=15), {})

    assert spread.stored()["issued"] == [((NOW + 4 * QUARTER).timestamp(), 1, 1.0)]
    # Today's fallback survives storage past _LATEST through a full local day, then expires.
    restored = ForecastSpread(spread.stored())
    assert restored.issued_now(NOW.timestamp()) == 1.0
    restored.issue(NOW + timedelta(hours=25), {})
    assert restored.issued_now(NOW.timestamp()) == 1.0
    assert restored.issue(NOW + timedelta(hours=26), {}) is True
    assert restored.issued_now(NOW.timestamp()) is None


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

    known = spread_at(spread.bounds, 0, 2.0)
    assert known is not None
    low, high = known
    assert low == pytest.approx(-0.4, abs=0.02)
    assert high == pytest.approx(0.4, abs=0.02)
    # The range grows with the forecast, and keeps some width at none.
    assert spread_at(spread.bounds, 0, 6.0) == pytest.approx((-0.8, 0.8), abs=0.04)
    assert spread_at(spread.bounds, 0, 0.0) == pytest.approx((-0.2, 0.2), abs=0.01)
    assert spread.bounds[1:] == (None,) * (len(LEADS) - 1)
    assert spread_at(spread.bounds, 4, 2.0) is None
    assert ForecastSpread(spread.stored()).bounds == spread.bounds


def test_errors_are_reported_by_hour_and_local_day() -> None:
    spread = ForecastSpread()
    # Two local days, forecast a day ahead at 1 kW; odd hours use 1.3 kW and
    # even ones 0.9 kW.
    midnight = datetime(2026, 1, 19, 22, tzinfo=UTC)
    for i in range(2 * 96):
        start = midnight + i * QUARTER
        spread.issue(start - timedelta(days=1), {start: 1.0})
        spread.measured(start.timestamp(), 1.3 if i // 4 % 2 else 0.9)

    errors = spread.errors(ZONE)

    assert errors.hourly[DAY_AHEAD] == pytest.approx(0.2 / 1.1 * 100)
    assert errors.hourly[:DAY_AHEAD] == (None,) * DAY_AHEAD
    assert errors.daily == pytest.approx(0.1 / 1.1 * 100)
    # The forecasts were too low.
    assert errors.bias == pytest.approx(-0.1 / 1.1 * 100)
    assert errors.days == 2


def test_errors_are_kept_until_another_quarter_is_scored() -> None:
    spread = ForecastSpread()
    midnight = datetime(2026, 1, 19, 22, tzinfo=UTC)
    for i in range(2 * 96):
        start = midnight + i * QUARTER
        spread.issue(start - timedelta(days=1), {start: 1.0})
        spread.measured(start.timestamp(), 1.3 if i // 4 % 2 else 0.9)
    errors = spread.errors(ZONE)

    # A quarter without forecasts scores nothing.
    spread.measured((midnight - QUARTER).timestamp(), 5.0)
    assert spread.errors(ZONE) is errors
    later = midnight + 2 * 96 * QUARTER
    spread.issue(later - timedelta(days=1), {later: 1.0})
    spread.measured(later.timestamp(), 3.0)

    assert spread.errors(ZONE).bias == pytest.approx(-21.2 / 214.2 * 100)
    # Another zone groups the days anew.
    assert spread.errors(timezone(timedelta(hours=-10))).days == 1
    assert spread.errors(ZONE).days == 2


def test_quarters_between_leads_use_the_next_longer_lead() -> None:
    bounds = tuple((-float(lead), float(lead), 1.0) for lead in range(len(LEADS)))

    assert spread_at((), 0, 0.0) is None
    assert spread_at(bounds, 0, 0.0) == (0.0, 0.0)
    assert spread_at(bounds, 1, 0.0) == (-1.0, 1.0)
    assert spread_at(bounds, 4, 0.0) == (-1.0, 1.0)
    assert spread_at(bounds, 100, 0.0) == (-6.0, 6.0)
    assert spread_at(bounds, 1000, 1.0) == (-12.0, 12.0)


def test_low_energy_periods_suppress_relative_errors() -> None:
    spread = ForecastSpread()
    midnight = datetime(2026, 7, 1, 21, tzinfo=UTC)
    for i in range(96):
        start = midnight + i * QUARTER
        spread.issue(start - timedelta(days=1), {start: 0.005})
        spread.measured(start.timestamp(), 0.005)

    errors = spread.errors(ZONE)

    # 24 hours at 0.005 kW is 0.12 kWh (< 0.5 kWh threshold), so relative errors
    # would mislead and stay None.
    assert errors.hourly[DAY_AHEAD] is None
    assert errors.daily is None
    assert errors.bias is None
    assert errors.days == 1


def test_ring_eviction_json_roundtrip_dst_days_and_positive_bias() -> None:
    spread = ForecastSpread()
    start = NOW
    # Push more than WINDOW (14 * 96) scored quarters to exercise ring wraparound.
    for i in range(WINDOW + 20):
        spread.issue(start, {start: 2.0})
        spread.measured(start.timestamp(), 1.5 if i < WINDOW else 2.5)
        start += QUARTER
    assert spread.scored[0] == WINDOW
    # Full JSON round-trip preserves bounds and scored counts.
    roundtripped = ForecastSpread(json.loads(json.dumps(spread.stored())))
    assert roundtripped.scored == spread.scored
    assert roundtripped.bounds == spread.bounds
    # Negative kw clamps to 0.0 when scaling spread_at.
    assert spread_at(spread.bounds, 0, -1.0) == spread_at(spread.bounds, 0, 0.0)

    # DST 23 h and 25 h complete days score cleanly, incomplete day/hour skipped,
    # and over-forecasting gives positive bias.
    for day_start, hours in (
        (datetime(2027, 3, 27, 22, tzinfo=UTC), 23),
        (datetime(2026, 10, 24, 21, tzinfo=UTC), 25),
    ):
        dst_spread = ForecastSpread()
        for i in range(hours * 4):
            at = day_start + i * QUARTER
            dst_spread.issue(at - timedelta(days=1), {at: 1.5})
            dst_spread.measured(at.timestamp(), 1.0)
        # Add one partial quarter on the next day -> ignored by complete-day/hour stats.
        extra = day_start + hours * 4 * QUARTER
        dst_spread.issue(extra - timedelta(days=1), {extra: 5.0})
        dst_spread.measured(extra.timestamp(), 1.0)
        errors = dst_spread.errors(ZONE)
        assert errors.days == 1
        assert errors.daily == pytest.approx(50.0)
        if hours >= 24:
            # 100 complete quarters (+0.5 error each) plus 1 partial (+4.0 error)
            # over 101 kW-quarters measured -> positive over-forecast bias.
            assert errors.bias == pytest.approx(54.0 / 101.0 * 100)
            assert errors.hourly[DAY_AHEAD] == pytest.approx(50.0)
        else:
            # Single 23-hour spring-forward day has < 24 complete hours (92 < 96).
            assert errors.bias is None
            assert errors.hourly[DAY_AHEAD] is None
