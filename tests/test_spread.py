"""Test the range learned from earlier forecasts."""

import json
from datetime import UTC, datetime, timedelta, timezone

import pytest

from custom_components.boreas_forecast.const import QUARTER
from custom_components.boreas_forecast.spread import (
    DAY_AHEAD,
    LEADS,
    ForecastDeviation,
    ForecastSpread,
    SpreadStorage,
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
    # Two local days (Jan 20 and Jan 21), forecast a day ahead at 1 kW; odd hours
    # use 1.3 kW and even ones 0.9 kW, while yesterday used 1.5 kW every hour.
    midnight = datetime(2026, 1, 19, 22, tzinfo=UTC)
    for i in range(2 * 96):
        start = midnight + i * QUARTER
        spread.issue(start - timedelta(days=1), {start: 1.0})
        spread.measured(start.timestamp(), 1.3 if i // 4 % 2 else 0.9, baseline=1.5)

    # Just before midnight on day 2 (23:00 local, 92 quarters): day 2 is still in
    # progress, so only finished day 1 counts in daily_error.
    before_midnight = midnight + timedelta(days=1, hours=23)
    partial = spread.errors(ZONE, before_midnight)
    assert partial.days == 1

    # At midnight starting day 3 (Jan 22 00:00 local): both finished days count.
    end = midnight + timedelta(days=2)
    errors = spread.errors(ZONE, end)

    assert errors.hourly[DAY_AHEAD] == pytest.approx(0.2 / 1.1 * 100)
    assert errors.hourly[:DAY_AHEAD] == (None,) * DAY_AHEAD
    assert errors.daily == pytest.approx(0.1 / 1.1 * 100)
    # Measured heating exceeded the forecast -> positive bias.
    assert errors.bias == pytest.approx(0.1 / 1.1 * 100)
    assert errors.days == 2
    assert errors.hours == 48
    assert errors.measured_kwh == pytest.approx(48 * 1.1)
    assert errors.forecast_kwh == pytest.approx(48 * 1.0)
    assert errors.mean_absolute_error_kw == pytest.approx(0.2)
    assert errors.daily_bias_kwh == pytest.approx(2.4)
    # Yesterday's hourly MAE is (|1.3 - 1.5| + |0.9 - 1.5|) / 2 = 0.4 kW vs 0.2 kW.
    assert errors.baseline_hours == 48
    assert errors.baseline_mean_absolute_error_kw == pytest.approx(0.4)
    assert errors.skill == pytest.approx(50.0)

    # After 14 days + 1 hour past day 1's midnight, day 1 is partially evicted from
    # the rolling window so only day 2 counts; after 16 days all scores expire.
    assert spread.errors(ZONE, midnight + timedelta(days=14, hours=1)).days == 1
    expired = spread.errors(ZONE, end + timedelta(days=14))
    assert expired.hours == 0
    assert expired.days == 0
    assert expired.hourly == (None,) * len(LEADS)
    assert expired.bias is None
    assert expired.skill is None


def test_errors_are_kept_until_another_quarter_is_scored() -> None:
    spread = ForecastSpread()
    midnight = datetime(2026, 1, 19, 22, tzinfo=UTC)
    for i in range(2 * 96):
        start = midnight + i * QUARTER
        spread.issue(start - timedelta(days=1), {start: 1.0})
        spread.measured(start.timestamp(), 1.3 if i // 4 % 2 else 0.9)
    end = midnight + timedelta(days=2)
    errors = spread.errors(ZONE, end)
    assert errors.skill is None
    assert errors.baseline_hours == 0
    assert errors.baseline_mean_absolute_error_kw is None

    # A quarter without forecasts scores nothing and keeps the cached summary.
    spread.measured((midnight - QUARTER).timestamp(), 5.0)
    assert spread.errors(ZONE, end) is errors
    # Completing one more full hour updates the cached errors.
    for q in range(4):
        later = midnight + (2 * 96 + q) * QUARTER
        spread.issue(later - timedelta(days=1), {later: 1.0})
        spread.measured(later.timestamp(), 3.0)

    later_end = end + timedelta(hours=1)
    # 48 hours at mean 1.1 kW + 1 hour at 3.0 kW = 55.8 kWh measured vs 49.0 kWh forecast.
    assert spread.errors(ZONE, later_end).bias == pytest.approx(
        (55.8 - 49.0) / 55.8 * 100
    )
    # Another zone groups the days anew (at UTC-10, Jan 20 finished and Jan 21 is in progress).
    assert spread.errors(timezone(timedelta(hours=-10)), later_end).days == 1
    assert spread.errors(ZONE, later_end).days == 2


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
        spread.issue(start, {start: 0.005})
        spread.issue(start - timedelta(days=1), {start: 0.005})
        spread.measured(start.timestamp(), 0.005, baseline=0.01)

    end = midnight + timedelta(days=1)
    errors = spread.errors(ZONE, end)

    # 24 hours at 0.005 kW is 0.12 kWh (< 0.5 kWh threshold), so relative errors
    # would mislead and stay None.
    assert errors.hourly[0] is None
    assert errors.hourly[DAY_AHEAD] is None
    assert errors.daily is None
    assert errors.bias is None
    assert errors.skill is None
    assert errors.days == 1
    assert errors.hours == 24
    assert errors.baseline_hours == 24
    # Non-day-ahead leads also expire once all quarters age out past 14 days.
    assert spread.errors(ZONE, end + timedelta(days=14)).hourly[0] is None


def test_skill_requires_paired_hours_and_nonzero_baseline_error() -> None:
    # Partial baseline quarters disqualify an hour; < 24 paired hours keeps skill None.
    spread = ForecastSpread()
    midnight = datetime(2026, 1, 19, 22, tzinfo=UTC)
    for i in range(24 * 4):
        start = midnight + i * QUARTER
        spread.issue(start - timedelta(days=1), {start: 1.0})
        # Drop baseline on one quarter of the last hour -> only 23 paired hours.
        baseline = None if i == 24 * 4 - 1 else 1.5
        spread.measured(start.timestamp(), 1.2, baseline=baseline)

    end = midnight + timedelta(days=1)
    errors = spread.errors(ZONE, end)
    assert errors.hours == 24
    assert errors.baseline_hours == 23
    assert errors.baseline_mean_absolute_error_kw == pytest.approx(0.3)
    assert errors.skill is None

    # Identical heating yesterday and today gives zero baseline error -> skill is None.
    flat = ForecastSpread()
    for i in range(24 * 4):
        start = midnight + i * QUARTER
        flat.issue(start - timedelta(days=1), {start: 1.0})
        flat.measured(start.timestamp(), 1.2, baseline=1.2)
    flat_errors = flat.errors(ZONE, end)
    assert flat_errors.baseline_hours == 24
    assert flat_errors.baseline_mean_absolute_error_kw == pytest.approx(0.0)
    assert flat_errors.skill is None

    # Incomplete hours only (< 4 quarters per hour) leaves complete-hour stats None,
    # even when total quarters across non-day-ahead leads reaches 24 * 4.
    sparse = ForecastSpread()
    for h in range(32):
        for q in range(3):
            at = midnight + h * timedelta(hours=1) + q * QUARTER
            sparse.issue(at, {at: 1.0})
            if h < 4 and q == 0:
                sparse.issue(at - timedelta(days=1), {at: 1.0})
            sparse.measured(at.timestamp(), 1.2, baseline=1.5)
    sparse_errors = sparse.errors(ZONE, midnight + timedelta(hours=32))
    assert sparse_errors.hourly[0] is None
    assert sparse_errors.hours == 0
    assert sparse_errors.measured_kwh is None
    assert sparse_errors.forecast_kwh is None
    assert sparse_errors.mean_absolute_error_kw is None
    assert sparse_errors.daily_bias_kwh is None


def test_deviation_tracks_latest_completed_quarter_and_expires() -> None:
    spread = ForecastSpread()
    first = NOW
    second = NOW + QUARTER
    spread.issue(first, {first: 1.0})
    spread.issue(second, {second: 2.0})
    assert spread.deviation(second) is None

    spread.measured(second.timestamp(), 2.4)
    # Out-of-order older quarter does not overwrite the newer deviation, and
    # inserts cleanly without corrupting the ring.
    spread.measured(first.timestamp(), 1.5)
    assert spread.deviation(second + QUARTER) == ForecastDeviation(
        second.timestamp(), 2.4, 2.0
    )
    # Sub-second boundary clock skew (current == start) preserves the freshly
    # settled deviation in both issue() and deviation().
    assert spread.issue(second, {}) is False
    assert spread.deviation(second) == ForecastDeviation(second.timestamp(), 2.4, 2.0)
    # Actual backward clock step (current < start) hides and clears it.
    assert spread.deviation(first) is None
    # Survives JSON roundtrip while fresh.
    restored = ForecastSpread(json.loads(json.dumps(spread.stored())))
    assert restored.deviation(second + timedelta(hours=3, minutes=15)) == (
        ForecastDeviation(second.timestamp(), 2.4, 2.0)
    )
    # Expires once older than QUARTER + MAX_SPREAD (3 h 15 m).
    stale_at = second + timedelta(hours=3, minutes=30)
    assert restored.deviation(stale_at) is None
    assert restored.issue(stale_at, {}) is True
    assert restored.stored()["deviation"] is None


def test_duplicate_quarters_and_corrupt_storage_are_handled_safely() -> None:
    spread = ForecastSpread()
    midnight = datetime(2026, 1, 19, 22, tzinfo=UTC)
    for i in range(4):
        at = midnight + i * QUARTER
        spread.issue(at - timedelta(days=1), {at: 1.0})
        spread.measured(at.timestamp(), 1.5, baseline=2.0)
    # Backward clock step re-scores quarter 0 of the same hour: overwrites in place
    # so the hour still has 4 unique quarters instead of 5.
    spread.issue(midnight - timedelta(days=1), {midnight: 1.0})
    spread.measured(midnight.timestamp(), 2.5, baseline=2.0)
    # Even after an out-of-order earlier quarter makes the last appended timestamp
    # older than quarter 3, re-scoring quarter 3 still overwrites in place, both
    # live and after restoring from storage.
    earlier = midnight - QUARTER
    spread.issue(earlier - timedelta(days=1), {earlier: 1.0})
    spread.measured(earlier.timestamp(), 1.0, baseline=2.0)
    last_in_hour = midnight + 3 * QUARTER
    spread.issue(last_in_hour - timedelta(days=1), {last_in_hour: 1.0})
    spread.measured(last_in_hour.timestamp(), 1.5, baseline=2.0)
    assert spread.scored[DAY_AHEAD] == 5
    reloaded = ForecastSpread(spread.stored())
    reloaded.issue(last_in_hour - timedelta(days=1), {last_in_hour: 1.0})
    reloaded.measured(last_in_hour.timestamp(), 1.5, baseline=2.0)
    assert reloaded.scored[DAY_AHEAD] == 5
    errors = reloaded.errors(ZONE, midnight + timedelta(days=1))
    assert errors.hours == 1
    assert errors.measured_kwh == pytest.approx((2.5 + 1.5 * 3) * 0.25)

    # Corrupt rows, negative/bool/non-finite baselines, duplicate starts, and bad
    # deviation payloads are ignored cleanly on restore.
    bad_rows: list[list[object]] = [
        [0.5, 1.0, midnight.timestamp()],
        [1.5, 1.0, midnight.timestamp()],  # duplicate start -> overwrites first
        [float("nan"), 1.0, (midnight + QUARTER).timestamp()],
        [0.5, True, (midnight + 2 * QUARTER).timestamp()],
        [0.5, 1.0, float("inf")],
    ]
    bad_baselines: list[object] = [2.0, -1.0, 2.0, True, "bad"]
    payload: SpreadStorage = {
        "issued": [],
        "today": [],
        "errors": [
            bad_rows if lead == DAY_AHEAD else []  # type: ignore[misc]
            for lead in range(len(LEADS))
        ],
        "baselines": bad_baselines,  # type: ignore[typeddict-item]
        "deviation": (midnight.timestamp(), -1.0, 1.0),
    }
    restored = ForecastSpread(payload)
    assert restored.scored[DAY_AHEAD] == 1
    assert restored.stored()["errors"][DAY_AHEAD] == [(1.5, 1.0, midnight.timestamp())]
    assert restored.stored()["baselines"] == [None]
    assert restored.stored()["deviation"] is None

    # Wrong-length deviation tuple is ignored too.
    bad_dev: SpreadStorage = {
        "issued": [],
        "today": [],
        "errors": [[] for _ in LEADS],
        "deviation": (midnight.timestamp(), 1.0),  # type: ignore[typeddict-item]
    }
    assert ForecastSpread(bad_dev).stored()["deviation"] is None


def test_ring_eviction_json_roundtrip_dst_days_and_negative_bias() -> None:
    spread = ForecastSpread()
    start = NOW
    # Push more than WINDOW (14 * 96) scored quarters at both lead 0 and DAY_AHEAD
    # to exercise ring wraparound on both errors and baselines.
    for i in range(WINDOW + 20):
        spread.issue(start, {start: 2.0})
        spread.issue(start - timedelta(days=1), {start: 2.0})
        measured = 1.5 if i < WINDOW else 2.5
        baseline = None if i % 20 == 0 else 1.0 + (i % 5) * 0.2
        spread.measured(start.timestamp(), measured, baseline=baseline)
        start += QUARTER
    assert spread.scored[0] == WINDOW
    assert spread.scored[DAY_AHEAD] == WINDOW
    # Full JSON round-trip preserves bounds, scored counts, baselines, and skill.
    payload = json.loads(json.dumps(spread.stored()))
    roundtripped = ForecastSpread(payload)
    assert roundtripped.scored == spread.scored
    assert roundtripped.bounds == spread.bounds
    assert roundtripped.errors(ZONE, start) == spread.errors(ZONE, start)

    # Legacy storage without baselines or deviation restores cleanly.
    legacy: SpreadStorage = {
        "issued": payload["issued"],
        "today": payload["today"],
        "errors": payload["errors"],
    }
    from_legacy = ForecastSpread(legacy)
    assert from_legacy.scored == spread.scored
    assert from_legacy.errors(ZONE, start).baseline_hours == 0
    assert from_legacy.deviation(start) is None

    # Negative kw clamps to 0.0 when scaling spread_at.
    assert spread_at(spread.bounds, 0, -1.0) == spread_at(spread.bounds, 0, 0.0)

    # DST 23 h and 25 h complete days score cleanly, incomplete day/hour skipped,
    # and over-forecasting gives negative bias (measured - forecast).
    for day_start, hours in (
        (datetime(2027, 3, 27, 22, tzinfo=UTC), 23),
        (datetime(2026, 10, 24, 21, tzinfo=UTC), 25),
    ):
        dst_spread = ForecastSpread()
        for i in range(hours * 4):
            at = day_start + i * QUARTER
            dst_spread.issue(at - timedelta(days=1), {at: 1.5})
            dst_spread.measured(at.timestamp(), 1.0, baseline=2.0)
        # Add one partial quarter on the next day -> ignored by complete-day/hour stats.
        extra = day_start + hours * 4 * QUARTER
        dst_spread.issue(extra - timedelta(days=1), {extra: 5.0})
        dst_spread.measured(extra.timestamp(), 1.0, baseline=2.0)
        errors = dst_spread.errors(ZONE, extra + QUARTER)
        assert errors.days == 1
        assert errors.daily == pytest.approx(50.0)
        assert errors.hours == hours
        if hours >= 24:
            # 25 complete hours at 1.0 kW measured vs 1.5 kW forecast (-50% bias),
            # 2.0 kW yesterday (1.0 kW MAE vs 0.5 kW MAE -> +50% skill).
            assert errors.bias == pytest.approx(-50.0)
            assert errors.daily_bias_kwh == pytest.approx(-12.0)
            assert errors.hourly[DAY_AHEAD] == pytest.approx(50.0)
            assert errors.skill == pytest.approx(50.0)
        else:
            # Single 23-hour spring-forward day has < 24 complete hours.
            assert errors.bias is None
            assert errors.hourly[DAY_AHEAD] is None
            assert errors.skill is None
