"""Tests for the weighting and local-calendar helpers."""

from datetime import UTC, date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from custom_components.boreas_forecast.helpers import (
    clock_hour,
    hat_basis,
    is_weekend,
    local_calendar,
    local_date,
    local_day_ordinals,
    local_midnight,
    previous_local_day,
    recency,
    utc_offsets,
    weighted_quantiles,
)
from tests.common import ZONE

DAY = 86400.0


def test_recency_halves_with_each_half_life_before_now() -> None:
    now = 100 * DAY

    scalar = recency(now, now, DAY)
    assert type(scalar) is float
    assert scalar == 1.0
    assert recency(now - 2 * DAY, now, DAY) == 0.25
    starts = np.array([now - DAY, now - 3 * DAY])
    assert recency(starts, now, 2 * DAY).tolist() == pytest.approx([2**-0.5, 2**-1.5])


def test_hat_basis_interpolates_linearly_and_clamps_ends() -> None:
    knots = np.array([0.0, 10.0, 30.0])
    values = np.array([-5.0, 0.0, 5.0, 10.0, 15.0, 30.0, 50.0])

    basis = hat_basis(values, knots)

    assert basis == pytest.approx(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.75, 0.25],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ]
        )
    )
    assert hat_basis(np.empty(0), knots).shape == (0, 3)
    assert hat_basis(np.array([2.0, 5.0]), np.array([1.0])).tolist() == [[1.0], [1.0]]


def test_quantile_is_the_first_value_whose_weight_reaches_its_share() -> None:
    values = np.array([3.0, 1.0, 2.0, 4.0])

    even = weighted_quantiles(values, np.ones(4), (0.25, 0.5, 0.9))
    heavy = weighted_quantiles(values, np.array([1.0, 1.0, 1.0, 5.0]), (0.5,))

    # A value whose weight reaches the share exactly is its quantile.
    assert even.tolist() == [1.0, 2.0, 4.0]
    assert heavy.tolist() == [4.0]
    # Also when rounding leaves the summed weight a little short of it.
    weights = np.array([0.7, 0.1, 0.2])
    assert np.cumsum(weights)[1] < 0.8
    assert weighted_quantiles(np.arange(3.0), weights, (0.8,)).tolist() == [1.0]


def test_quantiles_of_columns_with_weights_that_do_not_add_up_to_one() -> None:
    values = np.array([[1.0, 5.0], [2.0, 4.0], [3.0, 6.0]])

    quantiles = weighted_quantiles(values, np.array([2.0, 2.0, 6.0]), (0.1, 0.9))

    assert quantiles.tolist() == [[1.0, 4.0], [3.0, 6.0]]


def test_quantiles_without_values_or_weight_are_unknown() -> None:
    shares = (0.1, 0.9)

    empty = weighted_quantiles(np.empty(0), np.empty(0), shares)
    columns = weighted_quantiles(np.empty((0, 3)), np.empty(0), shares)
    weightless = weighted_quantiles(np.array([1.0, 2.0]), np.zeros(2), shares)

    assert empty.shape == (2,) and np.isnan(empty).all()
    assert columns.shape == (2, 3) and np.isnan(columns).all()
    assert weightless.shape == (2,) and np.isnan(weightless).all()


def test_quantiles_handle_empty_and_boundary_shares() -> None:
    values = np.array([1.0, 2.0, 3.0])
    weights = np.array([0.0, 1.0, 2.0])

    assert weighted_quantiles(values, weights, ()).shape == (0,)
    assert weighted_quantiles(np.ones((3, 2)), weights, ()).shape == (0, 2)
    # share <= 0 and tiny 0 < share <= 1e-9 skip leading zero-weight rows
    # monotonically; share > 1 clamps to the largest positive-weight value.
    assert weighted_quantiles(
        values, weights, (-0.1, 0.0, 1e-10, 1.0, 1.5)
    ).tolist() == [2.0, 2.0, 2.0, 3.0, 3.0]


def test_local_date_and_midnight_follow_the_zone() -> None:
    # Helsinki is two hours ahead in winter.
    before = datetime(2026, 1, 19, 21, 59, tzinfo=UTC).timestamp()
    after = datetime(2026, 1, 19, 22, tzinfo=UTC).timestamp()

    assert local_date(before, ZONE) == date(2026, 1, 19)
    assert local_date(after, ZONE) == date(2026, 1, 20)
    # Summer time starts at 03:00 on 29 March, so that day lasts 23 hours.
    start = local_midnight(date(2026, 3, 29), ZONE)
    end = local_midnight(date(2026, 3, 30), ZONE)
    assert start == datetime(2026, 3, 28, 22, tzinfo=UTC)
    assert end.timestamp() - start.timestamp() == 23 * 3600


def test_clock_hour_reads_the_local_clock() -> None:
    assert clock_hour(datetime(2026, 1, 20, 13, 45, 36, tzinfo=ZONE)) == pytest.approx(
        13.76
    )
    # Summer time ends at 04:00 on 25 October, and the clock shows 03:30 twice.
    for hour in (0, 1):
        at = datetime(2026, 10, 25, hour, 30, tzinfo=UTC).astimezone(ZONE)
        assert clock_hour(at) == 3.5


def test_weekends_are_saturdays_and_sundays() -> None:
    # Friday 23 January 2026 to Monday 26 January.
    days = [date(2026, 1, day) for day in range(23, 27)]

    assert [is_weekend(day) for day in days] == [False, True, True, False]


def test_previous_local_day_follows_wall_clock_and_skips_dst_gaps() -> None:
    # Normal winter day: 24 hours earlier.
    winter = datetime(2026, 1, 20, 14, 15, tzinfo=ZONE).timestamp()
    assert previous_local_day(winter, ZONE) == (
        datetime(2026, 1, 19, 14, 15, tzinfo=ZONE).timestamp()
    )
    # Day of spring-forward (2026-03-29 in Helsinki skips 03:00-04:00): 04:15 is 23 h earlier.
    spring_after = datetime(2026, 3, 29, 4, 15, tzinfo=ZONE).timestamp()
    assert previous_local_day(spring_after, ZONE) == (
        datetime(2026, 3, 28, 4, 15, tzinfo=ZONE).timestamp()
    )
    assert spring_after - (previous_local_day(spring_after, ZONE) or 0) == 23 * 3600
    # Day after spring-forward at 03:15: nonexistent wall time yesterday -> None.
    spring_gap = datetime(2026, 3, 30, 3, 15, tzinfo=ZONE).timestamp()
    assert previous_local_day(spring_gap, ZONE) is None
    # 30-minute spring-forward gap (Australia/Lord_Howe skips 02:00-02:30 on 2026-10-04).
    lord_howe = ZoneInfo("Australia/Lord_Howe")
    lh_gap = datetime(2026, 10, 5, 2, 15, tzinfo=lord_howe).timestamp()
    assert previous_local_day(lh_gap, lord_howe) is None
    # Fall-back day (2026-10-25 repeats 03:00-04:00): 04:15 is 25 h earlier.
    fall_after = datetime(2026, 10, 25, 4, 15, tzinfo=ZONE).timestamp()
    prev_fall = previous_local_day(fall_after, ZONE)
    assert prev_fall == datetime(2026, 10, 24, 4, 15, tzinfo=ZONE).timestamp()
    assert fall_after - prev_fall == 25 * 3600


def test_vectorized_local_calendar_matches_datetime_across_dst_and_zones() -> None:
    # Empty arrays stay empty with the right dtypes.
    empty = np.empty(0, dtype=np.float64)
    assert len(utc_offsets(empty, ZONE)) == 0
    slots, workdays = local_calendar(empty, ZONE)
    assert len(slots) == 0 and len(workdays) == 0
    assert len(local_day_ordinals(empty, ZONE)) == 0

    # Multi-year span across Helsinki spring-forward and fall-back transitions.
    start = datetime(2025, 10, 25, 0, tzinfo=UTC).timestamp()
    stamps = start + np.arange(0, 366 * 24, 3, dtype=np.float64) * 3600.0
    # Also include exact transition boundaries (1s before and at spring-forward).
    spring = datetime(2026, 3, 29, 1, 0, tzinfo=UTC).timestamp()
    fall = datetime(2026, 10, 25, 1, 0, tzinfo=UTC).timestamp()
    stamps = np.concatenate(
        [stamps, np.array([spring - 1.0, spring, fall - 1.0, fall])]
    )

    offsets = utc_offsets(stamps, ZONE)
    slots, workdays = local_calendar(stamps, ZONE)
    ordinals = local_day_ordinals(stamps, ZONE)
    for i, ts in enumerate(stamps):
        at = datetime.fromtimestamp(float(ts), ZONE)
        off = at.utcoffset()
        assert offsets[i] == (0.0 if off is None else off.total_seconds())
        assert int(slots[i]) == at.hour * 4 + at.minute // 15
        assert bool(workdays[i]) == (at.weekday() < 5)
        assert int(ordinals[i]) == at.date().toordinal()

    # Fixed-offset zones (single segment) and 45-minute offset zones (Kathmandu).
    fixed = timezone(timedelta(hours=5, minutes=45))
    nepal = ZoneInfo("Asia/Kathmandu")
    sample = np.array(
        [
            datetime(2026, 1, 1, 18, 30, tzinfo=UTC).timestamp(),
            datetime(2026, 7, 1, 18, 15, tzinfo=UTC).timestamp(),
        ]
    )
    assert utc_offsets(sample, fixed).tolist() == [20700.0, 20700.0]
    assert utc_offsets(sample, nepal).tolist() == [20700.0, 20700.0]
    n_slots, _ = local_calendar(sample, nepal)
    assert n_slots.tolist() == [1, 0]
