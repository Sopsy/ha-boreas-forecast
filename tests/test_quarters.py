"""Tests for assembling complete quarter-hours."""

from datetime import UTC, datetime, timedelta

import pytest

from custom_components.boreas_forecast.const import Weather
from custom_components.boreas_forecast.quarters import (
    LivePower,
    PendingQuarter,
    QuarterCollector,
    QuarterEnergy,
    quarter_spans,
)

START = datetime(2026, 12, 7, 6, tzinfo=UTC)
STAMP = START.timestamp()


def minutes(value: float) -> datetime:
    return START + timedelta(minutes=value)


def approx_quarters(*quarters: tuple[float, float]) -> list[tuple[float, object]]:
    """Quarters with their mean kW compared approximately."""
    return [(start, pytest.approx(kw)) for start, kw in quarters]


@pytest.mark.parametrize(
    ("begin", "end", "expected"),
    [
        pytest.param(STAMP + 10, STAMP + 10, [], id="empty"),
        pytest.param(STAMP + 20, STAMP + 10, [], id="backwards"),
        pytest.param(STAMP + 10, STAMP + 20, [(STAMP, 10.0)], id="within"),
        pytest.param(STAMP, STAMP + 100, [(STAMP, 100.0)], id="from a boundary"),
        pytest.param(STAMP - 60, STAMP, [(STAMP - 900, 60.0)], id="to a boundary"),
        pytest.param(
            STAMP, STAMP + 1800, [(STAMP, 900.0), (STAMP + 900, 900.0)], id="whole"
        ),
        # A minute before the hour, the next quarter, and 100 s of the one after.
        pytest.param(
            STAMP - 60,
            STAMP + 1000,
            [(STAMP - 900, 60.0), (STAMP, 900.0), (STAMP + 900, 100.0)],
            id="several",
        ),
        pytest.param(
            STAMP + 899.5,
            STAMP + 900.25,
            [(STAMP, 0.5), (STAMP + 900, 0.25)],
            id="fractions",
        ),
    ],
)
def test_spans_are_split_at_quarter_hours(
    begin: float, end: float, expected: list[tuple[float, float]]
) -> None:
    assert list(quarter_spans(begin, end)) == expected


def test_live_power_time_weights_complete_quarters() -> None:
    live = LivePower()

    assert live.observe(minutes(-1), 2.0) == []
    # Partly observed quarters end without a mean.
    assert live.observe(minutes(5), 4.0) == [(STAMP - 900, None)]
    assert live.observe(minutes(14), None) == []
    assert live.observe(minutes(15), 1.0) == [(STAMP, None)]
    assert live.observe(minutes(31), 3.0) == [(STAMP + 900, 1.0)]
    # A gap starts over.
    assert live.observe(minutes(60), 3.0) == []
    assert live.observe(minutes(61), 3.0) == []
    assert live.observe(minutes(76), 3.0) == [(STAMP + 3600, 3.0)]


def test_live_power_covers_quarters_read_at_fractions_of_a_second() -> None:
    live = LivePower()
    second = timedelta(seconds=1)
    live.observe(START - 0.3 * second, 2.0)
    live.observe(START + 123.456789 * second, 4.0)

    # Unix seconds subtract exactly, so the parts add up to the whole quarter.
    assert live.observe(START + 900.5 * second, 1.0) == approx_quarters(
        (STAMP, (2 * 123.456789 + 4 * 776.543211) / 900)
    )


def test_quarter_energy_splits_meter_readings() -> None:
    meter = QuarterEnergy()

    assert meter.observe(minutes(-5), 10.0) == []
    assert meter.observe(minutes(-5), 10.0) == []
    # The first quarter is only partly observed.
    assert meter.observe(minutes(10), 10.5) == []
    # 2 kW for ten minutes, then 1.5 kW.
    assert meter.observe(minutes(20), 10.75) == approx_quarters((STAMP, 11 / 6))
    assert meter.observe(minutes(30), 11.0) == approx_quarters((STAMP + 900, 1.5))
    # Drops below 90% and invalid readings start over.
    assert meter.observe(minutes(35), 1.0) == []
    # Readings up to three hours apart are spread evenly.
    assert meter.observe(minutes(60), 1.5) == approx_quarters((STAMP + 2700, 1.2))
    assert meter.observe(minutes(61), None) == []
    assert meter.observe(minutes(62), 1.6) == []
    assert meter.observe(minutes(75), 2.0) == []
    assert meter.observe(minutes(90), 2.5) == approx_quarters((STAMP + 4500, 2.0))
    # An hourly meter fills every quarter of its hour.
    assert meter.observe(minutes(150), 4.5) == approx_quarters(
        *((STAMP + 900 * quarter, 2.0) for quarter in range(6, 10))
    )
    assert meter.observe(minutes(331), 5.0) == []


def test_quarter_energy_spreads_steps_between_changes() -> None:
    meter = QuarterEnergy()

    assert meter.observe(minutes(0), 100.0) == []
    # A whole-kWh meter at 2.5 kW repeats its total until it steps.
    assert meter.observe(minutes(10), 100.0) == []
    assert meter.observe(minutes(20), 100.0) == []
    assert meter.settled == minutes(0)
    assert meter.observe(minutes(24), 101.0) == approx_quarters((STAMP, 2.5))
    assert meter.observe(minutes(40), 101.0) == []
    assert meter.observe(minutes(48), 102.0) == approx_quarters(
        (STAMP + 900, 2.5), (STAMP + 1800, 2.5)
    )
    assert meter.settled == minutes(48)
    # Unchanged for two hours, it used nothing up to then.
    assert meter.observe(minutes(167), 102.0) == []
    assert meter.observe(minutes(168), 102.0) == [
        (STAMP + 2700, pytest.approx(0.5)),
        *((STAMP + 900 * quarter, 0.0) for quarter in range(4, 11)),
    ]
    assert meter.settled == minutes(168)
    assert meter.observe(minutes(198), 103.0) == approx_quarters(
        (STAMP + 9900, 1.6), (STAMP + 10800, 2.0)
    )
    assert meter.observe(minutes(199), None) == []
    assert meter.settled is None


def test_quarter_energy_reads_a_dip_as_the_total_before_it() -> None:
    meter = QuarterEnergy()

    assert meter.observe(minutes(0), 10.0) == []
    assert meter.observe(minutes(15), 10.25) == approx_quarters((STAMP, 1.0))
    # A dip of a watt-hour, within a quarter it still fills.
    assert meter.observe(minutes(20), 10.249) == []
    assert meter.settled == minutes(15)
    assert meter.observe(minutes(30), 10.5) == approx_quarters((STAMP + 900, 1.0))
    # A dip held for two hours settles at the total before it.
    assert meter.observe(minutes(40), 9.5) == []
    assert meter.observe(minutes(150), 9.5) == [
        (STAMP + 900 * quarter, 0.0) for quarter in range(2, 10)
    ]
    assert meter.observe(minutes(165), 10.75) == approx_quarters((STAMP + 9000, 1.0))


def test_quarter_energy_forgets_a_drop_the_meter_is_back_from() -> None:
    meter = QuarterEnergy()

    # 6 kW, dropping twice across a quarter-hour and reading zero again.
    assert meter.observe(minutes(0), 1000.0) == []
    assert meter.observe(minutes(10), 1001.0) == []
    assert meter.observe(minutes(14.5), 100.0) == []
    assert meter.observe(minutes(15), 0.0) == []
    assert meter.observe(minutes(15.5), 0.0) == []
    # Back, so neither a reset nor 1001.6 kWh used in a minute.
    assert meter.observe(minutes(16), 1001.6) == approx_quarters((STAMP, 6.0))
    assert meter.settled == minutes(16)
    assert meter.observe(minutes(30), 1003.0) == approx_quarters((STAMP + 900, 6.0))


def test_quarter_energy_blocks_post_gap_and_multi_step_return_spikes() -> None:
    # Unavailable -> 0 -> 1000 restarts instead of spreading 1000 kWh over 1 min.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 1000.0) == []
    assert meter.observe(minutes(5), None) == []
    assert meter.observe(minutes(6), 0.0) == []
    assert meter.observe(minutes(7), 1000.0) == []
    assert meter.observe(minutes(15), 1000.2) == []
    assert meter.observe(minutes(30), 1000.7) == approx_quarters((STAMP + 900, 2.0))

    # 1000 -> 0 -> 0.1 -> 1000.1 restarts on the abrupt jump back.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 1000.0) == []
    assert meter.observe(minutes(5), 0.0) == []
    assert meter.observe(minutes(6), 0.1) == []
    assert meter.observe(minutes(7), 1000.1) == []

    # Same-timestamp increase preserves the quarter in progress and its energy.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 10.0) == []
    assert meter.observe(minutes(5), 10.1) == []
    assert meter.observe(minutes(5), 10.2) == []
    assert meter.observe(minutes(15), 10.5) == approx_quarters((STAMP, 2.0))


def test_collector_waits_until_every_source_reported_past_a_quarter() -> None:
    collector = QuarterCollector({"kw", "heat"})
    collector.add("kw", [(STAMP, 1.0), (STAMP + 900, 2.0)], minutes(30))
    collector.set_weather(STAMP, Weather(-5.0, 0.2))
    collector.set_weather(STAMP + 900, Weather(-6.0, None, 3.0))
    collector.add("heat", [], minutes(1))

    assert collector.complete(minutes(30)) == []
    collector.add("heat", [(STAMP + 900, 3.0)], minutes(30))
    done = collector.complete(minutes(30))

    # The heat meter's first quarter was only partly observed, so it is missing.
    assert done == [
        (STAMP, PendingQuarter({"kw": 1.0}, Weather(-5.0, 0.2))),
        (
            STAMP + 900,
            PendingQuarter({"kw": 2.0, "heat": 3.0}, Weather(-6.0, None, 3.0)),
        ),
    ]
    # A finished quarter is not reopened, and late weather for it is ignored.
    collector.add("kw", [(STAMP + 900, 9.0)], minutes(31))
    collector.set_weather(STAMP + 900, Weather(-1.0))
    assert collector.complete(minutes(31)) == []

    # A quiet source is waited for three hours, a missed weather reading is not.
    collector.add("kw", [(STAMP + 1800, 1.5)], minutes(45))
    assert collector.complete(minutes(50)) == []
    assert collector.complete(minutes(224)) == []
    assert collector.complete(minutes(225)) == [
        (STAMP + 1800, PendingQuarter({"kw": 1.5}))
    ]

    # start_from ignores pre-startup quarters, and rewind clears after a clock step back.
    collector.start_from(minutes(60))
    collector.add("kw", [(STAMP + 2700, 2.0)], minutes(60))
    assert collector.complete(minutes(60)) == []
    collector.rewind(minutes(30))
    collector.add("kw", [(STAMP + 1800, 3.0)], minutes(45))
    collector.add("heat", [(STAMP + 1800, 6.0)], minutes(45))
    collector.set_weather(STAMP + 1800, Weather(-2.0))
    assert collector.complete(minutes(45)) == [
        (STAMP + 1800, PendingQuarter({"kw": 3.0, "heat": 6.0}, Weather(-2.0)))
    ]


def test_quarter_energy_handles_drop_then_none_and_same_timestamp_uncovered() -> None:
    # Leading None and consecutive None readings restart cleanly.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), None) == []
    assert meter.observe(minutes(1), None) == []
    assert meter.observe(minutes(2), 1000.0) == []
    # Drop to 0 followed by None retains pre-drop total as _pre_gap.
    assert meter.observe(minutes(3), 0.0) == []
    assert meter.observe(minutes(4), None) == []
    assert meter.observe(minutes(5), 0.0) == []
    assert meter.observe(minutes(15), 1000.5) == []

    # Same-timestamp increase when _covered == 0 and with _pre_gap active.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 1000.0) == []
    assert meter.observe(minutes(1), None) == []
    assert meter.observe(minutes(5), 0.0) == []
    assert meter.observe(minutes(5), 0.5) == []
    assert meter.observe(minutes(6), 1001.0) == []


def test_quarter_energy_blocks_alternating_gap_double_drop_and_long_low_spikes() -> (
    None
):
    # Alternating unavailable/0 preserves the pre-gap high-water mark.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 1000.0) == []
    assert meter.observe(minutes(5), None) == []
    assert meter.observe(minutes(6), 0.0) == []
    assert meter.observe(minutes(7), None) == []
    assert meter.observe(minutes(8), 0.0) == []
    assert meter.observe(minutes(20), 1000.5) == []

    # Drop -> brief rise -> second drop -> return to real total restarts cleanly.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 1000.0) == []
    assert meter.observe(minutes(1), 0.0) == []
    assert meter.observe(minutes(5), 0.2) == []
    assert meter.observe(minutes(6), 0.0) == []
    assert meter.observe(minutes(20), 1000.5) == []

    # Real meter replacement that glitches while still low restores the low total
    # without losing protection against a later return to the old total.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 1000.0) == []
    assert meter.observe(minutes(1), 0.0) == []
    assert meter.observe(minutes(2), 0.2) == []
    assert meter.observe(minutes(5), 0.0) == []
    assert meter.observe(minutes(15), 0.3) == []
    assert meter.observe(minutes(30), 1000.5) == []

    # Drop lasting longer than MAX_SPREAD preserves _pre_gap on return.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 1000.0) == []
    assert meter.observe(minutes(5), 0.0) == []
    assert meter.observe(minutes(250), 0.2) == []
    assert meter.observe(minutes(270), 1000.5) == []


def test_quarter_energy_through_holds_watermark_during_drop_and_allows_daily_reset_climb() -> (
    None
):
    # During a transient drop to 0, `through` stays at the pre-drop reading so
    # QuarterCollector does not close pending quarters before recovery arrives.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 100.0) == []
    assert meter.observe(minutes(15), 101.0) == approx_quarters((STAMP, 4.0))
    assert meter.through == minutes(15)
    assert meter.observe(minutes(31), 0.0) == []
    assert meter.settled == minutes(31)
    assert meter.through == minutes(15)
    recovered = meter.observe(minutes(31) + timedelta(seconds=1), 102.0)
    assert len(recovered) == 1
    assert recovered[0][0] == STAMP + 900
    assert meter.through == minutes(31) + timedelta(seconds=1)

    # A daily-resetting coarse meter climbing 8 -> 0 -> 1 -> ... -> 8 must not
    # drop the 7 -> 8 hour when crossing 0.9 * pre_gap.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 8.0) == []
    assert meter.observe(minutes(60), 0.0) == []
    completed: list[tuple[float, float | None]] = []
    for hour in range(1, 9):
        completed.extend(meter.observe(minutes(60 * (hour + 1)), float(hour)))
    # All 8 hours (32 quarters) at 1.0 kW are emitted without dropping hour 8.
    assert len(completed) == 32
    assert all(kw == pytest.approx(1.0) for _, kw in completed)

    # Glitch protection still works at a lower total after an earlier real reset
    # (daily-resetting meter: 40 -> 0 -> 1..20 -> None -> 0 -> 20.25).
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 40.0) == []
    assert meter.observe(minutes(1), 0.0) == []
    for hour in range(1, 21):
        meter.observe(minutes(60 * hour), float(hour))
    assert meter.observe(minutes(1201), None) == []
    assert meter.observe(minutes(1202), 0.0) == []
    assert meter.observe(minutes(1215), 20.25) == []

    # Replaced cumulative meter: 50000 -> 0 -> ... -> 3000 -> 0 -> 0.1 -> 3000.5.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 50000.0) == []
    assert meter.observe(minutes(1), 0.0) == []
    meter.observe(minutes(60), 1000.0)
    meter.observe(minutes(120), 2000.0)
    meter.observe(minutes(180), 3000.0)
    assert meter.observe(minutes(181), 0.0) == []
    assert meter.observe(minutes(182), 0.1) == []
    assert meter.observe(minutes(195), 3000.5) == []

    # Multi-step drop (1000 -> 500 -> 0 -> 500.1) and drop-then-gap
    # (1000 -> 500 -> None -> 0 -> 500.1) both preserve the intermediate 500 level.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 1000.0) == []
    assert meter.observe(minutes(1), 500.0) == []
    assert meter.observe(minutes(2), 0.0) == []
    assert meter.observe(minutes(32), 500.1) == []

    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 1000.0) == []
    assert meter.observe(minutes(1), 500.0) == []
    assert meter.observe(minutes(2), None) == []
    assert meter.observe(minutes(3), 0.0) == []
    assert meter.observe(minutes(33), 500.1) == []

    # Chained reset with B between 2/3 and 90% of A (10000 -> 7000 -> 7000.1
    # -> 0 -> 10002) restarts instead of restoring 7000.1 and emitting 3000 kWh.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 10000.0) == []
    assert meter.observe(minutes(1), 7000.0) == []
    assert meter.observe(minutes(2), 7000.1) == []
    assert meter.observe(minutes(3), 0.0) == []
    assert meter.observe(minutes(30), 10002.0) == []

    # 10%-50% multi-phase drop + step + return (10000 -> 7000 -> 7000.1 -> 10002)
    # and post-gap 10%-50% drop (1000 -> None -> 600 -> 1000.1) restart cleanly.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 10000.0) == []
    assert meter.observe(minutes(1), 7000.0) == []
    assert meter.observe(minutes(2), 7000.1) == []
    assert meter.observe(minutes(30), 10002.0) == []

    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 1000.0) == []
    assert meter.observe(minutes(1), None) == []
    assert meter.observe(minutes(2), 600.0) == []
    assert meter.observe(minutes(30), 1000.1) == []

    # A <10% dip arriving after a > MAX_SPREAD pause clamps to the prior higher
    # total so returning to 100.0 does not fabricate a 20 kW phantom quarter.
    meter = QuarterEnergy()
    assert meter.observe(minutes(0), 100.0) == []
    assert meter.observe(minutes(210), 95.0) == []
    assert meter.observe(minutes(225), 100.0) == []
    assert meter.observe(minutes(345), 100.0) == [
        (STAMP + (210 + 15 * i) * 60, 0.0) for i in range(9)
    ]


def test_backward_timestamps_and_collector_weather_waiting() -> None:
    live = LivePower()
    assert live.observe(minutes(0), 2.0) == []
    assert live.observe(minutes(5), 2.0) == []
    # Backward timestamp resets live accumulation instead of completing.
    assert live.observe(minutes(4), 2.0) == []
    assert live.observe(minutes(15), 2.0) == [(STAMP, None)]

    # Backward timestamp combined with a drop does not poison QuarterEnergy.through.
    meter = QuarterEnergy()
    assert meter.observe(minutes(15), 1000.0) == []
    assert meter.observe(minutes(10), 0.0) == []
    assert meter.through == minutes(10)
    assert meter.observe(minutes(30), 1000.5) == []

    # QuarterCollector waits specifically when pending.weather is None for the
    # just-ended quarter, and tracks has_pending accurately.
    collector = QuarterCollector(["kw"])
    assert not collector.has_pending
    collector.add("kw", [(STAMP, 1.0)], minutes(15))
    assert collector.has_pending
    assert collector.complete(minutes(15)) == []
    collector.set_weather(STAMP, Weather(-2.0))
    assert collector.complete(minutes(15)) == [
        (STAMP, PendingQuarter({"kw": 1.0}, Weather(-2.0)))
    ]
    assert not collector.has_pending
