"""Tests for assembling complete quarter-hours."""

from datetime import UTC, datetime, timedelta

import pytest

from custom_components.boreas_forecast.quarters import (
    LivePower,
    PendingQuarter,
    QuarterCollector,
    QuarterEnergy,
)

START = datetime(2026, 12, 7, 6, tzinfo=UTC)
STAMP = START.timestamp()


def minutes(value: float) -> datetime:
    return START + timedelta(minutes=value)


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


def test_quarter_energy_splits_meter_readings() -> None:
    meter = QuarterEnergy()

    assert meter.observe(minutes(-5), 10.0) == []
    assert meter.observe(minutes(-5), 10.0) == []
    # The first quarter is only partly observed.
    assert meter.observe(minutes(10), 10.5) == []
    # 2 kW for ten minutes, then 1.5 kW.
    assert meter.observe(minutes(20), 10.75) == [(STAMP, pytest.approx(11 / 6))]
    assert meter.observe(minutes(30), 11.0) == [(STAMP + 900, pytest.approx(1.5))]
    # Decreases and invalid readings start over.
    assert meter.observe(minutes(35), 1.0) == []
    # Readings up to three hours apart are spread evenly.
    assert meter.observe(minutes(60), 1.5) == [(STAMP + 2700, pytest.approx(1.2))]
    assert meter.observe(minutes(61), None) == []
    assert meter.observe(minutes(62), 1.6) == []
    assert meter.observe(minutes(75), 2.0) == []
    assert meter.observe(minutes(90), 2.5) == [(STAMP + 4500, pytest.approx(2.0))]
    # An hourly meter fills every quarter of its hour.
    assert meter.observe(minutes(150), 4.5) == [
        (STAMP + 900 * quarter, pytest.approx(2.0)) for quarter in range(6, 10)
    ]
    assert meter.observe(minutes(331), 5.0) == []


def test_collector_waits_until_every_source_reported_past_a_quarter() -> None:
    collector = QuarterCollector({"kw", "heat"})
    collector.add("kw", [(STAMP, 1.0), (STAMP + 900, 2.0)], minutes(30))
    collector.set_weather(STAMP, (-5.0, 0.2))
    collector.set_weather(STAMP + 900, (-6.0, None))
    collector.add("heat", [], minutes(1))

    assert collector.complete(minutes(30)) == []
    collector.add("heat", [(STAMP + 900, 3.0)], minutes(30))
    done = collector.complete(minutes(30))

    # The heat meter's first quarter was only partly observed, so it is missing.
    assert done == [
        (STAMP, PendingQuarter({"kw": 1.0}, (-5.0, 0.2))),
        (STAMP + 900, PendingQuarter({"kw": 2.0, "heat": 3.0}, (-6.0, None))),
    ]
    # A finished quarter is not reopened.
    collector.add("kw", [(STAMP + 900, 9.0)], minutes(31))
    assert collector.complete(minutes(31)) == []

    # A quiet source is waited for three hours, a missed weather reading is not.
    collector.add("kw", [(STAMP + 1800, 1.5)], minutes(45))
    assert collector.complete(minutes(50)) == []
    assert collector.complete(minutes(224)) == []
    assert collector.complete(minutes(225)) == [
        (STAMP + 1800, PendingQuarter({"kw": 1.5}))
    ]
