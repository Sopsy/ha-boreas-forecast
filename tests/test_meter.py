"""Check that sensor readings are normalized before they reach the heating model."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import cast
from unittest.mock import ANY
from zoneinfo import ZoneInfo

import pytest
from homeassistant.core import HomeAssistant, State

from custom_components.boreas_forecast.const import QUARTER
from custom_components.boreas_forecast.meter import (
    LiveAverage,
    MeterRate,
    async_track_meter,
    celsius,
    energy_kwh,
    heat_kw,
    irradiance_wm2,
    number,
    optional_number,
    power_kw,
    temperature_celsius,
    timestamp,
)
from tests.common import config_entry

ZONE = ZoneInfo("Europe/Tallinn")
MORNING = datetime(2026, 12, 7, 10, tzinfo=UTC)
MINUTE = timedelta(minutes=1)
PV_MAX_AGE = timedelta(minutes=2)


def minutes(value: float) -> datetime:
    return MORNING + timedelta(minutes=value)


def test_number_parses_sensor_strings_and_numeric_objects() -> None:
    assert number(" -1.25 ") == -1.25
    assert number(Decimal("0.125")) == 0.125
    assert number(7) == 7.0
    for invalid in (None, b"2", [1]):
        with pytest.raises(TypeError, match="Not a number"):
            number(invalid)
    with pytest.raises(TypeError, match="Boolean"):
        number(True)


@pytest.mark.parametrize("value", ["NaN", "inf", float("-inf"), 10**400])
def test_number_rejects_nonfinite_values(value: object) -> None:
    with pytest.raises(ValueError, match="Not a finite number"):
        number(value)


def test_optional_number_reads_missing_and_invalid_values_as_none() -> None:
    assert optional_number("2.5") == 2.5
    for invalid in (None, "unavailable", "nan", True, [1]):
        assert optional_number(invalid) is None


def test_timestamp_rejects_missing_offsets_and_non_timestamps() -> None:
    with pytest.raises(ValueError, match="must include an offset"):
        timestamp("2026-12-07T07:00:00")
    with pytest.raises(ValueError, match="Expected a timestamp"):
        timestamp(cast("str | datetime", None))


@pytest.mark.parametrize(
    "value", ["not a time", "9999-12-31T24:00:00", "0001-01-01T00:00:00+05:00"]
)
def test_timestamp_rejects_unparseable_and_out_of_range_values(value: str) -> None:
    with pytest.raises(ValueError):
        timestamp(value)


def test_timestamp_normalizes_offsets_and_local_times_to_utc() -> None:
    assert timestamp("2026-12-07T12:00:00+02:00") == MORNING
    assert timestamp("2026-12-07T12:00:00", ZONE) == MORNING
    assert timestamp(datetime(2026, 12, 7, 12), ZONE) == MORNING
    assert timestamp("2026-10-25", ZONE) == datetime(2026, 10, 24, 21, tzinfo=UTC)
    assert timestamp(MORNING.astimezone(ZONE)).tzinfo is UTC


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("3000", "Wh", 3),
        ("0", "kWh", 0),
        ("0.002", "MWh", 2),
        ("-1", "kWh", None),
        ("2", "kW", None),
        ("unknown", "kWh", None),
        ("inf", "kWh", None),
        (None, None, None),
    ],
)
def test_energy_units_and_invalid_readings(value, unit, expected) -> None:
    state = (
        State("sensor.meter", value, {"unit_of_measurement": unit}) if value else None
    )
    assert energy_kwh(state) == expected


def power(value: str, unit: str | None = "W") -> State:
    return State("sensor.power", value, {"unit_of_measurement": unit} if unit else {})


def test_power_units_and_sign() -> None:
    assert power_kw(power("1500")) == 1.5
    assert power_kw(power("2", "kW")) == 2
    assert power_kw(power("2", "kWh")) is None
    assert power_kw(power("-1500")) is None
    assert power_kw(power("-1500"), signed=True) == -1.5
    assert power_kw(power("1500"), signed=True, invert=True) == -1.5
    assert power_kw(power("-1500"), invert=True) == 1.5
    assert power_kw(power("1500"), invert=True) is None
    assert power_kw(power("unavailable")) is None
    assert power_kw(None) is None
    # There is no default unit, so a sensor without one is never guessed as W.
    assert power_kw(power("1500", None)) is None
    assert power_kw(power("1500", None), signed=True) is None


@pytest.mark.parametrize(
    ("value", "unit", "invert", "expected"),
    [
        ("2", "kW", False, 2),
        ("60", "W", False, 0.06),
        ("50", "W", False, 0.05),
        ("40", "W", False, 0),
        ("-50", "W", False, 0),
        ("-60", "W", False, None),
        ("-1500", "W", True, 1.5),
        ("1500", "W", True, None),
        ("1500", None, False, None),
        ("unknown", "W", False, None),
    ],
)
def test_heat_treats_readings_within_50_w_as_idle(
    value, unit, invert, expected
) -> None:
    assert heat_kw(power(value, unit), invert=invert) == expected


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        (20, "°C", 20),
        ("50", "°F", 10),
        (263.15, "K", -10),
        (75, "°C", 75),
        (167, "°F", 75),
        (-100, "°C", -100),
        (76, "°C", None),
        (-101, "°C", None),
        (0, "K", None),
        ("unavailable", "°C", None),
        (True, "°C", None),
        (20, "W", None),
        (20, None, None),
        (20, 1, None),
    ],
)
def test_celsius_converts_plausible_outdoor_temperatures(value, unit, expected) -> None:
    result = celsius(value, unit)
    assert result == (None if expected is None else pytest.approx(expected))
    attributes = {} if unit is None else {"unit_of_measurement": unit}
    state = State("sensor.outdoor", str(value), attributes)
    if not isinstance(value, bool):
        assert temperature_celsius(state) == result


def test_irradiance_requires_a_valid_power_density() -> None:
    assert irradiance_wm2(None) is None
    for value, unit, expected in (
        ("0", "W/m²", 0),
        ("650", "W/m2", 650),
        ("2000", "W/m²", 2000),
        ("650", "W", None),
        ("unavailable", "W/m²", None),
        ("NaN", "W/m²", None),
        ("-1", "W/m²", None),
        ("6500", "W/m²", None),
    ):
        assert (
            irradiance_wm2(State("sensor.sun", value, {"unit_of_measurement": unit}))
            == expected
        )


def test_live_average_weights_time_not_number_of_reports() -> None:
    start = MORNING
    meter = LiveAverage(MINUTE, PV_MAX_AGE)
    meter.observe(start, 1, None)
    meter.observe(start + timedelta(seconds=40), 4, start)
    meter.observe(start + timedelta(seconds=55), 0, start + timedelta(seconds=40))
    assert meter.average(start + timedelta(seconds=59), start, MINUTE) is None
    assert meter.average(start + timedelta(seconds=60), start, MINUTE) == (
        pytest.approx(100 / 60)
    )
    assert meter.average(start + timedelta(seconds=100), start, MINUTE) == 1


def test_live_average_restarts_after_invalid_or_stale_data() -> None:
    start = MORNING
    meter = LiveAverage(MINUTE, PV_MAX_AGE)
    meter.observe(start, 2, None)
    invalid = start + timedelta(seconds=30)
    meter.observe(invalid, None, start)
    meter.observe(invalid, 0, invalid)
    assert meter.average(start + MINUTE, invalid, MINUTE) is None
    assert meter.average(invalid + MINUTE, invalid, MINUTE) == 0
    after_gap = invalid + 3 * MINUTE
    meter.observe(after_gap, 3, invalid)
    assert meter.average(after_gap, after_gap, MINUTE) is None
    assert meter.average(after_gap + MINUTE, after_gap, MINUTE) == 3
    stale = after_gap + 3 * MINUTE
    assert meter.average(stale, after_gap, MINUTE) is None
    assert meter.average(stale, None, MINUTE) is None


def test_meter_rate_interpolates_the_reading_at_the_window_start() -> None:
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 100)
    assert meter.rate(minutes(14)) is None
    assert meter.rate(minutes(15)) == 0
    meter.observe(minutes(10), 101)
    meter.observe(minutes(10), 101)
    assert meter.rate(minutes(15)) == pytest.approx(4)
    meter.observe(minutes(20), 102.5)
    assert meter.rate(minutes(20)) == pytest.approx((102.5 - 100.5) * 4)
    # Without a newer report, nothing is assumed to be used since the last one.
    assert meter.rate(minutes(25)) == pytest.approx((102.5 - 101) * 4)
    assert meter.rate(minutes(35)) == 0
    assert meter.rate(minutes(19)) is None
    assert meter.rate(minutes(41)) is None


def test_meter_rate_restarts_after_gaps_resets_and_invalid_readings() -> None:
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 100)
    meter.observe(minutes(15), 101)
    assert meter.rate(minutes(15)) == pytest.approx(4)

    meter.observe(minutes(36), 102)  # 21 minutes since the last report.
    assert meter.rate(minutes(36)) is None
    meter.observe(minutes(51), 103)
    assert meter.rate(minutes(51)) == pytest.approx(4)

    meter.observe(minutes(55), 0.5)  # The counter was reset.
    assert meter.rate(minutes(55)) is None
    meter.observe(minutes(70), 1.5)
    assert meter.rate(minutes(70)) == pytest.approx(4)

    meter.observe(minutes(75), None)
    assert meter.rate(minutes(75)) is None
    meter.observe(minutes(80), 2)
    assert meter.rate(minutes(90)) is None
    meter.observe(minutes(95), 3)
    assert meter.rate(minutes(95)) == pytest.approx(4)

    meter.observe(minutes(90), 4)  # Older than the previous report.
    assert meter.rate(minutes(95)) is None


@pytest.mark.asyncio
async def test_meter_tracking_forwards_changes_and_repeated_reports(
    tmp_path: Path,
) -> None:
    hass = HomeAssistant(str(tmp_path))
    entity_id = "sensor.heating_energy"
    kwh = {"unit_of_measurement": "kWh"}
    entry = config_entry({})
    first: list[tuple[datetime, float | None, datetime | None]] = []
    second: list[tuple[datetime, float | None, datetime | None]] = []
    async_track_meter(
        hass, entry, entity_id, energy_kwh, lambda *args: first.append(args)
    )
    assert first == []

    hass.states.async_set(entity_id, "1", kwh, timestamp=minutes(0).timestamp())
    hass.states.async_set(entity_id, "1", kwh, timestamp=minutes(5).timestamp())
    hass.states.async_set(entity_id, "2", kwh, timestamp=minutes(10).timestamp())
    await hass.async_block_till_done()
    assert first == [
        (minutes(0), 1, None),
        (minutes(5), 1, minutes(0)),
        (minutes(10), 2, minutes(5)),
    ]

    async_track_meter(
        hass, entry, entity_id, energy_kwh, lambda *args: second.append(args)
    )
    assert second == [(minutes(10), 2, None)]
    hass.states.async_remove(entity_id)
    await hass.async_block_till_done()
    assert first[-1] == second[-1] == (ANY, None, minutes(10))
    assert len(first) == 4
    assert len(second) == 2
