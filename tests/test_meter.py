"""Check that sensor readings are normalized before they reach the heating model."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import ANY

import pytest
from homeassistant.core import HomeAssistant, State

from custom_components.boreas_forecast.const import ENTITY_INPUTS, QUARTER
from custom_components.boreas_forecast.meter import (
    READERS,
    LiveAverage,
    MeterRate,
    async_track_meter,
    bind_input,
    celsius,
    energy_kwh,
    heat_kw,
    irradiance_wm2,
    optional_number,
    power_kw,
    read_input,
    temperature_celsius,
    was_reset,
    wind_ms,
)
from tests.common import config_entry

MORNING = datetime(2026, 12, 7, 10, tzinfo=UTC)
MINUTE = timedelta(minutes=1)
PV_MAX_AGE = timedelta(minutes=2)


def minutes(value: float) -> datetime:
    return MORNING + timedelta(minutes=value)


def test_optional_number_reads_numeric_objects_and_rejects_invalid() -> None:
    assert optional_number(" -1.25 ") == -1.25
    assert optional_number(Decimal("0.125")) == 0.125
    assert optional_number(7) == 7.0
    assert optional_number(2.5) == 2.5

    class BadFloat:
        def __float__(self) -> float:
            raise ValueError("broken")

    for invalid in (
        None,
        "unavailable",
        "NaN",
        "inf",
        float("-inf"),
        10**400,
        True,
        b"2",
        [1],
        BadFloat(),
    ):
        assert optional_number(invalid) is None


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("3000", "Wh", 3),
        ("0", "kWh", 0),
        ("0.002", "MWh", 2),
        ("1e306", "MWh", None),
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
    assert power_kw(power("-1500"), invert=True) == 1.5
    assert power_kw(power("1500"), invert=True) is None
    assert power_kw(power("unavailable")) is None
    assert power_kw(None) is None
    # There is no default unit, so a sensor without one is never guessed as W.
    assert power_kw(power("1500", None)) is None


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


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("36", "km/h", 10),
        ("0", "m/s", 0),
        ("75", "m/s", 75),
        ("3", "Beaufort", 0.836 * 3**1.5),
        ("-1", "Beaufort", None),
        ("1e210", "Beaufort", None),
        ("300", "km/h", None),
        ("-1", "m/s", None),
        ("5", "W", None),
        ("5", "mm/h", None),
        ("5", "in/h", None),
        ("5", None, None),
        ("unavailable", None, None),
    ],
)
def test_wind_speed_is_read_in_plausible_meters_per_second(
    value, unit, expected
) -> None:
    attributes = {} if unit is None else {"unit_of_measurement": unit}
    result = wind_ms(State("sensor.wind", value, attributes))
    assert result == (None if expected is None else pytest.approx(expected))


def test_wind_speed_is_missing_without_a_sensor() -> None:
    assert wind_ms(None) is None


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("0", "W/m²", 0),
        ("650", "W/m2", 650),
        ("2000", "W/m²", 2000),
        ("650", "W", None),
        ("unavailable", "W/m²", None),
        ("NaN", "W/m²", None),
        ("-1", "W/m²", None),
        ("6500", "W/m²", None),
    ],
)
def test_irradiance_requires_a_valid_power_density(value, unit, expected) -> None:
    state = State("sensor.sun", value, {"unit_of_measurement": unit})
    assert irradiance_wm2(state) == expected


def test_irradiance_is_missing_without_a_sensor() -> None:
    assert irradiance_wm2(None) is None


def test_each_input_but_the_weather_is_read_in_the_unit_it_is_learned_in() -> None:
    assert set(READERS) == set(ENTITY_INPUTS) - {"weather"}
    assert READERS["outdoor_temperature"].reads("°F")
    assert not READERS["solar_irradiance"].reads("kW")
    assert not READERS["heating_energy"].reads(None)
    assert read_input("heat_energy", "0.0036", "GJ") == pytest.approx(1.0)
    assert read_input("household_power", "2", "MW") is None
    assert read_input("pv_power", "-1500", "W", invert=True) == 1.5
    assert read_input("solar_irradiance", "2500", "W/m²") is None
    assert not READERS["wind_speed"].reads("mm/h")
    # Bound parsers match read_input across identity, converted, and inverted units.
    assert bind_input("heating_energy", "kWh")("12.5") == 12.5
    assert bind_input("heat_energy", "GJ")("0.0036") == pytest.approx(1.0)
    assert bind_input("pv_power", "W", invert=True)("-1500") == 1.5
    assert bind_input("external_heat", "W", invert=True)("-40") == 0.0
    assert bind_input("external_heat", "W")("-60") is None
    assert bind_input("wind_speed", "Beaufort")("1e210") is None
    assert bind_input("outdoor_temperature", "°C")("unavailable") is None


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
    # Consecutive None gaps, backward timestamps, and retention eviction stay clean.
    t0 = stale + MINUTE
    meter.observe(t0, 5.0, None)
    meter.observe(t0 + timedelta(seconds=10), None, t0)
    meter.observe(t0 + timedelta(seconds=20), None, t0 + timedelta(seconds=10))
    meter.observe(t0 + timedelta(seconds=15), 2.0, t0 + timedelta(seconds=20))
    assert meter.average(t0 + MINUTE, t0 + timedelta(seconds=15), MINUTE) is None
    t1 = t0 + 5 * MINUTE
    meter.observe(t1, 4.0, None)
    meter.observe(t1 + 3 * MINUTE, 6.0, t1 + 2 * MINUTE)
    assert meter.average(t1 + 4 * MINUTE, t1 + 3 * MINUTE, MINUTE) == 6.0


def test_meter_rate_of_a_fine_meter_is_its_mean_over_the_window() -> None:
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 100)
    for minute in range(1, 16):
        meter.observe(minutes(minute), 100 + minute / 20)
        meter.observe(minutes(minute), 100 + minute / 20)
    # The first reading is no step, so the window is not observed yet.
    assert meter.rate(minutes(15)) is None
    meter.observe(minutes(16), 100.8)
    assert meter.rate(minutes(16)) == pytest.approx(3)
    # Silent for longer than its steps have been apart, the rate falls.
    assert meter.rate(minutes(18)) == pytest.approx(0.65 / (14 / 60))
    for minute in range(17, 60):
        meter.observe(minutes(minute), 100 + minute / 20)
    assert meter.rate(minutes(59)) == pytest.approx(3)
    # Not before the last report.
    assert meter.rate(minutes(58)) is None


def test_meter_rate_spans_two_steps_of_a_change_only_meter() -> None:
    # A whole-kWh meter at 2.5 kW, reporting only when it steps.
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 100)
    meter.observe(minutes(10), 101)
    meter.observe(minutes(34), 102)
    # The first reading is no step, so two steps are not measured yet.
    assert meter.rate(minutes(50)) is None
    meter.observe(minutes(58), 103)
    assert meter.rate(minutes(60)) == pytest.approx(2.5)
    meter.observe(minutes(82), 104)
    assert meter.rate(minutes(82)) == pytest.approx(2.5)
    assert meter.rate(minutes(106)) == pytest.approx(2.5)
    # Silent for longer than its steps have been apart, the rate falls.
    assert meter.rate(minutes(118)) == pytest.approx(2)
    # Without two steps over the last two hours, their mean.
    assert meter.rate(minutes(160)) == pytest.approx(1)
    assert meter.rate(minutes(202)) == 0


def test_meter_rate_of_a_silent_meter_is_zero_once_observed_for_two_hours() -> None:
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 100)
    meter.observe(minutes(60), 100)
    assert meter.rate(minutes(119)) is None
    assert meter.rate(minutes(120)) == 0
    meter.observe(minutes(150), 101)
    assert meter.rate(minutes(150)) == pytest.approx(0.5)
    assert meter.rate(minutes(270)) == 0


def test_meter_rate_restarts_after_resets_invalid_readings_and_going_back() -> None:
    meter = MeterRate(QUARTER)
    for minute in range(0, 25, 5):
        meter.observe(minutes(minute), 100 + minute / 15)
    assert meter.rate(minutes(20)) == pytest.approx(4)

    meter.observe(minutes(25), 0.5)  # The counter was reset.
    assert meter.rate(minutes(25)) is None
    for minute in range(30, 50, 5):
        meter.observe(minutes(minute), 0.5 + (minute - 25) / 15)
    assert meter.rate(minutes(45)) == pytest.approx(4)

    meter.observe(minutes(50), None)
    assert meter.rate(minutes(50)) is None
    for minute in range(55, 80, 5):
        meter.observe(minutes(minute), 2 + (minute - 55) / 15)
    assert meter.rate(minutes(75)) == pytest.approx(4)

    meter.observe(minutes(70), 9)  # Older than the previous report.
    assert meter.rate(minutes(75)) is None
    assert meter.rate(minutes(190)) == 0


def test_a_meter_was_reset_only_below_90_percent_of_its_total() -> None:
    assert not was_reset(10, 10.5)
    assert not was_reset(10, 9)
    assert was_reset(10, 8.99)
    assert not was_reset(0, 0)


def test_meter_rate_reads_a_dip_as_the_total_before_it() -> None:
    # A whole-kWh meter at 1 kW, which once dips by a watt-hour.
    meter = MeterRate(QUARTER)
    for hour in range(4):
        meter.observe(minutes(60 * hour), 100 + hour)
    assert meter.rate(minutes(180)) == pytest.approx(1)
    meter.observe(minutes(190), 102.999)
    assert meter.rate(minutes(190)) == pytest.approx(1)
    meter.observe(minutes(240), 104)
    assert meter.rate(minutes(240)) == pytest.approx(1)


def test_meter_rate_forgets_a_drop_the_meter_is_back_from() -> None:
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 12345)
    meter.observe(minutes(60), 0)
    meter.observe(minutes(61), 12345)
    # Neither a reset nor 12345 kWh used in a minute.
    assert meter.rate(minutes(180)) == 0

    # 4 kW, dropping twice and reading zero again before it is back.
    meter = MeterRate(QUARTER)
    for minute in range(0, 25, 5):
        meter.observe(minutes(minute), 100 + minute / 15)
    meter.observe(minutes(25), 50)
    meter.observe(minutes(26), 0)
    meter.observe(minutes(27), 0)
    assert meter.rate(minutes(27)) is None
    meter.observe(minutes(30), 102)
    assert meter.rate(minutes(30)) == pytest.approx(4)

    # Unavailable -> 0 -> back to 1000 restarts instead of spiking to 12,000 kW.
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 1000)
    meter.observe(minutes(5), None)
    meter.observe(minutes(6), 0)
    meter.observe(minutes(7), 1000)
    assert meter.rate(minutes(7)) is None
    meter.observe(minutes(22), 1001)
    assert meter.rate(minutes(22)) is None

    # 1000 -> 0 -> 0.1 -> 1000.1 restarts on return rather than counting 1000 kWh.
    meter = MeterRate(QUARTER)
    for minute in range(0, 25, 5):
        meter.observe(minutes(minute), 1000 + minute / 15)
    meter.observe(minutes(25), 0)
    meter.observe(minutes(26), 0.1)
    meter.observe(minutes(27), 1002)
    assert meter.rate(minutes(27)) is None

    # Consecutive None gaps preserve _pre_gap, and a >=2h drop to 0 drops stale _before.
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 1000)
    meter.observe(minutes(5), None)
    meter.observe(minutes(6), None)
    meter.observe(minutes(7), 0)
    meter.observe(minutes(8), 1000)
    assert meter.rate(minutes(8)) is None

    meter = MeterRate(QUARTER)
    for minute in range(0, 25, 5):
        meter.observe(minutes(minute), 1000 + minute / 15)
    meter.observe(minutes(25), 0)
    meter.observe(minutes(150), 0)
    meter.observe(minutes(155), 1005)
    assert meter.rate(minutes(155)) is None

    # Alternating None/0 keeps the original pre-gap high-water mark.
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 1000.0)
    meter.observe(minutes(5), None)
    meter.observe(minutes(6), 0.0)
    meter.observe(minutes(7), None)
    meter.observe(minutes(8), 0.0)
    meter.observe(minutes(10), 1000.5)
    assert meter.rate(minutes(10)) is None

    # Drop -> brief rise -> second drop -> return to old total restarts cleanly.
    meter = MeterRate(QUARTER)
    for minute in range(0, 25, 5):
        meter.observe(minutes(minute), 1000 + minute / 15)
    meter.observe(minutes(25), 0.0)
    meter.observe(minutes(26), 0.2)
    meter.observe(minutes(27), 0.0)
    meter.observe(minutes(28), 1002.0)
    assert meter.rate(minutes(28)) is None

    # Real meter replacement that glitches while low recovers its low total and
    # still blocks a later jump back to the old pre-drop total.
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 1000.0)
    meter.observe(minutes(1), 0.0)
    meter.observe(minutes(2), 0.2)
    meter.observe(minutes(3), 0.0)
    meter.observe(minutes(4), 0.3)
    meter.observe(minutes(5), 1000.5)
    assert meter.rate(minutes(5)) is None

    # A daily-resetting meter climbing 8 -> 0 -> 1 -> ... -> 8 keeps its rate
    # instead of clearing readings when crossing 0.9 * pre_gap.
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 8.0)
    meter.observe(minutes(60), 0.0)
    for hour in range(1, 9):
        meter.observe(minutes(60 * (hour + 1)), float(hour))
    assert meter.rate(minutes(540)) == pytest.approx(1.0)

    # A backward timestamp combined with a drop to 0 still keeps _pre_gap so
    # returning to the old total never emits a 500+ kW spike.
    meter = MeterRate(QUARTER)
    meter.observe(minutes(60), 1000.0)
    meter.observe(minutes(55), 0.0)
    meter.observe(minutes(180), 1002.0)
    assert meter.rate(minutes(180)) is None

    # After a real reset from a higher lifetime total (50000 -> 0 -> 3000), a
    # subsequent 0 -> 0.1 -> 3000.5 glitch at the lower total still restarts.
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 50000.0)
    meter.observe(minutes(1), 0.0)
    meter.observe(minutes(60), 1000.0)
    meter.observe(minutes(120), 2000.0)
    meter.observe(minutes(180), 3000.0)
    meter.observe(minutes(181), 0.0)
    meter.observe(minutes(182), 0.1)
    meter.observe(minutes(195), 3000.5)
    assert meter.rate(minutes(195)) is None

    # Multi-step drop (1000 -> 500 -> 0 -> 500.1) and drop-then-backward
    # preserve the intermediate 500 level and restart instead of spiking.
    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 1000.0)
    meter.observe(minutes(1), 500.0)
    meter.observe(minutes(2), 0.0)
    meter.observe(minutes(3), 500.1)
    assert meter.rate(minutes(3)) is None

    meter = MeterRate(QUARTER)
    meter.observe(minutes(10), 1000.0)
    meter.observe(minutes(15), 500.0)
    meter.observe(minutes(14), 0.0)
    meter.observe(minutes(16), 0.1)
    meter.observe(minutes(17), 500.1)
    assert meter.rate(minutes(17)) is None

    # A silent drop lasting >= QUIET (with no intervening 0 after QUIET) expires
    # stale _before instead of dividing hours of use by QUIET.
    meter = MeterRate(QUARTER)
    for minute in range(0, 25, 5):
        meter.observe(minutes(minute), 1000 + minute / 15)
    meter.observe(minutes(25), 0.0)
    meter.observe(minutes(1460), 1097.3333)
    assert meter.rate(minutes(1460)) is None

    # A polled idle meter recovers from a brief glitch even after >= QUIET idle.
    meter = MeterRate(QUARTER)
    for minute in range(0, 125, 5):
        meter.observe(minutes(minute), 12345.0)
    assert meter.rate(minutes(120)) == 0.0
    meter.observe(minutes(121), 0.0)
    meter.observe(minutes(122), 12345.0)
    assert meter.rate(minutes(122)) == 0.0

    # Chained reset where B is between 2/3 and 90% of A (10000 -> 7000 -> 7000.1
    # -> 0 -> 10002) restarts instead of restoring B and emitting a 3000 kWh spike.
    meter = MeterRate(QUARTER)
    for minute in range(0, 25, 5):
        meter.observe(minutes(minute), 10000 + minute / 15)
    meter.observe(minutes(25), 7000.0)
    meter.observe(minutes(26), 7000.1)
    meter.observe(minutes(27), 0.0)
    meter.observe(minutes(28), 10002.0)
    assert meter.rate(minutes(28)) is None

    # 10%-50% multi-phase drop + step + return (10000 -> 7000 -> 7000.1 -> 10002)
    # and post-gap 10%-50% drop (1000 -> None -> 600 -> 1000.1) restart cleanly.
    meter = MeterRate(QUARTER)
    for minute in range(0, 25, 5):
        meter.observe(minutes(minute), 10000 + minute / 15)
    meter.observe(minutes(25), 7000.0)
    meter.observe(minutes(26), 7000.1)
    meter.observe(minutes(27), 10002.0)
    assert meter.rate(minutes(27)) is None

    meter = MeterRate(QUARTER)
    meter.observe(minutes(0), 1000.0)
    meter.observe(minutes(5), None)
    meter.observe(minutes(6), 600.0)
    meter.observe(minutes(7), 1000.1)
    assert meter.rate(minutes(7)) is None


@pytest.mark.asyncio
async def test_meter_tracking_forwards_changes_and_repeated_reports(
    hass: HomeAssistant,
) -> None:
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
