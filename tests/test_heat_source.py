"""Test how a heater's firings, cooling, and habit are learned and forecast."""

from collections.abc import Iterable
from datetime import date, datetime, timedelta
from math import exp, nan
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from custom_components.boreas_forecast.const import FireplacePlan
from custom_components.boreas_forecast.heat_source import (
    FiringPlan,
    Heater,
    Scenario,
    _reading_near,
    _share,
    learn_heater,
)
from tests.common import ZONE

STEP = 900.0
# A Monday at local midnight.
START = datetime(2026, 11, 2, tzinfo=ZONE).timestamp()
FLOOR = 0.1
PEAK = 4.0
# Quarters from the start of a firing to its peak.
RISE = 16


def cooled(level: float) -> float:
    """A quarter of cooling: the hotter the heater, the faster."""
    excess = level - FLOOR
    return FLOOR + excess * exp(-(0.05 + 0.02 * excess) / 4)


def readings(
    count: int,
    firings: dict[int, float],
    current: float = FLOOR,
    *,
    rounded: bool = True,
) -> np.ndarray:
    """Quarter readings in 100 W steps unless not rounded, with firings by
    quarter and peak."""
    out = np.empty(count)
    level, rising = current, None
    for i in range(count):
        if i in firings:
            rising = level, firings[i], 0
        if rising is None:
            level = cooled(level)
        else:
            low, peak, quarters = rising
            quarters += 1
            level = low + (peak - low) * quarters / RISE
            rising = None if quarters >= RISE else (low, peak, quarters)
        out[i] = round(level, 1) if rounded else level
    return out


def released(current: float) -> float:
    """kWh above the cold reading released through a week, as it truly cools."""
    total, level = 0.0, current
    for _ in range(7 * 96):
        total += max(0.0, level - FLOOR) / 4
        level = cooled(level)
    return total


def half_time() -> float:
    """Hours from the peak until half of it above the cold reading is left."""
    level, quarters = PEAK, 0
    while level > (PEAK + FLOOR) / 2:
        level, quarters = cooled(level), quarters + 1
    return quarters / 4


def starts(count: int) -> np.ndarray:
    return START + STEP * np.arange(count)


def evenings(days: Iterable[int], quarter: int = 72) -> dict[int, float]:
    """Firings at 18:00 on the given days."""
    return {day * 96 + quarter: PEAK for day in days}


def learned(reading: np.ndarray, temperatures: np.ndarray | None = None) -> Heater:
    count = len(reading)
    temps = np.full(count, -5.0) if temperatures is None else temperatures
    heater = learn_heater(
        starts(count), reading, temps, FLOOR, START + STEP * count, ZONE
    )
    assert heater is not None
    return heater


def local(day: date, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=ZONE)


def daily_firings(heater: Heater, stamp: float, count: int) -> list[datetime]:
    """Local starts of the firings expected every day, from a time on."""
    moments = [stamp + i * STEP for i in range(count)]
    (daily,), _ = heater.forecast(
        moments, [-5.0] * count, FLOOR, ZONE, FiringPlan(FireplacePlan.DAILY)
    )
    rises = np.flatnonzero(np.diff(daily.readings) > 0.1)
    return [
        datetime.fromtimestamp(moments[i], ZONE)
        for i in rises[np.diff(rises, prepend=-2) > 1]
    ]


def test_firings_are_sustained_rises_and_a_refuel_is_the_same_one() -> None:
    reading = readings(600, {100: PEAK, 400: PEAK, 408: PEAK + 1})
    # A blip of the sensor is no firing.
    reading[30] = 1.0
    # Nor is a single 100 W step.
    reading[60:70] = 0.2

    heater = learned(reading)

    first, second = heater.firings
    assert first.start == START + 99 * STEP
    assert first.level == FLOOR
    assert first.peak == PEAK
    assert not first.open
    assert second.start == START + 399 * STEP
    assert second.peak == pytest.approx(PEAK + 1, abs=0.1)
    # From the quarter before the first rise to the refuel's peak.
    assert second.rise == 8 + RISE
    # The newer firing counts most, though with equal weights the lower peak
    # would be the median.
    assert heater.peak == second.peak
    # Two firings in the 6.25 days seen.
    assert heater.per_week == pytest.approx(2 * 7 / 6.25)


def test_a_firing_still_rising_is_open_and_continues_to_the_usual_peak() -> None:
    history = readings(96 * 6, evenings(range(5)))
    firing = readings(7, {0: PEAK}, history[-1])
    heater = learned(np.concatenate([history, firing[:6]]))
    assert heater.firings[-1].open
    stamp = START + STEP * (len(history) + 6)

    scenarios, outlook = heater.forecast(
        [stamp + i * STEP for i in range(40)],
        [-5.0] * 40,
        float(firing[6]),
        ZONE,
        FiringPlan(FireplacePlan.OFF),
    )

    (only,) = scenarios
    # It goes on rising from the current reading.
    assert np.all(np.diff(only.readings[: RISE - 6]) > 0)
    assert only.readings.max() == pytest.approx(PEAK, abs=0.15)
    # It peaks when the usual firing does, sixteen quarters after its start.
    assert int(np.argmax(only.readings)) == RISE - 7
    assert only.readings[-1] < only.readings.max()
    # Still rising at 01:30, it started at 23:45, so today has no firing yet.
    assert dict(outlook.chances)[date(2026, 11, 8)] == 0.0


def test_cooling_is_learned_level_by_level_and_stops_at_the_cold_reading() -> None:
    heater = learned(readings(96 * 20, evenings(range(0, 20, 4))))

    for level in (3.5, 2.0, 1.0, 0.4):
        # The heat released over four hours, as it truly is.
        learned_level = true_level = level
        for _ in range(16):
            learned_level, true_level = heater.cool(learned_level), cooled(true_level)
        assert level - learned_level == pytest.approx(level - true_level, rel=0.2)
    assert heater.cool(FLOOR) == FLOOR
    assert heater.cool(0.05) == 0.05
    # From readings not rounded to 100 W, a week's release is close to the truth.
    exact = learned(readings(96 * 20, evenings(range(0, 20, 4)), rounded=False))
    stamp = START + 20 * 86400
    _, outlook = exact.forecast(
        [stamp + i * STEP for i in range(8)],
        [-5.0] * 8,
        1.0,
        ZONE,
        FiringPlan(FireplacePlan.OFF),
    )
    assert outlook.stored == pytest.approx(released(1.0), rel=0.1)
    # Without readings, the heat is released at an hourly rate of 0.1, so
    # about 9.5% of it an hour.
    assert Heater().cool(1.0) == pytest.approx(exp(-0.1 / 4))


def test_the_rise_peak_and_usual_time_follow_earlier_firings() -> None:
    reading = readings(96 * 14, evenings(range(0, 14, 2)))
    # Each rise falls back once on the way.
    for day in range(0, 14, 2):
        reading[day * 96 + 80] = reading[day * 96 + 78]
    heater = learned(reading)

    assert heater.peak == pytest.approx(PEAK, abs=0.05)
    assert len(heater.shape) == RISE + 1
    assert heater.shape[0] == 0
    assert heater.shape[-1] == 1
    # The usual rise never falls back.
    assert np.all(np.diff(heater.shape) >= 0)
    # Each firing starts with the quarter before the rise.
    assert heater.outlook(FireplacePlan.AUTO).usual_time == 17.75


def test_firings_are_likelier_in_the_cold_and_once_the_heater_has_cooled() -> None:
    days = 40
    temps = np.where(np.arange(days) % 2, -10.0, 6.0)
    # Fired on cold days, and never two days in a row.
    reading = readings(96 * days, evenings(range(1, days, 2)))
    heater = learned(reading, np.repeat(temps, 96))

    cold = heater.chance(-10.0, FLOOR, weekend=False)
    assert cold > 0.8
    assert heater.chance(6.0, FLOOR, weekend=False) < 0.2
    # A heater still warm from yesterday was never fired again.
    assert heater.chance(-10.0, 3.0, weekend=False) < cold
    assert Heater().chance(-10.0, FLOOR, weekend=False) == 0.0


def test_forecast_follows_the_plan_and_planned_firings() -> None:
    # Noon on the next day, with the last evening's heat still in it.
    history = readings(96 * 14 + 48, evenings(range(14)))
    heater = learned(history)
    stamp = START + STEP * len(history)
    moments = [stamp + i * STEP for i in range(192)]
    temps = [-5.0] * 192
    current = float(history[-1])
    evening = 23  # 17:45 is 23 quarters after noon.

    def forecast(plan: FiringPlan):
        return heater.forecast(moments, temps, current, ZONE, plan)

    (off,), outlook = forecast(FiringPlan(FireplacePlan.OFF))
    assert np.all(np.diff(off.readings) <= 0)
    assert outlook.next_firing is None
    # As learned, the heat cools much as it truly does.
    assert outlook.stored == pytest.approx(released(current), rel=0.25)
    assert outlook.usual_peak == pytest.approx(PEAK, abs=0.05)
    assert outlook.half_time == pytest.approx(half_time(), rel=0.1)

    (daily,), outlook = forecast(FiringPlan(FireplacePlan.DAILY))
    rises = np.flatnonzero(np.diff(daily.readings) > 0.1)
    assert rises[0] == evening
    assert evening + 96 in rises
    assert daily.readings[evening + RISE] == pytest.approx(PEAK, abs=0.05)
    assert outlook.next_firing is not None
    assert outlook.next_firing.timestamp() == moments[evening]
    assert all(chance == 1.0 for _, chance in outlook.chances[:2])

    automatic, outlook = forecast(FiringPlan())
    # Today's and tomorrow's firings may each come or not.
    assert len(automatic) == 4
    assert sum(scenario.probability for scenario in automatic) == pytest.approx(1)
    # Every evening was fired, so firings are likely.
    assert dict(outlook.chances)[date(2026, 11, 16)] > 0.5

    # A plan replaces a day's firing: none today, half a firing tomorrow.
    tomorrow = moments[evening + 96 + 8]
    plan = FiringPlan(FireplacePlan.DAILY, ((moments[30], 0.0), (tomorrow, 0.5)))
    (planned,), _ = forecast(plan)
    assert np.all(np.diff(planned.readings[: evening + 96]) <= 0)
    low = planned.readings[evening + 104]
    assert planned.readings.max() == pytest.approx(low + (PEAK - low) * 0.5, abs=0.1)
    # Planned firings count even when no others are expected.
    (only_planned,), _ = forecast(FiringPlan(FireplacePlan.OFF, ((tomorrow, 1.0),)))
    assert only_planned.readings.max() == pytest.approx(PEAK, abs=0.05)


def test_no_more_firings_today_once_one_was_seen_and_late_ones_come_next() -> None:
    history = readings(96 * 14 + 92, evenings(range(15)))
    heater = learned(history)
    # 23:00, an hour after today's firing peaked.
    stamp = START + STEP * len(history)
    moments = [stamp + i * STEP for i in range(48)]

    (daily,), outlook = heater.forecast(
        moments, [-5.0] * 48, float(history[-1]), ZONE, FiringPlan(FireplacePlan.DAILY)
    )
    assert np.all(np.diff(daily.readings) <= 0)
    assert dict(outlook.chances)[date(2026, 11, 16)] == 1.0

    # Without today's firing, a certain one that is late comes next quarter.
    unfired = learned(readings(96 * 14 + 92, evenings(range(14))))
    (late,), _ = unfired.forecast(
        moments, [-5.0] * 48, 1.0, ZONE, FiringPlan(FireplacePlan.DAILY)
    )
    assert late.readings[1] < late.readings[0] < late.readings[2] < late.readings[3]
    # The habit has no firing later than 17:45, so none is expected today.
    (habit,), _ = unfired.forecast(moments, [-5.0] * 48, 1.0, ZONE, FiringPlan())
    assert np.all(np.diff(habit.readings) <= 0)


def test_a_late_firing_is_not_expected_once_its_day_ends() -> None:
    # Fired every evening but today's; now 23:45 on a Monday.
    history = readings(96 * 14 + 95, evenings(range(14)))
    heater = learned(history)
    stamp = START + STEP * len(history)

    # The next quarter is tomorrow, which has a firing of its own.
    assert daily_firings(heater, stamp, 96) == [local(date(2026, 11, 17), 17, 45)]
    # Today's missed plan does not take the quarter of tomorrow's at 00:00.
    moments = [stamp + i * STEP for i in range(8)]
    plan = FiringPlan(FireplacePlan.OFF, ((stamp - 4 * 3600, 1.0), (stamp + STEP, 1.0)))
    (planned,), outlook = heater.forecast(
        moments, [-5.0] * 8, float(history[-1]), ZONE, plan
    )
    assert outlook.chances == ((date(2026, 11, 16), 0.0), (date(2026, 11, 17), 1.0))
    assert planned.readings[1] < planned.readings[0] < planned.readings[2]


def test_a_missed_firing_is_no_longer_expected_after_midnight() -> None:
    # Fired every evening but yesterday's; now 00:30 on a Tuesday.
    history = readings(96 * 15 + 2, evenings(range(14)))
    heater = learned(history)
    stamp = START + STEP * len(history)

    assert daily_firings(heater, stamp, 96) == [local(date(2026, 11, 17), 17, 45)]


def test_a_plan_after_midnight_is_met_by_that_days_firing() -> None:
    # Fired every evening but yesterday's, and today at 01:00 as planned; now
    # 14:00.
    history = readings(96 * 14 + 56, {**evenings(range(13)), 96 * 14 + 5: PEAK})
    heater = learned(history)
    stamp = START + STEP * len(history)
    moments = [stamp + i * STEP for i in range(48)]
    plan = FiringPlan(FireplacePlan.DAILY, ((stamp - 13 * 3600, 1.0),))

    (daily,), outlook = heater.forecast(
        moments, [-5.0] * 48, float(history[-1]), ZONE, plan
    )

    # Today was fired, so none comes until tomorrow evening.
    assert np.all(np.diff(daily.readings) <= 0)
    assert dict(outlook.chances)[date(2026, 11, 16)] == 1.0


def test_a_firing_in_the_usual_quarter_is_still_to_come() -> None:
    history = readings(96 * 14 + 71, evenings(range(14)))
    heater = learned(history)
    # 17:45 on a Monday, the usual firing time, without a firing today.
    stamp = START + STEP * len(history)
    moments = [stamp + i * STEP for i in range(32)]
    current = float(history[-1])

    scenarios, outlook = heater.forecast(
        moments, [-5.0] * 32, current, ZONE, FiringPlan()
    )

    # It may start now, so the reading rises from the next quarter on.
    (fired,) = (scenario for scenario in scenarios if scenario.fired)
    assert fired.readings[1] > current
    # All of the day's usual firings are still to come.
    today = dict(outlook.chances)[date(2026, 11, 16)]
    assert today == pytest.approx(heater.chance(-5.0, current, weekend=False))
    assert today > 0.5


def test_a_new_rise_is_a_firing_under_way_once_it_lasts() -> None:
    history = readings(96 * 10, evenings(range(0, 10, 2)))
    heater = learned(history)
    stamp = START + STEP * len(history)
    moments = [stamp + i * STEP for i in range(40)]
    plan = FiringPlan(FireplacePlan.OFF)

    # A rise in the current quarter alone may be a blip ...
    (blip,), _ = heater.forecast(moments, [-5.0] * 40, history[-1] + 0.6, ZONE, plan)
    assert blip.readings.max() == blip.readings[0]
    # ... but a clear one is a firing, which continues to the usual peak.
    (rising,), _ = heater.forecast(moments, [-5.0] * 40, history[-1] + 1.2, ZONE, plan)
    assert rising.readings.max() == pytest.approx(PEAK, abs=0.05)
    # So is the same rise as the blip once the quarter before had begun it.
    begun = learned(np.append(history, history[-1] + 0.3))
    later = [moment + STEP for moment in moments]
    (lasting,), _ = begun.forecast(later, [-5.0] * 40, history[-1] + 0.6, ZONE, plan)
    assert lasting.readings.max() == pytest.approx(PEAK, abs=0.05)


@pytest.mark.parametrize(
    ("since", "current"),
    [
        # Learned and over, as the reading fell for two quarters,
        ([0.6, 0.6, 3.0, 2.95, 2.9], 2.85),
        # learned and open, but fallen more than 0.1 kW from its peak,
        ([0.6, 0.6, 3.0, 2.95], 2.85),
        # and not yet learned, but already falling.
        ([0.6, 0.6, 0.6, 3.0], 2.85),
    ],
)
def test_a_firing_that_has_turned_down_does_not_climb_again(
    since: list[float], current: float
) -> None:
    history = np.concatenate([readings(96 * 10, evenings(range(0, 10, 2))), since])
    heater = learned(history)
    stamp = START + STEP * len(history)

    (off,), _ = heater.forecast(
        [stamp + i * STEP for i in range(40)],
        [-5.0] * 40,
        current,
        ZONE,
        FiringPlan(FireplacePlan.OFF),
    )

    # Within the hour after the rise, it is not taken for a new one.
    assert np.all(np.diff(off.readings) <= 0)


def test_without_readings_nothing_is_learned() -> None:
    nothing = np.full(8, np.nan)
    assert learn_heater(starts(8), nothing, nothing, 0.0, START, ZONE) is None
    # A forecast still releases the current heat, at an hourly rate of 0.1.
    (only,), outlook = Heater().forecast(
        [START + i * STEP for i in range(8)], [np.nan] * 8, 2.0, ZONE, FiringPlan()
    )
    assert only.readings[4] == pytest.approx(2.0 * exp(-0.1))
    kept = exp(-0.1 / 4)
    assert outlook.stored == pytest.approx(
        2.0 / 4 * (1 - kept ** (7 * 96)) / (1 - kept)
    )
    assert outlook.firings == 0
    assert outlook.usual_time is None
    assert outlook.next_firing is None
    assert outlook.half_time is None


def test_after_the_usual_time_only_the_later_firings_count_today() -> None:
    # Fired in the morning on even days and in the evening on odd ones.
    firings = {
        **{day * 96 + 40: PEAK for day in range(0, 21, 2)},
        **evenings(range(1, 21, 2)),
    }
    # The newer workday firings came in the morning.
    midnight = START + 21 * 86400
    at_midnight = learned(readings(96 * 21, firings))
    assert daily_firings(at_midnight, midnight, 48) == [
        local(date(2026, 11, 23), 9, 45)
    ]
    # 14:00 on a Monday, without a firing today.
    heater = learned(readings(96 * 21 + 56, firings))
    stamp = midnight + 14 * 3600
    moments = [stamp + i * STEP for i in range(48)]

    scenarios, outlook = heater.forecast(moments, [-5.0] * 48, 0.5, ZONE, FiringPlan())

    # Only the evening firing may still come, at 17:45.
    fired = [scenario for scenario in scenarios if scenario.fired]
    (evening,) = {int(np.argmax(np.diff(s.readings) > 0.1)) for s in fired}
    assert evening == 15
    # 7 of the 15 workday firings came that late, so about half by recency.
    later = heater._later(False, 14.0)
    assert later is not None
    share, hour = later
    assert hour == 17.75
    assert 0.4 < share < 0.5
    # A day like today fires with chance c, a share s of such firings this
    # late, so with none yet today, by Bayes it fires with c s / (c s + 1 - c).
    chance = heater.chance(-5.0, float(scenarios[0].readings[evening]), weekend=False)
    today = dict(outlook.chances)[date(2026, 11, 23)]
    assert today == pytest.approx(chance * share / (chance * share + 1 - chance))
    assert today < chance


def test_day_type_firing_times_once_each_has_enough() -> None:
    weekdays = [day for day in range(21) if day % 7 < 5]
    weekends = [day for day in range(21) if day % 7 >= 5]
    firings = {**evenings(weekdays), **evenings(weekends, quarter=40)}
    heater = learned(readings(96 * 21, firings))

    week = daily_firings(heater, START + 21 * 86400, 96 * 7)
    assert [(at.weekday(), at.hour, at.minute) for at in week] == [
        *((day, 17, 45) for day in range(5)),
        (5, 9, 45),
        (6, 9, 45),
    ]
    # A firing at the hour itself is later too.
    assert heater._later(False, 17.75) == (1.0, 17.75)
    assert heater._later(False, 18.0) is None
    assert heater._later(True, 8.0) == (1.0, 9.75)

    # Two weekend firings are too few for a time of their own.
    workdays = [*range(5), *range(7, 12)]
    few = learned(
        readings(96 * 12, {**evenings(workdays), **evenings((5, 6), quarter=40)})
    )
    saturday = START + 12 * 86400
    assert daily_firings(few, saturday, 96) == [local(date(2026, 11, 14), 17, 45)]


def test_a_habit_around_midnight_stays_together() -> None:
    # Fired every other day, alternately at 23:30 and, a day later, at 00:30.
    late = {pair * 192 + (95 if pair % 2 == 0 else 99): PEAK for pair in range(8)}
    history = readings(96 * 16 + 80, late)
    heater = learned(history)
    # 20:00 on a Wednesday.
    stamp = START + STEP * len(history)
    moments = [stamp + i * STEP for i in range(32)]

    scenarios, outlook = heater.forecast(
        moments, [-5.0] * 32, float(history[-1]), ZONE, FiringPlan()
    )

    # The newest firing came at 00:30, the others an hour around midnight.
    assert outlook.usual_time == 0.5
    assert outlook.time_spread == 0.5
    # Today's firing may still come at 23:30, and tomorrow's at 00:30.
    rises = {
        scenario.fired: int(np.argmax(np.diff(scenario.readings) > 0.1))
        for scenario in scenarios
        if len(scenario.fired) == 1
    }
    assert rises == {(date(2026, 11, 18),): 14, (date(2026, 11, 19),): 18}


def test_todays_chance_falls_as_each_usual_firing_time_passes() -> None:
    # Fired every other day, at starts cycling from 15:45 to 19:45.
    firings = {
        day * 96 + 64 + 4 * (n % 5): PEAK for n, day in enumerate(range(1, 21, 2))
    }
    monday = date(2026, 11, 23)

    def forecast(quarter: int) -> tuple[Heater, list[Scenario], float]:
        """The heater, scenarios, and today's chance at a quarter of a Monday
        without a firing yet."""
        history = readings(96 * 21 + quarter, firings)
        heater = learned(history)
        stamp = START + STEP * len(history)
        scenarios, outlook = heater.forecast(
            [stamp + i * STEP for i in range(48)],
            [-5.0] * 48,
            float(history[-1]),
            ZONE,
            FiringPlan(),
        )
        return heater, scenarios, dict(outlook.chances)[monday]

    # At 17:30, before the usual time, the firings at 15:45 and 16:45 have
    # passed, so only the later ones count, at their middle.
    heater, scenarios, today = forecast(70)
    assert heater.outlook(FireplacePlan.AUTO).usual_time == 17.75
    later = heater._later(False, 17.5)
    assert later is not None
    share, hour = later
    assert share < 1
    assert hour == 18.75
    level = float(scenarios[0].readings[5])
    chance = heater.chance(-5.0, level, weekend=False)
    assert today == pytest.approx(chance * share / (chance * share + 1 - chance))
    # Each usual time that passes lowers it a little, not all at once at the
    # usual time.
    hourly = [forecast(quarter)[2] for quarter in range(60, 84, 4)]
    assert np.all(np.diff(hourly) < -0.02)
    assert hourly[-1] == 0.0


def test_the_nearest_reading_is_the_earlier_of_two_as_near() -> None:
    grid = np.full(12, np.nan)
    grid[7], grid[9] = 1.0, 2.0

    assert _reading_near(grid, 0, 8 * STEP) == 1.0
    assert _reading_near(grid, 1, 9 * STEP) == 1.0
    assert _reading_near(grid, 0, 9 * STEP) == 2.0
    # Nothing within an hour.
    assert _reading_near(grid, 0, 2 * STEP) is None


def test_todays_chance_takes_the_mean_of_the_whole_day() -> None:
    days = 40
    temps = np.where(np.arange(days) % 2, -10.0, 6.0)
    # Fired on cold days; today is a Saturday, cold until noon and milder after.
    reading = readings(96 * days + 48, evenings(range(1, days, 2)))
    heater = learned(reading, np.append(np.repeat(temps, 96), np.full(48, -10.0)))
    stamp = START + STEP * len(reading)
    moments = [stamp + i * STEP for i in range(48)]

    scenarios, outlook = heater.forecast(
        moments, [2.0] * 48, float(reading[-1]), ZONE, FiringPlan()
    )

    # The usual firing at 17:45, with the heat then left in the heater.
    level = float(scenarios[0].readings[23])
    today = dict(outlook.chances)[date(2026, 12, 12)]
    # Twelve hours seen at -10 °C and twelve forecast at 2 °C.
    assert today == pytest.approx(heater.chance(-4.0, level, weekend=True))
    # The forecast hours alone are too few for a mean.
    assert abs(today - heater.chance(nan, level, weekend=True)) > 0.1


def test_a_days_mean_needs_three_quarters_of_its_temperatures() -> None:
    temps = np.full(96 * 5, -5.0)
    # Of the second day, 60 quarters are known, and of the third 72.
    temps[96 + 60 : 96 * 2] = np.nan
    temps[96 * 2 + 72 : 96 * 3] = np.nan
    heater = learned(readings(96 * 5, evenings(range(5))), temps)

    means = [mean for mean, *_ in heater.days]
    assert means[0] == means[2] == -5.0
    assert np.isnan(means[1])


@pytest.mark.parametrize(
    ("change", "hours"),
    [
        # The clocks are turned back an hour early on Sunday 25 October 2026,
        (date(2026, 10, 25), 25),
        # and forward an hour early on Sunday 28 March 2027.
        (date(2027, 3, 28), 23),
    ],
)
def test_firing_days_and_times_follow_the_local_clock_across_dst(
    change: date, hours: int
) -> None:
    first = change - timedelta(days=13)
    begin = local(first).timestamp()

    def learned_until(end: datetime) -> Heater:
        count = round((end.timestamp() - begin) / STEP)
        # Fired at 19:00 local every evening.
        fired: dict[int, float] = {}
        for day in range(19):
            at = local(first + timedelta(days=day), 19).timestamp()
            fired[round((at - begin) / STEP)] = PEAK
        heater = learn_heater(
            begin + STEP * np.arange(count, dtype=np.float64),
            readings(count, fired),
            np.full(count, -5.0),
            FLOOR,
            end.timestamp(),
            ZONE,
        )
        assert heater is not None
        return heater

    across = learned_until(local(change + timedelta(days=3), 12))
    assert across.outlook(FireplacePlan.AUTO).usual_time == 18.75
    # Each of the 16 days before, the one of the change too, was fired.
    assert len(across.days) == 16
    assert all(fired for _, _, _, fired, _ in across.days)

    eve = change - timedelta(days=1)
    now = local(eve, 12)
    moments = [now.timestamp() + i * STEP for i in range(300)]
    (daily,), outlook = learned_until(now).forecast(
        moments, [-5.0] * 300, 1.0, ZONE, FiringPlan(FireplacePlan.DAILY)
    )

    rises = np.flatnonzero(np.diff(daily.readings) > 0.1)
    # At 18:45 each day, as many hours apart as the day of the change lasts.
    after = 27 + 4 * hours
    assert rises[np.diff(rises, prepend=-2) > 1].tolist() == [27, after, after + 96]
    assert outlook.next_firing == local(eve, 18, 45)
    assert dict(outlook.chances) == {
        eve: 1.0,
        change: 1.0,
        change + timedelta(days=1): 1.0,
        change + timedelta(days=2): 0.0,
    }


def test_a_firing_early_on_the_long_autumn_day_counts_until_its_end() -> None:
    # Fired in the evenings until the 23rd, and at 00:15 on Sunday 25 October
    # 2026, which lasts 25 hours as the clocks are turned back.
    begin = local(date(2026, 10, 11)).timestamp()
    stamp = local(date(2026, 10, 25), 23, 30).timestamp()
    count = round((stamp - begin) / STEP)
    reading = readings(count, {**evenings(range(13)), 96 * 14 + 2: PEAK})
    heater = learn_heater(
        begin + STEP * np.arange(count, dtype=np.float64),
        reading,
        np.full(count, -5.0),
        FLOOR,
        stamp,
        ZONE,
    )
    assert heater is not None
    moments = [stamp + i * STEP for i in range(8)]

    (daily,), outlook = heater.forecast(
        moments, [-5.0] * 8, float(reading[-1]), ZONE, FiringPlan(FireplacePlan.DAILY)
    )

    # Over 24 hours later, it is still the firing's day, so no late one comes
    # in its last quarter.
    assert np.all(np.diff(daily.readings) <= 0)
    assert dict(outlook.chances)[date(2026, 10, 25)] == 1.0


def test_short_histories_do_not_crash_firing_detection() -> None:
    for count in (1, 2, 3):
        heater = learned(np.full(count, FLOOR))
        assert heater.firings == ()
        assert heater.levels == ()
        assert heater.outlook(FireplacePlan.AUTO).stored is None


def test_closed_firing_rising_flank_is_not_re_detected_while_cooling_slowly() -> None:
    # A firing peaks at t=2 (2.5 kW) and cools slowly (2.45, 2.42, current=2.41);
    # its rising flank at t=1 (1.5 kW) is still within the last hour (tail).
    base = readings(96 * 10, evenings(range(0, 10, 2)))
    since = [0.1, 1.5, 2.5, 2.45, 2.42]
    history = np.concatenate([base, since])
    heater = learned(history)
    assert not heater.firings[-1].open
    stamp = START + STEP * len(history)
    (off,), _ = heater.forecast(
        [stamp + i * STEP for i in range(40)],
        [-5.0] * 40,
        2.41,
        ZONE,
        FiringPlan(FireplacePlan.OFF),
    )
    assert np.all(np.diff(off.readings) <= 0)


def test_extended_horizon_caps_branching_and_keeps_tail_chances_and_plans() -> None:
    # 10-day forecast in AUTO mode with a planned firing on day 7.
    history = readings(96 * 14 + 48, evenings(range(14)))
    heater = learned(history)
    stamp = START + STEP * len(history)
    count = 10 * 96
    moments = [stamp + i * STEP for i in range(count)]
    day7 = moments[6 * 96 + 24]
    plan = FiringPlan(FireplacePlan.AUTO, ((day7, 1.0),))

    scenarios, outlook = heater.forecast(
        moments, [-5.0] * count, float(history[-1]), ZONE, plan
    )

    # Exhaustive branching is capped at 2**5 = 32 scenarios.
    assert len(scenarios) == 32
    assert sum(s.probability for s in scenarios) == pytest.approx(1.0)
    chances = dict(outlook.chances)
    assert len(chances) >= 10
    # Day 7 planned firing is certain; tail uncertain days still have > 0.5 chance.
    assert chances[date(2026, 11, 22)] == 1.0
    assert chances[date(2026, 11, 24)] > 0.5


def test_open_first_firing_and_peak_scaling_clamps() -> None:
    # First firing ever seen, still rising -> peak is None, shape is empty.
    first = np.array([FLOOR, FLOOR, FLOOR + 0.6, FLOOR + 1.2])
    heater = learned(first)
    assert len(heater.firings) == 1 and heater.firings[0].open
    assert heater.peak is None
    stamp = START + STEP * len(first)
    (only,), _ = heater.forecast(
        [stamp + i * STEP for i in range(8)],
        [-5.0] * 8,
        FLOOR + 1.5,
        ZONE,
        FiringPlan(FireplacePlan.OFF),
    )
    assert only.readings[0] == pytest.approx(FLOOR + 1.5)
    # Without a learned shape, an unclosed first firing cools immediately at i=1.
    assert only.readings[1] < only.readings[0]

    # Sharp drop on the last quarter or a sensor outage closes the firing.
    sharp_drop = np.array([FLOOR, FLOOR, FLOOR + 1.0, FLOOR + 2.5, FLOOR + 1.5])
    assert not learned(sharp_drop).firings[-1].open
    outage_stamp = START + STEP * (len(first) + 10)
    stale = learn_heater(
        starts(len(first)), first, np.full(len(first), -5.0), FLOOR, outage_stamp, ZONE
    )
    assert stale is not None and not stale.firings[-1].open

    # Rapid rise scales expected peak up, clamped at 2x usual rise (~7.9 kW).
    history = readings(96 * 6, evenings(range(5)))
    fast = np.array(
        [FLOOR, FLOOR + 1.0, FLOOR + 2.0, FLOOR + 3.0, FLOOR + 4.0, FLOOR + 5.0]
    )
    fast_heater = learned(np.concatenate([history, fast]))
    stamp = START + STEP * (len(history) + len(fast))
    (scaled,), _ = fast_heater.forecast(
        [stamp + i * STEP for i in range(40)],
        [-5.0] * 40,
        FLOOR + 6.0,
        ZONE,
        FiringPlan(FireplacePlan.OFF),
    )
    assert scaled.readings.max() == pytest.approx(FLOOR + 2 * (PEAK - FLOOR), abs=0.1)


def test_day_one_closed_firing_and_edge_helpers() -> None:
    # A single completed firing today gives peak != None and days == ():
    # AUTO forecast skips uncertain branching instead of running 32 empty scenarios.
    day_one = readings(48, {4: PEAK})
    heater = learned(day_one)
    assert heater.peak is not None and heater.days == ()
    stamp = START + STEP * len(day_one)
    scenarios, outlook = heater.forecast(
        [stamp + i * STEP for i in range(96 * 3)],
        [-5.0] * (96 * 3),
        float(day_one[-1]),
        ZONE,
        FiringPlan(FireplacePlan.AUTO),
    )
    assert len(scenarios) == 1
    chances = dict(outlook.chances)
    assert chances[date(2026, 11, 2)] == 1.0
    assert chances[date(2026, 11, 3)] == 0.0

    # Cooling returns empty when all readings stay at floor; _share handles peak <= floor;
    # _halving returns None when cooling rate is zero.
    flat = learned(np.full(20, FLOOR))
    assert flat.levels == () and flat.cooling == ()
    assert _share(1.0, 2.0, 2.0) == 0.0
    zero_cool = Heater(floor=0.0, levels=(0.0,), cooling=(0.0,), peak=2.0)
    assert zero_cool.outlook(FireplacePlan.AUTO).half_time is None


def test_habit_skips_unfired_day_without_reading_near_usual_time() -> None:
    # Fired on days 0..4 at 18:00; day 5 has readings only in the morning (48 quarters)
    # and NaN all afternoon/evening around 17:45.
    reading = readings(96 * 6, evenings(range(5)))
    reading[96 * 5 + 48 :] = np.nan
    heater = learned(reading)
    # Only the 5 fired days enter the habit table; day 5 is skipped cleanly.
    assert len(heater.days) == 5


def test_heater_handles_non_finite_current_without_crashing() -> None:
    heater = learned(readings(96 * 5, evenings(range(4))))
    assert heater.levels
    assert np.isnan(heater.cool(float("nan")))
    assert heater._progress(START + 96 * 5 * STEP, float("nan")) is None
    assert heater._progress(START + 96 * 5 * STEP, float("inf")) is None


def test_late_evening_firing_stays_on_its_day_across_greenland_spring_forward() -> None:
    # America/Nuuk skips 23:00 on Saturday 2026-03-28 (22:59:59-02:00 -> 2026-03-29 00:00:00-01:00).
    nuuk = ZoneInfo("America/Nuuk")
    # Weekend habit at 23:30 so Saturday 2026-03-28 hits the skipped 23:00 hour
    # and must clamp to 22:45-02:00, strictly before a planned Sunday 00:15-01:00 firing.
    heater = Heater(
        floor=FLOOR,
        peak=PEAK,
        shape=(0.0, 0.5, 1.0),
        levels=(0.0,),
        cooling=(0.1,),
        days=(
            (-5.0, 0.0, False, True, 1.0),
            (-5.0, 0.0, True, True, 1.0),
        ),
        times=(
            *((23.5, False, 1.0) for _ in range(5)),
            *((23.5, True, 1.0) for _ in range(5)),
        ),
    )
    begin = datetime(2026, 3, 27, 12, 0, tzinfo=nuuk).timestamp()
    moments = [begin + i * STEP for i in range(96 * 3)]
    sun_early = datetime(2026, 3, 29, 0, 15, tzinfo=nuuk).timestamp()
    plan = FiringPlan(FireplacePlan.DAILY, ((sun_early, 1.0),))
    expected = heater._expected(
        moments,
        [-5.0] * len(moments),
        [datetime.fromtimestamp(m, nuuk).date() for m in moments],
        nuuk,
        plan,
        fired_today=False,
    )
    by_day = {f.day: datetime.fromtimestamp(moments[f.quarter], nuuk) for f in expected}
    assert by_day[date(2026, 3, 28)] == datetime(2026, 3, 28, 22, 45, tzinfo=nuuk)
    assert by_day[date(2026, 3, 29)] == datetime(2026, 3, 29, 0, 15, tzinfo=nuuk)
    quarters = [f.quarter for f in expected]
    assert quarters == sorted(quarters)
    assert len(quarters) == len(set(quarters))
    # Also run full AUTO forecast with Sunday 00:15 planned to verify walk().
    scenarios, _ = heater.forecast(
        moments,
        [-5.0] * len(moments),
        FLOOR,
        nuuk,
        FiringPlan(FireplacePlan.AUTO, ((sun_early, 1.0),)),
    )
    assert sum(s.probability for s in scenarios) == pytest.approx(1.0)

    # Learning _habit directly across America/Nuuk spring-forward also clamps cleanly.
    learn_begin = datetime(2026, 3, 24, 0, 0, tzinfo=nuuk).timestamp()
    learn_count = 96 * 6
    learn_starts = learn_begin + STEP * np.arange(learn_count, dtype=np.float64)
    nuuk_firings = {}
    for d in range(5):
        at = datetime(2026, 3, 24 + d, 22, 30, tzinfo=nuuk).timestamp()
        nuuk_firings[round((at - learn_begin) / STEP)] = PEAK
    learned_nuuk = learn_heater(
        learn_starts,
        readings(learn_count, nuuk_firings),
        np.full(learn_count, -5.0),
        FLOOR,
        learn_begin + STEP * learn_count,
        nuuk,
    )
    assert learned_nuuk is not None
    assert len(learned_nuuk.days) >= 5


def test_tail_blending_nan_day_weights_non_stall_and_hand_constructed_heater() -> None:
    # Low-chance tail day (warm weather, chance ~ 0.05) still cools during the
    # 4-hour rise window instead of stalling at its pre-rise level.
    days = 30
    temps = np.where(np.arange(days + 1) % 2, -10.0, 15.0)
    heater = learned(
        readings(96 * days + 48, evenings(range(1, days, 2))),
        np.repeat(temps, 96)[: 96 * days + 48],
    )
    stamp = START + STEP * (96 * days + 48)
    count = 8 * 96
    moments = [stamp + i * STEP for i in range(count)]
    # First 5 days cold (branching days), days 6-7 warm (tail days, low chance).
    fc_temps = [-10.0] * (5 * 96) + [15.0] * (3 * 96)
    scenarios, _ = heater.forecast(
        moments, fc_temps, 3.0, ZONE, FiringPlan(FireplacePlan.AUTO)
    )
    # On warm tail day 7 starting hot, no scenario stalls flat across the rise window.
    tail_idx = 6 * 96 + 23
    assert all(s.readings[tail_idx + 1] != s.readings[tail_idx] for s in scenarios)

    # NaN-temperature history days receive zero weight when target temperature is known.
    nan_days = Heater(
        floor=FLOOR,
        peak=PEAK,
        shape=(0.0, 0.5, 1.0),
        levels=(0.0,),
        cooling=(0.1,),
        days=(
            (-10.0, 0.0, False, True, 1.0),
            (-10.0, 0.0, False, True, 1.0),
            (-10.0, 0.0, False, True, 1.0),
            (float("nan"), 0.0, False, False, 10.0),
            (float("nan"), 0.0, False, False, 10.0),
        ),
        times=((18.0, False, 1.0),),
    )
    assert nan_days.chance(-10.0, 0.0, weekend=False) > 0.75

    # When current level is already above planned peak, cooling continues without stalling.
    hot_plan = FiringPlan(FireplacePlan.OFF, ((moments[4], 0.2),))
    (hot,), _ = heater.forecast(moments[:40], [-5.0] * 40, PEAK + 1.0, ZONE, hot_plan)
    assert np.all(np.diff(hot.readings) <= 0)

    # Low-chance tail firing still rising into the next day does not suppress
    # an overlapping certain planned firing.
    late_heater = Heater(
        floor=FLOOR,
        peak=PEAK,
        shape=(0.0, 0.25, 0.5, 0.75, 1.0),
        levels=(0.0,),
        cooling=(0.1,),
        days=((-10.0, 0.0, False, True, 1.0), (15.0, 0.0, False, False, 10.0)),
        times=((23.5, False, 1.0), (23.5, True, 1.0)),
    )
    tail_rising = late_heater._start_firing(FLOOR, 1.0, None, chance=0.05)
    assert tail_rising is not None
    planned_override = late_heater._start_firing(FLOOR, 1.0, tail_rising, chance=1.0)
    assert planned_override is not None and planned_override[3] == 1.0

    # Hand-constructed Heater(peak=2.0) without shape/times does not crash.
    bare = Heater(peak=2.0)
    (bare_only,), _ = bare.forecast(
        moments[:16], [-5.0] * 16, 1.0, ZONE, FiringPlan(FireplacePlan.DAILY)
    )
    assert np.all(np.diff(bare_only.readings) <= 0)

    # Non-finite current passed directly to forecast() degrades safely.
    (nan_only,), _ = heater.forecast(
        moments[:8], [-5.0] * 8, float("nan"), ZONE, FiringPlan(FireplacePlan.OFF)
    )
    assert np.isnan(nan_only.readings).all()


def test_trailing_unconfirmed_rise_does_not_poison_cooling() -> None:
    # Real cooldown after one firing, then a nascent rise (+0.45 kW) in the last
    # two quarters before _firings() can confirm it with a following quarter.
    history = readings(96 * 5, {100: PEAK}, rounded=False)
    trailing = np.concatenate([history, [FLOOR + 0.15, FLOOR + 0.35, FLOOR + 0.55]])
    base = learned(history)
    with_rise = learned(trailing)

    assert with_rise.cooling
    assert with_rise.cooling[0] == pytest.approx(base.cooling[0], rel=0.2)
    stamp = START + STEP * len(trailing)
    _, outlook = with_rise.forecast(
        [stamp + i * STEP for i in range(8)],
        [-5.0] * 8,
        FLOOR + 0.65,
        ZONE,
        FiringPlan(FireplacePlan.OFF),
    )
    assert outlook.stored is not None
    assert outlook.stored < released(PEAK) * 1.5


def test_flat_cold_plateau_and_collapsed_low_knot_do_not_stall_cooling() -> None:
    # Firing + cooldown to 0.0 kW, followed by 5 days of drifted/chattering 0..0.1 kW
    # while floor is still 0.0 (simulating baseline drift before floor adapts).
    cool = readings(96 * 4, {20: PEAK}, current=FLOOR) - FLOOR
    chatter = np.tile([0.1, 0.1, 0.0, 0.1], 96 * 5 // 4)
    series = np.concatenate([cool, chatter])
    heater = learn_heater(
        starts(len(series)),
        series,
        np.full(len(series), -5.0),
        0.0,
        START + STEP * len(series),
        ZONE,
    )
    assert heater is not None
    assert heater.cooling
    assert heater.cooling[0] > 0.04
    stamp = START + STEP * len(series)
    _, outlook = heater.forecast(
        [stamp + i * STEP for i in range(8)],
        [-5.0] * 8,
        0.1,
        ZONE,
        FiringPlan(FireplacePlan.OFF),
    )
    # Never inflates into a 7-day perpetual tail (16.8 kWh).
    assert outlook.stored is not None and outlook.stored < 2.5

    # Purely flat elevated reading teaches no cooling (empty levels/cooling).
    all_flat = learn_heater(
        starts(96 * 3),
        np.full(96 * 3, 0.2),
        np.full(96 * 3, -5.0),
        0.0,
        START + STEP * 96 * 3,
        ZONE,
    )
    assert all_flat is not None
    assert all_flat.levels == () and all_flat.cooling == ()

    # Short 12 h flat stall right at 0.1 kW (below the 24 h plateau window)
    # collapses only the lowest knot, which is pruned against the healthy knot above.
    short_stall = np.concatenate(
        [
            readings(96 * 3, {20: PEAK}, current=0.0, rounded=False),
            np.full(48, 0.1),
            np.zeros(48),
        ]
    )
    pruned = learn_heater(
        starts(len(short_stall)),
        short_stall,
        np.full(len(short_stall), -5.0),
        0.0,
        START + STEP * len(short_stall),
        ZONE,
    )
    assert pruned is not None and pruned.cooling
    assert all(r > 0.03 for r in pruned.cooling)


@pytest.mark.parametrize("on_hours", [12, 48])
def test_pellet_stove_steady_burn_does_not_bias_cooldown(on_hours: int) -> None:
    count = 14 * 96
    series = np.empty(count)
    level = 0.0
    for i in range(count):
        hr = i / 4.0
        if hr >= 48 and (hr % (2 * on_hours)) < on_hours:
            level = min(2.5, level + 0.5)
        else:
            level *= exp(-0.4 / 4.0)
            if level < 0.01:
                level = 0.0
        series[i] = level
    heater = learn_heater(
        starts(count),
        series,
        np.full(count, -5.0),
        0.0,
        START + STEP * count,
        ZONE,
    )
    assert heater is not None
    # True half-time at k = 0.4/h is ln(2) / 0.4 = 1.73 h.
    assert heater.outlook(FireplacePlan.OFF).half_time == pytest.approx(1.75, abs=0.25)
    assert heater.cooling[-1] == pytest.approx(0.4, rel=0.1)


def test_hourly_lts_firing_shape_smooths_staircase_for_live_mid_firing() -> None:
    # 6-hour firing stored as hourly means repeated across each hour's 4 quarters.
    hourly = [0.1] * 24 + [0.1, 0.85, 1.7, 2.6, 3.3, 3.9, 4.18]
    level = 4.18
    for _ in range(72):
        level = 0.1 + (level - 0.1) * exp(-0.07)
        hourly.append(level)
    lts_quarters = np.repeat(hourly, 4)
    heater = learned(lts_quarters)

    # Midpoint-to-midpoint duration is 6.0 h (24 quarters), not compressed 5.25 h.
    assert len(heater.shape) == 25
    assert heater.outlook(FireplacePlan.OFF).time_to_peak == pytest.approx(6.0)
    # Linear interpolation between hourly midpoints removes flat 4-quarter steps.
    assert np.all(np.diff(heater.shape) > 0)

    # Live 15-minute replay mid-way through an identical firing stays near peak.
    live_rise = np.interp(
        np.arange(12, dtype=np.float64),
        np.arange(0, 28, 4, dtype=np.float64),
        [0.1, 0.85, 1.7, 2.6, 3.3, 3.9, 4.18],
    )
    combined = np.concatenate([lts_quarters, np.full(16, 0.1), live_rise])
    live_heater = learned(combined)
    stamp = START + STEP * len(combined)
    (only,), _ = live_heater.forecast(
        [stamp + i * STEP for i in range(40)],
        [-5.0] * 40,
        float(live_rise[-1] + 0.2),
        ZONE,
        FiringPlan(FireplacePlan.OFF),
    )
    assert only.readings.max() == pytest.approx(4.18, abs=0.45)

    # Hourly firing starting right at the start of the array (no full hour before)
    # or containing a NaN gap falls back cleanly to quarter-level shape.
    short_lts = np.repeat([0.1, 1.5, 4.0, 3.2, 2.5], 4)[2:]
    short_heater = learned(short_lts)
    assert short_heater.shape and short_heater.shape[-1] == 1.0


def test_double_hump_glass_plus_lagged_stone_peak_does_not_flatten_cooling() -> None:
    # Mimics a calibrated fireplace sensor with both firebox glass radiation
    # (sharp flame peak) and lagged stone thermal output (secondary hump +0.35 kW
    # 3 hours after the flame peak, followed by k = 0.07/h stone cooldown).
    cycle: list[float] = [0.0] * 16
    # 4 h climb to flame peak (4.6 kW)
    cycle.extend(np.linspace(0.2, 4.6, 16).tolist())
    # 1 h glass drop as flames die out (4.6 -> 3.5 kW)
    cycle.extend(np.linspace(4.3, 3.5, 4).tolist())
    # 3 h lagged stone wave rebound (3.5 -> 3.85 kW)
    cycle.extend(np.linspace(3.55, 3.85, 12).tolist())
    # 60 h clean stone cooldown at k = 0.07/h
    lv = 3.85
    for _ in range(60 * 4):
        lv *= exp(-0.07 / 4.0)
        cycle.append(lv)
    series = np.tile(cycle, 3)
    heater = learn_heater(
        starts(len(series)),
        series,
        np.full(len(series), -5.0),
        0.0,
        START + STEP * len(series),
        ZONE,
    )
    assert heater is not None
    # True stone half-time at k = 0.07/h is ~10 h; without rebound masking,
    # negative drops at 3.5-3.85 kW collapse the top knot and stretch t1/2 to ~18 h.
    assert heater.outlook(FireplacePlan.OFF).half_time == pytest.approx(10.0, abs=1.5)
    assert heater.cooling[-1] > 0.05


def test_slow_lagged_burn_and_ember_reload_dips_stay_detected_and_open() -> None:
    # 1. Slow stone-lagged firing (~360 W/h, < 500 W in any 1 h, > 500 W over 2 h)
    # is still detected via the 2-hour lookback window.
    slow_cycle: list[float] = [0.0] * 16
    slow_cycle.extend(np.linspace(0.09, 1.9, 24).tolist())
    lv = 1.9
    for _ in range(56 * 4):
        lv *= exp(-0.07 / 4.0)
        slow_cycle.append(lv)
    slow_series = np.tile(slow_cycle, 3)
    slow_heater = learn_heater(
        starts(len(slow_series)),
        slow_series,
        np.full(len(slow_series), -5.0),
        0.0,
        START + STEP * len(slow_series),
        ZONE,
    )
    assert slow_heater is not None
    assert len(slow_heater.firings) == 3
    assert slow_heater.peak == pytest.approx(1.9, abs=0.05)

    # 2. Multi-batch ember-reload firing (e.g. with firebox glass radiation) that
    # dips > 0.1 kW between batches and reloads up to 3.5 h later stays one firing
    # and stays open live during an ember trough before the usual peak time.
    ember_cycle: list[float] = [0.0] * 16
    # Batch 1 flare -> ember trough (-1.1 kW dip!) -> Batch 2 reloaded 3.5 h later -> peak
    ember_cycle.extend(
        [
            0.4,
            1.8,
            1.6,
            1.4,
            1.2,
            1.1,
            1.0,
            0.9,
            0.85,
            0.8,
            0.78,
            0.75,
            0.73,
            0.72,
            1.9,
            3.6,
            4.4,
        ]
    )
    lv = 4.4
    for _ in range(56 * 4):
        lv *= exp(-0.07 / 4.0)
        ember_cycle.append(lv)
    # Three completed cycles + live fourth firing currently sitting in the ember trough.
    live_prefix = ember_cycle[
        : 16 + 7
    ]  # cur = 1.0 kW (dipped 0.8 kW from 1.8 kW Batch 1!)
    series = np.concatenate([np.tile(ember_cycle, 3), live_prefix])
    heater = learn_heater(
        starts(len(series)),
        series,
        np.full(len(series), -5.0),
        0.0,
        START + STEP * len(series),
        ZONE,
    )
    assert heater is not None
    assert len(heater.firings) == 4
    assert heater.firings[-1].open
    assert heater.dip > 0.5
    stamp = START + STEP * len(series)
    (live_fc,), _ = heater.forecast(
        [stamp + i * STEP for i in range(40)],
        [-5.0] * 40,
        0.9,
        ZONE,
        FiringPlan(FireplacePlan.OFF),
    )
    assert live_fc.readings.max() == pytest.approx(4.4, abs=0.3)

    # Once past the usual rise duration, a > 0.1 kW drop closes the firing immediately.
    post_peak_prefix = ember_cycle[: 16 + 18]  # 1 quarter past peak (4.4 -> 4.25)
    closed_series = np.concatenate([np.tile(ember_cycle, 3), post_peak_prefix])
    closed_heater = learn_heater(
        starts(len(closed_series)),
        closed_series,
        np.full(len(closed_series), -5.0),
        0.0,
        START + STEP * len(closed_series),
        ZONE,
    )
    assert closed_heater is not None
    stamp2 = START + STEP * len(closed_series)
    (cooling_fc,), _ = closed_heater.forecast(
        [stamp2 + i * STEP for i in range(20)],
        [-5.0] * 20,
        4.1,
        ZONE,
        FiringPlan(FireplacePlan.OFF),
    )
    assert np.all(np.diff(cooling_fc.readings) <= 0)
