"""Tests for learning and forecasting heating."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from custom_components.boreas_forecast import model
from custom_components.boreas_forecast.const import Mode, Weather
from custom_components.boreas_forecast.model import (
    CopCurve,
    HeatingProfile,
    Row,
    Thermal,
    _array,
    _Continuation,
    _cop_curves,
    _smooth,
    forecast_rows,
)
from tests.common import (
    NOW,
    ZONE,
    Constant,
    history,
    local_hours,
    profile,
    temperatures,
)

HOUR = 3600.0
DAY = 86400.0
STAMP = NOW.timestamp()
LOCATION = (60.2, 25.0)
# 6:00 in Helsinki in mid-March.
MARCH = datetime(2026, 3, 15, 4, tzinfo=UTC)


def smooth(values: np.ndarray, delay: float) -> np.ndarray:
    if not delay:
        return values.copy()
    keep = np.exp(-1 / delay)
    result = np.empty_like(values)
    result[0] = values[0]
    for i in range(1, len(values)):
        result[i] = values[i] + (result[i - 1] - values[i]) * keep
    return result


def first(forecast: dict[datetime, float]) -> float:
    return next(iter(forecast.values()))


def test_search_learns_balance_point_delay_and_heat_loss() -> None:
    hours = 150 * 24
    temps = temperatures(hours)
    rng = np.random.default_rng(1)
    routine = 0.3 * np.sin(2 * np.pi * np.arange(hours) / 24)
    heating = 0.2 * np.maximum(0, 15 - smooth(temps, 24))
    kw = 1 + routine + heating + rng.normal(0, 0.3, hours)
    learned = profile(Mode.HOUSEHOLD, history(kw, temps))

    result = learned.forecast(NOW, NOW + timedelta(hours=72), Constant(-20.0))

    summary = result.summary
    assert summary.thermal == Thermal(
        15.0, 24, learned=True, validated=True, balance_learned=True
    )
    assert summary.immediate_w_per_k is not None
    assert summary.delayed_w_per_k is not None
    assert summary.immediate_w_per_k + summary.delayed_w_per_k == pytest.approx(
        200, abs=15
    )
    assert summary.days >= 140
    values = list(result.power.values())
    # Only the weather-driven part is heating, and it rises as the house cools.
    assert values[0] < values[-1] == pytest.approx(0.2 * 35, rel=0.1)
    assert result.temperature == -20.0

    # The next day's search keeps a nearly as good previous choice.
    for previous, chosen in (((15.5, 24), (15.5, 24)), ((8.0, 0), (15.0, 24))):
        learned._fits.thermal = (
            (0, 0),
            Thermal(*previous, learned=True, balance_learned=True),
        )
        later = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(-20.0))
        assert later.summary.thermal == Thermal(
            *chosen, learned=True, validated=True, balance_learned=True
        )


@pytest.mark.parametrize("delay", [4, 36, 96])
def test_delay_fits_light_and_heavy_houses(delay: int) -> None:
    hours = 150 * 24
    temps = temperatures(hours)
    rng = np.random.default_rng(2)
    # Half of heating follows the outdoor temperature, half the house's mass.
    heating = 0.1 * np.maximum(0, 15 - temps) + 0.1 * np.maximum(
        0, 15 - smooth(temps, delay)
    )
    kw = 1 + heating + rng.normal(0, 0.1, hours)
    learned = profile(Mode.ELECTRICITY, history(kw, temps))

    summary = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(-5.0)).summary

    assert summary.thermal.balance == pytest.approx(15, abs=0.5)
    assert summary.thermal.delay == pytest.approx(delay, rel=0.2, abs=1)
    assert summary.average_lag == pytest.approx(delay / 2, rel=0.3)
    # A short delay barely differs from the current temperature, so only its
    # average lag is clear, not the share.
    if delay > 12:
        assert summary.delayed_share == pytest.approx(0.5, abs=0.1)


def test_heating_electricity_rises_faster_as_the_cop_falls() -> None:
    hours = 150 * 24
    temps = temperatures(hours)
    cop = np.clip(2.9 + 0.07 * temps, 1.5, 4.5)
    kw = 0.15 * np.maximum(0, 15 - temps) / cop
    learned = profile(Mode.ELECTRICITY, history(kw, temps))

    # A straight line through these hours forecast over 20% too little here.
    for cold, error in ((-10.0, 0.05), (float(temps.min()), 0.1)):
        result = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(cold))
        truth = 0.15 * (15 - cold) / (2.9 + 0.07 * cold)
        assert first(result.power) == pytest.approx(truth, rel=error)

    summary = result.summary
    assert summary.thermal.balance == pytest.approx(15, abs=0.5)
    assert summary.cold_w_per_k > 0
    assert summary.wind_w_per_k == 0
    assert summary.w_per_k == pytest.approx(
        summary.immediate_w_per_k
        + (summary.delayed_w_per_k or 0.0)
        + summary.cold_w_per_k
    )


def test_external_heat_does_not_hide_the_balance_point() -> None:
    hours = 150 * 24
    temps = temperatures(hours, seed=7)
    # Over a day of hours is warmer than 13 °C, enough to place it.
    kw = 0.2 * np.maximum(0, 13 - temps)
    rows = history(kw, temps)
    evening = (local_hours(rows) >= 18) & (local_hours(rows) < 21)
    weekend = np.array(
        [datetime.fromtimestamp(row.start, ZONE).weekday() >= 5 for row in rows]
    )
    # Fires reduce heating, so their hours and the next one are left out.
    for burning in (evening, evening & weekend):
        fire = np.where(burning, 4.0, 0.0)
        reduced = np.maximum(0, kw - np.where(burning, 1.0, 0.0))
        learned = profile(Mode.ELECTRICITY, history(reduced, temps, fire=fire))

        result = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(-5.0))

        assert result.summary.thermal == Thermal(
            13.0, 0, learned=True, validated=True, balance_learned=True
        )
        assert result.summary.immediate_w_per_k == pytest.approx(200, abs=10)


def test_balance_points_above_every_temperature_seen_default_to_18() -> None:
    hours = 60 * 24
    temps = temperatures(hours, seed=9)
    assert temps.max() < 13
    kw = 1 + 0.15 * np.maximum(0, 17 - temps)
    learned = profile(Mode.HOUSEHOLD, history(kw, temps))

    result = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(-5.0))

    # Any balance point from 13 °C up fits, so the default is the best guess,
    # and the balance point is not reported as learned.
    assert result.summary.thermal == Thermal(18.0, 0, learned=True, validated=True)
    assert not result.summary.thermal.balance_learned
    assert first(result.power) == pytest.approx(0.15 * 22, rel=0.05)


def test_heat_output_places_the_balance_point_from_winter_alone() -> None:
    hours = 60 * 24
    temps = temperatures(hours, seed=9)
    assert temps.max() < 13
    rows = history(np.zeros(hours), temps)
    # The routine moves heat between hours, but adds none.
    routine = 0.4 * np.sin(2 * np.pi * local_hours(rows) / 24)
    heat = 0.2 * np.maximum(0, 15 - temps) + routine
    learned = profile(Mode.HEAT, history(heat / 3, temps, heat=heat))

    result = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(-5.0))

    # Heat output fades to nothing where heating starts.
    thermal = result.summary.thermal
    assert thermal.balance == pytest.approx(15, abs=0.5)
    assert thermal.balance_estimated
    assert not thermal.balance_learned
    assert first(result.heat) == pytest.approx(0.2 * 20, rel=0.1)


def test_heating_meter_extends_the_line_below_the_temperatures_seen() -> None:
    hours = 120 * 24
    temps = np.maximum(temperatures(hours, seed=5) + 4, -8)
    kw = 0.2 * np.maximum(0, 17 - temps)
    learned = profile(Mode.ELECTRICITY, history(kw, temps))

    result = learned.forecast(NOW, NOW + timedelta(hours=2), Constant(-28.0))

    assert result.summary.thermal.balance == pytest.approx(17, abs=0.5)
    assert result.summary.thermal.delay == 0
    assert first(result.power) == pytest.approx(0.2 * 45, rel=0.05)


def test_sunshine_and_wind_change_heating() -> None:
    hours = 150 * 24
    temps = temperatures(hours, seed=4)
    rng = np.random.default_rng(4)
    sun = np.clip(rng.uniform(-0.2, 0.8, hours), 0, None)
    wind = rng.uniform(0, 12, hours)
    degrees = np.maximum(0, 20 - temps) / 10
    # Solar gain is a fixed number of watts once the house needs heat.
    kw = (
        2 * degrees
        - 0.5 * sun / 0.3 * np.minimum(1, degrees / 0.3)
        + 0.3 * degrees * wind / 5
    )
    learned = profile(Mode.ELECTRICITY, history(kw, temps, sun=sun, wind=wind))

    def at(sunshine: float | None, wind: float | None) -> float:
        weather = Constant(-5.0, sunshine, wind)
        return first(learned.forecast(NOW, NOW + timedelta(hours=1), weather).power)

    calm = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(-5.0, 0.0, 0.0))
    summary = calm.summary

    assert summary.thermal.balance == pytest.approx(20, abs=0.5)
    assert at(0.0, 0.0) - at(0.6, 0.0) == pytest.approx(1.0, abs=0.1)
    assert at(0.0, 10) - at(0.0, 0.0) == pytest.approx(1.5, abs=0.15)
    # Without clouds in the forecast, the recent sunshine at that time is used.
    assert at(0.6, 0.0) < at(None, 0.0) < at(0.0, 0.0)
    # Without wind, the usual wind of heating weather is.
    assert summary.mean_wind == pytest.approx(6, abs=0.2)
    assert at(0.0, None) == pytest.approx(at(0.0, summary.mean_wind))
    # Per kelvin, heat loss includes the usual wind: 200 W/K and 6 W/K per m/s.
    assert summary.w_per_k == pytest.approx(200 + 6 * summary.mean_wind, rel=0.05)
    assert summary.wind_w_per_k == pytest.approx(6 * summary.mean_wind, rel=0.1)


def test_statistics_without_wind_learn_the_calm_heat_loss() -> None:
    hours = 150 * 24
    temps = temperatures(hours, seed=4)
    wind = np.random.default_rng(5).uniform(0, 12, hours)
    degrees = np.maximum(0, 20 - temps) / 10
    kw = 2 * degrees + 0.3 * degrees * wind / 5
    # Only the last eight weeks were measured live, with the wind.
    live = np.arange(hours) >= hours - 56 * 24
    rows = history(kw, temps, wind=np.where(live, wind, np.nan))
    learned = profile(Mode.ELECTRICITY, rows)

    summary = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(-5.0)).summary

    assert summary.mean_wind == pytest.approx(6, abs=0.3)
    assert summary.immediate_w_per_k == pytest.approx(200, rel=0.1)
    assert summary.w_per_k == pytest.approx(200 + 6 * summary.mean_wind, rel=0.05)


class Clear:
    """Cold weather with a clear-sky fraction, shining at the sun's height."""

    def __init__(self, clear: float) -> None:
        self.clear = clear

    def __call__(self, at: datetime) -> Weather:
        height = model.sun_heights(np.array([at.timestamp()]), LOCATION)[0]
        return Weather(-5.0, self.clear * max(0.0, float(height)))

    def temperature(self, _at: datetime) -> float | None:
        return -5.0


def wall_sun(sunshine: np.ndarray, times: np.ndarray, facing: float) -> np.ndarray:
    """Share of full sun on a wall facing a compass direction in degrees."""
    height, azimuth = model._sun_position(times, LOCATION)
    up = height > 0.02
    clear = np.minimum(1, sunshine / np.where(up, height, 1.0))
    beam = clear * 0.7 ** (1 / np.maximum(height, 0.02)) ** 0.678
    angle = np.maximum(0, np.cos(azimuth - np.radians(facing)))
    return np.where(up, beam * np.sqrt(1 - height**2) * angle, 0.0)


def west_gain(sunshine: np.ndarray, times: np.ndarray) -> np.ndarray:
    """kW of sun through west windows, which trees shade below 6–14° elevation."""
    height = model.sun_heights(times, LOCATION)
    elevation = np.degrees(np.arcsin(np.clip(height, -1, 1)))
    shade = np.clip((elevation - 6) / 8, 0, 1)
    return 1.5 * wall_sun(sunshine, times, 270) * shade


def conducted(gain: np.ndarray, steps: int) -> np.ndarray:
    """Heat through a heavy wall, a mean of steps later: little arrives at once."""
    lags = np.arange(6 * steps) + 0.5
    kernel = lags**2 * np.exp(-3 * lags / steps)
    return np.convolve(gain, kernel / kernel.sum())[: len(gain)]


def test_sun_through_windows_is_learned_by_direction_and_elevation() -> None:
    hours = 150 * 24
    temps = temperatures(hours, seed=4)
    rows = history(np.zeros(hours), temps, end=MARCH)
    middles = np.array([row.start for row in rows]) + HOUR / 2
    rng = np.random.default_rng(4)
    clear = rng.uniform(0, 1, hours // 24 + 1)[np.arange(hours) // 24]
    sun = clear * np.maximum(0, model.sun_heights(middles, LOCATION))
    degrees = np.maximum(0, 18 - temps) / 10
    kw = 2 * degrees - west_gain(sun, middles) * np.minimum(1, degrees / 0.3)
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, location=LOCATION)
    learned.merge(history(kw, temps, sun=sun, end=MARCH), MARCH)

    end = MARCH + timedelta(hours=16)
    sunny = learned.forecast(MARCH, end, Clear(1.0)).power
    cloudy = learned.forecast(MARCH, end, Clear(0.0)).power
    times = list(sunny)
    saved = np.array([cloudy[start] - sunny[start] for start in times])
    middles = np.array([start.timestamp() for start in times]) + 450
    sunshine = np.maximum(0, model.sun_heights(middles, LOCATION))
    expected = west_gain(sunshine, middles)
    local = np.array([start.astimezone(ZONE).hour for start in times])

    # West windows save nothing in the morning, and follow the afternoon sun
    # until the trees shade it.
    assert np.abs(saved[local < 12]).max() < 0.05
    assert saved.sum() == pytest.approx(expected.sum(), rel=0.1)
    assert np.abs(saved - expected).max() < 0.15 * expected.max()
    shaded = (local >= 17) & (sunshine > 0) & (expected == 0)
    assert shaded.any()
    assert saved[shaded].max() < 0.2 * saved.max()
    # Sun through windows warms the rooms at once, so none is released later.
    summary = learned.forecast(MARCH, end, Clear(1.0)).summary
    assert summary.thermal.sun_delay == 0
    assert summary.stored_gains == ()


def test_sun_on_a_heavy_dark_wall_saves_heating_hours_later() -> None:
    hours = 150 * 24
    temps = temperatures(hours, seed=4)
    rows = history(np.zeros(hours), temps, end=MARCH)
    middles = np.array([row.start for row in rows]) + HOUR / 2
    rng = np.random.default_rng(4)
    clear = rng.uniform(0, 1, hours // 24 + 1)[np.arange(hours) // 24]
    sun = clear * np.maximum(0, model.sun_heights(middles, LOCATION))
    degrees = np.maximum(0, 18 - temps) / 10
    # A dark concrete wall facing south: 2 kW in full sun, 10 hours later.
    stored = conducted(2 * wall_sun(sun, middles, 180), 10)
    noise = rng.normal(0, 0.2, hours)
    kw = 2 * degrees - stored * np.minimum(1, degrees / 0.3) + noise
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, location=LOCATION)
    learned.merge(history(kw, temps, sun=sun, end=MARCH), MARCH)

    end = MARCH + timedelta(hours=48)
    sunny = learned.forecast(MARCH, end, Clear(1.0))
    cloudy = learned.forecast(MARCH, end, Clear(0.0)).power
    times = list(sunny.power)
    saved = np.array([cloudy[start] - sunny.power[start] for start in times])
    middles = np.array([start.timestamp() for start in times]) + 450
    sunshine = np.maximum(0, model.sun_heights(middles, LOCATION))
    expected = conducted(2 * wall_sun(sunshine, middles, 180), 40)
    local = np.array([start.astimezone(ZONE).hour for start in times])
    night = (local >= 18) | (local < 6)

    summary = sunny.summary
    assert summary.thermal.sun_delay == pytest.approx(10, abs=3)
    assert summary.stored_gains[2] == max(summary.stored_gains)
    assert saved.sum() == pytest.approx(expected.sum(), rel=0.15)
    # Much of it after sunset, when sun through windows saves nothing.
    assert expected[night].sum() > 0.3 * expected.sum()
    assert saved[night].sum() == pytest.approx(expected[night].sum(), rel=0.2)
    assert np.abs(saved - expected).max() < 0.25 * expected.max()

    # The next day's search keeps a nearly as good previous sun delay only.
    thermal = summary.thermal
    for previous, kept in ((thermal.sun_delay + 1, True), (48, False)):
        learned._fits.thermal = (
            (0, 0),
            Thermal(thermal.balance, thermal.delay, previous, learned=True),
        )
        later = learned.forecast(MARCH, end, Clear(1.0)).summary.thermal
        assert (later.sun_delay == previous) is kept
        assert later.sun_delay == pytest.approx(10, abs=3)


def test_stored_sun_heat_arrives_hours_later() -> None:
    starts = np.arange(96) * HOUR
    sunshine = np.zeros((96, 1))
    sunshine[48] = 1.0

    released = model._released(starts, sunshine, 12, HOUR)[:, 0]

    # Little at once, most a few hours later, and all of it in the end.
    assert released[48] < 0.05
    assert np.argmax(released[48:]) == 5
    assert released[48:].sum() == pytest.approx(1, abs=0.01)
    # The first hours need earlier ones, and hours without sunshine are bridged.
    assert np.isnan(released[0])
    sunshine[60:66] = np.nan
    assert np.isfinite(model._released(starts, sunshine, 12, HOUR)[48:]).all()
    assert model._released(starts[:0], sunshine[:0], 12, HOUR).shape == (0, 1)


def test_sun_position_follows_the_seasons_and_the_day() -> None:
    times = [
        datetime(2026, 6, 21, 10, 20, tzinfo=UTC).timestamp(),
        datetime(2026, 12, 21, 10, 20, tzinfo=UTC).timestamp(),
        datetime(2026, 12, 21, 22, 20, tzinfo=UTC).timestamp(),
        datetime(2026, 12, 21, 8, 0, tzinfo=UTC).timestamp(),
        datetime(2026, 12, 21, 12, 30, tzinfo=UTC).timestamp(),
    ]
    height, azimuth = model._sun_position(np.array(times), LOCATION)
    summer, winter, night, morning, afternoon = np.degrees(np.arcsin(height))
    assert summer == pytest.approx(53.2, abs=0.5)
    assert winter == pytest.approx(6.4, abs=0.5)
    assert night < 0 < morning < winter
    assert 0 < afternoon < winter
    # South at noon, east of it in the morning, and west in the afternoon.
    compass = np.degrees(azimuth)
    assert compass[1] == pytest.approx(180, abs=2)
    assert compass[3] < 160 < 200 < compass[4]

    sunshine = np.maximum(0, height)
    shape = -1, len(model.SOLAR_FACADES), len(model.SOLAR_ELEVATIONS)
    windows = model._windows(sunshine, (height, azimuth)).reshape(shape)
    east, south, west = windows.sum(axis=2).T
    # A wall facing the low winter sun gets more than the ground, and none at night.
    assert south[1] > sunshine[1]
    assert south[0] < sunshine[0]
    assert east[1] == pytest.approx(0, abs=0.01) and west[1] == pytest.approx(
        0, abs=0.01
    )
    assert east[3] > 0 == west[3]
    assert west[4] > 0 == east[4]
    assert not windows[2].any()
    # The winter noon sun, 6.4° up, counts between 5 and 10°.
    assert windows[1, 1, [0, *range(3, len(model.SOLAR_ELEVATIONS))]].sum() == 0
    assert windows[1, 1, 1] > windows[1, 1, 2] > 0
    assert not model._windows(np.array([0.5]), None).any()


def test_heat_pump_forecast_divides_heat_by_the_learned_cop() -> None:
    hours = 150 * 24
    temps = temperatures(hours, seed=7)
    cop = np.clip(2.6 + 0.07 * temps, 1.5, 4.5)
    heat = 0.3 * np.maximum(0, 16 - temps)
    learned = profile(Mode.HEAT, history(heat / cop + 0.01, temps, heat=heat))

    result = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(-7.0))

    summary = result.summary
    assert summary.cop is not None
    assert summary.water_cop is None
    assert summary.immediate_w_per_k == pytest.approx(300, abs=20)
    assert summary.cop.at(-7) == pytest.approx(2.6 - 0.49, abs=0.15)
    assert summary.cop.at(2) == pytest.approx(2.74, abs=0.15)
    assert summary.cop.at(-80) == 1
    assert first(result.heat) == pytest.approx(0.3 * 23, rel=0.05)
    assert first(result.power) == pytest.approx(first(result.heat) / summary.cop.at(-7))


def test_heat_pump_separates_the_hot_water_cop() -> None:
    hours = 150 * 24
    temps = temperatures(hours, seed=7)
    cop = np.clip(2.6 + 0.07 * temps, 1.5, 4.5)
    heat = 0.3 * np.maximum(0, 16 - temps)
    rows = history(heat, temps)
    water = np.where(local_hours(rows) % 6 == 0, 3.0, 0.2)
    # Hot water needs a higher supply temperature, so its COP is lower.
    electricity = heat / cop + water / (0.7 * cop)
    learned = profile(Mode.HEAT, history(electricity, temps, heat=heat, water=water))

    summary = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(-7.0)).summary

    assert summary.cop is not None and summary.water_cop is not None
    assert summary.cop.at(-7) == pytest.approx(2.11, abs=0.05)
    assert summary.water_cop.at(-7) == pytest.approx(0.7 * 2.11, abs=0.1)


def test_heat_pump_waits_for_a_cop() -> None:
    temps = np.full(48, 0.0)
    learned = profile(
        Mode.HEAT, history(np.full(48, 0.01), temps, heat=np.full(48, 4.0))
    )

    result = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(0.0))

    assert result.power == {}
    assert result.heat == {}
    assert result.temperature == 0.0


def test_holdout_keeps_the_simple_model_when_recent_weeks_disagree() -> None:
    hours = 150 * 24
    temps = temperatures(hours, seed=11)
    recent = np.arange(hours) >= hours - 14 * 24
    heating = np.where(
        recent,
        0.25 * np.maximum(0, 18 - temps),
        0.25 * np.maximum(0, 18 - smooth(temps, 72)),
    )
    learned = profile(Mode.ELECTRICITY, history(heating, temps))

    result = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(0.0))

    assert result.summary.thermal == Thermal()


def test_short_history_uses_defaults_and_household_waits_for_a_response() -> None:
    temps = np.linspace(-5, 5, 6)
    learned = profile(Mode.HOUSEHOLD, history(np.full(6, 2.0), temps))

    result = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(0.0))

    assert result.power == {}
    assert result.summary.thermal == Thermal()
    assert result.summary.immediate_w_per_k is None


def test_forecast_ends_with_the_weather_forecast_and_follows_a_burn() -> None:
    hours = 30 * 24
    temps = temperatures(hours)
    learned = profile(Mode.ELECTRICITY, history(0.2 * np.maximum(0, 17 - temps), temps))
    end = NOW + timedelta(hours=10)

    class Ending(Constant):
        def __call__(self, at: datetime):
            return self.weather if at < end else Constant(None).weather

    idle = learned.forecast(NOW, NOW + timedelta(days=2), Ending(-3.0), 0.0)
    burning = learned.forecast(NOW, NOW + timedelta(days=2), Ending(-3.0), 6.0)

    assert len(idle.power) == 40
    assert set(idle.external.values()) == {0.0}
    assert len(idle.external) == 192
    # Without earlier burns, only the current output is known.
    assert burning.external == {NOW: 6.0}


def test_learned_external_heat_reduces_the_current_quarter() -> None:
    quarters = []
    for day in range(56):
        start = STAMP - (56 - day) * DAY
        # Fires burn every other evening and save 0.25 kW per kW.
        for quarter in range(96):
            at = start + quarter * 900
            fire = 4.0 if day % 2 and 72 <= quarter < 78 else 0.0
            quarters.append(Row(at, 2.0 - 0.25 * fire, 0.0, fire=fire))
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, quarters=quarters)

    idle = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(0.0), 0.0)
    burning = learned.forecast(NOW, NOW + timedelta(hours=1), Constant(0.0), 4.0)

    assert idle.power[NOW] == pytest.approx(2.0, abs=0.05)
    assert burning.power[NOW] == pytest.approx(1.0, abs=0.15)


def test_fits_are_reused_until_the_quarter_or_history_changes(monkeypatch) -> None:
    hours = 20 * 24
    temps = temperatures(hours)
    learned = profile(Mode.ELECTRICITY, history(0.2 * np.maximum(0, 17 - temps), temps))
    fits, searches = [], []
    fit, search = HeatingProfile._fit, HeatingProfile._search

    def counted_fit(self, *args):
        fits.append(args[0])
        return fit(self, *args)

    def counted_search(self, *args):
        searches.append(args[1])
        return search(self, *args)

    monkeypatch.setattr(HeatingProfile, "_fit", counted_fit)
    monkeypatch.setattr(HeatingProfile, "_search", counted_search)
    weather = Constant(0.0)

    learned.snapshot().forecast(NOW, NOW + timedelta(hours=1), weather)
    later = NOW + timedelta(minutes=5)
    learned.snapshot().forecast(later, later + timedelta(hours=1), weather)
    assert len(fits) == len(searches) == 1

    learned.add(Row(STAMP, 1.0, 0.0))
    learned.forecast(NOW + timedelta(minutes=15), NOW + timedelta(hours=1), weather)
    assert len(fits) == 2
    assert len(searches) == 1

    # Older history means a new search, the same day.
    assert learned.merge([Row(STAMP - 400 * DAY, 1.0, 0.0)], NOW) == 1
    learned.forecast(NOW + timedelta(minutes=15), NOW + timedelta(hours=1), weather)
    assert len(searches) == 2

    learned.forecast(NOW + timedelta(days=1), NOW + timedelta(days=1, hours=1), weather)
    assert len(searches) == 3


def test_prune_averages_old_quarters_into_hours_and_expires_rows() -> None:
    old = STAMP - 9 * 7 * DAY
    quarters = [
        # A complete hour, with one fire reading and a missing temperature.
        Row(old, 1.0, 1.0),
        Row(old + 900, 2.0, 2.0, fire=0.5),
        Row(old + 1800, 3.0, None),
        Row(old + 2700, 4.0, 3.0),
        # Two quarters are not enough for an hour.
        Row(old + HOUR, 1.0, 0.0),
        Row(old + HOUR + 900, 1.0, 0.0),
        Row(STAMP - 900, 5.0),
        Row(STAMP + 900, 5.0),
    ]
    hours = [Row(STAMP - 800 * DAY, 1.0), Row(old - HOUR, 1.0)]
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, hours, quarters)

    assert learned.prune(NOW)
    assert learned.hours == [
        Row(old - HOUR, 1.0),
        Row(old, 2.5, 2.0, fire=0.5),
    ]
    assert learned.quarters == [Row(STAMP - 900, 5.0)]
    assert not learned.prune(NOW)


def test_merge_fills_unknown_values_and_expands_recent_hours() -> None:
    old = STAMP - 70 * DAY
    recent = STAMP - 2 * HOUR
    # Temperatures cleared after a new outdoor sensor was selected.
    learned = HeatingProfile(
        ZONE,
        Mode.ELECTRICITY,
        [Row(old, 1.0)],
        [Row(recent + i * 900, 2.0, fire=0.0) for i in range(4)],
    )
    statistics = [
        Row(old, 9.0, -4.0, fire=1.0),
        Row(recent, 9.0, -3.0, fire=1.0),
        Row(recent + HOUR, 3.0, -2.0),
    ]

    assert learned.merge(statistics, NOW) == 3
    assert learned.hours == [Row(old, 1.0, -4.0, fire=1.0)]
    assert learned.quarters == [
        *(Row(recent + i * 900, 2.0, -3.0, fire=0.0) for i in range(4)),
        *(Row(recent + HOUR + i * 900, 3.0, -2.0) for i in range(4)),
    ]
    assert learned.merge(statistics, NOW) == 0


def test_history_keeps_order_and_precision() -> None:
    learned = HeatingProfile(ZONE, Mode.HEAT)
    learned.add(Row(STAMP, 1.23456, -3.04, 0.12345, 4.44, 0.5004, 2.0004, 0.1))
    learned.add(Row(STAMP + 900, 2.0))
    # After a clock step back, a quarter replaces the later ones.
    learned.add(Row(STAMP, 3.0))
    assert learned.quarters == [Row(STAMP, 3.0)]

    learned.add(Row(STAMP + 900, 1.23456, -3.04, 0.12345, 4.44, 0.5004, 2.0004, 0.1))
    assert learned.quarters[-1] == Row(
        STAMP + 900, 1.235, -3.0, 0.123, 4.4, 0.5, 2.0, 0.1
    )
    assert learned.quarters[-1].cleared({"temperature", "fire"}) == Row(
        STAMP + 900, 1.235, None, 0.123, 4.4, None, 2.0, 0.1
    )


def test_cop_curves_bands_fallbacks_and_limits() -> None:
    def hours(*bands: tuple[float, float, float, int]) -> np.ndarray:
        rows = [
            Row(STAMP - HOUR * i, electricity, temperature, heat=heat)
            for temperature, heat, electricity, count in bands
            for i in range(count)
        ]
        return _array(rows)

    space, water = _cop_curves(hours((-10.5, 2.0, 1.0, 8), (5.5, 3.5, 1.0, 8)), STAMP)
    assert water is None
    assert space is not None
    # Each band's COP is at the mean temperature of its hours.
    assert np.array(space.points) == pytest.approx(np.array([[-10.5, 2.0], [5.5, 3.5]]))
    assert space.slope == pytest.approx(1.5 / 16)
    assert space.at(5.5) == pytest.approx(3.5)
    assert space.at(20.0) == pytest.approx(3.5)
    assert space.at(-12.5) == pytest.approx(2.0 - space.slope * 2)
    # Bands with a single hour count from the start.
    sparse = hours(*((float(t), 3.0, 1.0, 1) for t in range(0, 16, 2)))
    assert _cop_curves(sparse, STAMP) == (
        CopCurve(tuple((float(t), 3.0) for t in range(0, 16, 2)), 0.0),
        None,
    )
    assert _cop_curves(hours((0.0, 30.0, 1.0, 8)), STAMP) == (None, None)
    assert _cop_curves(hours((0.0, 3.0, 1.0, 7)), STAMP) == (None, None)
    assert CopCurve(((0.0, 3.0),), 0.5).at(-10) == 1


def test_cop_follows_a_new_cold_record_at_once() -> None:
    hours = 150 * 24
    temps = temperatures(hours, seed=7)
    # The last hours are a record cold snap, where this heat pump keeps its COP.
    temps[-6:] = -25.0
    cop = np.where(temps < -20, 2.0, np.clip(2.6 + 0.07 * temps, 1.5, 4.5))
    heat = 0.3 * np.maximum(0, 13 - temps)
    rows = _array(history(heat / cop, temps, heat=heat))

    before, _ = _cop_curves(rows[:-6], STAMP - 6 * HOUR)
    after, _ = _cop_curves(rows, STAMP)

    assert before is not None and after is not None
    # The line through the bands seen expected direct electric heating.
    assert before.at(-25) == pytest.approx(1.0, abs=0.1)
    # Six hours take the new band most of the way to the measured COP.
    assert after.at(-25) == pytest.approx(2.0, abs=0.3)
    assert after.at(-7) == pytest.approx(2.6 - 0.49, abs=0.15)


def test_cop_follows_a_recent_change() -> None:
    hours = 150 * 24
    temps = temperatures(hours, seed=7)
    # A higher heating curve lowered the COP by 0.4 for the last two weeks.
    recent = np.arange(hours) >= hours - 14 * 24
    cop = np.clip(2.6 + 0.07 * temps, 1.5, 4.5) - np.where(recent, 0.4, 0.0)
    heat = 0.3 * np.maximum(0, 13 - temps)
    space, _ = _cop_curves(_array(history(heat / cop, temps, heat=heat)), STAMP)

    assert space is not None
    typical = float(np.median(temps[recent]))
    assert space.at(typical) == pytest.approx(2.6 + 0.07 * typical - 0.4, abs=0.1)


def test_smoothing_restarts_after_gaps_and_continues_into_the_forecast() -> None:
    starts = np.array([0.0, HOUR, 2 * HOUR, 6 * HOUR, 31 * HOUR])
    values, since = _smooth(starts, np.array([0.0, 10.0, np.nan, 20.0, 5.0]), 2)
    assert values[1] == pytest.approx(10 + (0 - 10) * np.exp(-0.5))
    assert np.isnan(values[2])
    # The unknown hours are bridged along a line from 10 to 20 °C.
    bridged = values[1]
    for between in (12.0, 14.0, 16.0, 18.0, 20.0):
        bridged = between + (bridged - between) * np.exp(-0.5)
    assert (values[3], since[3]) == (pytest.approx(bridged), 6.0)
    # A gap of over a day restarts smoothing.
    assert (values[4], since[4]) == (5.0, 0.0)
    assert since[1] == 1.0

    start = datetime.fromtimestamp(10 * HOUR, UTC)
    follow = _Continuation((9 * HOUR, 0.0), 2, Constant(10.0).temperature)
    assert follow.at(start, 10.0) == pytest.approx(10 * (1 - np.exp(-0.5)))
    assert follow.at(start + timedelta(minutes=15), 4.0) == pytest.approx(
        10 * (1 - np.exp(-0.5))
    )
    # Over a day after the history ends, smoothing restarts; within it, the
    # unknown hours hold the current temperature.
    stale = _Continuation((-20 * HOUR, 0.0), 2, Constant(None).temperature)
    assert stale.at(start, 7.0) == 7.0
    recent = _Continuation((0.0, 0.0), 2, Constant(None).temperature)
    assert recent.at(start, 7.0) == pytest.approx(7 * (1 - np.exp(-5)))
    assert _Continuation(None, 0, Constant(None).temperature).at(start, 7.0) == 7.0
    # Missing forecast hours hold the current temperature.
    missing = _Continuation((8 * HOUR, 0.0), 2, Constant(None).temperature)
    assert missing.at(start, 5.0) == pytest.approx(5 * (1 - np.exp(-1)))


def test_forecast_rows_use_local_time_and_add_the_range_and_other_forecasts() -> None:
    later = NOW + timedelta(minutes=15)
    assert forecast_rows({NOW: 1.23456, later: 0.0}, ZONE) == [
        {"datetime": "2026-01-20T14:00:00+02:00", "watts": 1234.6},
        {"datetime": "2026-01-20T14:15:00+02:00", "watts": 0.0},
    ]
    assert model.watts(-0.0) == 0.0

    power = {NOW: 1.25, later: 0.0, later + timedelta(minutes=15): 1.0}
    # Errors per kW of the forecast plus the mean forecast of 1.25 kW.
    bounds = ((-0.2, 0.1, 1.25), (-0.4, 0.2, 1.25), None, None, None, None, None)
    # The quarters after the first use the bounds an hour ahead, never below zero,
    # and the range grows with the forecast.
    assert forecast_rows(power, ZONE, bounds, {"heat_watts": {NOW: 3.0}}) == [
        {
            "datetime": "2026-01-20T14:00:00+02:00",
            "watts": 1250.0,
            "p10": 750.0,
            "p90": 1500.0,
            "heat_watts": 3000.0,
        },
        {
            "datetime": "2026-01-20T14:15:00+02:00",
            "watts": 0.0,
            "p10": 0.0,
            "p90": 250.0,
        },
        {
            "datetime": "2026-01-20T14:30:00+02:00",
            "watts": 1000.0,
            "p10": 100.0,
            "p90": 1450.0,
        },
    ]
    # Until a range is known, it is null.
    assert forecast_rows({NOW: 1.0}, ZONE, ()) == [
        {
            "datetime": "2026-01-20T14:00:00+02:00",
            "watts": 1000.0,
            "p10": None,
            "p90": None,
        }
    ]
