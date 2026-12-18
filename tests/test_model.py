"""Tests for learning and forecasting heating."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from itertools import product
from math import cos, exp, pi, sin
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from numpy.typing import NDArray

from custom_components.boreas_forecast import (
    cop,
    history as history_mod,
    model,
    regression,
    solar,
)
from custom_components.boreas_forecast.const import FireplacePlan, Mode, Weather
from custom_components.boreas_forecast.cop import CopCurve
from custom_components.boreas_forecast.heat_source import FiringPlan
from custom_components.boreas_forecast.helpers import recency
from custom_components.boreas_forecast.history import _array, _floor
from custom_components.boreas_forecast.meter import idle_kw
from custom_components.boreas_forecast.model import (
    HeatingForecast,
    HeatingProfile,
    Row,
    Thermal,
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
    remember_thermal,
    temperatures,
)

HOUR = 3600.0
DAY = 86400.0
STAMP = NOW.timestamp()
LOCATION = (60.2, 25.0)
# 6:00 in Helsinki in mid-March.
MARCH = datetime(2026, 3, 15, 4, tzinfo=UTC)
# 2000-01-01 12:00 UTC, from which the year's angle is counted.
J2000 = datetime(2000, 1, 1, 12, tzinfo=UTC).timestamp()


def smooth(values: np.ndarray, delay: float) -> np.ndarray:
    """Exponential lag of hourly values, as a normalised kernel over past hours.

    Before the first hour, the values stood at the first one.
    """
    if not delay:
        return values.copy()
    count = len(values)
    kernel = np.exp(-np.arange(count) / delay)
    padded = np.concatenate([np.full(count, values[0]), values])
    return np.convolve(padded, kernel / kernel.sum())[count : 2 * count]


def heat_pump_cop(temps: np.ndarray) -> np.ndarray:
    """The COP of the heat pump in these tests, rising 0.07 per kelvin."""
    return np.clip(2.6 + 0.07 * temps, 1.5, 4.5)


def heat_pump_house(
    days: int, balance: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Temperatures, the heat pump's COP, and a 300 W/K house's heat output."""
    temps = temperatures(days * 24, seed=7)
    return temps, heat_pump_cop(temps), 0.3 * np.maximum(0, balance - temps)


def hot_water(
    temps: np.ndarray, heat: np.ndarray, cop: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Hot water every six hours, and the electricity with it.

    Hot water needs a higher supply temperature, so its COP is lower.
    """
    water = np.where(local_hours(history(heat, temps)) % 6 == 0, 3.0, 0.2)
    return water, heat / cop + water / (0.7 * cop)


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

    result = learned.forecast(
        NOW, NOW + timedelta(hours=72), Constant(-20.0), None, None, None
    )

    summary = result.summary
    assert summary.thermal == Thermal(
        15.0, 24, learned=True, validated=True, balance_learned=True
    )
    assert summary.immediate_w_per_k is not None
    assert summary.delayed_w_per_k is not None
    assert summary.immediate_w_per_k + summary.delayed_w_per_k == pytest.approx(
        200, abs=15
    )
    # Local days from the first hour after the day's warm-up.
    assert summary.days == 150
    values = list(result.power.values())
    # Only the weather-driven part is heating, and it rises as the house cools.
    assert values[0] < values[-1] == pytest.approx(0.2 * 35, rel=0.1)
    assert result.temperature == -20.0

    # The next day's search keeps a nearly as good previous choice.
    for previous, chosen in (((15.5, 24), (15.5, 24)), ((8.0, 0), (15.0, 24))):
        remember_thermal(
            learned, Thermal(*previous, learned=True, balance_learned=True)
        )
        later = learned.forecast(
            NOW, NOW + timedelta(hours=1), Constant(-20.0), None, None, None
        )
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

    summary = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(-5.0), None, None, None
    ).summary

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
        result = learned.forecast(
            NOW, NOW + timedelta(hours=1), Constant(cold), None, None, None
        )
        truth = 0.15 * (15 - cold) / (2.9 + 0.07 * cold)
        assert first(result.power) == pytest.approx(truth, rel=error)

    summary = result.summary
    assert summary.thermal.balance == pytest.approx(15, abs=0.5)
    assert summary.wind_w_per_k == 0


def test_cold_w_per_k_is_what_the_falling_cop_adds_per_kelvin() -> None:
    hours = 150 * 24
    # Three weeks of spring weather over and over, so however the hours are
    # weighed, each three weeks add the same per kelvin.
    block = temperatures(hours)[-21 * 24 :]
    temps = np.tile(block, 8)[-hours:]
    kelvins = np.maximum(0, 15 - temps)
    # 150 W/K, and 0.5 kW per (10 K)² more for each 10 K beyond the first 10 K.
    extra = 0.5 * kelvins / 10 * np.maximum(0, kelvins / 10 - 1)
    learned = profile(Mode.ELECTRICITY, history(0.15 * kelvins + extra, temps))

    summary = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(-5.0), None, None, None
    ).summary

    assert summary.thermal.balance == 15.0
    # The extra watts per kelvin over three weeks.
    expected = 1000 * float(extra[-len(block) :].sum() / kelvins[-len(block) :].sum())
    assert expected > 10
    assert summary.cold_w_per_k == pytest.approx(expected, rel=0.05)
    assert summary.w_per_k == pytest.approx(150 + expected, rel=0.05)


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
    # Fires reduce heating, so their hours are modeled by external heat rather than
    # obscuring the weather balance point.
    for burning in (evening, evening & weekend):
        fire = np.where(burning, 4.0, 0.0)
        reduced = np.maximum(0, kw - np.where(burning, 1.0, 0.0))
        learned = profile(Mode.ELECTRICITY, history(reduced, temps, fire=fire))

        result = learned.forecast(
            NOW, NOW + timedelta(hours=1), Constant(-5.0), None, None, None
        )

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

    result = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(-5.0), None, None, None
    )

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

    result = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(-5.0), None, None, None
    )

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

    result = learned.forecast(
        NOW, NOW + timedelta(hours=2), Constant(-28.0), None, None, None
    )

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
        end = NOW + timedelta(hours=1)
        return first(learned.forecast(NOW, end, weather, None, None, None).power)

    calm = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(-5.0, 0.0, 0.0), None, None, None
    )
    summary = calm.summary

    assert summary.thermal.balance == pytest.approx(20, abs=0.5)
    assert at(0.0, 0.0) - at(0.6, 0.0) == pytest.approx(1.0, abs=0.1)
    assert at(0.0, 10) - at(0.0, 0.0) == pytest.approx(1.5, abs=0.15)
    # Without clouds in the forecast, the recent sunshine at that time is used.
    assert at(0.6, 0.0) < at(None, 0.0) < at(0.0, 0.0)
    # Without wind, the usual wind of heating weather is.
    assert summary.mean_wind is not None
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

    summary = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(-5.0), None, None, None
    ).summary

    assert summary.mean_wind is not None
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


def sun_vector(times: np.ndarray) -> np.ndarray:
    """Unit vectors towards the sun, east, north, and up, by NOAA's formulas."""
    latitude, longitude = np.radians(LOCATION)
    year = 2 * np.pi * ((times - J2000) / DAY % 365.25) / 365.25
    declination = (
        0.006918
        - 0.399912 * np.cos(year)
        + 0.070257 * np.sin(year)
        - 0.006758 * np.cos(2 * year)
        + 0.000907 * np.sin(2 * year)
        - 0.002697 * np.cos(3 * year)
        + 0.00148 * np.sin(3 * year)
    )
    equation = 229.18 * (
        0.000075
        + 0.001868 * np.cos(year)
        - 0.032077 * np.sin(year)
        - 0.014615 * np.cos(2 * year)
        - 0.040849 * np.sin(2 * year)
    )
    minutes = times % DAY / 60 + equation + 4 * np.degrees(longitude)
    hour = np.radians(minutes / 4 - 180)
    return np.column_stack(
        [
            -np.cos(declination) * np.sin(hour),
            np.sin(declination) * np.cos(latitude)
            - np.cos(declination) * np.sin(latitude) * np.cos(hour),
            np.sin(declination) * np.sin(latitude)
            + np.cos(declination) * np.cos(latitude) * np.cos(hour),
        ]
    )


def wall_sun(clear: np.ndarray, times: np.ndarray, facing: float) -> np.ndarray:
    """Beam on a wall facing a compass direction in degrees, per beam overhead.

    ASHRAE's clear-sky beam for March, times the share of clear sky.
    """
    east, north, up = sun_vector(times).T
    normal = np.radians(facing)
    incidence = np.maximum(0, east * np.sin(normal) + north * np.cos(normal))
    beam = np.exp(0.156 - 0.156 / np.maximum(up, 1e-3))
    return np.where(up > 0, clear * beam * incidence, 0.0)


def west_gain(clear: np.ndarray, times: np.ndarray) -> np.ndarray:
    """kW of sun through west windows, which trees shade below 6–14° elevation."""
    elevation = np.degrees(np.arcsin(np.clip(sun_vector(times)[:, 2], -1, 1)))
    shade = np.clip((elevation - 6) / 8, 0, 1)
    gain: np.ndarray = 1.5 * wall_sun(clear, times, 270) * shade
    return gain


def conducted(gain: np.ndarray, steps: int) -> np.ndarray:
    """Heat through a heavy wall, a mean of steps later: little arrives at once."""
    lags = np.arange(6 * steps) + 0.5
    kernel = lags**2 * np.exp(-3 * lags / steps)
    return np.convolve(gain, kernel / kernel.sum())[: len(gain)]


def march_sun() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.random.Generator
]:
    """150 days to mid-March: temperatures, hour middles, and each day's clear sky.

    Also the sunshine measured on the ground, the kelvins below 18 °C in
    tens, and the generator for further noise.
    """
    hours = 150 * 24
    temps = temperatures(hours, seed=4)
    rows = history(np.zeros(hours), temps, end=MARCH)
    middles = np.array([row.start for row in rows]) + HOUR / 2
    rng = np.random.default_rng(4)
    clear = rng.uniform(0, 1, hours // 24 + 1)[np.arange(hours) // 24]
    sun = clear * np.maximum(0, model.sun_heights(middles, LOCATION))
    return temps, middles, clear, sun, np.maximum(0, 18 - temps) / 10, rng


def sunny_profile(kw: np.ndarray, temps: np.ndarray, sun: np.ndarray) -> HeatingProfile:
    """A profile at the test location that learned hours up to mid-March."""
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, location=LOCATION)
    learned.merge(history(kw, temps, sun=sun, end=MARCH), MARCH, HOUR)
    return learned


def test_sun_through_windows_is_learned_by_direction_and_elevation() -> None:
    temps, middles, clear, sun, degrees, _ = march_sun()
    kw = 2 * degrees - west_gain(clear, middles) * np.minimum(1, degrees / 0.3)
    learned = sunny_profile(kw, temps, sun)

    end = MARCH + timedelta(hours=16)
    sunny = learned.forecast(MARCH, end, Clear(1.0), None, None, None)
    cloudy = learned.forecast(MARCH, end, Clear(0.0), None, None, None).power
    times = list(sunny.power)
    saved = np.array([cloudy[start] - sunny.power[start] for start in times])
    middles = np.array([start.timestamp() for start in times]) + 450
    expected = west_gain(np.ones(len(times)), middles)
    local = np.array([start.astimezone(ZONE).hour for start in times])

    # West windows save nothing in the morning, and follow the afternoon sun
    # until the trees shade it.
    assert np.abs(saved[local < 12]).max() < 0.05
    assert saved.sum() == pytest.approx(expected.sum(), rel=0.1)
    assert np.abs(saved - expected).max() < 0.15 * expected.max()
    shaded = (local >= 17) & (sun_vector(middles)[:, 2] > 0) & (expected == 0)
    assert shaded.any()
    assert saved[shaded].max() < 0.2 * saved.max()
    # Sun through windows warms the rooms at once, so none is released later.
    summary = sunny.summary
    assert summary.thermal.sun_delay == 0
    assert summary.stored_gains == ()


def test_sun_on_a_heavy_dark_wall_saves_heating_hours_later() -> None:
    temps, middles, clear, sun, degrees, rng = march_sun()
    # A dark concrete wall facing south: 2 kW in full sun, 10 hours later.
    stored = conducted(2 * wall_sun(clear, middles, 180), 10)
    noise = rng.normal(0, 0.2, len(temps))
    kw = 2 * degrees - stored * np.minimum(1, degrees / 0.3) + noise
    learned = sunny_profile(kw, temps, sun)

    end = MARCH + timedelta(hours=48)
    sunny = learned.forecast(MARCH, end, Clear(1.0), None, None, None)
    overcast = learned.forecast(MARCH, end, Clear(0.0), None, None, None)
    cloudy = overcast.power
    times = list(sunny.power)
    saved = np.array([cloudy[start] - sunny.power[start] for start in times])
    middles = np.array([start.timestamp() for start in times]) + 450
    expected = conducted(2 * wall_sun(np.ones(len(times)), middles, 180), 40)
    local = np.array([start.astimezone(ZONE).hour for start in times])
    night = (local >= 18) | (local < 6)

    summary = sunny.summary
    assert summary.thermal.sun_delay == pytest.approx(10, abs=3)
    assert summary.stored_gains[2] == max(summary.stored_gains)
    # The model's beam on a wall falls differently with the sun's elevation
    # than this one, which one gain per wall cannot follow over a winter.
    assert saved.sum() == pytest.approx(expected.sum(), rel=0.2)
    # Much of it after sunset, when sun through windows saves nothing.
    assert expected[night].sum() > 0.3 * expected.sum()
    assert saved[night].sum() == pytest.approx(expected[night].sum(), rel=0.25)
    assert np.abs(saved - expected).max() < 0.3 * expected.max()
    # The reported saving adds the release of earlier sun, which an overcast
    # forecast also has; at night all of it comes from the wall. It is never
    # below zero, though sunshine on the ground may add a little heating.
    reported = np.array([sunny.solar[start] for start in times])
    saving = reported > 0
    assert saving.mean() > 0.9
    assert reported.min() >= 0
    solar = np.array([sunny.solar[start] - overcast.solar[start] for start in times])
    assert solar[saving] == pytest.approx(saved[saving], abs=1e-9)
    released = np.array([sunny.stored_solar[start] for start in times])
    # At 18:00 in March the sun is still up.
    dark = (local >= 19) | (local < 6)
    assert released[dark] == pytest.approx(reported[dark])
    assert released.sum() > 0.5 * reported.sum()
    # Learned quarters of the last day report what the sun saved in them.
    past = [kw for start, kw in sunny.solar.items() if start < MARCH]
    assert len(past) >= 96
    assert min(past) >= 0 < max(past)

    # The next day's search keeps a nearly as good previous sun delay only.
    thermal = summary.thermal
    for previous, kept in ((thermal.sun_delay + 1, True), (48, False)):
        remember_thermal(
            learned, Thermal(thermal.balance, thermal.delay, previous, learned=True)
        )
        forecast = learned.forecast(MARCH, end, Clear(1.0), None, None, None)
        later = forecast.summary.thermal
        assert (later.sun_delay == previous) is kept
        assert later.sun_delay == pytest.approx(10, abs=3)


def test_stored_sun_heat_arrives_hours_later() -> None:
    starts = np.arange(96, dtype=np.float64) * HOUR
    sunshine = np.zeros((96, 1))
    sunshine[48] = 1.0

    released = solar._released(starts, sunshine, 12, HOUR)[:, 0]

    # Little at once, most around half the mean delay (continuous Erlang-2 mode = 6 h),
    # and all of it in the end.
    assert released[48] < 0.05
    assert np.argmax(released[48:]) == 6
    assert released[48:].sum() == pytest.approx(1, abs=0.01)
    # Hourly and quarter-hourly continuous-CDF kernels share the same mean lag.
    k_h, _ = solar._kernel(12, HOUR, 2, 200)
    k_q, _ = solar._kernel(12, HOUR / 4, 2, 800)
    mean_h = float(np.arange(len(k_h)) @ k_h)
    mean_q = float(np.arange(len(k_q)) @ k_q) / 4.0
    assert mean_h == pytest.approx(mean_q, abs=0.1)
    # The first hours need earlier ones, and hours without sunshine are bridged.
    assert np.isnan(released[0])
    sunshine[60:66] = np.nan
    assert np.isfinite(solar._released(starts, sunshine, 12, HOUR)[48:]).all()
    assert solar._released(starts[:0], sunshine[:0], 12, HOUR).shape == (0, 1)
    # Without a delay, nothing is released later.
    instant = solar._released(starts, np.ones((96, 2)), 0, HOUR)
    assert instant.shape == (96, 2)
    assert not instant.any()


def test_sun_position_follows_the_seasons_and_the_day() -> None:
    times = [
        datetime(2026, 6, 21, 10, 20, tzinfo=UTC).timestamp(),
        datetime(2026, 12, 21, 10, 20, tzinfo=UTC).timestamp(),
        datetime(2026, 12, 21, 22, 20, tzinfo=UTC).timestamp(),
        datetime(2026, 12, 21, 8, 0, tzinfo=UTC).timestamp(),
        datetime(2026, 12, 21, 12, 30, tzinfo=UTC).timestamp(),
    ]
    height, azimuth = solar._sun_position(np.array(times), LOCATION)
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
    shape = -1, len(solar.SOLAR_FACADES), len(solar.SOLAR_ELEVATIONS)
    sun = height, azimuth
    windows = solar._windows(solar._walls(sunshine, sun), sun).reshape(shape)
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
    assert windows[1, 1, [0, *range(3, len(solar.SOLAR_ELEVATIONS))]].sum() == 0
    assert windows[1, 1, 1] > windows[1, 1, 2] > 0
    assert not solar._windows(solar._walls(np.array([0.5]), None), None).any()


def test_heat_pump_forecast_divides_heat_by_the_learned_cop() -> None:
    temps, cop, heat = heat_pump_house(150, 16)
    learned = profile(Mode.HEAT, history(heat / cop + 0.01, temps, heat=heat))

    result = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(-7.0), None, None, None
    )

    summary = result.summary
    assert summary.cop is not None
    assert summary.water_cop is None
    assert summary.immediate_w_per_k == pytest.approx(300, abs=20)
    assert summary.cop.at(-7) == pytest.approx(2.6 - 0.49, abs=0.15)
    assert summary.cop.at(2) == pytest.approx(2.74, abs=0.15)
    assert summary.cop.at(-80) == 1
    assert first(result.heat) == pytest.approx(0.3 * 23, rel=0.05)
    # 6.9 kW of heat at the true COP of 2.11.
    assert first(result.power) == pytest.approx(0.3 * 23 / 2.11, rel=0.02)


def test_heat_pump_separates_the_hot_water_cop() -> None:
    temps, cop, heat = heat_pump_house(150, 16)
    water, electricity = hot_water(temps, heat, cop)
    learned = profile(Mode.HEAT, history(electricity, temps, heat=heat, water=water))

    summary = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(-7.0), None, None, None
    ).summary

    assert summary.cop is not None and summary.water_cop is not None
    assert summary.cop.at(-7) == pytest.approx(2.11, abs=0.05)
    assert summary.water_cop.at(-7) == pytest.approx(0.7 * 2.11, abs=0.1)


@pytest.mark.parametrize(
    ("steady", "days", "learned"),
    [(False, 21, True), (True, 21, False), (False, 10, False)],
)
def test_heat_loss_is_learned_after_two_weeks_of_varied_weather(
    steady: bool, days: int, learned: bool
) -> None:
    hours = days * 24
    rng = np.random.default_rng(5)
    temps = 3 + rng.normal(0, 0.2, hours) if steady else temperatures(hours, seed=5)
    heat = 0.15 * np.maximum(0, 15 - temps) + rng.normal(0, 0.2, hours)
    rows = history(heat / 3, temps, heat=heat)

    summary = (
        profile(Mode.HEAT, rows)
        .forecast(NOW, NOW + timedelta(hours=1), Constant(0.0), None, None, None)
        .summary
    )

    assert summary.w_per_k is not None and summary.w_per_k_error is not None
    assert summary.w_per_k_learned is learned
    if learned:
        assert summary.w_per_k == pytest.approx(150, rel=0.1)
        assert summary.w_per_k_error < 10


def test_cop_leaves_out_hours_before_the_hot_water_meter() -> None:
    temps, cop, heat = heat_pump_house(60, 16)
    water, electricity = hot_water(temps, heat, cop)
    # The hot water meter was added ten days ago.
    hours = len(temps)
    metered = np.where(np.arange(hours) >= hours - 10 * 24, water, np.nan)

    space, _ = _cop_curves(
        _array(history(electricity, temps, heat=heat, water=metered)), STAMP
    )

    assert space is not None
    middle = float(np.median(temps[-10 * 24 :]))
    assert space.at(middle) == pytest.approx(2.6 + 0.07 * middle, abs=0.05)


def test_heat_pump_forecasts_heat_while_its_power_waits_for_a_cop() -> None:
    temps = np.full(48, 0.0)
    # A COP of 400 is no heat pump's, so the meters say nothing about it.
    learned = profile(
        Mode.HEAT, history(np.full(48, 0.01), temps, heat=np.full(48, 4.0))
    )

    result = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(0.0), None, None, None
    )

    assert result.power == {}
    assert result.summary.cop is None
    assert list(result.heat.values()) == pytest.approx([4.0] * 4)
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

    result = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(0.0), None, None, None
    )

    assert result.summary.thermal == Thermal()


def test_short_history_uses_defaults_and_household_waits_for_a_response() -> None:
    temps = np.linspace(-5, 5, 6)
    learned = profile(Mode.HOUSEHOLD, history(np.full(6, 2.0), temps))

    result = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(0.0), None, None, None
    )

    assert result.power == {}
    assert result.summary.thermal == Thermal()
    assert result.summary.immediate_w_per_k is None


type Tables = tuple[list[Row], list[Row]]


@pytest.fixture(scope="module")
def mild_rows() -> Tables:
    """The hours and quarters of a month of heating without external heat."""
    temps = temperatures(30 * 24)
    learned = profile(Mode.ELECTRICITY, history(0.2 * np.maximum(0, 17 - temps), temps))
    return learned.hours, learned.quarters


@pytest.fixture
def mild_house(mild_rows: Tables) -> HeatingProfile:
    """A profile of its own that learned the month, as profiles cache fits."""
    return HeatingProfile(ZONE, Mode.ELECTRICITY, *mild_rows)


class Ending(Constant):
    """Constant weather for the next ten hours, and none after."""

    def __call__(self, at: datetime) -> Weather:
        if at < NOW + timedelta(hours=10):
            return self.weather
        return Constant(None).weather


def test_forecast_ends_with_the_weather_forecast(mild_house: HeatingProfile) -> None:
    result = mild_house.forecast(
        NOW, NOW + timedelta(days=2), Ending(-3.0), 0.0, None, None
    )

    assert len(result.power) == 40
    # External heat needs no weather, so it is forecast to the end.
    assert len(result.external) == 192


def test_external_heat_the_history_never_had_leaves_heating_alone(
    mild_house: HeatingProfile,
) -> None:
    end = NOW + timedelta(days=2)

    idle = mild_house.forecast(NOW, end, Ending(-3.0), 0.0, None, None)
    burning = mild_house.forecast(NOW, end, Ending(-3.0), 6.0, None, None)

    # The forecast starts from the current reading and runs to the end.
    assert burning.external[NOW] == 6.0
    assert len(burning.external) == 192
    assert burning.heater is not None
    assert idle.power == burning.power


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

    idle = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(0.0), 0.0, None, None
    )
    burning = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(0.0), 4.0, None, None
    )

    assert idle.power[NOW] == pytest.approx(2.0, abs=0.05)
    assert burning.power[NOW] == pytest.approx(1.0, abs=0.15)


def test_fits_are_reused_until_the_quarter_or_history_changes(monkeypatch) -> None:
    hours = 20 * 24
    temps = temperatures(hours)
    learned = profile(Mode.ELECTRICITY, history(0.2 * np.maximum(0, 17 - temps), temps))
    calls = {"_fit": 0, "_search": 0}

    def counted(name: str) -> Callable[..., object]:
        method = getattr(HeatingProfile, name)

        def call(*args: object, **kwargs: object) -> object:
            calls[name] += 1
            return method(*args, **kwargs)

        return call

    for name in calls:
        monkeypatch.setattr(HeatingProfile, name, counted(name))
    weather = Constant(0.0)
    hour = timedelta(hours=1)
    later = NOW + timedelta(minutes=5)
    next_quarter = NOW + timedelta(minutes=15)
    next_day = NOW + timedelta(days=1)

    learned.snapshot().forecast(NOW, NOW + hour, weather, None, None, None)
    learned.snapshot().forecast(later, later + hour, weather, None, None, None)
    assert calls == {"_fit": 1, "_search": 1}

    learned.add(Row(STAMP, 1.0, 0.0))
    learned.forecast(next_quarter, NOW + hour, weather, None, None, None)
    assert calls == {"_fit": 2, "_search": 1}

    # Older history means a new search, the same day.
    assert learned.merge([Row(STAMP - 400 * DAY, 1.0, 0.0)], NOW, HOUR) == 1
    learned.forecast(next_quarter, NOW + hour, weather, None, None, None)
    assert calls["_search"] == 2

    learned.forecast(next_day, next_day + hour, weather, None, None, None)
    assert calls["_search"] == 3


def test_history_arrays_are_built_once_per_quarter_and_history(monkeypatch) -> None:
    hours = [Row(STAMP - 100 * DAY, 1.0, -20.0, heat=3.0)]
    quarters = [Row(STAMP - (8 - i) * 900, 1.0, -5.0, heat=3.0) for i in range(8)]
    learned = HeatingProfile(ZONE, Mode.HEAT, hours, quarters)
    built: list[int] = []
    array = history_mod._array

    def counted(rows: list[Row]) -> np.ndarray:
        built.append(len(rows))
        return array(rows)

    monkeypatch.setattr(history_mod, "_array", counted)
    weather = Constant(-5.0)
    end = NOW + timedelta(hours=2)

    def refresh(at: datetime) -> tuple[object, ...]:
        """What the coordinator reads from a snapshot of the profile."""
        snapshot = learned.snapshot()
        forecast = snapshot.forecast(at, end, weather, None, None, None)
        return (
            forecast.heat,
            snapshot.coldest(at, -np.inf),
            snapshot.coverage(at),
            snapshot.measured_cop(at, (1,)),
        )

    first = refresh(NOW)
    # The stored hours and the quarters, once for every reader and snapshot.
    assert built == [1, 8]
    assert refresh(NOW + timedelta(minutes=5)) == first
    assert built == [1, 8]
    # Snapshots share them across threads, so they are read-only.
    for shared in learned._history(STAMP):
        assert not shared.flags.writeable
        with pytest.raises(ValueError):
            shared[0, 1] = 0.0

    # Adding a quarter updates the cached quarter array incrementally without
    # re-unpacking all stored quarters or hours.
    learned.add(Row(STAMP, 1.0, -5.0, heat=9.0))
    later = refresh(NOW + timedelta(minutes=15))
    assert built == [1, 8]
    assert later[3] == {1: pytest.approx(8.25 / 2.25)}
    # Updating stored hours via merge invalidates and rebuilds only the hours cache.
    assert learned.merge([Row(STAMP - 101 * DAY, 1.0, -20.0, heat=3.0)], NOW, HOUR) == 1
    refresh(NOW + timedelta(minutes=15))
    assert built == [1, 8, 2, 9]


def test_partial_hour_quarter_reuses_cached_hourly_fit(monkeypatch) -> None:
    temps = temperatures(20 * 24)
    learned = profile(Mode.ELECTRICITY, history(0.2 * np.maximum(0, 17 - temps), temps))
    hourly_calls = 0
    orig = HeatingProfile._fit_hourly

    def counted(self: HeatingProfile, *args, **kwargs):
        nonlocal hourly_calls
        hourly_calls += 1
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(HeatingProfile, "_fit_hourly", counted)
    weather = Constant(0.0)
    # Initial fit at 12:00 caches hourly fit for hour 12.
    learned.forecast(NOW, NOW + timedelta(hours=1), weather, None, None, None)
    assert hourly_calls == 1
    # Adding 1st and 2nd quarters of hour 12 does not change hourly aggregates.
    learned.add(Row(STAMP, 1.0, 0.0))
    learned.forecast(
        NOW + timedelta(minutes=15), NOW + timedelta(hours=1), weather, None, None, None
    )
    learned.add(Row(STAMP + 900, 1.0, 0.0))
    learned.forecast(
        NOW + timedelta(minutes=30), NOW + timedelta(hours=1), weather, None, None, None
    )
    # Both partial quarters hit the hourly fit cache inside _fit_hourly.
    assert learned._fits.hourly is not None
    # Adding the 3rd quarter completes the hour and bumps _hourly_revision.
    rev_before = learned._hourly_revision
    learned.add(Row(STAMP + 1800, 1.0, 0.0))
    assert learned._hourly_revision != rev_before


def test_quarters_waiting_to_become_hours_are_learned() -> None:
    # Until the next prune, the hours from eight weeks ago are still quarters,
    # however long nothing is learned.
    old = STAMP - 56 * DAY
    quarters = [Row(old + i * 900, 1.0, 0.0) for i in range(12)]
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, quarters=quarters)

    for minutes in (45, 75, 135, 195):
        now = NOW + timedelta(minutes=minutes)
        assert learned.coverage(now)["electricity"] == 3
    assert learned.prune(now)
    assert len(learned.hours) == 3
    assert learned.coverage(now)["electricity"] == 3


def test_prune_averages_old_quarters_into_hours_and_expires_rows() -> None:
    old = STAMP - 9 * 7 * DAY
    quarters = [
        # A complete hour, with one fire reading and a missing temperature.
        Row(old, 1.0, 1.0),
        Row(old + 900, 2.0, 2.0, fire=0.5),
        Row(old + 1800, 3.0, None),
        Row(old + 2700, 4.001, 3.1),
        # Two quarters are not enough for an hour.
        Row(old + HOUR, 1.0, 0.0),
        Row(old + HOUR + 900, 1.0, 0.0),
        Row(STAMP - 900, 5.0),
        Row(STAMP + 900, 5.0),
    ]
    hours = [Row(STAMP - 800 * DAY, 1.0), Row(old - HOUR, 1.0)]
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, hours, quarters)

    assert learned.prune(NOW)
    # Its means of 2.50025 kW and 2.033 °C are stored as precisely as quarters.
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

    assert learned.merge(statistics, NOW, HOUR) == 3
    assert learned.hours == [Row(old, 1.0, -4.0, fire=1.0)]
    assert learned.quarters == [
        *(Row(recent + i * 900, 2.0, -3.0, fire=0.0) for i in range(4)),
        *(Row(recent + HOUR + i * 900, 3.0, -2.0) for i in range(4)),
    ]
    assert learned.merge(statistics, NOW, HOUR) == 0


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
    cop = np.where(temps < -20, 2.0, heat_pump_cop(temps))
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
    temps, cop, heat = heat_pump_house(150, 13)
    # A higher heating curve lowered the COP by 0.4 for the last two weeks.
    hours = len(temps)
    recent = np.arange(hours) >= hours - 14 * 24
    cop = cop - np.where(recent, 0.4, 0.0)
    space, _ = _cop_curves(_array(history(heat / cop, temps, heat=heat)), STAMP)

    assert space is not None
    typical = float(np.median(temps[recent]))
    assert space.at(typical) == pytest.approx(2.6 + 0.07 * typical - 0.4, abs=0.1)


def test_smoothing_restarts_after_gaps_and_continues_into_the_forecast() -> None:
    starts = np.array([0.0, HOUR, 2 * HOUR, 6 * HOUR, 31 * HOUR])
    temps = np.array([0.0, 10.0, np.nan, 20.0, 5.0])
    values, since = _smooth(starts, temps, 2), model._since(starts, temps)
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
    assert since[2] == 0.0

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


def test_quarter_rows_fill_only_their_own_quarter_in_the_window() -> None:
    learned = HeatingProfile(
        ZONE, Mode.ELECTRICITY, quarters=[Row(STAMP - 1800, 1.0, 0.0)]
    )
    rows = [
        # A measured quarter keeps its values and gains the missing ones.
        Row(STAMP - 1800, 5.0, 3.0, 0.2),
        Row(STAMP - 900, 2.0, 1.0),
        # Older quarters are not averaged into hours.
        Row(STAMP - 60 * DAY, 2.0, 1.0),
    ]

    assert learned.merge(rows, NOW, 900) == 2
    assert learned.quarters == [
        Row(STAMP - 1800, 1.0, 0.0, 0.2),
        Row(STAMP - 900, 2.0, 1.0),
    ]
    assert learned.hours == []


def test_coverage_counts_hours_with_each_input_and_external_heat() -> None:
    temps = np.zeros(48)
    fire = np.zeros(48)
    fire[10:12] = 2.0
    fire[30] = 2.0
    heat = np.full(48, 3.0)
    heat[:6] = np.nan
    # The heat pump stood idle in one hour while external heat was on.
    heat[10] = 0.0
    learned = profile(Mode.HEAT, history(np.ones(48), temps, fire=fire, heat=heat))

    assert learned.coverage(NOW) == {
        "electricity": 48,
        "heat_output": 42,
        "temperature": 48,
        "complete": 42,
        # That hour and the two after, while heating recovered.
        "external_heat": 3,
    }
    # Household power cannot tell when heating stood idle.
    household = profile(Mode.HOUSEHOLD, history(heat, temps, fire=fire))
    assert household.coverage(NOW)["external_heat"] == 0


FIRED_END = NOW + timedelta(hours=12)
OFF = FiringPlan(FireplacePlan.OFF)


@pytest.fixture(scope="module")
def fireplace_rows() -> Tables:
    """The hours and quarters of a heat pump house fired every third evening."""
    hours = 150 * 24
    temps = temperatures(hours, seed=7)
    rows = history(np.zeros(hours), temps)
    # The reading peaks after four hours and fades.
    fired = (local_hours(rows) == 18) & (np.arange(hours) // 24 % 3 == 0)
    lags = np.arange(120)
    kernel = 4.0 * np.where(lags < 4, lags / 4, np.exp(-(lags - 4) / 15))
    reading = np.convolve(fired.astype(float), kernel)[:hours] + 0.1
    # The room gets 80% of the reading above its cold 0.1 kW, six hours later.
    room = 0.8 * smooth(reading - 0.1, 6)
    noise = 1 + 0.1 * np.random.default_rng(4).normal(size=hours)
    heat = np.maximum(0, 0.2 * np.maximum(0, 15 - temps) - room) * noise
    learned = profile(Mode.HEAT, history(heat / 3, temps, fire=reading, heat=heat))
    return learned.hours, learned.quarters


@pytest.fixture
def fireplace(fireplace_rows: Tables) -> HeatingProfile:
    """A profile of its own that learned the house, as profiles cache fits."""
    return HeatingProfile(ZONE, Mode.HEAT, *fireplace_rows)


@pytest.fixture(scope="module")
def unfired(fireplace_rows: Tables) -> HeatingForecast:
    """The house's forecast with its heater cold and no firing planned."""
    learned = HeatingProfile(ZONE, Mode.HEAT, *fireplace_rows)
    return learned.forecast(NOW, FIRED_END, Constant(-5.0), 0.1, None, OFF)


def test_heater_heat_counts_in_the_house_fit_with_its_lag(
    unfired: HeatingForecast,
) -> None:
    summary = unfired.summary
    assert summary.thermal.fire_delay == pytest.approx(6, abs=2)
    assert sum(summary.fire_gains) == pytest.approx(0.8, abs=0.1)
    assert summary.immediate_w_per_k is not None
    assert summary.immediate_w_per_k + (summary.delayed_w_per_k or 0) == pytest.approx(
        200, abs=15
    )


def test_design_load_is_the_houses_own_without_the_heater(
    fireplace: HeatingProfile,
) -> None:
    result = fireplace.forecast(NOW, FIRED_END, Constant(-5.0), 0.1, -30.0, OFF)

    assert result.design is not None
    assert result.design.kw == pytest.approx(0.2 * 45, rel=0.05)


def test_a_firing_saves_heating_as_its_heat_arrives(
    fireplace: HeatingProfile, unfired: HeatingForecast
) -> None:
    cold = unfired
    # A sudden 3 kW is a firing.
    warm = fireplace.forecast(NOW, FIRED_END, Constant(-5.0), 3.0, None, OFF)

    saved = np.array([cold.heat[at] - warm.heat[at] for at in cold.heat])
    extra = np.array([warm.external[at] - cold.external[at] for at in cold.heat])
    lag = 4 * cold.summary.thermal.fire_delay
    arrived = 0.8 * smooth(np.concatenate([np.zeros(10 * lag), extra]), lag)
    assert saved[0] < saved[-1]
    assert saved.sum() == pytest.approx(arrived[10 * lag :].sum(), rel=0.15)


def test_next_search_keeps_a_nearly_as_good_heater_lag(
    fireplace: HeatingProfile, unfired: HeatingForecast
) -> None:
    thermal = unfired.summary.thermal
    lag = thermal.fire_delay + 1
    remember_thermal(fireplace, replace(thermal, fire_delay=lag))

    later = fireplace.forecast(NOW, FIRED_END, Constant(-5.0), 0.1, None, OFF)

    assert later.summary.thermal.fire_delay == lag


def test_power_range_spans_a_firing_that_may_or_may_not_come(
    fireplace: HeatingProfile,
) -> None:
    habit = fireplace.forecast(
        NOW, NOW + timedelta(hours=48), Constant(-5.0), 0.1, None, None
    )
    at, (low, high) = max(
        habit.power_range.items(), key=lambda item: item[1][1] - item[1][0]
    )
    assert low < habit.power[at] < high
    assert high - low > 0.1
    rows = forecast_rows(habit.power, ZONE, ((0.0, 0.0, 0.5),), None, habit.power_range)
    row = rows[list(habit.power).index(at)]
    # In W, rounded to 0.1 W.
    assert (row["p10"], row["p90"]) == pytest.approx(
        (1000 * low, 1000 * high), abs=0.05
    )


@pytest.mark.parametrize(
    ("lags", "level"),
    list(product(product((0, 24), (0, 12), (0, 6)), (False, True))),
)
def test_normal_equations_match_the_design(
    lags: tuple[int, int, int], level: bool
) -> None:
    rng = np.random.default_rng(3)
    count = 300
    hours = np.column_stack(
        [
            STAMP - HOUR * np.arange(count)[::-1],
            rng.random(count),
            rng.normal(5, 8, count),
            rng.random(count),
            5 * rng.random(count),
            3 * rng.random(count),
            rng.random(count),
            np.zeros(count),
        ]
    )
    smoothed = {24: rng.normal(5, 4, count)}
    released = {12: rng.random((count, len(model.SOLAR_SURFACES)))}
    lagged = {6: 2 * rng.random(count)}
    sun = solar._sun_position(hours[:, 0], LOCATION)
    problem = regression._Problem(
        groups=rng.integers(0, 5, count),
        weights=rng.random(count),
        hours=hours,
        target=1,
        smooth=smoothed.__getitem__,
        released=released.__getitem__,
        lagged=lagged.__getitem__,
        sun=sun,
        walls=solar._walls(hours[:, 3], sun),
        curved=True,
        level=level,
    )

    gram, moments = problem._normal(15.0, *lags)

    design = problem._full_design(15.0, *lags)
    target = (
        np.append(problem._target0, problem._target_level)
        if level
        else problem._target0
    )
    assert gram == pytest.approx(design.T @ design)
    assert moments == pytest.approx(design.T @ target)
    # Explicit level= override works identically when coefficients are supplied.
    fitted_alt = problem.fit(15.0, *lags, level=not level)
    design_alt = problem._full_design(15.0, *lags, level=not level)
    target_alt = (
        np.append(problem._target0, problem._target_level)
        if not level
        else problem._target0
    )
    assert problem.error(15.0, *lags, fitted_alt, level=not level) == pytest.approx(
        float(np.sum((target_alt - design_alt @ fitted_alt) ** 2))
    )
    days = (hours[:, 0] // DAY).astype(np.int64)
    ordered_days = days if problem._order is None else days[problem._order]
    fitted = problem.fit(15.0, *lags)
    combination = np.where((design != 0).any(axis=0), 1.0, 0.0)
    error = problem.deviation(15.0, *lags, fitted, combination, days)
    # The sandwich of the days' summed scores within the inverse products of
    # the columns used. A level is no hour, so it adds to the products only.
    used = fitted != 0
    inputs = design[:, used]
    residuals = target - design @ fitted
    scores = np.array(
        [
            inputs[:count][ordered_days == day].T
            @ residuals[:count][ordered_days == day]
            for day in np.unique(ordered_days)
        ]
    )
    bread = np.linalg.pinv(inputs.T @ inputs)
    covariance = bread @ scores.T @ scores @ bread * len(scores) / (len(scores) - 1)
    assert error == pytest.approx(
        np.sqrt(combination[used] @ covariance @ combination[used])
    )


@pytest.mark.parametrize(("days", "learned"), [(7, False), (9, True)])
def test_balance_point_and_delay_wait_for_a_week_after_a_days_warm_up(
    days: int, learned: bool
) -> None:
    hours = days * 24
    temps = temperatures(hours, seed=5) + 4
    felt = 0.6 * temps + 0.4 * smooth(temps, 24)
    history_rows = history(0.25 * np.maximum(0, 15 - felt), temps)

    result = profile(Mode.ELECTRICITY, history_rows).forecast(
        NOW, NOW + timedelta(hours=1), Constant(0.0), None, None, None
    )

    thermal = result.summary.thermal
    assert thermal.learned is learned
    assert not thermal.validated
    if learned:
        # Nine days place the 24-hour delay only roughly: more days move it
        # between 16 and 33 hours before it settles.
        assert 12 <= thermal.delay <= 36


@pytest.mark.parametrize("mode", [Mode.HEAT, Mode.ELECTRICITY])
def test_design_load_is_a_sunless_day_at_the_design_temperature(mode: Mode) -> None:
    # 300 W/K from a 15 °C balance point, at a COP of 2.5.
    temps, _, heat = heat_pump_house(150, 15)
    rows = history(heat / 2.5, temps, heat=heat if mode is Mode.HEAT else None)
    learned = profile(mode, rows)
    end = NOW + timedelta(hours=1)

    design = learned.forecast(NOW, end, Constant(-5.0), None, -30.0, None).design

    assert design is not None
    assert design.temperature == -30.0
    # Colder than the history saw, heating continues along its line.
    assert min(temps) > -25
    expected = 0.3 * 45 if mode is Mode.HEAT else 0.3 * 45 / 2.5
    assert design.kw == pytest.approx(expected, rel=0.05)
    # Heating has no routine, so no quarter of the day needs more.
    assert design.peak == pytest.approx(design.kw, rel=0.05)
    if mode is Mode.HEAT:
        assert design.cop == pytest.approx(2.5, abs=0.05)
    else:
        assert design.power is None
    assert learned.forecast(NOW, end, Constant(-5.0), None, None, None).design is None


def test_coldest_hour_is_a_steady_hourly_mean_since_a_time() -> None:
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY)
    # An old cold hour, and one no sensor could have measured.
    learned.merge(
        [Row(STAMP - 101 * DAY, 1.0, -80.0), Row(STAMP - 100 * DAY, 1.0, -25.0)],
        NOW,
        HOUR,
    )
    start = STAMP - 4 * HOUR
    quarters = [-10, -10.5, -10, -10, -11, -11, -11, -11.5, -9, -40, -9, -9]
    # Two quarters are not an hour.
    quarters += [-30, -30]
    for i, temperature in enumerate(quarters):
        learned.add(Row(start + i * 900, 1.0, temperature))

    assert learned.coldest(NOW, -np.inf) == (-25.0, STAMP - 100 * DAY)
    # A faulty reading spoils the last full hour, so the one before is coldest.
    assert learned.coldest(NOW, start) == (-11.125, start + HOUR)
    assert learned.coldest(NOW, STAMP) is None


def test_measured_cop_counts_hot_water_once_it_is_metered() -> None:
    learned = HeatingProfile(ZONE, Mode.HEAT)
    learned.merge([Row(STAMP - 100 * DAY, 1.0, 0.0, heat=2.0, water=0.0)], NOW, HOUR)
    for i in range(8):
        learned.add(Row(STAMP - (8 - i) * 900, 1.0, 0.0, heat=2.5, water=0.5))
    # Without hot water, an hour of a meter that has it is left out.
    learned.merge([Row(STAMP - 99 * DAY, 1.0, 0.0, heat=9.0)], NOW, HOUR)

    cops = learned.measured_cop(NOW, (1, 365))

    assert cops[1] == pytest.approx(3.0)
    # 1 kWh at a COP of 2 and 2 kWh at 3.
    assert cops[365] == pytest.approx(8 / 3)
    assert HeatingProfile(ZONE, Mode.HEAT).measured_cop(NOW, (1,)) == {1: None}


def test_local_slots_workdays_and_days_follow_daylight_saving() -> None:
    def utc(month: int, day: int, hour: int, minute: int = 0) -> float:
        return datetime(2026, month, day, hour, minute, tzinfo=UTC).timestamp()

    starts = [
        # Summer time ends at 04:00 on Sunday, 25 October 2026.
        utc(10, 25, 0, 45),
        utc(10, 25, 1),
        utc(10, 25, 21, 45),
        utc(10, 25, 22),
        # A Friday ends, and summer time starts at 03:00 on Sunday, 29 March.
        utc(3, 27, 21, 45),
        utc(3, 27, 22),
        utc(3, 29, 0, 45),
        utc(3, 29, 1),
        utc(3, 29, 21),
    ]

    slots, workdays = model._calendar(starts, ZONE)

    # 03:45, 03:00 again, 23:45, and Monday's 00:00; 23:45 on Friday,
    # Saturday's 00:00, 02:45, 04:00, and Monday's 00:00.
    assert slots.tolist() == [15, 12, 95, 0, 95, 0, 11, 16, 0]
    assert workdays.tolist() == [
        *(False, False, False, True),
        *(True, False, False, False, True),
    ]
    # Those Sundays last 25 and 23 hours.
    autumn = utc(10, 24, 21) + HOUR * np.arange(27, dtype=np.float64)
    spring = utc(3, 28, 22) + HOUR * np.arange(25, dtype=np.float64)
    for hours, length in ((autumn, 25), (spring, 23)):
        days = model._local_days(hours, ZONE)
        assert np.count_nonzero(days == days[0]) == length
    # 5:45 ahead, the hour from 23:45 falls mostly on the next day.
    kathmandu = model._local_days(
        np.array([utc(1, 19, 18)]), ZoneInfo("Asia/Kathmandu")
    )
    assert kathmandu.tolist() == [date(2026, 1, 20).toordinal()]


def test_errors_below_a_tiny_share_of_the_target_tie() -> None:
    count = 2000
    starts = STAMP - HOUR * np.arange(count, dtype=np.float64)[::-1]
    temps = np.random.default_rng(3).normal(5, 8, count)
    zeros = np.zeros(count)
    # Without sun or fire delays, nothing is released.
    unreleased: dict[int, NDArray[np.float64]] = {}
    hours = np.column_stack(
        [starts, 0.2 * np.maximum(0, 15 - temps), temps, *[zeros] * 5]
    )
    smoothed = {delay: _smooth(starts, temps, delay) for delay in (6, 24)}
    problem = regression._Problem(
        groups=np.zeros(count, dtype=np.int64),
        weights=np.ones(count),
        hours=hours,
        target=1,
        smooth=smoothed.__getitem__,
        released=unreleased.__getitem__,
        lagged=unreleased.__getitem__,
        sun=None,
        walls=np.zeros((count, len(solar.SOLAR_FACADES))),
        curved=False,
    )

    errors = {(15.0, delay): problem.error(15.0, delay, 0, 0) for delay in (6, 24)}
    errors[16.0, 0] = problem.error(16.0, 0, 0, 0)

    # The ridge leaves these perfect fits errors near zero, and rounding can
    # leave them below it; their differences are noise. All below a tiny
    # share of the target's squares count as that share, so they tie and the
    # shorter delay wins, though the longer one's own error is lower.
    floor = regression._EXACT * problem._target_sq
    own = {
        delay: problem.error(15.0, delay, 0, 0, problem.fit(15.0, delay, 0, 0))
        for delay in (6, 24)
    }
    assert 0 < own[24] < own[6] / (1 + regression._THERMAL_TIE) < floor
    assert [errors[15.0, delay] for delay in (6, 24)] == [floor] * 2
    assert errors[16.0, 0] > 1e6 * floor
    assert regression._tied_best(errors) == (15.0, 6)
    # Within a share of the floor still ties, and the default wins.
    tie = regression._THERMAL_TIE
    within = {(15.0, 0): floor, (18.0, 0): (1 + tie / 2) * floor}
    beyond = {(15.0, 0): floor, (18.0, 0): (1 + 2 * tie) * floor}
    assert regression._tied_best(within) == (18.0, 0)
    assert regression._tied_best(beyond) == (15.0, 0)


def test_range_needs_two_scenarios() -> None:
    values = np.array([[1.0, 5.0], [2.0, 4.0]])

    span = model._span(values, np.array([0.5, 0.5]))

    assert span is not None
    assert span.tolist() == [[1.0, 4.0], [2.0, 5.0]]
    assert model._span(values[:1], np.array([1.0])) is None


def test_cop_is_unknown_at_an_unknown_temperature() -> None:
    curve = CopCurve(((0.0, 3.0), (10.0, 4.0)), 0.1)

    assert np.isnan(curve.at(float("nan")))
    assert curve.at(5.0) == pytest.approx(3.5)


def test_merge_leaves_out_rows_prune_would_drop() -> None:
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY)
    rows = [
        # The current hour fills its quarters up to now, the next one nothing.
        Row(STAMP, 2.0, 1.0),
        Row(STAMP + HOUR, 3.0, 1.0),
        # Older than the history keeps.
        Row(STAMP - 800 * DAY, 1.0, 0.0),
    ]

    assert learned.merge(rows, NOW, HOUR) == 1
    assert learned.quarters == [Row(STAMP, 2.0, 1.0)]
    assert learned.hours == []
    assert not learned.prune(NOW)


def test_quarters_after_the_last_smoothed_hour_continue_its_smoothing() -> None:
    starts = np.array([0.5, 1, 1.25, 1.5, 3, 3.25, 4.5, 5, 30]) * HOUR
    temperature = np.array([7.0, 10.0, 12.0, np.nan, 6.0, np.nan, 20.0, np.nan, 4.0])

    smoothed = model._quarter_smooth(starts, temperature, {0: 0.0, 4 * HOUR: 8.0}, 2)

    # Hours without a smoothed value move towards the mean of their known
    # quarters, and an hour without quarters towards that of the hour
    # continued; every quarter of an hour gets the same. An hour without a
    # known temperature has none, and over a day on, smoothing restarts.
    keep = np.exp(-0.5)
    first = 11 * (1 - keep)
    third = 6 + (6 + (first - 6) * keep - 6) * keep
    expected = [0.0, *[first] * 3, third, third, 8.0, np.nan, 4.0]
    assert smoothed.tolist() == pytest.approx(expected, nan_ok=True)
    # Without a delay, an hour is its mean.
    instant = model._quarter_smooth(starts, temperature, {0: 7.0, 4 * HOUR: 20.0}, 0)
    assert instant.tolist() == pytest.approx(
        [7.0, 11.0, 11.0, 11.0, 6.0, 6.0, 20.0, np.nan, 4.0], nan_ok=True
    )
    empty = model._quarter_smooth(np.empty(0), np.empty(0), {0.0: 5.0}, 12)
    assert empty.size == 0


def test_summer_dhw_only_bands_do_not_pollute_space_cop() -> None:
    # Summer-only installation (hot water only, zero space heating).
    summer_rows = [
        Row(STAMP - HOUR * i, 1.0, 18.0 + (i % 6), heat=0.0, water=2.0)
        for i in range(24)
    ]
    space, water = _cop_curves(_array(summer_rows), STAMP)
    assert (space, water) == (None, None)

    # Full-year heat pump: winter space heating + warm summer DHW-only hours.
    temps, cop, heat = heat_pump_house(120, 15)
    water_kw, elec = hot_water(temps, heat, cop)
    winter_rows = history(elec, temps, heat=heat, water=water_kw)
    # Add summer DHW-only bands at 20..26 °C with zero space heat.
    extra = [
        Row(
            STAMP - HOUR * (len(winter_rows) + i),
            3.0 / 2.2,
            20.0 + (i % 6),
            heat=0.0,
            water=3.0,
        )
        for i in range(48)
    ]
    space_yr, water_yr = _cop_curves(_array([*extra, *winter_rows]), STAMP)
    assert space_yr is not None and water_yr is not None
    # Space curve must not contain points from the >= 20 °C DHW-only bands.
    assert max(temp for temp, _ in space_yr.points) < 18.0
    assert space_yr.at(-7.0) == pytest.approx(2.6 - 0.49, abs=0.1)
    assert water_yr.at(22.0) == pytest.approx(2.2, abs=0.25)


def test_cop_effective_sample_size_shrinks_single_recent_hour() -> None:
    # 100 very old hours (200 days ago) plus 1 recent hour: effective sample
    # size is ~1, so the single recent hour must shrink halfway toward the prior.
    old_age = 200 * DAY
    times = np.concatenate(
        [np.full(100, STAMP - old_age), np.array([STAMP], dtype=np.float64)]
    )
    weights = recency(times, STAMP, cop._COP_HALF_LIFE)
    space = np.ones(101)
    water = np.zeros(101)
    # Old hours COP=3.0, single recent hour COP=1.5; prior COP=3.0 (inv=1/3).
    electricity = np.concatenate([np.full(100, 1 / 3), np.array([1 / 1.5])])

    inv_space, inv_water = cop._inverse_cops(
        space, water, electricity, weights, prior=(1 / 3, None)
    )

    assert inv_water is None
    assert inv_space is not None
    # With n_eff ~= 1 and prior strength = 1, blended inverse is ~= (2/3 + 1/3)/2 = 0.5.
    assert 1 / inv_space == pytest.approx(2.0, abs=0.1)


def test_cop_line_flat_fallback_uses_consistent_weights() -> None:
    # Cold band (-10 °C) has 80 effective hours at COP=4.0, warm band (+5 °C) has 8
    # effective hours at COP=2.0. Negative raw slope falls back to flat weighted mean.
    assert cop._cop_line([(-10.0, 4.0, 80.0), (5.0, 2.0, 8.0)]) == pytest.approx(
        ((80 * 4.0 + 8 * 2.0) / 88, 0.0)
    )
    rows = [
        *(Row(STAMP - HOUR * i, 1.0, -10.0, heat=4.0) for i in range(80)),
        Row(STAMP - HOUR * 80, 1.0, 5.0, heat=2.0),
    ]
    space, _ = _cop_curves(_array(rows), STAMP)
    assert space is not None
    assert space.slope == 0.0
    # 1-hour warm band shrinks toward n_eff-weighted mean (~3.98 -> ~2.66),
    # clearly above what an unweighted mean (3.0 -> ~2.40) would give.
    assert space.at(5.0) == pytest.approx(2.66, abs=0.05)


def test_released_returns_nan_when_series_shorter_than_horizon() -> None:
    for size in (1, 8):
        starts = np.arange(size, dtype=np.float64) * HOUR
        sunshine = np.ones((size, 1))
        released = solar._released(starts, sunshine, 48, HOUR)
        assert released.shape == (size, 1)
        assert np.isnan(released).all()


def test_cooling_and_sun_cooling_learn_and_enforce_non_negative_signs() -> None:
    hours = 150 * 24
    rng = np.random.default_rng(12)
    temps = np.clip(temperatures(hours, seed=12) + 22, 10, 34)
    sun = np.clip(rng.uniform(-0.1, 0.9, hours), 0, None)
    cool = np.maximum(0, temps - 22.0) / 10
    kw = (
        0.2 * np.maximum(0, 15 - temps)
        + 2.0 * cool
        + 0.6 * (sun / 0.3) * np.minimum(1, cool / 0.3)
    )
    learned = profile(Mode.ELECTRICITY, history(kw, temps, sun=sun))

    hot_cloudy = first(
        learned.forecast(
            NOW, NOW + timedelta(hours=1), Constant(30.0, 0.0), None, None, None
        ).power
    )
    hot_sunny = first(
        learned.forecast(
            NOW, NOW + timedelta(hours=1), Constant(30.0, 0.6), None, None, None
        ).power
    )
    # Extreme temperature well beyond seen max clamps at max + 5 K.
    extreme = first(
        learned.forecast(
            NOW, NOW + timedelta(hours=1), Constant(60.0, 0.0), None, None, None
        ).power
    )
    clamped = first(
        learned.forecast(
            NOW, NOW + timedelta(hours=1), Constant(45.0, 0.0), None, None, None
        ).power
    )
    assert hot_sunny > hot_cloudy + 0.8
    assert extreme == pytest.approx(clamped)

    # Unphysical negative cooling above 22 °C must be clamped to zero.
    negative_kw = 0.2 * np.maximum(0, 15 - temps) - 0.5 * cool
    unphysical = profile(Mode.ELECTRICITY, history(negative_kw, temps, sun=sun))
    result = unphysical.forecast(
        NOW, NOW + timedelta(hours=1), Constant(30.0, 0.6), None, None, None
    )
    assert first(result.power) == pytest.approx(0.0, abs=0.05)


def test_cold_beyond_continues_along_tangent_below_seen_minimum() -> None:
    seen = np.array([0.5, 2.0])
    heating = np.array([1.5, 3.0])
    continued = regression._cold_beyond(seen, heating)
    # Below _COLD_START (1.0), slope is 0; at 2.0, _cold(2)=2 and slope=3 -> 2 + 3*1 = 5.
    assert continued.tolist() == pytest.approx([0.0, 5.0])


def test_southern_hemisphere_flips_solar_facades_to_north() -> None:
    cape_town = (-33.9, 18.4)
    assert solar.is_southern(cape_town)
    assert not solar.is_southern(LOCATION)
    assert solar.solar_facades(True) == ("east", "north", "west")
    assert solar.solar_surfaces(True) == ("roof", "east", "north", "west")

    # Noon in Cape Town (~10:45 UTC) in March has the sun due north (azimuth ~ 0°).
    noon = np.array([datetime(2026, 3, 15, 10, 45, tzinfo=UTC).timestamp()])
    height, azimuth = solar._sun_position(noon, cape_town)
    assert height[0] > 0.5
    walls_south = solar._walls(height, (height, azimuth), southern=True)
    walls_north = solar._walls(height, (height, azimuth), southern=False)
    # Index 1 is north in the Southern Hemisphere and receives the noon beam,
    # whereas a south-facing wall there is in shade at solar noon.
    assert walls_south[0, 1] > 0.3
    assert walls_south[0, 0] < 0.1 and walls_south[0, 2] < 0.1
    assert walls_north[0, 1] == 0.0

    # End-to-end profile flags southern=True in summary.
    temps = temperatures(30 * 24, seed=4)
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, location=cape_town)
    learned.merge(history(0.2 * np.maximum(0, 17 - temps), temps), NOW, HOUR)
    summary = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(0.0), None, None, None
    ).summary
    assert summary.southern is True


def test_unavailable_external_heat_keeps_learned_heater_metadata(
    fireplace: HeatingProfile,
) -> None:
    result = fireplace.forecast(NOW, FIRED_END, Constant(-5.0), None, None, None)
    cold = fireplace.forecast(NOW, FIRED_END, Constant(-5.0), 0.1, None, OFF)

    assert result.external == {}
    assert result.heater is not None
    assert result.heater.firings > 0
    assert result.heater.usual_time is not None
    assert result.heater.usual_peak is not None
    assert result.heater.stored is None
    assert result.heater.next_firing is None
    assert result.heater.chances == ()
    # Unavailable external heat keeps the routine's usual fireplace baseline
    # instead of jumping upward as if the heater suddenly became cold and unfired.
    assert sum(result.heat.values()) < sum(cold.heat.values())


def test_prune_keeps_hours_sorted_after_large_backward_clock_step() -> None:
    old = STAMP - 60 * DAY
    later = STAMP - 10 * DAY
    quarters = [Row(old + i * 900, 2.0, 0.0) for i in range(4)]
    hours = [Row(old, 1.0, 0.0), Row(later, 3.0, 0.0)]
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, hours, quarters)

    assert learned.prune(NOW)
    assert [row.start for row in learned.hours] == [old, later]
    # Averaged quarters replace the coarse hour without duplicating the timestamp.
    assert learned.hours[0].kw == 2.0


def test_problem_deviation_returns_inf_for_unidentifiable_combination() -> None:
    rng = np.random.default_rng(9)
    count = 48
    starts = STAMP - HOUR * np.arange(count, dtype=np.float64)[::-1]
    temps = rng.normal(5, 3, count)
    zeros = np.zeros(count)
    hours = np.column_stack(
        [starts, 0.2 * np.maximum(0, 15 - temps), temps, *[zeros] * 5]
    )
    # Identical immediate and delayed columns create a rank-deficient design.
    smoothed = {24: temps.copy()}
    unreleased: dict[int, NDArray[np.float64]] = {}
    problem = regression._Problem(
        groups=np.zeros(count, dtype=np.int64),
        weights=np.ones(count),
        hours=hours,
        target=1,
        smooth=smoothed.__getitem__,
        released=unreleased.__getitem__,
        lagged=unreleased.__getitem__,
        sun=None,
        walls=np.zeros((count, len(solar.SOLAR_FACADES))),
        curved=False,
    )
    coefficients = np.zeros(len(regression._RIDGE))
    coefficients[regression._HEATING] = 1.0
    coefficients[regression._DELAYED] = 1.0
    # Contrast (1, -1) lies in the nullspace of identical columns.
    combination = np.zeros(len(regression._RIDGE))
    combination[regression._HEATING] = 1.0
    combination[regression._DELAYED] = -1.0
    days = (starts // DAY).astype(np.int64)

    assert problem.deviation(15.0, 24, 0, 0, coefficients, combination, days) == float(
        "inf"
    )


def test_design_load_for_household_and_unlearned_response() -> None:
    temps = temperatures(30 * 24, seed=4)
    household = profile(
        Mode.HOUSEHOLD, history(1 + 0.2 * np.maximum(0, 17 - temps), temps)
    )
    design = household.forecast(
        NOW, NOW + timedelta(hours=1), Constant(-5.0), None, -30.0, None
    ).design
    assert design is not None
    assert design.kw == pytest.approx(0.2 * 47, rel=0.1)
    assert design.peak == pytest.approx(design.kw)
    assert design.power is None and design.cop is None

    short = profile(Mode.ELECTRICITY, history(np.full(6, 2.0), np.zeros(6)))
    assert (
        short.forecast(
            NOW, NOW + timedelta(hours=1), Constant(-5.0), None, -30.0, None
        ).design
        is None
    )
    # NaN design temperature returns None cleanly.
    assert (
        household.forecast(
            NOW, NOW + timedelta(hours=1), Constant(-5.0), None, float("nan"), None
        ).design
        is None
    )


def test_one_sided_clamping_stops_winter_solar_in_summer_and_cooling_in_winter() -> (
    None
):
    # Winter-only history (all <= 10 °C) with sunshine savings below 18 °C:
    # on a hot sunny 25 °C day, heating solar gain must be 0 (not clamped at 15 °C).
    hours = 60 * 24
    rng = np.random.default_rng(14)
    winter_temps = np.clip(temperatures(hours, seed=14), -15, 10)
    sun = np.clip(rng.uniform(-0.1, 0.8, hours), 0, None)
    kw = (
        0.2 * np.maximum(0, 18 - winter_temps)
        - 0.5 * (sun / 0.3) * np.minimum(1, np.maximum(0, 18 - winter_temps) / 3)
        + 0.2
    )
    winter_profile = profile(Mode.ELECTRICITY, history(kw, winter_temps, sun=sun))
    hot_cloudy = first(
        winter_profile.forecast(
            NOW, NOW + timedelta(hours=1), Constant(25.0, 0.0), None, None, None
        ).power
    )
    hot_sunny = first(
        winter_profile.forecast(
            NOW, NOW + timedelta(hours=1), Constant(25.0, 0.8), None, None, None
        ).power
    )
    assert hot_sunny == pytest.approx(hot_cloudy)

    # Summer-only history (all >= 28 °C, so min - 5 °C = 23 °C > 22 °C) with cooling
    # above 22 °C: on a 10 °C winter day, cooling must remain 0.
    summer_temps = rng.uniform(28.0, 35.0, hours)
    cool_kw = 0.25 * np.maximum(0, summer_temps - 22.0)
    summer_profile = profile(Mode.HOUSEHOLD, history(cool_kw, summer_temps))
    cold_power = first(
        summer_profile.forecast(
            NOW, NOW + timedelta(hours=1), Constant(10.0, 0.0), None, None, None
        ).power
    )
    assert cold_power == pytest.approx(0.0, abs=0.05)


def test_solve_from_inv_guards_nan_and_non_positive_diagonal() -> None:
    cols = np.array([regression._HEATING, regression._SUN_HEATING], dtype=np.intp)
    # NaN in b must terminate and return all zeros instead of looping.
    nan_out = regression._solve_from_inv(
        np.eye(2), np.array([float("nan"), 1.0]), cols, len(regression._RIDGE)
    )
    assert (nan_out == 0.0).all()
    # Non-positive diagonal returns all zeros instead of leaking sign-violated weights.
    bad_diag = regression._solve_from_inv(
        np.array([[0.0, -1.0], [-1.0, 1.0]]),
        np.array([0.0, 1.0]),
        cols,
        len(regression._RIDGE),
    )
    assert (bad_diag == 0.0).all()
    assert (regression._SIGN * bad_diag >= 0).all()

    # Batched Schur solver guards non-positive denominators, NaNs, and bad diagonals.
    cols0 = np.array([regression._HEATING], dtype=np.intp)
    assert (
        regression._batch_schur_solve(
            np.eye(1),
            cols0,
            np.array([1.0]),
            np.array([[10.0]]),
            np.array([0.0]),
            np.array([1.0]),
        )
        is None
    )
    nan_batch = regression._batch_schur_solve(
        np.eye(1),
        cols0,
        np.array([float("nan")]),
        np.array([[0.0]]),
        np.array([1.0]),
        np.array([1.0]),
    )
    assert nan_batch is not None and (nan_batch == 0.0).all()
    bad_diag_batch = regression._batch_schur_solve(
        np.array([[-1.0]]),
        cols0,
        np.array([1.0]),
        np.array([[0.0]]),
        np.array([1.0]),
        np.array([1.0]),
    )
    assert bad_diag_batch is not None and (bad_diag_batch == 0.0).all()


def test_mixed_cop_band_weights_rare_water_hour_by_its_own_count() -> None:
    # Band 0 °C: 99 space-only hours (COP=3.0) + 1 noisy water hour (COP=5.5).
    # Bands 10 °C & 18 °C: 10 water hours each (COP=2.5 & 3.5).
    # Water line must weight Band 0 °C by 1 (not 100), keeping positive slope.
    rows = [
        *(Row(STAMP - HOUR * i, 1.0, 0.0, heat=3.0, water=0.0) for i in range(99)),
        Row(STAMP - HOUR * 99, 1.0 + 2.0 / 5.5, 0.0, heat=3.0, water=2.0),
        *(
            Row(STAMP - HOUR * (100 + i), 2.0 / 2.5, 10.0, heat=0.0, water=2.0)
            for i in range(10)
        ),
        *(
            Row(STAMP - HOUR * (110 + i), 2.0 / 3.5, 18.0, heat=0.0, water=2.0)
            for i in range(10)
        ),
        # Negative water glitch is skipped cleanly.
        Row(STAMP - HOUR * 130, 1.0, 5.0, heat=3.0, water=-1.0),
    ]
    space, water = _cop_curves(_array(rows), STAMP)
    assert space is not None and water is not None
    assert water.slope > 0.0
    assert water.at(10.0) == pytest.approx(2.5, abs=0.2)


def test_add_and_merge_keep_hours_and_quarters_disjoint_on_clock_step_back() -> None:
    old = STAMP - 60 * DAY
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, hours=[Row(old, 1.0)])
    # Clock steps back past `old`: merge fills `old` in hours and routes `old + 1h` to quarters.
    t_back = datetime.fromtimestamp(old + 56 * DAY - HOUR, UTC)
    learned.merge([Row(old, 1.0, -2.0), Row(old + HOUR, 2.0, -3.0)], t_back, HOUR)
    assert [row.start for row in learned.hours] == [old]
    assert learned.hours[0].temperature == -2.0
    assert learned.quarters[0].start == old + HOUR

    # Adding a quarter older than stored hours trims overlapping stored hours.
    learned.add(Row(old, 3.0, -4.0))
    assert learned.hours == []
    assert learned.quarters == [Row(old, 3.0, -4.0)]


def test_smooth_ignores_inf_and_zero_dof_holdout_is_not_validated() -> None:
    starts = np.arange(4, dtype=np.float64) * HOUR
    temps = np.array([0.0, float("inf"), 10.0, 10.0])
    smoothed = _smooth(starts, temps, 2)
    assert np.isnan(smoothed[1])
    assert np.isfinite(smoothed[2:]).all()

    # 1 workday (24 h) + 1 weekend day (24 h) contiguous right inside the 14-day
    # holdout window -> holdout has >= 48 hours with since >= 168, yet every
    # (hour, day_type) group has size 1 -> validation._target_sq == 0.0 -> not validated.
    # 2026-01-01 22:00 UTC is Friday 2026-01-02 00:00 Helsinki; end 14 days minus
    # one quarter later so exactly the 48 holdout rows (and zero old rows) fall
    # inside stamp - start < _HOLDOUT.
    holdout_start = datetime(2026, 1, 1, 22, tzinfo=UTC)
    end = holdout_start + timedelta(days=14) - timedelta(minutes=15)
    past_hours = 40 * 24
    past_temps = temperatures(past_hours, seed=3)
    old_rows = history(
        0.2 * np.maximum(0, 15 - past_temps), past_temps, end=holdout_start
    )
    holdout_rows = [
        Row(
            holdout_start.timestamp() + i * HOUR,
            0.2 * (15 - (-5.0 + i % 4)),
            -5.0 + i % 4,
        )
        for i in range(48)
    ]
    learned = HeatingProfile(ZONE, Mode.HOUSEHOLD)
    learned.merge([*old_rows, *holdout_rows], end, HOUR)
    thermal = learned.forecast(
        end, end + timedelta(hours=1), Constant(0.0), None, None, None
    ).summary.thermal
    assert thermal.learned and not thermal.validated


def test_household_mode_with_fireplace_reduces_forecast_power(
    fireplace_rows: Tables,
) -> None:
    household = HeatingProfile(ZONE, Mode.HOUSEHOLD, *fireplace_rows)
    cold = household.forecast(NOW, FIRED_END, Constant(-5.0), 0.1, None, OFF)
    warm = household.forecast(NOW, FIRED_END, Constant(-5.0), 3.0, None, OFF)
    assert sum(warm.power.values()) < sum(cold.power.values())


def test_schur_downdate_zeros_dropped_columns_and_handles_mixed_masks_and_inf() -> None:
    # Multi-step sign-constrained Schur downdate must leave exact 0.0 on dropped variables.
    gram = np.array(
        [
            [4.0, 1.5, 0.8, 0.6],
            [1.5, 3.0, 1.1, 0.4],
            [0.8, 1.1, 2.5, 0.9],
            [0.6, 0.4, 0.9, 2.0],
        ]
    )
    inv = np.linalg.inv(gram)
    cols = np.array(
        [
            regression._HEATING,
            regression._DELAYED,
            regression._COOLING,
            regression._WIND_TERM,
        ],
        dtype=np.intp,
    )
    # Drive three non-negative columns negative so multiple sequential downdates run.
    rhs = np.array([2.0, -3.0, -4.0, -5.0])
    coeffs = regression._solve_from_inv(inv, rhs, cols, len(regression._RIDGE))
    for col in (regression._DELAYED, regression._COOLING, regression._WIND_TERM):
        assert coeffs[col] == 0.0

    # _Groups.centered/level/levels handle unsorted, empty, all-NaN, and mixed masks
    # with non-uniform weights (no double permutation on mixed-mask levels).
    groups = regression._Groups(
        np.array([1, 0, 1, 0], dtype=np.int64), np.array([1.0, 2.0, 3.0, 4.0])
    )
    mixed = np.array(
        [[1.0, np.nan], [3.0, 2.0], [np.nan, 4.0], [5.0, 6.0]], dtype=np.float64
    )
    centered = groups.centered(mixed)
    assert centered[:, 0].tolist() == pytest.approx(groups.centered(mixed[:, 0]))
    assert centered[:, 1].tolist() == pytest.approx(groups.centered(mixed[:, 1]))
    assert groups.levels(mixed).tolist() == pytest.approx(
        [groups.level(mixed[:, 0]), groups.level(mixed[:, 1])]
    )
    assert groups.level(np.full(4, np.nan)) == 0.0
    assert groups.levels(np.full((4, 2), np.nan)).tolist() == [0.0, 0.0]
    assert groups.centered(np.empty((4, 0))).shape == (4, 0)
    empty_g = regression._Groups(np.empty(0, dtype=np.int64), np.empty(0))
    assert empty_g.centered(np.empty(0)).size == 0
    assert empty_g.level(np.empty(0)) == 0.0
    assert empty_g.levels(np.empty((0, 2))).tolist() == [0.0, 0.0]

    # Non-finite daytime sunshine yields NaN walls instead of 1.0.
    noon = np.array(
        [
            datetime(2026, 6, 21, 10, tzinfo=UTC).timestamp(),
            datetime(2026, 6, 21, 11, tzinfo=UTC).timestamp(),
        ]
    )
    sun = solar._sun_position(noon, LOCATION)
    walls = solar._walls(np.array([0.5, float("inf")]), sun)
    assert np.isfinite(walls[0]).all()
    assert np.isnan(walls[1]).all()

    # Non-finite electricity/heat/water rows are ignored by _cop_curves and measured_cop.
    rows = [
        *(Row(STAMP - HOUR * i, 1.0, -5.0, heat=3.0, water=0.0) for i in range(40)),
        Row(STAMP - HOUR * 41, float("inf"), -5.0, heat=3.0, water=0.0),
        Row(STAMP - HOUR * 42, 1.0, -5.0, heat=float("inf"), water=0.0),
        Row(STAMP - HOUR * 43, 1.0, -5.0, heat=3.0, water=float("inf")),
    ]
    space, _ = _cop_curves(_array(rows), STAMP)
    assert space is not None
    assert space.at(-5.0) == pytest.approx(3.0, abs=0.05)
    # Single +inf water row without any other finite water readings stays finite.
    only_inf_water = [
        *(Row(STAMP - HOUR * i, 1.0, -5.0, heat=3.0) for i in range(10)),
        Row(STAMP - HOUR * 11, 1.0, -5.0, heat=3.0, water=float("inf")),
    ]
    learned = HeatingProfile(ZONE, Mode.HEAT, hours=only_inf_water)
    assert learned.measured_cop(NOW, (7,))[7] == pytest.approx(3.0)


def test_forecast_normalizes_local_dst_times_to_utc() -> None:
    temps = temperatures(30 * 24, seed=2)
    learned = profile(Mode.ELECTRICITY, history(0.2 * np.maximum(0, 15 - temps), temps))

    # Spring-forward in Europe/Helsinki (2026-03-29 03:00 -> 04:00): 3h UTC = 12 quarters.
    spring_start = datetime(2026, 3, 29, 2, 0, tzinfo=ZONE)
    spring_end = datetime(2026, 3, 29, 6, 0, tzinfo=ZONE)
    spring = learned.forecast(spring_start, spring_end, Constant(0.0), None, None, None)
    assert len(spring.power) == 12
    assert all(at.tzinfo is UTC for at in spring.power)

    # Fall-back in Europe/Helsinki (2026-10-25 04:00 -> 03:00): 4h UTC = 16 quarters.
    fall_start = datetime(2026, 10, 25, 2, 0, tzinfo=ZONE)
    fall_end = datetime(2026, 10, 25, 5, 0, tzinfo=ZONE)
    fall = learned.forecast(fall_start, fall_end, Constant(0.0), None, None, None)
    assert len(fall.power) == 16
    assert all(at.tzinfo is UTC for at in fall.power)


def test_cop_curves_preserve_winter_space_slope_after_summer_hot_water() -> None:
    # 270-day-old space heating across -3..15 °C + recent hot water in mild bands.
    winter_end = STAMP - 270 * DAY
    rows: list[Row] = []
    index = 0
    for band_temp in range(-3, 16, 2):
        cop = 3.0 + 0.1 * band_temp
        heat = max(0.4, 0.2 * (17 - band_temp))
        for _ in range(40):
            rows.append(
                Row(
                    winter_end - index * HOUR,
                    heat / cop,
                    float(band_temp),
                    heat=heat,
                    water=0.0,
                )
            )
            index += 1
    for offset, band_temp in enumerate((9, 11, 13, 15)):
        for hour in range(10):
            rows.append(
                Row(
                    STAMP - (offset * 10 + hour) * HOUR,
                    3.0 / 2.2,
                    float(band_temp),
                    heat=0.0,
                    water=3.0,
                )
            )
    space, water = _cop_curves(_array(rows), STAMP)
    assert space is not None and water is not None
    assert space.slope == pytest.approx(0.1, abs=0.015)
    assert space.at(15.0) == pytest.approx(4.5, abs=0.1)
    assert space.at(-15.0) == pytest.approx(1.5, abs=0.2)


def test_coupled_unobserved_solar_knots_solve_to_exact_zero() -> None:
    # High-latitude winter sun never reaches high elevation knots; positive sun
    # correlation drops every observed knot, so coupled unobserved knots must
    # solve to exact 0.0 rather than leaving ~1e-16 Schur-downdate residue.
    winter = datetime(2026, 1, 20, 12, tzinfo=UTC)
    hours = 30 * 24
    temps = temperatures(hours, seed=5)
    sun = np.where((np.arange(hours) // 24) % 2 == 0, 0.5, 0.0)
    kw = 0.2 * np.maximum(0.0, 15.0 - temps) + 2.0 * sun
    rows = history(kw, temps, sun=sun, end=winter)
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, location=LOCATION)
    learned.merge(rows, winter, HOUR)
    summary = learned.forecast(
        winter, winter + timedelta(hours=1), Constant(0.0, 0.0), None, None, None
    ).summary
    assert summary.solar_gains == ()


def test_faulty_temperature_spike_is_dropped_during_hourly_pruning() -> None:
    # A quarter-hour temperature spike (-60 °C inside a 0 °C hour) must not
    # survive prune() as a bogus -15 °C hourly average.
    old = STAMP - 60 * DAY
    quarters = [
        Row(old, 1.0, 0.0),
        Row(old + 900, 1.0, -60.0),
        Row(old + 1800, 1.0, 0.0),
        Row(old + 2700, 1.0, 0.0),
    ]
    learned = HeatingProfile(ZONE, Mode.ELECTRICITY, quarters=quarters)
    assert learned.prune(NOW)
    assert len(learned.hours) == 1
    assert learned.hours[0].temperature is None
    assert learned.coldest(NOW, 0.0) is None


def test_measured_cop_rejects_negative_rows_and_cop_line_weights_by_neff() -> None:
    # Negative kw/heat/water rows must not inflate or corrupt measured_cop().
    rows = [
        Row(STAMP - HOUR, 1.0, 0.0, heat=3.0, water=0.0),
        Row(STAMP - 2 * HOUR, -1.0, 0.0, heat=3.0, water=0.0),
        Row(STAMP - 3 * HOUR, 1.0, 0.0, heat=-3.0, water=0.0),
        Row(STAMP - 4 * HOUR, 1.0, 0.0, heat=3.0, water=-2.0),
    ]
    learned = HeatingProfile(ZONE, Mode.HEAT, hours=rows)
    assert learned.measured_cop(NOW, (1,)) == {1: pytest.approx(3.0)}

    # 100 ancient hours plus 1 fresh hour at -10 °C (COP 4.0) -> n_eff ~= 1
    # (vs raw count 101), so the 10 fresh hours each at 0 °C (2.5) and 10 °C (3.5)
    # dominate _cop_line and keep the slope positive (~0.1 / K).
    ancient = STAMP - 365 * DAY
    weighted_rows = [
        *(Row(ancient - i * HOUR, 1.0, -10.0, heat=4.0) for i in range(100)),
        Row(STAMP - 25 * HOUR, 1.0, -10.0, heat=4.0),
        *(Row(STAMP - i * HOUR, 1.0, 0.0, heat=2.5) for i in range(10)),
        *(Row(STAMP - (10 + i) * HOUR, 1.0, 10.0, heat=3.5) for i in range(10)),
    ]
    space, _ = _cop_curves(_array(weighted_rows), STAMP)
    assert space is not None
    assert space.slope > 0.04
    assert space.at(0.0) == pytest.approx(2.5, abs=0.25)
    assert space.at(10.0) == pytest.approx(3.5, abs=0.25)


def test_kkt_active_set_reenters_variable_dropped_by_greedy_downdates() -> None:
    # Construct a 2x2 SPD system where unconstrained x = [-0.5, -0.25] has
    # x0 < x1 < 0 so greedy backward elimination drops x0 first, then drops x1,
    # leaving [0, 0] even though b0 = 0.125 > 0 makes x = [0.125, 0] the unique
    # KKT optimum. Extending with a 3rd variable tests _batch_schur_solve too.
    A = np.array([[1.0, -2.5], [-2.5, 7.0]])
    b = A @ np.array([-0.5, -0.25])  # [0.125, -0.5]
    cols = np.array([regression._HEATING, regression._COOLING], dtype=np.intp)
    sol = regression._solve_from_inv(
        np.linalg.inv(A), b, cols, len(regression._RIDGE), system=A
    )[cols]
    assert sol.tolist() == pytest.approx([0.125, 0.0], abs=1e-12)
    grad = A @ sol - b
    assert (grad >= -1e-9).all()
    assert np.allclose(sol * grad, 0.0, atol=1e-9)

    # Batch Schur solver reaches the exact same KKT optimum on the extended 3x3 system.
    A3 = np.block([[A, np.zeros((2, 1))], [np.zeros((1, 2)), np.array([[1.0]])]])
    b3 = np.array([b[0], b[1], 1.0])
    batch = regression._batch_schur_solve(
        np.linalg.inv(A),
        cols,
        b,
        np.zeros((2, 1)),
        np.array([1.0 - float(regression._RIDGE[regression._DELAYED])]),
        np.array([1.0]),
        system0=A,
    )
    assert batch is not None
    assert batch[0].tolist() == pytest.approx([0.125, 0.0, 1.0], abs=1e-12)
    grad3 = A3 @ batch[0] - b3
    assert (grad3 >= -1e-9).all()
    assert np.allclose(batch[0] * grad3, 0.0, atol=1e-9)

    # Re-entry that causes an already-active variable to turn negative triggers
    # the Lawson-Hanson interpolation step-back and still reaches the KKT optimum.
    A_lh = np.array([[1.0, 0.6, 0.0], [0.6, 1.0, 0.6], [0.0, 0.6, 1.0]])
    b_lh = np.array([1.0, 0.5, 0.0])
    polished = regression._kkt_polish(
        A_lh,
        b_lh,
        np.array([1, 1, 1], dtype=np.int8),
        np.array([False, True, False]),
        np.array([0.0, 0.5, 0.0]),
    )
    assert polished.tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)


def test_smooth_fft_lengths_and_apparent_sun_heights() -> None:
    assert solar._next_smooth(1) == 2
    assert solar._next_smooth(2) == 2
    assert solar._next_smooth(16) == 16
    assert solar._next_smooth(17760) == 18000
    assert solar._next_smooth(6336) == 6400
    # Refraction keeps the sun just above the apparent horizon near sunrise,
    # vanishes near zenith (>= 85°), and returns 0 below -0.575°.
    equinox = datetime(2026, 3, 20, 6, 6, tzinfo=UTC).timestamp()
    zenith = datetime(2026, 3, 20, 12, 7, tzinfo=UTC).timestamp()
    midnight = datetime(2026, 3, 20, 0, 0, tzinfo=UTC).timestamp()
    apparent = solar.apparent_sun_heights(
        np.array([equinox, zenith, midnight], dtype=np.float64), (0.0, 0.0)
    )
    geometric = solar.sun_heights(
        np.array([equinox, zenith, midnight], dtype=np.float64), (0.0, 0.0)
    )
    assert apparent[0] > geometric[0]
    assert apparent[1] == pytest.approx(geometric[1], abs=1e-6)
    assert apparent[2] == 0.0


def test_heat_mode_solar_divides_by_cop_and_polar_and_southern_dst_stay_finite() -> (
    None
):
    # Mode.HEAT divides learned solar heat saving by COP when reporting solar electricity saving.
    hours = 120 * 24
    temps, pump_cop, base_heat = heat_pump_house(120, 16)
    rng = np.random.default_rng(21)
    sun = np.clip(rng.uniform(-0.1, 0.8, hours), 0.0, None)
    solar_heat = 0.9 * (sun / 0.3) * np.minimum(1.0, np.maximum(0.0, 16 - temps) / 3)
    heat = np.maximum(0.0, base_heat - solar_heat)
    learned = profile(Mode.HEAT, history(heat / pump_cop, temps, sun=sun, heat=heat))
    res = learned.forecast(
        NOW, NOW + timedelta(hours=1), Constant(0.0, 0.6), None, None, None
    )
    assert res.summary.cop is not None
    # At 0 °C, COP ~ 2.6, solar heat saving ~ 1.8 kW -> solar electricity saving ~ 0.7 kW.
    assert res.solar[NOW] == pytest.approx(1.8 / res.summary.cop.at(0.0), rel=0.35)

    # Polar latitude (Tromsø, 69.65° N) and Southern Hemisphere DST (Sydney) stay finite.
    tromso = (69.65, 18.96)
    polar_times = np.array(
        [
            datetime(2026, 6, 21, 0, tzinfo=UTC).timestamp(),
            datetime(2026, 12, 21, 12, tzinfo=UTC).timestamp(),
        ]
    )
    polar_h, polar_az = solar._sun_position(polar_times, tromso)
    assert np.isfinite(polar_h).all() and np.isfinite(polar_az).all()
    assert polar_h[0] > 0.0 and polar_h[1] < 0.0  # Midnight sun and polar night.

    sydney = ZoneInfo("Australia/Sydney")
    sydney_start = datetime(2026, 10, 3, 12, tzinfo=UTC)
    sydney_rows = [
        Row(sydney_start.timestamp() + i * HOUR, 1.5, 10.0) for i in range(48)
    ]
    aus = HeatingProfile(sydney, Mode.ELECTRICITY, location=(-33.9, 151.2))
    aus_end = sydney_start + timedelta(hours=48)
    aus.merge(sydney_rows, aus_end, HOUR)
    aus_fc = aus.forecast(
        aus_end, aus_end + timedelta(hours=24), Constant(10.0), None, None, None
    )
    assert len(aus_fc.power) == 96

    # Empty profile forecasts empty power cleanly.
    empty = HeatingProfile(ZONE, Mode.ELECTRICITY)
    empty_fc = empty.forecast(
        NOW, NOW + timedelta(hours=1), Constant(0.0), None, None, None
    )
    assert empty_fc.power == {}
    assert empty_fc.heater is None

    # Real ForecastLookup vectorized path: handles missing sunshine and empty forecasts.
    from custom_components.boreas_forecast import weather as weather_mod

    temps = temperatures(10 * 24, seed=4)
    kw = 1.0 + 0.15 * np.maximum(0.0, 15.0 - temps)
    real = profile(Mode.ELECTRICITY, history(kw, temps))
    empty_lookup = weather_mod.ForecastLookup(
        LOCATION,
        weather_mod._Readings(None, weather_mod._UNKNOWN, None),
        [],
        (0.0, 0.0, 0.0, 0.0),
        (0.0,) * 24,
        NOW,
        1.0,
    )
    assert (
        real.forecast(
            NOW, NOW + timedelta(hours=1), empty_lookup, None, None, None
        ).power
        == {}
    )
    no_sun_lookup = weather_mod.ForecastLookup(
        LOCATION,
        weather_mod._Readings(-5.0, weather_mod._UNKNOWN, None),
        [
            (NOW, weather_mod._Conditions(-5.0, None, 2.0)),
            (NOW + timedelta(hours=2), weather_mod._Conditions(-4.0, None, 2.0)),
        ],
        (0.0, 0.0, 0.0, 0.0),
        (0.0,) * 24,
        NOW,
        1.0,
    )
    with_lookup = real.forecast(
        NOW, NOW + timedelta(hours=2), no_sun_lookup, None, None, None
    )
    assert len(with_lookup.power) == 8
    assert all(np.isfinite(val) for val in with_lookup.power.values())

    # Warm-cache add rewind and prune keep stored arrays in sync with lists.
    real.forecast(NOW, NOW + timedelta(hours=1), Constant(-5.0), None, None, None)
    real.add(Row((NOW - timedelta(days=70)).timestamp(), 2.0, -4.0))
    real.prune(NOW - timedelta(days=80))
    assert (
        real.hours == []
        or real.hours[-1].start <= (NOW - timedelta(days=80)).timestamp()
    )


def test_floor_handles_chatter_upgrades_and_textbook_sensors() -> None:
    def make_hours(values: Sequence[float], *, offset_days: float = 0.0) -> np.ndarray:
        end_ts = STAMP - offset_days * 86400.0
        n = len(values)
        arr = np.full((n, len(Row._fields)), np.nan)
        arr[:, 0] = end_ts - HOUR * np.arange(n, 0, -1)
        arr[:, 5] = values
        return arr

    # Empty / all-NaN -> 0.0; shorter than 24 h -> min().
    assert _floor(np.empty((0, len(Row._fields))), STAMP) == 0.0
    assert _floor(make_hours([0.1, 0.2, 0.3]), STAMP) == pytest.approx(0.1)

    # Inaccurate sensor: 100 W idle week with 0 W dips, 36 h chatter, and door spike.
    rng = np.random.default_rng(7)
    week = np.full(7 * 24, 0.1)
    week[:2] = 0.0
    week[62] = 0.2
    week[106:142] = rng.choice([0.0, 0.0, 0.1], size=36)
    assert _floor(make_hours(week.tolist()), STAMP) == pytest.approx(0.1)

    # 50/50 0 <-> 100 W chatter settles at 0.1 kW, not 0.0 kW.
    chatter = [0.0 if i % 2 == 0 else 0.1 for i in range(96)]
    assert _floor(make_hours(chatter), STAMP) == pytest.approx(0.1)

    # Textbook clean 0 W sensor stays at 0.0 kW.
    assert _floor(make_hours([0.0] * 72 + [2.0, 1.0, 0.5] + [0.0] * 48), STAMP) == 0.0

    # Slow quantized 0 W sensor (k = 0.04/h) pauses >24 h at 0.1 kW before dropping
    # to 0.0 kW: descending shelf is rejected so floor stays 0.0 kW.
    slow: list[float] = []
    lv = 0.0
    for h in range(21 * 24):
        if (h % (7 * 24)) < 6:
            lv = 4.0 * ((h % (7 * 24)) + 1) / 6.0
        else:
            lv *= exp(-0.04)
        slow.append(round(lv, 1))
    assert _floor(make_hours(slow), STAMP) == 0.0

    # Daily-fired heater never sits flat -> falls back to minimum.
    daily: list[float] = []
    lv = 0.0
    for h in range(10 * 24):
        if (h % 24) < 4:
            lv = min(4.0, lv + 1.0)
        else:
            lv *= exp(-0.07)
        daily.append(lv)
    assert _floor(make_hours(daily), STAMP) == pytest.approx(min(daily))

    # Pellet stove flat at 2.5 kW for 48 h, off for 48 h -> floor stays 0.0 kW.
    pellet = ([0.0] * 48 + [2.5] * 48) * 3
    assert _floor(make_hours(pellet), STAMP) == 0.0

    # Upgrade transition (14 d raw 100 W -> 10 d calibrated 0 W) adapts to 0.0 kW.
    upgrade = [0.1] * (14 * 24) + [0.0] * (10 * 24)
    assert _floor(make_hours(upgrade), STAMP) == 0.0

    # Older-than-routine history still computes floor without underflow.
    assert _floor(make_hours([0.1] * 72, offset_days=200.0), STAMP) == pytest.approx(
        0.1
    )


@pytest.mark.parametrize(
    "controller",
    [
        "inaccurate_raw",
        "inaccurate_lts_plus_raw",
        "textbook_continuous",
        "textbook_quantized",
    ],
)
def test_inaccurate_and_textbook_controllers_produce_matching_house_forecasts(
    controller: str,
) -> None:
    t0 = NOW - timedelta(days=35)
    total_q = 35 * 96
    rng = np.random.default_rng(123)

    def outdoor_temp(at: datetime) -> float:
        hrs = (at - t0).total_seconds() / 3600.0
        return -5.0 + 5.0 * sin(2 * pi * hrs / (7 * 24)) + 2.0 * cos(2 * pi * hrs / 24)

    class _SinWeather:
        def __call__(self, at: datetime) -> Weather:
            return Weather(outdoor_temp(at), 0.0, 2.0)

        def temperature(self, at: datetime) -> float | None:
            return outdoor_temp(at)

    firing_days = {2, 6, 10, 14, 18, 22}
    true_fire = np.zeros(total_q)
    lv = 0.0
    for i in range(total_q):
        day, q = divmod(i, 96)
        if day in firing_days and 72 <= q < 96:
            lv = 4.0 * (q - 71) / 24.0
        else:
            lv *= exp(-0.07 / 4.0)
            if lv < 0.005:
                lv = 0.0
        true_fire[i] = lv

    alpha = 1.0 - exp(-0.25 / 6.0)
    delayed = np.zeros(total_q)
    for i in range(total_q):
        delayed[i] = (1 - alpha) * (delayed[i - 1] if i else 0.0) + alpha * true_fire[i]

    q_rows: list[Row] = []
    for i in range(total_q):
        at = t0 + timedelta(minutes=15 * i)
        temp = outdoor_temp(at)
        kw = max(0.0, 0.20 * (18.0 - temp) - (0.80 * true_fire[i] + 0.20 * delayed[i]))
        tf = true_fire[i]
        if controller == "textbook_continuous":
            sf = tf
        elif controller == "textbook_quantized":
            sf = round(tf, 1)
        else:
            sf = round(tf + 0.10, 1)
            day, q = divmod(i, 96)
            if tf < 0.02:
                if (day == 31 and q >= 56) or day == 32:
                    sf = float(rng.choice([0.0, 0.0, 0.1]))
                elif day == 28 and q == 62:
                    sf = 0.2
                elif (day == 27 and q in (0, 1)) or (day == 29 and q == 40):
                    sf = 0.0
        q_rows.append(Row(at.timestamp(), kw, temp, 0.0, 2.0, fire=idle_kw(sf)))

    prof = HeatingProfile(ZONE, Mode.ELECTRICITY)
    if controller == "inaccurate_lts_plus_raw":
        lts_rows = [
            Row(
                q_rows[4 * h].start,
                float(np.mean([r.kw for r in q_rows[4 * h : 4 * h + 4]])),
                float(
                    np.mean([r.temperature or 0.0 for r in q_rows[4 * h : 4 * h + 4]])
                ),
                0.0,
                2.0,
                fire=idle_kw(
                    float(np.mean([r.fire or 0.0 for r in q_rows[4 * h : 4 * h + 4]]))
                ),
            )
            for h in range(25 * 24)
        ]
        prof.merge(q_rows[25 * 96 :], NOW, 900.0)
        prof.merge(lts_rows, NOW, HOUR)
    else:
        prof.merge(q_rows, NOW, 900.0)

    weather = _SinWeather()
    is_raw = "inaccurate" in controller
    cold_fc = prof.forecast(
        NOW, NOW + timedelta(hours=48), weather, 0.1 if is_raw else 0.0, None, OFF
    )
    assert cold_fc.heater is not None
    assert cold_fc.heater.floor == pytest.approx(0.1 if is_raw else 0.0, abs=0.01)
    assert cold_fc.heater.stored == pytest.approx(0.0, abs=0.05)
    assert cold_fc.heater.half_time == pytest.approx(10.0, abs=0.5)
    assert sum(cold_fc.summary.fire_gains) == pytest.approx(1.0, abs=0.05)
    cold_mae = float(
        np.mean(
            [
                abs(pred - max(0.0, 0.20 * (18.0 - outdoor_temp(dt))))
                for dt, pred in cold_fc.power.items()
            ]
        )
    )
    assert cold_mae < 0.03

    # Append a 6 h firing and verify post-peak cooldown power and excess external heat.
    prof_peak = prof.snapshot()
    d_fire = 0.0
    rise_rows: list[Row] = []
    for q in range(24):
        at = NOW + timedelta(minutes=15 * q)
        tf = 4.0 * (q + 1) / 24.0
        d_fire = (1 - alpha) * d_fire + alpha * tf
        temp = outdoor_temp(at)
        kw = max(0.0, 0.20 * (18.0 - temp) - (0.80 * tf + 0.20 * d_fire))
        sf = (
            round(tf + 0.10, 1)
            if is_raw
            else (round(tf, 1) if "quantized" in controller else tf)
        )
        rise_rows.append(Row(at.timestamp(), kw, temp, 0.0, 2.0, fire=idle_kw(sf)))
    peak_now = NOW + timedelta(hours=6)
    prof_peak.merge(rise_rows, peak_now, 900.0)
    peak_fc = prof_peak.forecast(
        peak_now,
        peak_now + timedelta(hours=48),
        weather,
        4.1 if is_raw else 4.0,
        None,
        OFF,
    )
    assert peak_fc.heater is not None
    assert peak_fc.heater.stored == pytest.approx(58.0, rel=0.05)
    ext_errs = [
        abs(
            (peak_fc.external[dt] - peak_fc.heater.floor) - 4.0 * exp(-0.07 * idx / 4.0)
        )
        for idx, dt in enumerate(peak_fc.power)
    ]
    assert float(np.mean(ext_errs)) < 0.05
