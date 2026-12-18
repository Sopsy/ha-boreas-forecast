"""Exercise the weather inputs with Home Assistant states and service responses."""

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta, timezone

import probatio
import pytest
from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN, UnitOfTemperature
from homeassistant.core import HomeAssistant, ServiceCall, SupportsResponse
from homeassistant.exceptions import HomeAssistantError

from custom_components.boreas_forecast.weather import (
    NO_WIND_CALIBRATION,
    WeatherInputs,
)

ENTITY_ID = "weather.home"
OUTDOOR = "sensor.outdoor_temperature"
WIND = "sensor.wind_speed"
NOON = datetime(2026, 3, 20, 12, tzinfo=UTC)
HOUR = timedelta(hours=1)
MINUTE = timedelta(minutes=1)
QUARTER = timedelta(minutes=15)
MISSING = (None, None, None)
CELSIUS = {"temperature_unit": UnitOfTemperature.CELSIUS}
# The sine of the sun's elevation at latitude and longitude 0 on the equinox,
# by UTC hour: nearly overhead at noon.
SUN = {
    8: 0.47181,
    12: 0.99947,
    12.5: 0.99517,
    12.75: 0.98662,
    13: 0.97384,
    13.5: 0.93586,
    14: 0.88186,
    15.25: 0.68356,
}
FAILED = ("WARNING", f"Hourly forecast from {ENTITY_ID} failed: provider failed")


@pytest.fixture
def hass(hass: HomeAssistant) -> HomeAssistant:
    """Home Assistant at latitude and longitude 0."""
    hass.config.latitude = 0.0
    hass.config.longitude = 0.0
    return hass


def about(value: float):
    """Sunshine from the sun's elevation, to five decimals."""
    return pytest.approx(value, abs=1e-5)


def register_forecasts(hass, handler):
    hass.services.async_register(
        "weather", "get_forecasts", handler, supports_response=SupportsResponse.ONLY
    )


def row(at: datetime, **values):
    return {"datetime": at.isoformat(), **values}


def forecast_rows(*rows):
    return {ENTITY_ID: {"forecast": list(rows)}}


def serve(hass, *responses) -> list[ServiceCall]:
    """Answer each forecast request with the next response, or raise it."""
    calls: list[ServiceCall] = []

    async def get_forecasts(call: ServiceCall):
        response = responses[len(calls)]
        calls.append(call)
        if isinstance(response, Exception):
            raise response
        return response

    register_forecasts(hass, get_forecasts)
    return calls


def weather_with(
    hass,
    rows: list[dict[str, object]] | None = None,
    attributes: Mapping[str, object] | None = None,
    state: str = "cloudy",
    **ids: str,
) -> WeatherInputs:
    """Weather inputs whose entity reads the attributes and forecasts the rows."""
    hass.states.async_set(
        ENTITY_ID, state, CELSIUS if attributes is None else attributes
    )
    if rows is not None:

        async def get_forecasts(_call: ServiceCall):
            return forecast_rows(*rows)

        register_forecasts(hass, get_forecasts)
    return WeatherInputs(hass, ENTITY_ID, **ids)


def records(caplog):
    return [
        record for record in caplog.records if record.name == WeatherInputs.__module__
    ]


def logged(caplog):
    return [(record.levelname, record.getMessage()) for record in records(caplog)]


def current(weather: WeatherInputs, at: datetime):
    return weather.weather_at(at)(at)


def forecast(weather: WeatherInputs, at: datetime):
    return weather.weather_at(at - HOUR)(at)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unit", "measured", "predicted"),
    [
        (UnitOfTemperature.CELSIUS, 20, 10),
        (UnitOfTemperature.FAHRENHEIT, 68, "50"),
        (UnitOfTemperature.KELVIN, 293.15, 283.15),
    ],
)
async def test_converts_temperatures_and_prefers_the_forecast_to_the_entity(
    hass, unit, measured, predicted
):
    weather = weather_with(
        hass,
        [row(NOON, temperature=predicted, condition="sunny")],
        {"temperature": measured, "temperature_unit": unit},
        "sunny",
    )
    assert current(weather, NOON)[0] == pytest.approx(20.0)
    assert forecast(weather, NOON) == MISSING
    await weather.async_refresh(NOON)
    assert forecast(weather, NOON) == pytest.approx((10.0, SUN[12], None), abs=1e-5)
    # The forecast comes before the entity's own reading.
    assert current(weather, NOON) == pytest.approx((10.0, SUN[12], None), abs=1e-5)


@pytest.mark.asyncio
async def test_local_sensor_comes_first_in_the_quarter_under_way(hass):
    weather = weather_with(
        hass,
        [row(NOON, temperature=10)],
        {**CELSIUS, "temperature": 20},
        temperature_id=OUTDOOR,
    )
    await weather.async_refresh(NOON)
    hass.states.async_set(
        OUTDOOR, "32", {"unit_of_measurement": UnitOfTemperature.FAHRENHEIT}
    )
    assert current(weather, NOON)[0] == 0
    assert forecast(weather, NOON)[0] == 10
    assert forecast(weather, NOON + HOUR) == MISSING


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reading", "unit"),
    [
        (STATE_UNAVAILABLE, UnitOfTemperature.CELSIUS),
        ("nan", UnitOfTemperature.CELSIUS),
        ("76", UnitOfTemperature.CELSIUS),
        ("5", "W"),
    ],
)
async def test_invalid_local_readings_leave_the_forecast(hass, reading, unit):
    weather = weather_with(
        hass,
        [row(NOON, temperature=10)],
        {**CELSIUS, "temperature": 20},
        temperature_id=OUTDOOR,
    )
    await weather.async_refresh(NOON)
    hass.states.async_set(OUTDOOR, reading, {"unit_of_measurement": unit})
    assert current(weather, NOON)[0] == 10


@pytest.mark.asyncio
async def test_sunshine_uses_home_solar_elevation_and_cloud_first(hass):
    attrs = {**CELSIUS, "temperature": 21}
    weather = weather_with(hass, attributes=attrs, state="sunny")

    assert current(weather, NOON) == (21, about(SUN[12]), None)
    assert current(weather, NOON - 4 * HOUR) == (21, about(SUN[8]), None)
    assert current(weather, NOON - 12 * HOUR) == (21, 0.0, None)

    hass.states.async_set(ENTITY_ID, "partlycloudy", attrs)
    assert current(weather, NOON)[1] == about(SUN[12] * 0.5)
    hass.states.async_set(ENTITY_ID, "exceptional", attrs)
    assert current(weather, NOON)[1] is None
    hass.states.async_set(ENTITY_ID, "sunny", {**attrs, "cloud_coverage": 75})
    assert current(weather, NOON)[1] == about(SUN[12] * 0.25)
    # Out-of-range cloud_coverage falls back to the condition clear fraction.
    for bogus in (-5, 120):
        hass.states.async_set(
            ENTITY_ID, "partlycloudy", {**attrs, "cloud_coverage": bogus}
        )
        assert current(weather, NOON)[1] == about(SUN[12] * 0.5)
    hass.config.longitude = 180
    assert current(weather, NOON) == (21, 0.0, None)


@pytest.mark.asyncio
async def test_live_readings_need_an_available_entity_and_valid_units(hass):
    weather = WeatherInputs(hass, ENTITY_ID)
    assert current(weather, NOON) == MISSING

    attrs = {**CELSIUS, "temperature": 21}
    hass.states.async_set(ENTITY_ID, STATE_UNAVAILABLE, attrs)
    assert current(weather, NOON) == MISSING
    # An unknown condition still has a temperature.
    hass.states.async_set(ENTITY_ID, STATE_UNKNOWN, attrs)
    assert current(weather, NOON) == (21, None, None)
    hass.states.async_set(ENTITY_ID, "sunny", {**attrs, "temperature_unit": "invalid"})
    assert current(weather, NOON) == (None, about(SUN[12]), None)


@pytest.mark.asyncio
async def test_wind_is_converted_and_forecasts_are_interpolated(hass):
    weather = weather_with(
        hass,
        [
            row(NOON, temperature=0, wind_speed=18),
            row(NOON + HOUR, temperature=4),
            row(NOON + 2 * HOUR, temperature=8, wind_speed=900),
        ],
        {**CELSIUS, "temperature": 1, "wind_speed": 36, "wind_speed_unit": "km/h"},
    )
    await weather.async_refresh(NOON)

    assert current(weather, NOON)[2] == pytest.approx(10)
    # Hourly values apply at the start of their hour.
    later = NOON + timedelta(minutes=45)
    assert forecast(weather, later)[0] == pytest.approx(3)
    # A missing value in the next hour holds the current one.
    assert forecast(weather, later)[2] == pytest.approx(5)
    # Implausible wind speeds are unknown.
    assert forecast(weather, NOON + 2 * HOUR)[2] is None
    assert weather.weather_at(NOON).temperature(later) == pytest.approx(3)

    hass.states.async_set(ENTITY_ID, "cloudy", {**CELSIUS, "wind_speed": 3})
    # The current quarter falls back to the forecast without a wind unit.
    assert current(weather, NOON)[2] == pytest.approx(5)


@pytest.mark.asyncio
async def test_local_sunshine_preference_and_forecast_calibration(hass):
    weather = weather_with(
        hass,
        [row(NOON + HOUR, temperature=12, condition="sunny")],
        {**CELSIUS, "temperature": 10},
        "sunny",
    )
    await weather.async_refresh(NOON)
    future = NOON + HOUR
    _, later, _ = forecast(weather, future)
    assert later == about(SUN[13])
    temperature, clear, _ = current(weather, NOON)
    assert (temperature, clear) == (10, about(SUN[12]))
    # Until PV is calibrated, the weather's sunshine stands.
    assert weather.observed(NOON, None, 5 * clear) == (10, clear, None)
    # Through the morning, irradiance reads 60 % of the clear-sky sun.
    morning = [NOON - (11 - quarter) * QUARTER for quarter in range(12)]
    suns = [current(weather, at)[1] for at in morning]
    assert {weather.observed(at, 600, 3) for at in morning} == {(10, 0.6, None)}

    # PV gave 3 kW at 0.6 sunshine, and both give no sun when there is none.
    assert weather.observed(NOON, None, 1.5)[1] == pytest.approx(0.3)
    assert weather.observed(NOON, 0, 3) == (10, 0, None)
    assert weather.observed(NOON, None, 0) == (10, 0, None)
    # The weather's sunshine moves to the irradiance by the least-squares ratio
    # of the quarters, each weighing 0.98 of the next: 0.589 of it was learned.
    points = [(sun, 0.6) for sun in suns] + [(clear, 0.0)]
    weights = [0.98**age for age in reversed(range(len(points)))]
    xy = sum(w * x * y for w, (x, y) in zip(weights, points, strict=True))
    xx = sum(w * x * x for w, (x, _) in zip(weights, points, strict=True))
    learned = clear * xy / xx
    assert weather.observed(NOON, None, None) == (10, about(learned), None)
    assert current(weather, NOON) == (10, about(learned), None)
    assert forecast(weather, future) == (12, about(later * xy / xx), None)
    reloaded = WeatherInputs(hass, ENTITY_ID)
    assert current(reloaded, NOON) == (10, about(SUN[12]), None)
    reloaded.calibration = weather.calibration
    assert current(reloaded, NOON) == (10, about(learned), None)


@pytest.mark.asyncio
async def test_forecast_follows_the_local_sensor_by_hour_of_day(hass):
    start = NOON - 24 * HOUR
    weather = weather_with(
        hass,
        [row(start + i * HOUR, temperature=-3) for i in range(26)],
        temperature_id=OUTDOOR,
    )
    await weather.async_refresh(start)

    def observe(at: datetime):
        # The sensor reads 2 K below the forecast, but 4 K at noon.
        reading = "-7" if at.hour == 12 else "-5"
        hass.states.async_set(
            OUTDOOR, reading, {"unit_of_measurement": UnitOfTemperature.CELSIUS}
        )
        return weather.observed(at, None, None)

    assert observe(start)[0] == -7
    for quarter in range(1, 79):
        observe(start + quarter * QUARTER)
    # Less than a day of quarters is not enough to move the forecast.
    assert weather.offsets() == (0.0,) * 24
    assert forecast(weather, NOON + HOUR)[0] == -3
    for quarter in range(79, 96):
        observe(start + quarter * QUARTER)

    # The four quarters of an hour, each weighing half after 28, weigh 3.856
    # against the 8 of the overall offset of -50/24 K (23 hours at -2 K, one
    # at -4 K), so each hour departs from it as its data allows.
    weight = sum(float(0.5 ** (k / 28)) for k in range(4))

    def hourly(offset: float) -> float:
        return (offset * weight + 8 * -50 / 24) / (weight + 8)

    offsets = weather.offsets()
    assert offsets[13] == pytest.approx(hourly(-2))  # About -2.05623.
    assert offsets[12] == pytest.approx(hourly(-4))  # About -2.70667.
    assert forecast(weather, NOON + HOUR)[0] == pytest.approx(-3 + hourly(-2))
    assert weather.weather_at(NOON).temperature(NOON + HOUR) == pytest.approx(
        -3 + hourly(-2)
    )

    # Without the sensor, the forecast stands in on the sensor's scale.
    learned = weather.offset
    hass.states.async_set(OUTDOOR, STATE_UNAVAILABLE)
    assert weather.observed(NOON, None, None)[0] == pytest.approx(-3 + hourly(-4))
    assert weather.offset == learned


@pytest.mark.asyncio
async def test_wind_sensor_scales_the_forecast_wind_to_its_own(hass):
    start = NOON - 4 * HOUR
    weather = weather_with(
        hass,
        [row(start + i * HOUR, wind_speed=36) for i in range(6)],
        {**CELSIUS, "temperature": 0, "wind_speed": 18, "wind_speed_unit": "km/h"},
        wind_id=WIND,
    )
    await weather.async_refresh(start)
    # A sheltered sensor reads 4 m/s while the forecast says 10 m/s.
    hass.states.async_set(WIND, "14.4", {"unit_of_measurement": "km/h"})
    assert current(weather, start)[2] == pytest.approx(4)
    assert forecast(weather, start + HOUR)[2] == pytest.approx(10)
    for step in range(4):
        assert weather.observed(start + step * QUARTER, None, None, 4.0)[2] == 4
    # Until a few hours of wind are learned, the forecast is used as it is.
    assert weather.wind_scale() == 1
    for step in range(4, 12):
        weather.observed(start + step * QUARTER, None, None, 4.0)
    assert weather.wind_scale() == pytest.approx(0.4)
    assert forecast(weather, start + 2 * HOUR)[2] == pytest.approx(4)
    # Without a fresh reading, the entity's 5 m/s stands in on the sensor's
    # scale, before the forecast's 10 m/s.
    hass.states.async_set(WIND, STATE_UNAVAILABLE)
    assert weather.observed(start + 3 * HOUR, None, None)[2] == pytest.approx(2)
    assert current(weather, start)[2] == pytest.approx(2)
    reloaded = WeatherInputs(hass, ENTITY_ID, wind_id=WIND)
    assert reloaded.wind_scale() == 1
    reloaded.wind_calibration = weather.wind_calibration
    assert reloaded.wind_scale() == pytest.approx(0.4)
    # Without a sensor, no wind scale is learned, so the forecast's wind stands.
    unscaled = WeatherInputs(hass, ENTITY_ID)
    await unscaled.async_refresh(start)
    for step in range(12):
        unscaled.observed(start + step * QUARTER, None, None, 4.0)
    assert unscaled.wind_calibration == NO_WIND_CALIBRATION
    assert unscaled.wind_scale() == 1
    assert forecast(unscaled, start + 2 * HOUR)[2] == pytest.approx(10)


@pytest.mark.asyncio
async def test_pv_calibrates_without_irradiance(hass):
    weather = weather_with(
        hass, attributes={**CELSIUS, "temperature": 10}, state="sunny"
    )

    def observe(at: datetime):
        # The PV gives 2 kW per unit of the weather's sunshine.
        weather.observed(at, None, 2 * current(weather, at)[1])

    start = NOON - 2 * HOUR
    observe(start)
    # A single sunny quarter is not enough to calibrate the PV.
    assert weather.pv_scale() is None
    for quarter in range(1, 8):
        observe(start + quarter * QUARTER)
    assert weather.observed(NOON, None, 1) == pytest.approx((10, 0.5, None))
    # Without a PV reading, the weather's own sunshine is left as it is.
    assert weather.observed(NOON, None, None) == (10, about(SUN[12]), None)


@pytest.mark.asyncio
async def test_a_passing_cloud_does_not_calibrate_the_sunshine(hass):
    weather = weather_with(
        hass, attributes={**CELSIUS, "temperature": 10}, state="partlycloudy"
    )
    # Under a partly cloudy sky, a passing cloud cuts irradiance to 50 W/m².
    assert weather.observed(NOON, 50, None) == (10, 0.05, None)
    assert current(weather, NOON)[1] == about(SUN[12] * 0.5)


@pytest.mark.asyncio
async def test_forecast_covers_valid_rows_and_interpolates_longer_steps(hass):
    hass.states.async_set(ENTITY_ID, "sunny", {**CELSIUS, "temperature": 20})
    first = NOON + timedelta(minutes=15)
    last = first + 3 * HOUR
    night = NOON + 12 * HOUR
    serve(
        hass,
        {
            "weather.other": {"forecast": [row(NOON, temperature=99)]},
            ENTITY_ID: {
                "forecast": [
                    {"datetime": last, "temperature": "nan", "condition": "cloudy"},
                    row(night, temperature=7),
                    row(NOON - 2 * HOUR, temperature=19),
                    None,
                    {"datetime": ["not", "a", "timestamp"], "temperature": 99},
                    {"datetime": "bad timestamp", "temperature": 99},
                    row(NOON.replace(tzinfo=None), temperature=99),
                    row(first + HOUR, temperature=True, condition=[]),
                    row(
                        first.astimezone(timezone(timedelta(hours=5, minutes=30))),
                        temperature=18,
                        cloud_coverage=25,
                        condition="cloudy",
                    ),
                ]
            },
        },
    )
    weather = WeatherInputs(hass, ENTITY_ID)
    await weather.async_refresh(NOON)
    # The step under way is kept, and steps of up to six hours interpolated.
    assert forecast(weather, NOON - 2 * HOUR) == (19, None, None)
    assert forecast(weather, NOON) == pytest.approx((19 - 2 / 2.25, None, None))
    for hour, clear in ((13, 0.75 - 0.55 / 4), (14, 0.75 - 0.55 * 7 / 12)):
        # A missing temperature in the next step holds the one before.
        assert forecast(weather, NOON.replace(hour=hour)) == pytest.approx(
            (18, SUN[hour] * clear, None), abs=1e-5
        )
    # A temperature that is not a number is unknown.
    assert forecast(weather, last) == (None, about(SUN[15.25] * 0.2), None)
    assert forecast(weather, night) == (7, 0.0, None)
    assert forecast(weather, night + HOUR) == MISSING


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "traceback"),
    [
        (HomeAssistantError, False),
        (TimeoutError, False),
        (probatio.Invalid, False),
        (RuntimeError, True),
    ],
)
async def test_forecast_failures_have_a_traceback_only_when_unexpected(
    hass, caplog, error, traceback
):
    caplog.set_level("INFO", logger=WeatherInputs.__module__)
    hass.states.async_set(ENTITY_ID, "sunny", CELSIUS)
    serve(hass, error("provider failed"))
    await WeatherInputs(hass, ENTITY_ID).async_refresh(NOON)
    (record,) = records(caplog)
    assert (record.levelname, record.getMessage()) == FAILED
    assert bool(record.exc_info) is traceback


@pytest.mark.asyncio
async def test_forecast_cache_keeps_valid_hours_when_the_provider_fails(hass):
    hass.states.async_set(ENTITY_ID, "sunny", CELSIUS)
    calls = serve(
        hass,
        forecast_rows(row(NOON, temperature=14), row(NOON + HOUR, temperature=16)),
        HomeAssistantError("provider failed"),
    )
    weather = WeatherInputs(hass, ENTITY_ID)
    await weather.async_refresh(NOON)
    # The hourly forecast is asked of the weather entity.
    (request,) = calls
    assert request.data == {"type": "hourly", "entity_id": ENTITY_ID}
    cached_at = NOON + 30 * MINUTE
    # The forecast is asked for at most every 30 minutes.
    await weather.async_refresh(cached_at - MINUTE)
    assert len(calls) == 1
    assert forecast(weather, cached_at) == (15, None, None)

    await weather.async_refresh(cached_at)
    assert len(calls) == 2
    # Transient provider failures keep still-valid cached hours.
    assert forecast(weather, cached_at) == (15, None, None)
    assert forecast(weather, NOON + HOUR) == (16, None, None)
    # A failed request waits as long as one that succeeded.
    await weather.async_refresh(cached_at + MINUTE)
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_forecast_cache_prunes_ended_hours_and_keeps_the_one_under_way(hass):
    hass.states.async_set(ENTITY_ID, "sunny", CELSIUS)
    serve(
        hass,
        forecast_rows(row(NOON, temperature=14), row(NOON + HOUR, temperature=16)),
        {ENTITY_ID: {"forecast": "invalid"}},
        # Providers drop the hour under way once it has started.
        forecast_rows(row(NOON + 2 * HOUR, temperature=18)),
        forecast_rows(),
    )
    weather = WeatherInputs(hass, ENTITY_ID)
    await weather.async_refresh(NOON)
    await weather.async_refresh(NOON + HOUR)
    # Ended hours are pruned even when the answer is invalid.
    assert weather.weather_at(NOON + HOUR)(NOON) == MISSING
    assert forecast(weather, NOON + HOUR) == (16, None, None)

    await weather.async_refresh(NOON + 90 * MINUTE)
    assert forecast(weather, NOON + 90 * MINUTE) == (17, None, None)
    await weather.async_refresh(NOON + 2 * HOUR)
    assert weather.weather_at(NOON + 2 * HOUR)(NOON + HOUR) == MISSING
    assert forecast(weather, NOON + 2 * HOUR) == (18, None, None)


@pytest.mark.asyncio
async def test_transient_empty_forecast_keeps_cached_future_hours(hass, caplog):
    caplog.set_level("INFO", logger=WeatherInputs.__module__)
    hass.states.async_set(ENTITY_ID, "sunny", CELSIUS)
    serve(
        hass,
        forecast_rows(
            row(NOON, temperature=14),
            row(NOON + HOUR, temperature=16),
            row(NOON + 2 * HOUR, temperature=18),
        ),
        HomeAssistantError("provider failed"),
        forecast_rows(),
    )
    weather = WeatherInputs(hass, ENTITY_ID)
    await weather.async_refresh(NOON)
    await weather.async_refresh(NOON + 30 * MINUTE)
    await weather.async_refresh(NOON + HOUR)
    # Empty response neither drops valid future hours nor logs recovery.
    assert forecast(weather, NOON + 2 * HOUR) == (18, None, None)
    assert logged(caplog) == [FAILED]


@pytest.mark.asyncio
async def test_stale_only_forecast_keeps_cache_and_backward_clock_bypasses_ttl(
    hass, caplog
):
    caplog.set_level("INFO", logger=WeatherInputs.__module__)
    hass.states.async_set(ENTITY_ID, "sunny", CELSIUS)
    calls = serve(
        hass,
        forecast_rows(
            row(NOON, temperature=14),
            row(NOON + HOUR, temperature=16),
            row(NOON + 2 * HOUR, temperature=18),
        ),
        HomeAssistantError("provider failed"),
        # Only rows that ended hours ago.
        forecast_rows(row(NOON - 3 * HOUR, temperature=5)),
        # After a backward clock step, TTL does not block a fresh fetch.
        forecast_rows(row(NOON, temperature=12), row(NOON + HOUR, temperature=13)),
    )
    weather = WeatherInputs(hass, ENTITY_ID)
    await weather.async_refresh(NOON)
    await weather.async_refresh(NOON + 30 * MINUTE)
    await weather.async_refresh(NOON + HOUR)
    assert forecast(weather, NOON + 2 * HOUR) == (18, None, None)
    assert logged(caplog) == [FAILED]

    # Stepping the clock backward bypasses the 30-minute TTL and recovers.
    await weather.async_refresh(NOON + 10 * MINUTE)
    assert len(calls) == 4
    assert forecast(weather, NOON + HOUR) == (13, None, None)
    assert logged(caplog)[-1] == ("INFO", f"Hourly forecast from {ENTITY_ID} recovered")

    # Stale-only response with an empty cache does not lock out for 30 min.
    serve(
        hass,
        forecast_rows(row(NOON - 5 * HOUR, temperature=5)),
        forecast_rows(row(NOON, temperature=11)),
    )
    empty_weather = WeatherInputs(hass, ENTITY_ID)
    await empty_weather.async_refresh(NOON)
    await empty_weather.async_refresh(NOON + 5 * MINUTE)
    assert forecast(empty_weather, NOON + 5 * MINUTE) == (11, None, None)


@pytest.mark.asyncio
async def test_empty_or_failed_startup_forecast_retries_immediately(hass):
    hass.states.async_set(ENTITY_ID, "sunny", CELSIUS)
    serve(
        hass,
        HomeAssistantError("startup timeout"),
        {ENTITY_ID: {"forecast": "invalid"}},
        forecast_rows(),
        forecast_rows(row(NOON, temperature=14)),
    )
    weather = WeatherInputs(hass, ENTITY_ID)
    # With an empty cache, failures and empty answers do not lock out for 30 min.
    for minutes in (0, 5, 10, 15):
        await weather.async_refresh(NOON + minutes * MINUTE)
    assert forecast(weather, NOON + 15 * MINUTE) == (14, None, None)


@pytest.mark.asyncio
async def test_calm_forecast_wind_does_not_decay_wind_calibration(hass):
    weather = weather_with(
        hass,
        [row(NOON, temperature=0, wind_speed=0)],
        {**CELSIUS, "wind_speed_unit": "m/s"},
        "sunny",
        wind_id=WIND,
    )
    await weather.async_refresh(NOON)
    weather.wind_calibration = (500.0, 250.0)
    weather.observed(NOON, None, None, anemometer=0.0)
    assert weather.wind_calibration == (500.0, 250.0)


def test_row_start_normalizes_offsets_and_rejects_invalid_timestamps() -> None:
    from zoneinfo import ZoneInfo

    from custom_components.boreas_forecast.weather import _row_start

    morning = datetime(2026, 12, 7, 10, tzinfo=UTC)
    assert _row_start("2026-12-07T12:00:00+02:00") == morning
    parsed = _row_start(morning.astimezone(ZoneInfo("Europe/Tallinn")))
    assert parsed == morning and parsed.tzinfo is UTC
    for invalid in (
        None,
        "2026-12-07T07:00:00",
        "not a time",
        "9999-12-31T24:00:00",
        "0001-01-01T00:00:00+05:00",
    ):
        assert _row_start(invalid) is None


@pytest.mark.asyncio
async def test_post_restart_bridging_covers_second_half_of_quarter_and_hour(hass):
    # Met.no omits the current hour; live entity briefly lacks current temperature.
    weather = weather_with(
        hass,
        [row(NOON + HOUR, temperature=5, condition="cloudy")],
        CELSIUS,
        "exceptional",
    )
    now = NOON + timedelta(minutes=10)
    await weather.async_refresh(now)
    lookup = weather.weather_at(now)
    # Quarter midpoint (12:07:30) is before now (12:10), yet still bridges to 13:00.
    assert lookup(NOON + timedelta(minutes=7, seconds=30))[0] == 5
    # Hour midpoint (12:30) queried at 12:40 still returns a temperature.
    later = NOON + timedelta(minutes=40)
    assert weather.weather_at(later).temperature(NOON + timedelta(minutes=30)) == 5


@pytest.mark.asyncio
async def test_forecast_end_extends_to_weather_forecast_up_to_14_days(hass):
    weather = weather_with(
        hass,
        [row(NOON + timedelta(days=9), temperature=2)],
        CELSIUS,
    )
    assert weather.forecast_end(NOON) == NOON + timedelta(days=4)
    await weather.async_refresh(NOON)
    assert weather.forecast_end(NOON) == NOON + timedelta(days=9, hours=1)
    # Capped at 14 days even if a provider lists further ahead.
    weather2 = weather_with(
        hass,
        [row(NOON + timedelta(days=20), temperature=2)],
        CELSIUS,
    )
    await weather2.async_refresh(NOON)
    assert weather2.forecast_end(NOON) == NOON + timedelta(days=14)


@pytest.mark.asyncio
async def test_sun_and_wind_calibration_are_clamped_to_bounds(hass):
    weather = weather_with(
        hass,
        [row(NOON, temperature=0, wind_speed=10)],
        {**CELSIUS, "wind_speed_unit": "m/s"},
        "sunny",
        wind_id=WIND,
    )
    await weather.async_refresh(NOON)
    weather.calibration = (10.0, 0.5, 0.0, 0.0)
    assert current(weather, NOON)[1] == about(SUN[12] * 0.25)
    weather.calibration = (10.0, 50.0, 0.0, 0.0)
    assert current(weather, NOON)[1] == 1.0
    weather.wind_calibration = (500.0, 5.0)
    assert weather.wind_scale() == 0.1
    weather.wind_calibration = (500.0, 5000.0)
    assert weather.wind_scale() == 3.0


@pytest.mark.asyncio
async def test_each_forecast_outage_is_reported_once(hass, caplog):
    caplog.set_level("INFO", logger=WeatherInputs.__module__)
    hass.states.async_set(ENTITY_ID, "sunny", CELSIUS)
    failure = HomeAssistantError("provider failed")
    serve(
        hass,
        failure,
        failure,
        {ENTITY_ID: {"forecast": "invalid"}},
        forecast_rows(row(NOON + 2 * HOUR, temperature=14)),
        failure,
    )
    weather = WeatherInputs(hass, ENTITY_ID)
    recovered = ("INFO", f"Hourly forecast from {ENTITY_ID} recovered")

    await weather.async_refresh(NOON)
    await weather.async_refresh(NOON + 30 * MINUTE)
    assert logged(caplog) == [FAILED]
    # An invalid answer is no recovery.
    await weather.async_refresh(NOON + HOUR)
    assert logged(caplog) == [FAILED]
    await weather.async_refresh(NOON + 90 * MINUTE)
    assert logged(caplog) == [FAILED, recovered]
    await weather.async_refresh(NOON + 2 * HOUR)
    assert logged(caplog) == [FAILED, recovered, FAILED]


@pytest.mark.asyncio
async def test_live_readings_lead_to_the_first_step_after_a_restart(hass):
    now = NOON + timedelta(minutes=20)
    # Like Met.no, the hour under way is not listed.
    weather = weather_with(
        hass,
        [
            row(NOON + hours * HOUR, temperature=temperature, condition="cloudy")
            for hours, temperature in ((1, 5), (2, 7))
        ],
        {**CELSIUS, "temperature": 3},
        "sunny",
        temperature_id=OUTDOOR,
    )
    hass.states.async_set(
        OUTDOOR, "1", {"unit_of_measurement": UnitOfTemperature.CELSIUS}
    )
    await weather.async_refresh(now)
    lookup = weather.weather_at(now)
    assert lookup(now)[0] == 1
    # The sensor's reading and the entity's clear sky lead to the first step.
    for minutes, temperature, clear in (
        (30, 2, 0.8),
        (45, 3.5, 0.5),
        (60, 5, 0.2),
        (90, 6, 0.2),
    ):
        at = NOON + timedelta(minutes=minutes)
        assert lookup.temperature(at) == pytest.approx(temperature)
        sun = SUN[12 + minutes / 60] * clear
        assert lookup(at) == pytest.approx((temperature, sun, None), abs=1e-5)
    # Not before now, nor towards a first step more than six hours ahead.
    assert lookup.temperature(NOON) is None
    assert weather.weather_at(NOON - 6 * HOUR).temperature(NOON) is None


@pytest.mark.asyncio
async def test_entity_leads_on_the_sensor_scale_while_the_sensor_is_missing(hass):
    now = NOON + timedelta(minutes=20)
    weather = weather_with(
        hass,
        [row(NOON + HOUR, temperature=5, condition="cloudy")],
        {**CELSIUS, "temperature": 3},
        temperature_id=OUTDOOR,
    )
    # The sensor, missing for now, has read 2 K below the forecast.
    weather.offset = ((-200.0, 100.0),) * 24
    assert weather.offsets() == (-2.0,) * 24
    await weather.async_refresh(now)
    lookup = weather.weather_at(now)
    # The entity's 3 °C leads to the forecast's 5 °C, both 2 K lower.
    assert lookup(now)[0] == 1
    for minutes, temperature in ((30, 1.5), (50, 2.5), (60, 3)):
        assert lookup.temperature(NOON + timedelta(minutes=minutes)) == (
            pytest.approx(temperature)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [None, STATE_UNKNOWN, STATE_UNAVAILABLE])
async def test_no_forecast_is_asked_of_an_entity_that_is_not_ready(hass, caplog, state):
    caplog.set_level("INFO", logger=WeatherInputs.__module__)
    calls = serve(hass, forecast_rows(row(NOON, temperature=5)))
    if state is not None:
        hass.states.async_set(ENTITY_ID, state, CELSIUS)
    weather = WeatherInputs(hass, ENTITY_ID)
    await weather.async_refresh(NOON)
    assert calls == []
    assert logged(caplog) == []
    assert forecast(weather, NOON) == MISSING

    # Once it is ready, the forecast is asked for at once.
    hass.states.async_set(ENTITY_ID, "cloudy", CELSIUS)
    await weather.async_refresh(NOON + MINUTE)
    assert len(calls) == 1
    assert forecast(weather, NOON) == (5, None, None)


@pytest.mark.asyncio
async def test_a_missing_forecast_service_is_reported_once(hass, caplog):
    caplog.set_level("INFO", logger=WeatherInputs.__module__)
    weather = weather_with(hass, state="sunny")
    await weather.async_refresh(NOON)
    await weather.async_refresh(NOON + HOUR)

    (record,) = records(caplog)
    assert record.levelname == "WARNING"
    assert record.getMessage().startswith(f"Hourly forecast from {ENTITY_ID} failed")
    assert not record.exc_info
    assert forecast(weather, NOON) == MISSING
    assert current(weather, NOON) == (None, about(SUN[12]), None)


@pytest.mark.asyncio
async def test_lookup_range_matches_pointwise_calls_across_day_and_night(hass):
    now = NOON + timedelta(minutes=20)
    weather = weather_with(
        hass,
        [
            row(NOON + HOUR, temperature=5, condition="cloudy", wind_speed=10),
            row(NOON + 2 * HOUR, temperature=4, condition="sunny", wind_speed=12),
            row(NOON + 12 * HOUR, temperature=1, condition="sunny"),
        ],
        {**CELSIUS, "temperature": 3, "wind_speed": 6, "wind_speed_unit": "m/s"},
        "sunny",
        temperature_id=OUTDOOR,
    )
    hass.states.async_set(
        OUTDOOR, "1", {"unit_of_measurement": UnitOfTemperature.CELSIUS}
    )
    weather.calibration = (10.0, 8.0, 0.0, 0.0)
    await weather.async_refresh(now)
    lookup = weather.weather_at(now)
    start = NOON + QUARTER
    end = NOON + 4 * HOUR
    times, temps, suns, winds = lookup.lookup_range(start, end)
    assert times == [start + i * QUARTER for i in range(len(times))]
    assert len(times) == 11  # Stops where hourly forecast ends after 14:00..15:00.
    for i, at in enumerate(times):
        point = lookup(at + QUARTER / 2)
        assert temps[i] == pytest.approx(point.temperature)
        if point.sunshine is None:
            assert suns[i] != suns[i]
        else:
            assert suns[i] == pytest.approx(point.sunshine)
        if point.wind is None:
            assert winds[i] != winds[i]
        else:
            assert winds[i] == pytest.approx(point.wind)
    # Empty range when no weather temperature is available.
    empty_times, empty_temps, _, _ = lookup.lookup_range(
        NOON + 20 * HOUR, NOON + 22 * HOUR
    )
    assert empty_times == [] and len(empty_temps) == 0
