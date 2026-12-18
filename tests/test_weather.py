"""Exercise the weather inputs with Home Assistant states and service responses."""

from datetime import UTC, datetime, timedelta, timezone

import pytest
import pytest_asyncio
from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN, UnitOfTemperature
from homeassistant.core import HomeAssistant, ServiceCall, SupportsResponse
from homeassistant.exceptions import HomeAssistantError

from custom_components.boreas_forecast.weather import WeatherInputs

ENTITY_ID = "weather.home"
OUTDOOR = "sensor.outdoor_temperature"
NOON = datetime(2026, 3, 20, 12, tzinfo=UTC)
HOUR = timedelta(hours=1)
MISSING = (None, None, None)


@pytest_asyncio.fixture
async def hass(tmp_path):
    hass = HomeAssistant(str(tmp_path))
    hass.config.latitude = 0.0
    hass.config.longitude = 0.0
    return hass


def register_forecasts(hass, handler):
    hass.services.async_register(
        "weather", "get_forecasts", handler, supports_response=SupportsResponse.ONLY
    )


def forecast_rows(*rows):
    return {ENTITY_ID: {"forecast": list(rows)}}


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
async def test_converts_observed_and_forecast_temperature(
    hass, unit, measured, predicted
):
    hass.states.async_set(
        ENTITY_ID, "sunny", {"temperature": measured, "temperature_unit": unit}
    )

    async def get_forecasts(call: ServiceCall):
        assert call.data == {"type": "hourly", "entity_id": ENTITY_ID}
        return forecast_rows(
            {
                "datetime": NOON.isoformat(),
                "temperature": predicted,
                "condition": "sunny",
            }
        )

    register_forecasts(hass, get_forecasts)
    weather = WeatherInputs(hass, ENTITY_ID, OUTDOOR)
    assert current(weather, NOON)[0] == pytest.approx(20.0)
    assert forecast(weather, NOON) == MISSING
    await weather.async_refresh(NOON)
    assert forecast(weather, NOON)[0] == pytest.approx(10.0)
    assert current(weather, NOON)[0] == pytest.approx(10.0)
    assert forecast(weather, NOON)[1] == current(weather, NOON)[1]

    hass.states.async_set(
        OUTDOOR, "32", {"unit_of_measurement": UnitOfTemperature.FAHRENHEIT}
    )
    assert current(weather, NOON)[0] == 0
    assert forecast(weather, NOON)[0] == pytest.approx(10.0)
    assert forecast(weather, NOON + HOUR) == MISSING

    for state, bad_unit in (
        (STATE_UNAVAILABLE, UnitOfTemperature.CELSIUS),
        ("nan", UnitOfTemperature.CELSIUS),
        ("76", UnitOfTemperature.CELSIUS),
        ("5", "W"),
    ):
        hass.states.async_set(OUTDOOR, state, {"unit_of_measurement": bad_unit})
        assert current(weather, NOON)[0] == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_sunshine_uses_home_solar_elevation_and_cloud_first(hass):
    weather = WeatherInputs(hass, ENTITY_ID)
    attrs = {"temperature": 21, "temperature_unit": UnitOfTemperature.CELSIUS}

    assert current(weather, NOON) == MISSING
    hass.states.async_set(ENTITY_ID, "sunny", attrs)
    temperature, clear, _ = current(weather, NOON)
    assert temperature == 21
    assert 0.95 < clear <= 1.0
    assert 0 < current(weather, NOON - 4 * HOUR)[1] < clear
    assert current(weather, NOON - 12 * HOUR) == (21, 0.0, None)

    hass.states.async_set(ENTITY_ID, "partlycloudy", attrs)
    assert current(weather, NOON)[1] == pytest.approx(clear * 0.5)
    hass.states.async_set(ENTITY_ID, "exceptional", attrs)
    assert current(weather, NOON)[1] is None
    hass.states.async_set(ENTITY_ID, "sunny", {**attrs, "cloud_coverage": 75})
    assert current(weather, NOON)[1] == pytest.approx(clear * 0.25)
    hass.config.longitude = 180
    assert current(weather, NOON) == (21, 0.0, None)

    hass.states.async_set(ENTITY_ID, STATE_UNAVAILABLE, attrs)
    assert current(weather, NOON) == MISSING
    hass.config.longitude = 0
    hass.states.async_set(ENTITY_ID, STATE_UNKNOWN, attrs)
    assert current(weather, NOON) == (21, None, None)
    hass.states.async_set(ENTITY_ID, "sunny", {**attrs, "temperature_unit": "invalid"})
    assert current(weather, NOON) == (None, clear, None)


@pytest.mark.asyncio
async def test_wind_is_converted_and_forecasts_are_interpolated(hass):
    hass.states.async_set(
        ENTITY_ID,
        "cloudy",
        {
            "temperature": 1,
            "temperature_unit": UnitOfTemperature.CELSIUS,
            "wind_speed": 36,
            "wind_speed_unit": "km/h",
        },
    )

    async def get_forecasts(_call: ServiceCall):
        return forecast_rows(
            {"datetime": NOON.isoformat(), "temperature": 0, "wind_speed": 18},
            {"datetime": (NOON + HOUR).isoformat(), "temperature": 4},
            {
                "datetime": (NOON + 2 * HOUR).isoformat(),
                "temperature": 8,
                "wind_speed": 900,
            },
        )

    register_forecasts(hass, get_forecasts)
    weather = WeatherInputs(hass, ENTITY_ID)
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

    hass.states.async_set(
        ENTITY_ID,
        "cloudy",
        {"temperature_unit": UnitOfTemperature.CELSIUS, "wind_speed": 3},
    )
    # The current quarter falls back to the forecast without a wind unit.
    assert current(weather, NOON)[2] == pytest.approx(5)


@pytest.mark.asyncio
async def test_local_sunshine_preference_and_forecast_calibration(hass):
    hass.states.async_set(
        ENTITY_ID, "sunny", {"temperature": 10, "temperature_unit": "°C"}
    )

    async def get_forecasts(_call: ServiceCall):
        return forecast_rows(
            {
                "datetime": (NOON + HOUR).isoformat(),
                "temperature": 12,
                "condition": "sunny",
            }
        )

    register_forecasts(hass, get_forecasts)
    weather = WeatherInputs(hass, ENTITY_ID)
    await weather.async_refresh(NOON)
    future = NOON + HOUR
    raw_forecast = forecast(weather, future)[1]
    temp, clear, _ = current(weather, NOON)
    assert weather.observed(NOON, None, 5 * clear) == (temp, clear, None)
    for quarter in range(12):
        at = NOON - timedelta(minutes=15 * (11 - quarter))
        assert weather.observed(at, 600, 3) == (10, 0.6, None)

    assert weather.observed(NOON, None, 1.5)[1] == pytest.approx(0.3)
    assert weather.observed(NOON, 0, 3) == (10, 0, None)
    assert weather.observed(NOON, None, 0) == (10, 0, None)
    assert weather.observed(NOON, None, None) == current(weather, NOON)
    assert forecast(weather, future)[0] == 12
    assert 0.4 < forecast(weather, future)[1] < raw_forecast
    reloaded = WeatherInputs(hass, ENTITY_ID)
    reloaded.calibration = weather.calibration
    assert current(reloaded, NOON) == current(weather, NOON)


@pytest.mark.asyncio
async def test_forecast_follows_the_local_sensor_by_hour_of_day(hass):
    hass.states.async_set(
        ENTITY_ID, "cloudy", {"temperature_unit": UnitOfTemperature.CELSIUS}
    )
    start = NOON - 24 * HOUR

    async def get_forecasts(_call: ServiceCall):
        return forecast_rows(
            *(
                {"datetime": (start + i * HOUR).isoformat(), "temperature": -3}
                for i in range(26)
            )
        )

    register_forecasts(hass, get_forecasts)
    weather = WeatherInputs(hass, ENTITY_ID, OUTDOOR)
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
        observe(start + quarter * timedelta(minutes=15))
    # Less than a day of quarters is not enough to move the forecast.
    assert weather.offsets() == (0.0,) * 24
    assert forecast(weather, NOON + HOUR)[0] == -3
    for quarter in range(79, 96):
        observe(start + quarter * timedelta(minutes=15))

    # Each hour departs from the overall offset as far as its data allows.
    weight = sum(0.5 ** (k / 28) for k in range(4))
    overall = (-2 * 23 - 4) / 24

    def expected(difference: float) -> float:
        return (difference * weight + 8 * overall) / (weight + 8)

    offsets = weather.offsets()
    assert offsets[13] == pytest.approx(expected(-2))
    assert offsets[12] == pytest.approx(expected(-4))
    assert forecast(weather, NOON + HOUR)[0] == pytest.approx(-3 + expected(-2))
    assert (
        weather.weather_at(NOON).temperature(NOON + HOUR)
        == forecast(weather, NOON + HOUR)[0]
    )

    # Without the sensor, the forecast stands in on the sensor's scale.
    learned = weather.offset
    hass.states.async_set(OUTDOOR, STATE_UNAVAILABLE)
    assert weather.observed(NOON, None, None)[0] == pytest.approx(-3 + offsets[12])
    assert weather.offset == learned


@pytest.mark.asyncio
async def test_pv_calibrates_without_irradiance(hass):
    hass.states.async_set(
        ENTITY_ID, "sunny", {"temperature": 10, "temperature_unit": "°C"}
    )
    weather = WeatherInputs(hass, ENTITY_ID)
    for hour in (9, 10, 11):
        at = NOON.replace(hour=hour)
        sun = current(weather, at)[1]
        weather.observed(at, None, 2 * sun)
    assert weather.observed(NOON, None, 1) == pytest.approx((10, 0.5, None))
    assert weather.observed(NOON, None, None) == current(weather, NOON)


@pytest.mark.asyncio
async def test_forecast_only_covers_valid_hourly_rows(hass):
    hass.states.async_set(
        ENTITY_ID,
        "sunny",
        {"temperature": 20, "temperature_unit": UnitOfTemperature.CELSIUS},
    )
    first = NOON + timedelta(minutes=15)
    last = first + 3 * HOUR
    night = NOON + 12 * HOUR

    async def get_forecasts(_call):
        return {
            "weather.other": {
                "forecast": [{"datetime": NOON.isoformat(), "temperature": 99}]
            },
            ENTITY_ID: {
                "forecast": [
                    {"datetime": last, "temperature": "nan", "condition": "cloudy"},
                    {"datetime": night.isoformat(), "temperature": 7},
                    {"datetime": (NOON - 2 * HOUR).isoformat(), "temperature": 19},
                    None,
                    {"datetime": ["not", "a", "timestamp"], "temperature": 99},
                    {"datetime": "bad timestamp", "temperature": 99},
                    {
                        "datetime": NOON.replace(tzinfo=None).isoformat(),
                        "temperature": 99,
                    },
                    {
                        "datetime": (first + HOUR).isoformat(),
                        "temperature": True,
                        "condition": [],
                    },
                    {
                        "datetime": first.astimezone(
                            timezone(timedelta(hours=5, minutes=30))
                        ).isoformat(),
                        "temperature": 18,
                        "cloud_coverage": 25,
                        "condition": "cloudy",
                    },
                ]
            },
        }

    register_forecasts(hass, get_forecasts)
    weather = WeatherInputs(hass, ENTITY_ID)
    await weather.async_refresh(NOON)
    assert forecast(weather, NOON - 2 * HOUR) == MISSING
    assert forecast(weather, NOON) == MISSING
    at = first + timedelta(minutes=45)
    assert forecast(weather, at) == pytest.approx(
        (18, current(weather, at)[1] * 0.75, None)
    )
    assert forecast(weather, first + HOUR) == MISSING
    assert forecast(weather, first + 2 * HOUR) == MISSING
    temperature, sun, _ = forecast(weather, last)
    assert temperature is None
    assert sun == pytest.approx(current(weather, last)[1] * 0.2)
    assert forecast(weather, night) == (7, 0.0, None)
    assert forecast(weather, night + HOUR) == MISSING


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "traceback"),
    [(HomeAssistantError, False), (TimeoutError, False), (RuntimeError, True)],
)
async def test_forecast_cache_retains_valid_hours_on_failure_and_prunes_expired(
    hass, caplog, error, traceback
):
    caplog.set_level("INFO", logger=WeatherInputs.__module__)
    hass.states.async_set(
        ENTITY_ID, "sunny", {"temperature_unit": UnitOfTemperature.CELSIUS}
    )
    calls = 0

    async def get_forecasts(_call):
        nonlocal calls
        calls += 1
        if calls in (2, 5, 6):
            raise error("provider failed")
        if calls == 3:
            return {ENTITY_ID: {"forecast": "invalid"}}
        # Providers drop the hour under way once it has started.
        first = NOON + HOUR if calls == 4 else NOON
        return forecast_rows(
            *(
                {"datetime": start.isoformat(), "temperature": temperature}
                for start, temperature in ((NOON, 14), (NOON + HOUR, 16))
                if start >= first
            )
        )

    register_forecasts(hass, get_forecasts)
    weather = WeatherInputs(hass, ENTITY_ID)
    await weather.async_refresh(NOON)
    cached_at = NOON + timedelta(minutes=30)
    await weather.async_refresh(cached_at - timedelta(minutes=1))
    assert calls == 1
    assert forecast(weather, cached_at) == (15, None, None)

    await weather.async_refresh(cached_at)
    assert calls == 2
    (record,) = caplog.records
    assert (record.levelname, record.getMessage()) == (
        "WARNING",
        f"Hourly forecast from {ENTITY_ID} failed: provider failed",
    )
    assert bool(record.exc_info) is traceback
    # Transient provider failures keep still-valid cached hours instead of wiping them.
    assert forecast(weather, cached_at) == (15, None, None)
    assert forecast(weather, NOON + HOUR) == (16, None, None)
    assert current(weather, cached_at)[1] > 0
    await weather.async_refresh(cached_at + timedelta(minutes=1))
    assert calls == 2
    await weather.async_refresh(NOON + HOUR)
    assert calls == 3
    # Expired hours are pruned even when the refresh payload is invalid.
    assert forecast(weather, NOON) == MISSING
    assert forecast(weather, NOON + HOUR) == (16, None, None)
    assert "recovered" not in caplog.text
    await weather.async_refresh(NOON + HOUR + timedelta(minutes=30))
    # The hour under way is kept after the provider dropped it.
    assert forecast(weather, NOON + HOUR) == (16, None, None)
    assert caplog.text.count(f"Hourly forecast from {ENTITY_ID} recovered") == 1
    await weather.async_refresh(NOON + 2 * HOUR)
    assert forecast(weather, NOON + HOUR) == MISSING
    # Each outage is reported once.
    await weather.async_refresh(NOON + 3 * HOUR)
    assert calls == 6
    assert caplog.text.count("failed: provider failed") == 2


@pytest.mark.asyncio
async def test_missing_entity_or_service_is_nonfatal(hass):
    weather = WeatherInputs(hass, ENTITY_ID)
    await weather.async_refresh(NOON)
    assert current(weather, NOON) == forecast(weather, NOON) == MISSING

    hass.states.async_set(
        ENTITY_ID, "sunny", {"temperature_unit": UnitOfTemperature.CELSIUS}
    )
    await weather.async_refresh(NOON)
    assert current(weather, NOON)[1] > 0
    assert forecast(weather, NOON) == MISSING
