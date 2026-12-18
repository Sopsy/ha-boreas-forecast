"""Read Home Assistant weather inputs for the heating model."""

import asyncio
import logging
from bisect import bisect_right
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from math import radians, sin
from operator import itemgetter
from typing import NamedTuple, cast

import probatio
from astral.sun import elevation  # type: ignore[import-untyped]
from homeassistant.components.weather import (
    ATTR_CONDITION_CLEAR_NIGHT,
    ATTR_CONDITION_CLOUDY,
    ATTR_CONDITION_FOG,
    ATTR_CONDITION_HAIL,
    ATTR_CONDITION_LIGHTNING,
    ATTR_CONDITION_LIGHTNING_RAINY,
    ATTR_CONDITION_PARTLYCLOUDY,
    ATTR_CONDITION_POURING,
    ATTR_CONDITION_RAINY,
    ATTR_CONDITION_SNOWY,
    ATTR_CONDITION_SNOWY_RAINY,
    ATTR_CONDITION_SUNNY,
    ATTR_CONDITION_WINDY,
    ATTR_CONDITION_WINDY_VARIANT,
    ATTR_FORECAST_CLOUD_COVERAGE,
    ATTR_FORECAST_CONDITION,
    ATTR_FORECAST_TEMP,
    ATTR_FORECAST_TIME,
    ATTR_FORECAST_WIND_SPEED,
    ATTR_WEATHER_CLOUD_COVERAGE,
    ATTR_WEATHER_TEMPERATURE,
    ATTR_WEATHER_TEMPERATURE_UNIT,
    ATTR_WEATHER_WIND_SPEED,
    ATTR_WEATHER_WIND_SPEED_UNIT,
    SERVICE_GET_FORECASTS,
)
from homeassistant.components.weather import DOMAIN as WEATHER_DOMAIN
from homeassistant.const import STATE_UNAVAILABLE
from homeassistant.core import HomeAssistant, State
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.sun import get_astral_observer

from .const import HOUR, Weather, quarter_start
from .meter import (
    celsius,
    meters_per_second,
    optional_number,
    temperature_celsius,
    timestamp,
)

type SunCalibration = tuple[float, float, float, float]
# Decayed sum of local minus forecast temperatures, and its weight, by UTC hour.
type TemperatureOffset = tuple[tuple[float, float], ...]

_LOGGER = logging.getLogger(__name__)
_FORECAST_TTL = timedelta(minutes=30)
_FORECAST_TIMEOUT = 3
_SUN_DECAY = 0.98
# Each hour of the day weighs half after a week of quarters.
_OFFSET_DECAY = 0.5 ** (1 / 28)
# About a day of quarters before any offset applies.
_OFFSET_MIN_WEIGHT = 80.0
# An hour of the day departs from the overall offset as it gathers two days.
_OFFSET_PRIOR = 8.0
NO_OFFSET: TemperatureOffset = ((0.0, 0.0),) * 24
_CONDITION_CLEAR_FRACTION = {
    ATTR_CONDITION_SUNNY: 1.0,
    ATTR_CONDITION_CLEAR_NIGHT: 1.0,
    ATTR_CONDITION_WINDY: 0.8,
    ATTR_CONDITION_WINDY_VARIANT: 0.5,
    ATTR_CONDITION_PARTLYCLOUDY: 0.5,
    ATTR_CONDITION_CLOUDY: 0.2,
    ATTR_CONDITION_FOG: 0.1,
    ATTR_CONDITION_RAINY: 0.1,
    ATTR_CONDITION_SNOWY: 0.1,
    ATTR_CONDITION_SNOWY_RAINY: 0.1,
    ATTR_CONDITION_POURING: 0.0,
    ATTR_CONDITION_HAIL: 0.0,
    ATTR_CONDITION_LIGHTNING: 0.0,
    ATTR_CONDITION_LIGHTNING_RAINY: 0.0,
}


class _Conditions(NamedTuple):
    """Outdoor °C, the clear-sky fraction (0–1), and wind in m/s."""

    temperature: float | None = None
    clear: float | None = None
    wind: float | None = None


class _Readings(NamedTuple):
    """The local sensor and the weather entity's current conditions."""

    sensor: float | None
    weather: _Conditions


_UNKNOWN = _Conditions()
_START = itemgetter(0)


def _clear_fraction(cloud: object, condition: object) -> float | None:
    coverage = optional_number(cloud)
    if coverage is not None and 0 <= coverage <= 100:
        return 1.0 - coverage / 100.0
    return (
        _CONDITION_CLEAR_FRACTION.get(condition) if isinstance(condition, str) else None
    )


def _row_start(value: object) -> datetime | None:
    try:
        return timestamp(value)
    except ValueError:
        return None


def _adjust_sun(calibration: SunCalibration, proxy: float | None) -> float | None:
    xx, xy, _, _ = calibration
    if proxy is None or xx < 0.2:
        return proxy
    return min(1.0, proxy * min(2.0, max(0.25, xy / xx)))


def _weather(observer: object, at: datetime, conditions: _Conditions) -> Weather:
    """Turn the clear-sky fraction into sunshine at the sun's elevation."""
    temperature, clear, wind = conditions
    if conditions == _UNKNOWN:
        return Weather()
    # Use the same apparent (refraction-corrected) elevation as HA's Sun entity.
    angle = cast("float", elevation(observer, at))
    if angle <= 0:
        return Weather(temperature, 0.0, wind)
    return Weather(
        temperature, None if clear is None else clear * sin(radians(angle)), wind
    )


def _first(*values: float | None) -> float | None:
    return next((value for value in values if value is not None), None)


def _current(readings: _Readings, forecast: _Conditions) -> _Conditions:
    """Prefer the local sensor, then the forecast on its scale, then the entity."""
    sensor, weather = readings
    return _Conditions(
        _first(sensor, forecast.temperature, weather.temperature),
        _first(weather.clear, forecast.clear),
        _first(weather.wind, forecast.wind),
    )


def _between(
    first: float | None, second: float | None, fraction: float
) -> float | None:
    if first is None or second is None:
        return first
    return first + (second - first) * fraction


def _forecast_at(
    hourly: list[tuple[datetime, _Conditions]], at: datetime
) -> _Conditions:
    """Interpolate hourly forecast values, which apply at the start of each hour."""
    index = bisect_right(hourly, at, key=_START) - 1
    if index < 0:
        return _UNKNOWN
    start, conditions = hourly[index]
    if at - start >= HOUR:
        return _UNKNOWN
    if index + 1 == len(hourly) or hourly[index + 1][0] - start != HOUR:
        return conditions
    fraction = (at - start) / HOUR
    return _Conditions(
        *(
            _between(first, second, fraction)
            for first, second in zip(conditions, hourly[index + 1][1], strict=True)
        )
    )


def _shifted(conditions: _Conditions, offset: float) -> _Conditions:
    temperature = conditions.temperature
    if temperature is None:
        return conditions
    return conditions._replace(temperature=temperature + offset)


def _offsets(offset: TemperatureOffset) -> tuple[float, ...]:
    """How much warmer the sensor reads than the forecast, by UTC hour."""
    total = sum(value for value, _ in offset)
    weight = sum(weight for _, weight in offset)
    if weight < _OFFSET_MIN_WEIGHT:
        return (0.0,) * 24
    overall = total / weight
    return tuple(
        (value + _OFFSET_PRIOR * overall) / (hour_weight + _OFFSET_PRIOR)
        for value, hour_weight in offset
    )


class ForecastLookup:
    """The weather at any time of the forecast, without the event loop."""

    def __init__(
        self,
        observer: object,
        readings: _Readings,
        hourly: list[tuple[datetime, _Conditions]],
        calibration: SunCalibration,
        offsets: tuple[float, ...],
        now: datetime,
    ) -> None:
        self._observer = observer
        self._readings = readings
        self._hourly = hourly
        self._calibration = calibration
        self._offsets = offsets
        self._current = quarter_start(now.astimezone(UTC))

    def __call__(self, at: datetime) -> Weather:
        """Use live readings for the quarter under way and the forecast later."""
        at = at.astimezone(UTC)
        conditions = _shifted(_forecast_at(self._hourly, at), self._offsets[at.hour])
        if quarter_start(at) == self._current:
            conditions = _current(self._readings, conditions)
        weather = _weather(self._observer, at, conditions)
        return weather._replace(
            sunshine=_adjust_sun(self._calibration, weather.sunshine)
        )

    def temperature(self, at: datetime) -> float | None:
        """Forecast temperature on the sensor's scale, without sunshine."""
        at = at.astimezone(UTC)
        return _shifted(_forecast_at(self._hourly, at), self._offsets[at.hour])[0]


class WeatherInputs:
    """Read outdoor temperature, sunshine, and wind from the configured inputs."""

    def __init__(
        self, hass: HomeAssistant, entity_id: str, temperature_id: str | None = None
    ) -> None:
        self._hass = hass
        self._entity_id = entity_id
        self._temperature_id = temperature_id
        self.calibration: SunCalibration = (0, 0, 0, 0)
        self.offset: TemperatureOffset = NO_OFFSET
        self._attempted_at: datetime | None = None
        self._failing = False
        self._hourly: list[tuple[datetime, _Conditions]] = []

    def _state(self) -> State | None:
        state = self._hass.states.get(self._entity_id)
        return state if state is not None and state.state != STATE_UNAVAILABLE else None

    def offsets(self) -> tuple[float, ...]:
        """How much warmer the local sensor reads than the forecast, by UTC hour."""
        return _offsets(self.offset)

    def pv_scale(self) -> float | None:
        """Sunshine per PV kW, once learned."""
        _, _, pv_xx, pv_xy = self.calibration
        return pv_xx / pv_xy if pv_xx >= 0.2 and pv_xy > 0 else None

    async def async_refresh(self, now: datetime) -> None:
        """Refresh the cached hourly forecast at most every 30 minutes."""
        entity_id = self._entity_id
        now = now.astimezone(UTC)
        self._hourly = [row for row in self._hourly if now - row[0] < HOUR]
        state = self._state()
        if state is None:
            self._attempted_at = None
            return
        if (
            self._attempted_at is not None
            and timedelta() <= now - self._attempted_at < _FORECAST_TTL
        ):
            return

        self._attempted_at = now
        try:
            async with asyncio.timeout(_FORECAST_TIMEOUT):
                response = await self._hass.services.async_call(
                    WEATHER_DOMAIN,
                    SERVICE_GET_FORECASTS,
                    {"type": "hourly"},
                    target={"entity_id": entity_id},
                    blocking=True,
                    return_response=True,
                )
        except Exception as err:  # Weather providers raise their own errors.
            if not self._failing:
                self._failing = True
                # Other errors are provider bugs, so log their traceback.
                expected = isinstance(
                    err, HomeAssistantError | TimeoutError | probatio.Invalid
                )
                _LOGGER.warning(
                    "Hourly forecast from %s failed: %s",
                    entity_id,
                    str(err) or type(err).__name__,
                    exc_info=not expected,
                )
            return

        entity = response.get(entity_id) if isinstance(response, Mapping) else None
        rows = entity.get("forecast") if isinstance(entity, Mapping) else None
        if not isinstance(rows, list):
            return
        if self._failing:
            self._failing = False
            _LOGGER.info("Hourly forecast from %s recovered", entity_id)

        attributes = state.attributes
        unit = attributes.get(ATTR_WEATHER_TEMPERATURE_UNIT)
        wind_unit = attributes.get(ATTR_WEATHER_WIND_SPEED_UNIT)
        # Providers list only hours that have not started; keep the one under way.
        hourly = {
            start: conditions for start, conditions in self._hourly if start <= now
        }
        for row in rows:
            if (
                not isinstance(row, Mapping)
                or (start := _row_start(row.get(ATTR_FORECAST_TIME))) is None
                or now - start >= HOUR
            ):
                continue
            conditions = _Conditions(
                celsius(row.get(ATTR_FORECAST_TEMP), unit),
                _clear_fraction(
                    row.get(ATTR_FORECAST_CLOUD_COVERAGE),
                    row.get(ATTR_FORECAST_CONDITION),
                ),
                meters_per_second(row.get(ATTR_FORECAST_WIND_SPEED), wind_unit),
            )
            if conditions != _UNKNOWN:
                hourly[start] = conditions
        self._hourly = sorted(hourly.items(), key=_START)

    def observed(
        self, at: datetime, irradiance: float | None, pv_kw: float | None
    ) -> Weather:
        """Describe a completed quarter and update the site calibrations.

        The forecast is moved by the learned offset, so forecasts use the
        temperature scale the model learned from.
        """
        at = at.astimezone(UTC)
        readings = self._live_readings()
        forecast = _forecast_at(self._hourly, at)
        observer = get_astral_observer(self._hass)
        temperature, proxy, wind = _weather(
            observer,
            at,
            _current(readings, _shifted(forecast, self.offsets()[at.hour])),
        )
        if (local := readings.sensor) is not None and (
            predicted := forecast.temperature
        ) is not None:
            offset = list(self.offset)
            total, weight = offset[at.hour]
            offset[at.hour] = (
                _OFFSET_DECAY * total + local - predicted,
                _OFFSET_DECAY * weight + 1,
            )
            self.offset = tuple(offset)
        sun = _adjust_sun(self.calibration, proxy)
        w_xx, w_xy, pv_xx, pv_xy = self.calibration
        measured = None if irradiance is None else min(1.0, irradiance / 1000)
        reference = measured if measured is not None else sun
        estimate = reference
        if measured is None and pv_kw is not None and pv_xx >= 0.2 and pv_xy > 0:
            estimate = min(1.0, pv_kw * (pv_xx / pv_xy))

        # Fit weather proxy -> irradiance, and sunshine -> PV kW, through zero.
        if measured is not None and proxy is not None and proxy >= 0.1:
            w_xx = _SUN_DECAY * w_xx + proxy**2
            w_xy = _SUN_DECAY * w_xy + proxy * measured
        if (
            reference is not None
            and reference >= 0.1
            and pv_kw is not None
            and pv_kw >= 0.05
        ):
            pv_xx = _SUN_DECAY * pv_xx + reference**2
            pv_xy = _SUN_DECAY * pv_xy + reference * pv_kw
        self.calibration = w_xx, w_xy, pv_xx, pv_xy
        return Weather(temperature, estimate, wind)

    def _live_readings(self) -> _Readings:
        sensor = (
            temperature_celsius(self._hass.states.get(self._temperature_id))
            if self._temperature_id
            else None
        )
        if (state := self._state()) is None:
            return _Readings(sensor, _UNKNOWN)
        attributes = state.attributes
        return _Readings(
            sensor,
            _Conditions(
                celsius(
                    attributes.get(ATTR_WEATHER_TEMPERATURE),
                    attributes.get(ATTR_WEATHER_TEMPERATURE_UNIT),
                ),
                _clear_fraction(
                    attributes.get(ATTR_WEATHER_CLOUD_COVERAGE), state.state
                ),
                meters_per_second(
                    attributes.get(ATTR_WEATHER_WIND_SPEED),
                    attributes.get(ATTR_WEATHER_WIND_SPEED_UNIT),
                ),
            ),
        )

    def weather_at(self, now: datetime) -> ForecastLookup:
        """Capture event-loop state so horizon sun elevations run in the executor."""
        return ForecastLookup(
            get_astral_observer(self._hass),
            self._live_readings(),
            self._hourly,
            self.calibration,
            self.offsets(),
            now,
        )
