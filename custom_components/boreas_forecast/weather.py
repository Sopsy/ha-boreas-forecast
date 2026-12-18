"""Read Home Assistant weather inputs for the heating model."""

import asyncio
import logging
from bisect import bisect_right
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from math import nan
from operator import itemgetter
from typing import NamedTuple

import numpy as np
import probatio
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
    DOMAIN as WEATHER_DOMAIN,
    SERVICE_GET_FORECASTS,
    WeatherEntityCapabilityAttribute,
    WeatherEntityStateAttribute,
)
from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import HomeAssistant, State
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util

from .const import (
    CLEAR_SKY_IRRADIANCE,
    HOUR,
    QUARTER,
    QUARTER_SECONDS,
    WIND_SCALE_BOUNDS,
    Weather,
    quarter_start,
)
from .helpers import Array
from .meter import (
    celsius,
    meters_per_second,
    optional_number,
    temperature_celsius,
    wind_ms,
)
from .solar import apparent_sun_heights

type SunCalibration = tuple[float, float, float, float]
# Decayed sums of forecast wind squared and times the wind sensor's.
type WindCalibration = tuple[float, float]
# Decayed sum of local minus forecast temperatures, and its weight, by UTC hour.
type TemperatureOffset = tuple[tuple[float, float], ...]

_LOGGER = logging.getLogger(__name__)
# Steps this far apart, as some providers give later in their forecast, are
# interpolated, and the live readings bridge to a first step this far ahead.
_LONGEST_STEP = timedelta(hours=6)
_FORECAST_TTL = timedelta(minutes=30)
_FORECAST_TIMEOUT = 3
_SUN_DECAY = 0.98
# A sun calibration applies after the weight of three full-sun quarters, about
# an hour of full sun or two of 0.7 sunshine, so a passing cloud does not set
# it. The least sunshine, and PV kW, a quarter is fitted with.
_SUN_MIN_WEIGHT = 3.0
_LEAST_SUN = 0.1
_LEAST_PV = 0.05
# Each hour of the day weighs half after a week of quarters.
_OFFSET_DECAY = 0.5 ** (1 / 28)
# About a day of quarters before any offset applies.
_OFFSET_MIN_WEIGHT = 80.0
# An hour of the day departs from the overall offset as it gathers two days.
_OFFSET_PRIOR = 8.0
NO_OFFSET: TemperatureOffset = ((0.0, 0.0),) * 24
# The wind scale weighs half after a week of quarters, and applies after about
# four hours of 5 m/s forecast wind.
_WIND_DECAY = 0.5 ** (1 / 672)
_WIND_MIN_WEIGHT = 400.0
NO_WIND_CALIBRATION: WindCalibration = (0.0, 0.0)
# Default and maximum forecast horizons.
_DEFAULT_HORIZON = timedelta(days=4)
_MAX_HORIZON = timedelta(days=14)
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
    """The local sensors and the weather entity's current conditions."""

    sensor: float | None
    weather: _Conditions
    wind: float | None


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
    """Parse an offset-aware forecast timestamp and normalize it to UTC."""
    try:
        parsed: object = (
            dt_util.parse_datetime(value, raise_on_error=True)
            if isinstance(value, str)
            else value
        )
        if (
            not isinstance(parsed, datetime)
            or parsed.tzinfo is None
            or parsed.utcoffset() is None
        ):
            return None
        return parsed.astimezone(UTC)
    except ValueError, OverflowError:
        return None


def _sun_factor(calibration: SunCalibration) -> float | None:
    xx, xy, _, _ = calibration
    if xx < _SUN_MIN_WEIGHT:
        return None
    return min(2.0, max(0.25, xy / xx))


def _adjust_sun(calibration: SunCalibration, proxy: float | None) -> float | None:
    if proxy is None or (factor := _sun_factor(calibration)) is None:
        return proxy
    return min(1.0, proxy * factor)


def _fitted(
    sums: tuple[float, float], decay: float, x: float, y: float
) -> tuple[float, float]:
    """Decay the sums of x² and x·y of a fit through zero, and add a point."""
    xx, xy = sums
    return decay * xx + x**2, decay * xy + x * y


def _weather(
    location: tuple[float, float], at: datetime, conditions: _Conditions
) -> Weather:
    """Turn the clear-sky fraction into sunshine at the sun's apparent elevation."""
    temperature, clear, wind = conditions
    if conditions == _UNKNOWN:
        return Weather()
    height = float(
        apparent_sun_heights(np.array([at.timestamp()], dtype=np.float64), location)[0]
    )
    if height <= 0.0:
        return Weather(temperature, 0.0, wind)
    return Weather(temperature, None if clear is None else clear * height, wind)


def _first(*values: float | None) -> float | None:
    return next((value for value in values if value is not None), None)


def _times(value: float | None, factor: float) -> float | None:
    return None if value is None else value * factor


def _current(
    readings: _Readings, forecast: _Conditions, offset: float, wind_scale: float
) -> _Conditions:
    """Combine the live readings with the forecast on the sensors' scale.

    The temperature prefers the local sensor, then the forecast, then the
    entity; the clear fraction the entity, then the forecast; and the wind the
    local sensor, then the entity, then the forecast. The entity's temperature
    and wind are moved to the sensors' scale, as the forecast is.
    """
    sensor, weather, wind = readings
    entity = _shifted(weather, offset, wind_scale)
    return _Conditions(
        _first(sensor, forecast.temperature, entity.temperature),
        _first(weather.clear, forecast.clear),
        _first(wind, entity.wind, forecast.wind),
    )


def _between(
    first: float | None, second: float | None, fraction: float
) -> float | None:
    if first is None or second is None:
        return first
    return first + (second - first) * fraction


def _interpolated(
    first: _Conditions, second: _Conditions, fraction: float
) -> _Conditions:
    """Between two conditions; a value missing in the second holds the first."""
    return _Conditions(
        *(
            _between(value, following, fraction)
            for value, following in zip(first, second, strict=True)
        )
    )


def _step(hourly: list[tuple[datetime, _Conditions]], index: int) -> timedelta:
    """How long a forecast row applies: up to the next, or an hour after a gap."""
    if index + 1 < len(hourly):
        step = hourly[index + 1][0] - hourly[index][0]
        if step <= _LONGEST_STEP:
            return step
    return HOUR


def _forecast_at(
    hourly: list[tuple[datetime, _Conditions]], at: datetime
) -> _Conditions:
    """Interpolate forecast values, which apply at the start of each step."""
    index = bisect_right(hourly, at, key=_START) - 1
    if index < 0:
        return _UNKNOWN
    start, conditions = hourly[index]
    step = _step(hourly, index)
    if at - start >= step:
        return _UNKNOWN
    if index + 1 == len(hourly) or hourly[index + 1][0] - start != step:
        return conditions
    return _interpolated(conditions, hourly[index + 1][1], (at - start) / step)


def _in_use(
    hourly: list[tuple[datetime, _Conditions]], now: datetime
) -> list[tuple[datetime, _Conditions]]:
    """The rows whose step has not ended."""
    return [
        row for index, row in enumerate(hourly) if now - row[0] < _step(hourly, index)
    ]


def _shifted(conditions: _Conditions, offset: float, wind_scale: float) -> _Conditions:
    """Move a forecast to the local sensors' scale."""
    temperature, _, wind = conditions
    return conditions._replace(
        temperature=None if temperature is None else temperature + offset,
        wind=_times(wind, wind_scale),
    )


def _wind_scale(calibration: WindCalibration) -> float:
    """The wind sensor's m/s per forecast m/s, once learned."""
    xx, xy = calibration
    if xx < _WIND_MIN_WEIGHT:
        return 1.0
    low, high = WIND_SCALE_BOUNDS
    return min(high, max(low, xy / xx))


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
        location: tuple[float, float],
        readings: _Readings,
        hourly: list[tuple[datetime, _Conditions]],
        calibration: SunCalibration,
        offsets: tuple[float, ...],
        now: datetime,
        wind_scale: float,
    ) -> None:
        self._location = location
        self._readings = readings
        self._hourly = hourly
        self._calibration = calibration
        self._offsets = offsets
        self._now = now.astimezone(UTC)
        self._current = quarter_start(self._now)
        self._wind_scale = wind_scale

    def _forecast(self, at: datetime) -> _Conditions:
        """The forecast on the sensors' scale.

        Providers list only steps that have not started, so after a restart
        the live readings lead to the first one.
        """
        hourly, now, offsets = self._hourly, self._now, self._offsets
        if (
            hourly
            and self._current <= at < (start := hourly[0][0]) <= now + _LONGEST_STEP
            and now < start
        ):
            live = _current(
                self._readings, _UNKNOWN, offsets[now.hour], self._wind_scale
            )
            first = _shifted(hourly[0][1], offsets[start.hour], self._wind_scale)
            fraction = max(0.0, (at - now) / (start - now))
            return _Conditions(
                *(
                    following if value is None else _between(value, following, fraction)
                    for value, following in zip(live, first, strict=True)
                )
            )
        return _shifted(_forecast_at(hourly, at), offsets[at.hour], self._wind_scale)

    def __call__(self, at: datetime) -> Weather:
        """Use live readings for the quarter under way and the forecast later."""
        at = at.astimezone(UTC)
        conditions = self._forecast(at)
        if quarter_start(at) == self._current:
            conditions = _current(
                self._readings, conditions, self._offsets[at.hour], self._wind_scale
            )
        weather = _weather(self._location, at, conditions)
        return weather._replace(
            sunshine=_adjust_sun(self._calibration, weather.sunshine)
        )

    def lookup_range(
        self, start: datetime, end: datetime
    ) -> tuple[list[datetime], Array, Array, Array]:
        """Vectorized weather lookup over contiguous UTC quarter-hours."""
        times: list[datetime] = []
        temps: list[float] = []
        clears: list[float] = []
        winds: list[float] = []
        half = QUARTER / 2
        current = self._current
        offsets = self._offsets
        wind_scale = self._wind_scale
        cursor = start
        while cursor < end:
            at = cursor + half
            conditions = self._forecast(at)
            if cursor == current:
                conditions = _current(
                    self._readings, conditions, offsets[at.hour], wind_scale
                )
            if conditions.temperature is None:
                break
            times.append(cursor)
            temps.append(conditions.temperature)
            clears.append(nan if conditions.clear is None else conditions.clear)
            winds.append(nan if conditions.wind is None else conditions.wind)
            cursor += QUARTER
        if not times:
            empty = np.empty(0, dtype=np.float64)
            return times, empty, empty, empty
        middles = (
            np.array([t.timestamp() for t in times], dtype=np.float64)
            + QUARTER_SECONDS / 2
        )
        heights = apparent_sun_heights(middles, self._location)
        clear_arr = np.array(clears, dtype=np.float64)
        sunshine: Array = np.where(heights <= 0.0, 0.0, clear_arr * heights)
        if (factor := _sun_factor(self._calibration)) is not None:
            sunshine = np.where(
                np.isnan(sunshine), np.nan, np.minimum(1.0, sunshine * factor)
            )
        return (
            times,
            np.array(temps, dtype=np.float64),
            sunshine,
            np.array(winds, dtype=np.float64),
        )

    def temperature(self, at: datetime) -> float | None:
        """Forecast temperature on the sensor's scale, without sunshine.

        Unlike a call, it keeps the forecast for the quarter under way rather
        than the live readings, which is steadier.
        """
        return self._forecast(at.astimezone(UTC)).temperature


class WeatherInputs:
    """Read outdoor temperature, sunshine, and wind from the configured inputs."""

    def __init__(
        self,
        hass: HomeAssistant,
        entity_id: str,
        temperature_id: str | None = None,
        wind_id: str | None = None,
    ) -> None:
        self._hass = hass
        self._entity_id = entity_id
        self._temperature_id = temperature_id
        self._wind_id = wind_id
        self.calibration: SunCalibration = (0, 0, 0, 0)
        self.offset: TemperatureOffset = NO_OFFSET
        self.wind_calibration: WindCalibration = NO_WIND_CALIBRATION
        self._attempted_at: datetime | None = None
        self._failing = False
        self._hourly: list[tuple[datetime, _Conditions]] = []

    def _state(self) -> State | None:
        state = self._hass.states.get(self._entity_id)
        return state if state is not None and state.state != STATE_UNAVAILABLE else None

    def _ready(self) -> State | None:
        """The entity's state once it is ready; until then it has no forecast."""
        state = self._state()
        return state if state is not None and state.state != STATE_UNKNOWN else None

    def offsets(self) -> tuple[float, ...]:
        """How much warmer the local sensor reads than the forecast, by UTC hour."""
        return _offsets(self.offset)

    def wind_scale(self) -> float:
        """The wind sensor's m/s per forecast m/s; 1 until learned, as without one."""
        return _wind_scale(self.wind_calibration)

    def pv_scale(self) -> float | None:
        """Sunshine per PV kW, once learned."""
        _, _, pv_xx, pv_xy = self.calibration
        return pv_xx / pv_xy if pv_xx >= _SUN_MIN_WEIGHT and pv_xy > 0 else None

    async def async_refresh(self, now: datetime) -> None:
        """Refresh the cached hourly forecast at most every 30 minutes."""
        entity_id = self._entity_id
        now = now.astimezone(UTC)
        self._hourly = _in_use(self._hourly, now)
        if (state := self._ready()) is None:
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
            if not self._hourly:
                # Retry on the next refresh instead of waiting 30 min with an empty cache.
                self._attempted_at = None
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
            if not self._hourly:
                self._attempted_at = None
            return

        attributes = state.attributes
        unit = attributes.get(WeatherEntityCapabilityAttribute.TEMPERATURE_UNIT)
        wind_unit = attributes.get(WeatherEntityCapabilityAttribute.WIND_SPEED_UNIT)
        incoming: dict[datetime, _Conditions] = {}
        for row in rows:
            if (
                not isinstance(row, Mapping)
                or (start := _row_start(row.get(ATTR_FORECAST_TIME))) is None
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
                incoming[start] = conditions
        usable = _in_use(sorted(incoming.items(), key=_START), now)
        if not usable:
            if not self._hourly:
                self._attempted_at = None
            return
        if self._failing:
            self._failing = False
            _LOGGER.info("Hourly forecast from %s recovered", entity_id)
        # Providers list only steps that have not started; keep the one under way.
        hourly = {
            start: conditions for start, conditions in self._hourly if start <= now
        }
        hourly.update(usable)
        self._hourly = _in_use(sorted(hourly.items(), key=_START), now)

    def observed(
        self,
        at: datetime,
        irradiance: float | None,
        pv_kw: float | None,
        anemometer: float | None = None,
    ) -> Weather:
        """Describe a completed quarter and update the site calibrations.

        The forecast is moved by the learned offset and wind scale, so
        forecasts use the scales the model learned from. The wind sensor's
        reading is its mean over the quarter.
        """
        at = at.astimezone(UTC)
        readings = self._live_readings(include_wind=False)._replace(wind=anemometer)
        forecast = _forecast_at(self._hourly, at)
        location = (self._hass.config.latitude, self._hass.config.longitude)
        shift, scale = self.offsets()[at.hour], self.wind_scale()
        temperature, proxy, wind = _weather(
            location,
            at,
            _current(readings, _shifted(forecast, shift, scale), shift, scale),
        )
        if (
            self._wind_id
            and anemometer is not None
            and (predicted_wind := forecast.wind) is not None
            and predicted_wind > 0
        ):
            self.wind_calibration = _fitted(
                self.wind_calibration, _WIND_DECAY, predicted_wind, anemometer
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
        measured = (
            None if irradiance is None else min(1.0, irradiance / CLEAR_SKY_IRRADIANCE)
        )
        reference = measured if measured is not None else sun
        estimate = reference
        if (
            measured is None
            and pv_kw is not None
            and (pv_scale := self.pv_scale()) is not None
        ):
            estimate = min(1.0, pv_kw * pv_scale)

        # Fit weather proxy -> irradiance, and sunshine -> PV kW, through zero.
        if measured is not None and proxy is not None and proxy >= _LEAST_SUN:
            w_xx, w_xy = _fitted((w_xx, w_xy), _SUN_DECAY, proxy, measured)
        if (
            reference is not None
            and reference >= _LEAST_SUN
            and pv_kw is not None
            and pv_kw >= _LEAST_PV
        ):
            pv_xx, pv_xy = _fitted((pv_xx, pv_xy), _SUN_DECAY, reference, pv_kw)
        self.calibration = w_xx, w_xy, pv_xx, pv_xy
        return Weather(temperature, estimate, wind)

    def _live_readings(self, *, include_wind: bool = True) -> _Readings:
        sensor = (
            temperature_celsius(self._hass.states.get(self._temperature_id))
            if self._temperature_id
            else None
        )
        wind = (
            wind_ms(self._hass.states.get(self._wind_id))
            if include_wind and self._wind_id
            else None
        )
        if (state := self._state()) is None:
            return _Readings(sensor, _UNKNOWN, wind)
        attributes = state.attributes
        return _Readings(
            sensor,
            _Conditions(
                celsius(
                    attributes.get(WeatherEntityStateAttribute.TEMPERATURE),
                    attributes.get(WeatherEntityCapabilityAttribute.TEMPERATURE_UNIT),
                ),
                _clear_fraction(
                    attributes.get(WeatherEntityStateAttribute.CLOUD_COVERAGE),
                    state.state,
                ),
                meters_per_second(
                    attributes.get(WeatherEntityStateAttribute.WIND_SPEED),
                    attributes.get(WeatherEntityCapabilityAttribute.WIND_SPEED_UNIT),
                ),
            ),
            wind,
        )

    def forecast_end(self, now: datetime) -> datetime:
        """How far ahead the forecast reaches, at least four days and at most 14."""
        now = now.astimezone(UTC)
        default = now + _DEFAULT_HORIZON
        if not self._hourly:
            return default
        end = self._hourly[-1][0] + _step(self._hourly, len(self._hourly) - 1)
        return min(now + _MAX_HORIZON, max(default, end))

    def weather_at(self, now: datetime) -> ForecastLookup:
        """Capture event-loop state so horizon sun elevations run in the executor."""
        return ForecastLookup(
            (self._hass.config.latitude, self._hass.config.longitude),
            self._live_readings(),
            self._hourly,
            self.calibration,
            self.offsets(),
            now,
            self.wind_scale(),
        )
