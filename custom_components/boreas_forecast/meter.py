"""Normalize Home Assistant sensor reports before feeding the heating model."""

from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, tzinfo
from math import isfinite
from typing import SupportsFloat

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import (
    ATTR_UNIT_OF_MEASUREMENT,
    UnitOfEnergy,
    UnitOfIrradiance,
    UnitOfPower,
    UnitOfSpeed,
    UnitOfTemperature,
)
from homeassistant.core import (
    Event,
    EventStateChangedData,
    EventStateReportedData,
    HomeAssistant,
    State,
    callback,
)
from homeassistant.helpers.event import (
    async_track_state_change_event,
    async_track_state_report_event,
)
from homeassistant.util import dt as dt_util
from homeassistant.util.unit_conversion import (
    BaseUnitConverter,
    EnergyConverter,
    PowerConverter,
    SpeedConverter,
    TemperatureConverter,
)

from .const import HOUR

# Meters must report at least this often to count as continuous.
MAX_GAP = timedelta(minutes=20)


def number(value: object) -> float:
    """Parse a finite sensor or service value."""
    if isinstance(value, bool):
        raise TypeError("Boolean is not a number")
    if not isinstance(value, str | SupportsFloat):
        raise TypeError(f"Not a number: {value!r}")
    try:
        result = float(value)
    except OverflowError as err:
        raise ValueError(f"Not a finite number: {value}") from err
    if not isfinite(result):
        raise ValueError(f"Not a finite number: {value}")
    return result


def optional_number(value: object) -> float | None:
    """Return a finite float, or None when the value is missing or non-numeric."""
    try:
        return number(value)
    except TypeError, ValueError:
        return None


def timestamp(value: object, local: tzinfo | None = None) -> datetime:
    """Normalize timestamps to UTC, using local time for values without an offset."""
    try:
        parsed: object = (
            dt_util.parse_datetime(value, raise_on_error=True)
            if isinstance(value, str)
            else value
        )
        if not isinstance(parsed, datetime):
            raise ValueError("Expected a timestamp")
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            if local is None:
                raise ValueError("Forecast timestamps must include an offset")
            parsed = parsed.replace(tzinfo=local)
        return parsed.astimezone(UTC)
    except OverflowError as err:
        raise ValueError("Invalid timestamp") from err


def _measure(
    state: State | None,
    converter: type[BaseUnitConverter],
    units: tuple[str, ...],
    target: str,
    valid: Callable[[float], bool],
    *,
    invert: bool = False,
) -> float | None:
    """Read a valid value in any of the units, converted to the target unit."""
    if (
        state is not None
        and (value := optional_number(state.state)) is not None
        and (unit := state.attributes.get(ATTR_UNIT_OF_MEASUREMENT)) in units
    ):
        value = converter.convert(-value if invert else value, unit, target)
        return value if valid(value) else None
    return None


def energy_kwh(state: State | None) -> float | None:
    """Read a non-negative cumulative Wh, kWh or MWh sensor value."""
    return _measure(
        state,
        EnergyConverter,
        (
            UnitOfEnergy.WATT_HOUR,
            UnitOfEnergy.KILO_WATT_HOUR,
            UnitOfEnergy.MEGA_WATT_HOUR,
        ),
        UnitOfEnergy.KILO_WATT_HOUR,
        lambda value: value >= 0,
    )


def power_kw(
    state: State | None, *, signed: bool = False, invert: bool = False
) -> float | None:
    """Read instantaneous power in W or kW."""
    return _measure(
        state,
        PowerConverter,
        (UnitOfPower.WATT, UnitOfPower.KILO_WATT),
        UnitOfPower.KILO_WATT,
        lambda value: signed or value >= 0,
        invert=invert,
    )


def idle_kw(kw: float | None) -> float | None:
    """Treat thermal output within ±50 W as idle, and lower output as invalid."""
    if kw is None or kw < -0.05:
        return None
    return kw if kw >= 0.05 else 0.0


def heat_kw(state: State | None, *, invert: bool = False) -> float | None:
    """Read a fireplace's thermal output in W or kW."""
    return idle_kw(power_kw(state, signed=True, invert=invert))


def temperature_celsius(state: State | None) -> float | None:
    """Read an outdoor temperature in Celsius."""
    if state is None:
        return None
    return celsius(state.state, state.attributes.get(ATTR_UNIT_OF_MEASUREMENT))


def celsius(value: object, unit: object) -> float | None:
    """Convert a plausible outdoor temperature to Celsius."""
    temperature = optional_number(value)
    if (
        temperature is None
        or not isinstance(unit, str)
        or unit not in TemperatureConverter.VALID_UNITS
    ):
        return None
    result = TemperatureConverter.convert(temperature, unit, UnitOfTemperature.CELSIUS)
    return result if -100 <= result <= 75 else None


def meters_per_second(value: object, unit: object) -> float | None:
    """Convert a plausible wind speed to m/s."""
    speed = optional_number(value)
    if (
        speed is None
        or not isinstance(unit, str)
        or unit not in SpeedConverter.VALID_UNITS
    ):
        return None
    result = SpeedConverter.convert(speed, unit, UnitOfSpeed.METERS_PER_SECOND)
    return result if 0 <= result <= 75 else None


def irradiance_wm2(state: State | None) -> float | None:
    """Read instantaneous solar irradiance in W/m²."""
    if state is None or state.attributes.get(ATTR_UNIT_OF_MEASUREMENT) not in (
        UnitOfIrradiance.WATTS_PER_SQUARE_METER,
        "W/m2",
    ):
        return None
    value = optional_number(state.state)
    return value if value is not None and 0 <= value <= 2000 else None


class LiveAverage:
    """Time-weight live readings, keeping gaps and a bounded change history."""

    def __init__(self, retention: timedelta, max_age: timedelta) -> None:
        self._retention = retention
        self._max_age = max_age
        self._samples: deque[tuple[datetime, float | None]] = deque()

    def observe(
        self, at: datetime, value: float | None, previous_report: datetime | None
    ) -> None:
        """Record a reading."""
        if (
            previous_report is None
            or previous_report > at
            or (self._samples and at < self._samples[-1][0])
        ):
            self._samples.clear()
        elif self._samples and at - previous_report > self._max_age:
            gap = max(self._samples[-1][0], previous_report + self._max_age)
            self._samples.append((gap, None))
        if not self._samples or self._samples[-1][1] != value:
            self._samples.append((at, value))
        while len(self._samples) > 1 and self._samples[1][0] <= at - self._retention:
            self._samples.popleft()

    def average(
        self, end: datetime, reported_at: datetime | None, window: timedelta
    ) -> float | None:
        """Use only fresh data with a complete averaging window."""
        if reported_at is None or end - reported_at > self._max_age:
            return None
        start = cursor = end - window
        value = None
        total = 0.0
        for at, next_value in self._samples:
            if at <= start:
                value = next_value
                continue
            if at >= end:
                break
            if value is None:
                return None
            total += (at - cursor).total_seconds() * value
            cursor, value = at, next_value
        if value is None:
            return None
        return (total + (end - cursor).total_seconds() * value) / window.total_seconds()


class MeterRate:
    """Estimate current power from a cumulative meter over a trailing window."""

    def __init__(self, window: timedelta) -> None:
        self._window = window
        self._readings: deque[tuple[datetime, float]] = deque()

    def observe(self, at: datetime, kwh: float | None) -> None:
        """Record a reading, restarting after gaps, resets, or invalid values."""
        readings = self._readings
        if kwh is None or (
            readings
            and (
                not timedelta() <= at - readings[-1][0] <= MAX_GAP
                or kwh < readings[-1][1]
            )
        ):
            readings.clear()
        if kwh is None:
            return
        if not readings or readings[-1] != (at, kwh):
            readings.append((at, kwh))
        while len(readings) > 2 and readings[1][0] <= at - self._window:
            readings.popleft()

    def rate(self, now: datetime) -> float | None:
        """Return kW over the window ending now, assuming no use since the last report."""
        readings = self._readings
        if not readings or not timedelta() <= now - readings[-1][0] <= MAX_GAP:
            return None
        start = now - self._window
        if readings[0][0] > start:
            return None
        # Interpolate the reading at the window start, which may follow the last report.
        kwh = readings[-1][1]
        for (before, low), (after, high) in zip(
            readings, list(readings)[1:], strict=False
        ):
            if before <= start <= after:
                kwh = low + (high - low) * ((start - before) / (after - before))
                break
        return (readings[-1][1] - kwh) / (self._window / HOUR)


@callback
def async_track_meter(
    hass: HomeAssistant,
    entry: ConfigEntry,
    entity_id: str,
    read: Callable[[State | None], float | None],
    observe: Callable[[datetime, float | None, datetime | None], None],
) -> None:
    """Forward changes and repeated reports without rereading the state machine."""

    @callback
    def changed(event: Event[EventStateChangedData]) -> None:
        previous, state = event.data["old_state"], event.data["new_state"]
        observe(
            state.last_updated if state else event.time_fired,
            read(state),
            previous.last_reported if previous else None,
        )

    @callback
    def reported(event: Event[EventStateReportedData]) -> None:
        data = event.data
        observe(
            data["last_reported"], read(data["new_state"]), data["old_last_reported"]
        )

    if (initial := hass.states.get(entity_id)) is not None:
        observe(initial.last_reported, read(initial), None)
    entry.async_on_unload(async_track_state_change_event(hass, entity_id, changed))
    entry.async_on_unload(async_track_state_report_event(hass, entity_id, reported))
