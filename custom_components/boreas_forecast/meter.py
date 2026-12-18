"""Normalize Home Assistant sensor reports before feeding the heating model."""

from collections import deque
from collections.abc import Callable, Collection
from datetime import datetime, timedelta
from math import isfinite
from typing import Literal, NamedTuple, SupportsFloat, TypeGuard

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
from homeassistant.util.unit_conversion import (
    BaseUnitConverter,
    EnergyConverter,
    PowerConverter,
    SpeedConverter,
    TemperatureConverter,
)

from .const import HOUR, IRRADIANCE_UNITS, EntityInput

# A cumulative meter that stays valid but unchanged this long used nothing.
QUIET = timedelta(hours=2)
# A coarse meter's rate spans at least this many of its steps within QUIET.
_STEPS = 2
# Single-step jump back to a remembered level above this kWh (and > 10% of the
# level) cannot be real use, catching 10%-50% drops on multi-phase/summed meters
# while allowing normal coarse daily-resetting climbs such as 2 -> 0 -> 1 -> 2.
_RETURN_JUMP_KWH = 10.0

type GuardAction = Literal["gap", "restart", "hold", "recover", "advance"]


def optional_number(value: object) -> float | None:
    """Return a finite float, or None when the value is missing or non-numeric."""
    if isinstance(value, float):
        return value if isfinite(value) else None
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str | int):
        try:
            result = float(value)
        except ValueError, OverflowError:
            return None
        return result if isfinite(result) else None
    if not isinstance(value, SupportsFloat):
        return None
    try:
        result = float(value)
    except TypeError, ValueError, OverflowError:
        return None
    return result if isfinite(result) else None


class Reader(NamedTuple):
    """How an input's readings convert, and which converted values are plausible.

    Readings are taken in the given units, by default any the converter knows;
    without a converter, they are already in the target unit.
    """

    converter: type[BaseUnitConverter] | None
    units: Collection[str] | None
    target: str
    valid: Callable[[float], bool]

    def reads(self, unit: object) -> TypeGuard[str]:
        """Whether readings in the unit are taken."""
        if not isinstance(unit, str):
            return False
        if self.units is not None:
            return unit in self.units
        return self.converter is not None and unit in self.converter.VALID_UNITS

    def read(
        self, value: object, unit: object, *, invert: bool = False
    ) -> float | None:
        """Convert a plausible value, or None."""
        if (parsed := optional_number(value)) is None or not self.reads(unit):
            return None
        if invert:
            parsed = -parsed
        if self.converter is not None:
            try:
                parsed = self.converter.convert(parsed, unit, self.target)
            except TypeError, ValueError, OverflowError:
                return None
        return parsed if isfinite(parsed) and self.valid(parsed) else None

    def bind(
        self, unit: str, *, invert: bool = False
    ) -> Callable[[object], float | None]:
        """Return a fast parser bound to one validated unit."""
        convert = (
            self.converter.converter_factory(unit, self.target)
            if self.converter is not None and unit != self.target
            else None
        )
        valid = self.valid

        def parse(value: object) -> float | None:
            if (parsed := optional_number(value)) is None:
                return None
            if invert:
                parsed = -parsed
            if convert is not None:
                try:
                    parsed = convert(parsed)
                except TypeError, ValueError, OverflowError:
                    return None
            return parsed if isfinite(parsed) and valid(parsed) else None

        return parse


_POWER_UNITS = (UnitOfPower.WATT, UnitOfPower.KILO_WATT)
_WIND_UNITS = frozenset(UnitOfSpeed)
_ENERGY = Reader(
    EnergyConverter, None, UnitOfEnergy.KILO_WATT_HOUR, lambda kwh: kwh >= 0
)
_POWER = Reader(PowerConverter, _POWER_UNITS, UnitOfPower.KILO_WATT, lambda kw: kw >= 0)
_SIGNED_POWER = Reader(
    PowerConverter, _POWER_UNITS, UnitOfPower.KILO_WATT, lambda _kw: True
)
_TEMPERATURE = Reader(
    TemperatureConverter,
    None,
    UnitOfTemperature.CELSIUS,
    lambda temperature: -100 <= temperature <= 75,
)
_WIND = Reader(
    SpeedConverter,
    _WIND_UNITS,
    UnitOfSpeed.METERS_PER_SECOND,
    lambda speed: 0 <= speed <= 75,
)
_IRRADIANCE = Reader(
    None,
    IRRADIANCE_UNITS,
    UnitOfIrradiance.WATTS_PER_SQUARE_METER,
    lambda wm2: 0 <= wm2 <= 2000,
)
# How each input is read, live and from the recorder's history.
READERS: dict[EntityInput, Reader] = {
    "outdoor_temperature": _TEMPERATURE,
    "wind_speed": _WIND,
    "heating_energy": _ENERGY,
    "household_power": _POWER,
    "heat_energy": _ENERGY,
    "hot_water_energy": _ENERGY,
    # Thermal output, which may dip below zero while idle.
    "external_heat": _SIGNED_POWER,
    "solar_irradiance": _IRRADIANCE,
    "pv_power": _POWER,
}


def _reading(state: State | None) -> tuple[object, object]:
    """A sensor's value and unit of measurement, both missing without a state."""
    if state is None:
        return None, None
    return state.state, state.attributes.get(ATTR_UNIT_OF_MEASUREMENT)


def idle_kw(kw: float | None) -> float | None:
    """Treat thermal output within ±50 W as idle, and lower output as invalid."""
    if kw is None or kw < -0.05:
        return None
    return kw if kw >= 0.05 else 0.0


def read_input(
    key: EntityInput, value: object, unit: object, *, invert: bool = False
) -> float | None:
    """Read a value of an input in the unit it is learned in, or None."""
    reading = READERS[key].read(value, unit, invert=invert)
    return idle_kw(reading) if key == "external_heat" else reading


def bind_input(
    key: EntityInput, unit: str, *, invert: bool = False
) -> Callable[[object], float | None]:
    """Return a fast parser for an input with a validated unit."""
    parse = READERS[key].bind(unit, invert=invert)
    if key != "external_heat":
        return parse
    return lambda value: idle_kw(parse(value))


def energy_kwh(state: State | None) -> float | None:
    """Read a non-negative cumulative energy, such as kWh, MWh, MJ or GJ."""
    return _ENERGY.read(*_reading(state))


def power_kw(state: State | None, *, invert: bool = False) -> float | None:
    """Read instantaneous power in W or kW."""
    return _POWER.read(*_reading(state), invert=invert)


def heat_kw(state: State | None, *, invert: bool = False) -> float | None:
    """Read a fireplace's thermal output in W or kW."""
    return read_input("external_heat", *_reading(state), invert=invert)


def celsius(value: object, unit: object) -> float | None:
    """Convert a plausible outdoor temperature to Celsius."""
    return _TEMPERATURE.read(value, unit)


def temperature_celsius(state: State | None) -> float | None:
    """Read an outdoor temperature in Celsius."""
    return celsius(*_reading(state))


def meters_per_second(value: object, unit: object) -> float | None:
    """Convert a plausible wind speed to m/s."""
    return _WIND.read(value, unit)


def wind_ms(state: State | None) -> float | None:
    """Read a wind speed sensor in m/s."""
    return meters_per_second(*_reading(state))


def irradiance_wm2(state: State | None) -> float | None:
    """Read instantaneous solar irradiance in W/m²."""
    return _IRRADIANCE.read(*_reading(state))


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
        elif (
            self._samples
            and self._samples[-1][1] is not None
            and at - previous_report > self._max_age
        ):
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


def was_reset(total: float, kwh: float) -> bool:
    """Whether a meter fell below 90% of its total, as Home Assistant tells resets.

    A smaller dip is noise, so the total stands.
    """
    return kwh < 0.9 * total


def remember_gap(levels: tuple[float, ...], total: float | None) -> tuple[float, ...]:
    """Record a pre-gap total while keeping any higher totals >10% above it."""
    if total is None or total <= 0.0:
        return levels
    higher = tuple(level for level in levels if was_reset(level, total))
    reached = max(
        (level for level in levels if not was_reset(level, total)), default=total
    )
    return (*higher, max(total, reached))


def below_gaps(levels: tuple[float, ...], kwh: float) -> tuple[float, ...]:
    """Keep pre-gap totals that kwh is still below by more than 10%."""
    return tuple(level for level in levels if was_reset(level, kwh))


def returned_to_total(levels: tuple[float, ...], old_kwh: float, kwh: float) -> bool:
    """Whether kwh jumped back to any pre-gap total."""
    return any(
        not was_reset(level, kwh)
        and (
            kwh - old_kwh > 0.5 * level
            or (
                was_reset(level, old_kwh)
                and kwh - old_kwh > max(_RETURN_JUMP_KWH, 0.1 * level)
            )
        )
        for level in levels
    )


class MeterGuard[StateT]:
    """Shared drop, gap, reset, and clock-step guard for cumulative meters."""

    def __init__(self, max_drop: timedelta) -> None:
        self._max_drop = max_drop
        self.reported: datetime | None = None
        self._last_kwh: float | None = None
        # (last valid report time, pre-drop total, consumer snapshot).
        self._before: tuple[datetime, float, StateT] | None = None
        # Totals before drops or gaps, so returning to any does not count as use.
        self._pre_gaps: tuple[float, ...] = ()

    @property
    def before(self) -> StateT | None:
        """The saved pre-drop snapshot while a drop may still recover."""
        return None if self._before is None else self._before[2]

    def clear_before(self, kwh: float) -> None:
        """Drop a pending glitch snapshot after an idle spell settles."""
        self._before = None
        self._pre_gaps = below_gaps(self._pre_gaps, kwh)

    def step(
        self,
        at: datetime,
        kwh: float | None,
        snapshot: Callable[[], StateT],
    ) -> tuple[GuardAction, StateT | None]:
        """Classify a meter reading and update drop/reset memory."""
        reported, last_kwh, before = self.reported, self._last_kwh, self._before
        pre_gaps = self._pre_gaps
        self.reported = None if kwh is None else at
        self._before = None
        self._pre_gaps = ()
        if before is not None and at - before[0] >= self._max_drop:
            before = None
        if kwh is None:
            self._last_kwh = None
            self._pre_gaps = remember_gap(pre_gaps, last_kwh)
            return "gap", None
        if reported is None or last_kwh is None or at < reported:
            self._last_kwh = kwh
            self._pre_gaps = below_gaps(remember_gap(pre_gaps, last_kwh), kwh)
            return "restart", None
        if was_reset(last_kwh, kwh):
            # A reset, unless the meter is back as it next rises.
            self._before = before or (reported, last_kwh, snapshot())
            self._pre_gaps = remember_gap(pre_gaps, last_kwh)
            self._last_kwh = kwh
            return "restart", None
        if kwh <= last_kwh:
            self._before = before
            self._pre_gaps = pre_gaps
            return "hold", None
        if (
            before is not None
            and not was_reset(before[1], kwh)
            and not returned_to_total(below_gaps(pre_gaps, before[1]), last_kwh, kwh)
        ):
            self._last_kwh = max(kwh, before[1])
            self._pre_gaps = below_gaps(pre_gaps, self._last_kwh)
            return "recover", before[2]
        if returned_to_total(pre_gaps, last_kwh, kwh):
            # Returned to a pre-gap/pre-drop total after rising from 0; restart.
            self._last_kwh = kwh
            self._pre_gaps = below_gaps(pre_gaps, kwh)
            return "restart", None
        self._last_kwh = kwh
        self._pre_gaps = below_gaps(pre_gaps, kwh)
        return "advance", None


class MeterRate:
    """Estimate current power from the steps of a cumulative meter.

    Readings are kept where the total changes, so those of a coarse meter mark
    when it passed each step. While the meter stays valid, silence is no use.
    """

    def __init__(self, window: timedelta) -> None:
        self._window = window
        # The first reading since a restart, which is no step, then each change.
        self._readings: deque[tuple[datetime, float]] = deque()
        self._guard: MeterGuard[deque[tuple[datetime, float]]] = MeterGuard(QUIET)

    def observe(self, at: datetime, kwh: float | None) -> None:
        """Record a reading, restarting after invalid values, resets or going back.

        A dip reads as the total before it. A drop the meter is back from as
        it next rises was a glitch, so the readings before it are kept.
        """
        action, restored = self._guard.step(at, kwh, self._readings.copy)
        if action in ("gap", "restart"):
            self._readings.clear()
        elif action == "recover" and restored is not None:
            self._readings = restored
        if kwh is not None and (not self._readings or kwh > self._readings[-1][1]):
            readings = self._readings
            readings.append((at, kwh))
            # Once a later step spans the window, the ones before it are unneeded.
            while len(readings) > _STEPS + 2 and readings[2][0] <= at - self._window:
                readings.popleft()

    def rate(self, now: datetime) -> float | None:
        """Return kW since a step before the window and two steps before the last.

        It falls once the meter stays silent longer than its steps have been
        apart. Without such a step over QUIET, it is the mean over QUIET.
        """
        readings = self._readings
        if self._guard.reported is None or now < self._guard.reported:
            return None
        last, kwh = readings[-1]
        earliest = now - QUIET
        # The first reading is no step, or one before a step spanning the window.
        for index in range(len(readings) - 1 - _STEPS, 0, -1):
            at, base = readings[index]
            if at < earliest:
                break
            if at <= now - self._window:
                interval = (last - at) / (len(readings) - 1 - index)
                return (kwh - base) / (max(last - at, now - at - interval) / HOUR)
        if readings[0][0] > earliest:
            return None
        base = next(total for at, total in reversed(readings) if at <= earliest)
        return (kwh - base) / (QUIET / HOUR)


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

    entity_id = entity_id.lower()
    if (initial := hass.states.get(entity_id)) is not None:
        observe(initial.last_reported, read(initial), None)
    entry.async_on_unload(async_track_state_change_event(hass, entity_id, changed))
    entry.async_on_unload(async_track_state_report_event(hass, entity_id, reported))
