"""Learn from the hourly long-term statistics Home Assistant already keeps."""

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from math import isfinite
from typing import Literal

import numpy as np
from homeassistant.components.recorder.statistics import (
    StatisticsRow,
    statistics_during_period,
)
from homeassistant.const import (
    UnitOfEnergy,
    UnitOfPower,
    UnitOfSpeed,
    UnitOfTemperature,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers.recorder import get_instance

from .const import (
    CLEAR_SKY_IRRADIANCE,
    HOUR,
    HOUR_SECONDS,
    METER_INPUTS,
    WEATHER_HISTORY,
    WIND_SCALE_BOUNDS,
    BoreasSettings,
    EntityInput,
    Mode,
    Weather,
)
from .meter import READERS, idle_kw
from .model import Row
from .solar import sun_heights

_LOGGER = logging.getLogger(__name__)
# PV hours with the sun this high place the clear sky, at the share of hours
# that are clear.
_PV_HEIGHT = 0.2
_PV_CLEAR = 0.95
_PV_HOURS = 24
# A week of hours with both a wind sensor and the archive scales the archive,
# and a day with both a temperature sensor and the archive moves it.
_WIND_HOURS = 168
_TEMPERATURE_HOURS = 24
# Home Assistant takes a meter that briefly reads 0 for a reset, so its
# statistics count the meter's whole total in the hour it comes back. No hour
# uses ten times the meter's usual high, nor the floor below before it has a
# day of use (thermal meters run COPx higher than electrical meters).
_GLITCH_FACTOR = 10.0
_GLITCH_FLOOR: dict[EntityInput, float] = {
    "heating_energy": 20.0,
    "heat_energy": 50.0,
    "hot_water_energy": 50.0,
}
_GLITCH_QUANTILE = 0.95
_GLITCH_HOURS = 24
_UNITS: dict[str, str] = {
    "energy": UnitOfEnergy.KILO_WATT_HOUR,
    "power": UnitOfPower.KILO_WATT,
    "speed": UnitOfSpeed.METERS_PER_SECOND,
    "temperature": UnitOfTemperature.CELSIUS,
}

# Hourly statistics, or quarters read from the recorder's states.
type StatisticRows = Sequence[StatisticsRow] | Sequence[Mapping[str, float]]


@dataclass(frozen=True, slots=True)
class HistoryResult:
    """Rows built from history, along with calibrations learned or pending."""

    rows: list[Row]
    pv_scale: float | None = None
    offset: float | None = None
    wind_scale: float | None = None
    usual: Mapping[EntityInput, float] = field(default_factory=dict)
    # True when an outdoor temperature sensor lacked 24 h of overlap with past
    # weather while earlier target periods had archive temperatures waiting.
    pending_offset: bool = False
    # Rows carrying optional columns for existing live-learned periods without
    # primary heating statistics; merged with fill_only=True.
    backfill: list[Row] = field(default_factory=list)
    # Re-builds rows from already-fetched statistics with new calibrations.
    rebuild: Callable[..., HistoryResult] | None = field(
        default=None, repr=False, compare=False
    )


def _contiguous_changes(rows: Sequence[StatisticsRow]) -> list[StatisticsRow]:
    """Keep hourly change rows whose previous reading was one hour earlier.

    Home Assistant's statistics_during_period computes change as sum - prev_sum
    across any missing-hour gap, which would pile multi-hour use into one hour.
    The first row with a change only anchors the next hour, since its own
    previous reading may predate the window or be missing for a new meter.
    """
    kept: list[StatisticsRow] = []
    prev_start: float | None = None
    for row in rows:
        if row.get("change") is None:
            continue
        start = row["start"]
        if prev_start is not None and start - prev_start == HOUR_SECONDS:
            kept.append(row)
        prev_start = start
    return kept


def _values_by_start(
    rows: StatisticRows,
    kind: Literal["mean", "change"],
    sign: float = 1.0,
    valid: Callable[[float], bool] | None = None,
) -> dict[float, float]:
    # Hours without a mean or change have None.
    values: dict[float, float] = {}
    for row in rows:
        if (value := row.get(kind)) is None or not isfinite(value):
            continue
        scaled = sign * value
        if valid is None or valid(scaled):
            values[row["start"]] = scaled
    return values


def _pv_scale(
    pv: Mapping[float, float],
    location: tuple[float, float],
    period: float = HOUR_SECONDS,
) -> float | None:
    """Sunshine per PV kW, where the clearest hours reach the sun's height.

    Under a clear sky, sunshine is the sine of the sun's elevation.
    """
    if not pv:
        return None
    starts, kw = np.array(list(pv.items())).T
    heights = sun_heights(starts + period / 2, location)
    use = (heights > _PV_HEIGHT) & (kw > 0.05)
    if np.count_nonzero(use) * period < _PV_HOURS * HOUR_SECONDS:
        return None
    return 1 / float(np.quantile(kw[use] / heights[use], _PV_CLEAR))


def _archive_wind_scale(
    measured: Mapping[float, float],
    past: Mapping[float, Weather],
    period: float = HOUR_SECONDS,
) -> float | None:
    """The sensor's wind per archive m/s, through zero, where both are known.

    The archive is open terrain at 10 m: a sheltered sensor reads lower, and
    one on a roof or mast may read higher.
    """
    pairs = [
        (wind, archive)
        for start, wind in measured.items()
        if (archive := past.get(start - start % HOUR_SECONDS, Weather()).wind)
        is not None
    ]
    if len(pairs) * period < _WIND_HOURS * HOUR_SECONDS:
        return None
    sensor, archive = np.array(pairs).T
    total = float(archive @ archive)
    cross = float(sensor @ archive)
    if total <= 0 or cross <= 0:
        return None
    low, high = WIND_SCALE_BOUNDS
    return min(high, max(low, cross / total))


def _archive_offset(
    measured: Mapping[float, float],
    past: Mapping[float, Weather],
    period: float = HOUR_SECONDS,
) -> float | None:
    """How much warmer the sensor reads than the archive, where both are known."""
    differences = [
        temperature - archive
        for start, temperature in measured.items()
        if (archive := past.get(start - start % HOUR_SECONDS, Weather()).temperature)
        is not None
    ]
    if len(differences) * period < _TEMPERATURE_HOURS * HOUR_SECONDS:
        return None
    return float(np.mean(differences))


def _usual_high(
    energy: Mapping[float, float], period: float = HOUR_SECONDS
) -> float | None:
    """The 95th percentile of positive power draw once a day of use is seen."""
    used = [kw for kw in energy.values() if kw > 0]
    if len(used) < round(_GLITCH_HOURS * HOUR_SECONDS / period):
        return None
    return float(np.quantile(used, _GLITCH_QUANTILE))


def _glitches(energy: Mapping[float, float], floor: float, usual: float) -> set[float]:
    """The periods far above a meter's usual high, as a meter glitch leaves."""
    limit = max(floor, _GLITCH_FACTOR * usual)
    return {start for start, kw in energy.items() if kw > limit}


def _share(value: float | None) -> float | None:
    return None if value is None else min(1.0, max(0.0, value))


def build_history(
    statistics: Mapping[str, StatisticRows],
    settings: BoreasSettings,
    mode: Mode,
    weather: Mapping[float, Weather] | None = None,
    pv_scale: float | None = None,
    location: tuple[float, float] | None = None,
    period: float = HOUR_SECONDS,
    offset: float | None = None,
    wind_scale: float | None = None,
    usual: Mapping[EntityInput, float] | None = None,
    backfill: Collection[float] | None = None,
    log_glitches: bool = True,
) -> HistoryResult:
    """Turn statistics into rows, returning learned calibrations and pending offset."""

    def series(
        key: EntityInput,
        kind: Literal["mean", "change"],
        invert: bool = False,
        *,
        validate: bool = False,
    ) -> dict[float, float]:
        rows: StatisticRows = statistics.get(key, ()) if settings.get(key) else ()
        # Energy per period, in kW.
        scale = HOUR_SECONDS / period if kind == "change" else 1.0
        valid = READERS[key].valid if validate else None
        return _values_by_start(rows, kind, -scale if invert else scale, valid)

    past = weather or {}
    temperature = series("outdoor_temperature", "mean", validate=True)
    has_sensor = bool(settings.get("outdoor_temperature"))
    if has_sensor:
        if offset is None:
            offset = _archive_offset(temperature, past, period)
    else:
        offset = 0.0
    irradiance = series("solar_irradiance", "mean", validate=True)
    pv = series(
        "pv_power", "mean", settings.get("invert_pv_power", False), validate=True
    )
    if pv_scale is None and location is not None:
        pv_scale = _pv_scale(pv, location, period)
    anemometer = bool(settings.get("wind_speed"))
    measured_wind = series("wind_speed", "mean", validate=True)
    if anemometer:
        if wind_scale is None:
            wind_scale = _archive_wind_scale(measured_wind, past, period)
    else:
        wind_scale = 1.0
    if mode is Mode.HOUSEHOLD:
        invert = settings.get("invert_household_power", False)
        target = series("household_power", "mean", invert)
    else:
        target = series("heating_energy", "change")
    heat = series("heat_energy", "change")
    water = series("hot_water_energy", "change")
    fire = series("external_heat", "mean", settings.get("invert_external_heat", False))
    if period == HOUR_SECONDS:
        # Statistics keep only means, so the idle rule goes by them; quarters
        # from states applied it to each reading, like live quarters.
        fire = {
            start: kw
            for start, mean in fire.items()
            if (kw := idle_kw(mean)) is not None
        }
    glitches: set[float] = set()
    meters: dict[EntityInput, dict[float, float]] = {
        "heat_energy": heat,
        "hot_water_energy": water,
    }
    if mode is not Mode.HOUSEHOLD:
        meters["heating_energy"] = target
    unit = "hour(s)" if period == HOUR_SECONDS else "quarter(s)"
    source = "statistics" if period == HOUR_SECONDS else "recent states"
    learned_usual: dict[EntityInput, float] = {}
    for key, energy in meters.items():
        if (high := _usual_high(energy, period)) is not None:
            learned_usual[key] = high
        baseline = max(high or 0.0, usual.get(key, 0.0) if usual else 0.0)
        if inflated := _glitches(energy, _GLITCH_FLOOR[key], baseline):
            if log_glitches:
                _LOGGER.warning(
                    "Skipped %d %s of %s %s far above its usual use, "
                    "the first at %s, as left by a meter that briefly reads 0",
                    len(inflated),
                    unit,
                    settings.get(key),
                    source,
                    datetime.fromtimestamp(min(inflated), UTC).isoformat(),
                )
            glitches |= inflated

    def optional_at(
        start: float,
    ) -> tuple[float | None, float | None, float | None, float | None, bool]:
        known = past.get(start - start % HOUR_SECONDS, Weather())
        temp = temperature.get(start)
        waiting = False
        if temp is None and known.temperature is not None:
            if offset is not None:
                temp = known.temperature + offset
            else:
                waiting = True
        sunshine = known.sunshine
        if (measured := irradiance.get(start)) is not None:
            sunshine = _share(measured / CLEAR_SKY_IRRADIANCE)
        elif pv_scale is not None and (pv_kw := pv.get(start)) is not None:
            sunshine = _share(pv_kw * pv_scale)
        wind = measured_wind.get(start)
        if wind is None and known.wind is not None and wind_scale is not None:
            wind = known.wind * wind_scale
        return temp, sunshine, wind, fire.get(start), waiting

    rows: list[Row] = []
    pending_offset = False
    for start, kw in sorted(target.items()):
        space, hot_water = heat.get(start), water.get(start)
        # A replaced meter can leave a large negative hour.
        if (
            kw < 0
            or start in glitches
            or (mode is Mode.HEAT and (space is None or space < 0))
            or (hot_water is not None and hot_water < 0)
        ):
            continue
        temp, sunshine, wind, external, waiting = optional_at(start)
        pending_offset |= waiting
        if temp is None:
            continue
        rows.append(Row(start, kw, temp, sunshine, wind, external, space, hot_water))
    backfilled: list[Row] = []
    if backfill:
        for start in sorted(backfill):
            if start in target:
                continue
            temp, sunshine, wind, external, waiting = optional_at(start)
            pending_offset |= waiting
            space = heat.get(start)
            if start in glitches or (space is not None and space < 0):
                space = None
            hot_water = water.get(start)
            if start in glitches or (hot_water is not None and hot_water < 0):
                hot_water = None
            if (
                temp is not None
                or sunshine is not None
                or wind is not None
                or external is not None
                or space is not None
                or hot_water is not None
            ):
                backfilled.append(
                    Row(start, 0.0, temp, sunshine, wind, external, space, hot_water)
                )
    return HistoryResult(
        rows,
        pv_scale=pv_scale,
        offset=offset if has_sensor else None,
        wind_scale=wind_scale if anemometer else None,
        usual=learned_usual,
        pending_offset=pending_offset,
        backfill=backfilled,
    )


def recorded_inputs(
    hass: HomeAssistant, settings: BoreasSettings, mode: Mode
) -> dict[EntityInput, str] | None:
    """The configured inputs history is read for, or None without a recorder."""
    if "recorder" not in hass.config.components:
        return None
    keys: list[EntityInput] = [
        "outdoor_temperature",
        "wind_speed",
        "external_heat",
        "solar_irradiance",
        "pv_power",
    ]
    if mode is Mode.HOUSEHOLD:
        keys.append("household_power")
    else:
        keys.extend(METER_INPUTS)
    return {key: entity_id for key in keys if (entity_id := settings.get(key))}


async def async_read_history(
    hass: HomeAssistant,
    settings: BoreasSettings,
    mode: Mode,
    end: datetime,
    weather: Mapping[float, Weather] | None = None,
    pv_scale: float | None = None,
    *,
    report_missing: bool,
    offset: float | None = None,
    backfill: Collection[float] | None = None,
) -> HistoryResult | None:
    """Read up to two years of hourly statistics, or None if that failed.

    Inputs without statistics are logged only if report_missing is set, so
    retries do not repeat the warning.
    """
    if (inputs := recorded_inputs(hass, settings, mode)) is None:
        return None
    ids = set(inputs.values())
    location = hass.config.latitude, hass.config.longitude

    def read() -> tuple[list[str], HistoryResult]:
        statistics = statistics_during_period(
            hass,
            start_time=end - WEATHER_HISTORY - HOUR,
            end_time=end,
            statistic_ids=ids,
            period="hour",
            units=_UNITS,
            types={"mean", "change"},
        )
        missing = sorted(ids - {key for key, rows in statistics.items() if rows})
        by_input: dict[str, list[StatisticsRow]] = {
            key: _contiguous_changes(statistics.get(entity_id, []))
            if key in METER_INPUTS
            else statistics.get(entity_id, [])
            for key, entity_id in inputs.items()
        }
        result = build_history(
            by_input,
            settings,
            mode,
            weather,
            pv_scale,
            location,
            offset=offset,
            backfill=backfill,
        )
        if weather and (
            result.pending_offset
            or (bool(settings.get("wind_speed")) and result.wind_scale is None)
        ):
            result = replace(
                result,
                rebuild=partial(
                    build_history,
                    by_input,
                    settings,
                    mode,
                    weather,
                    location=location,
                    backfill=backfill,
                    log_glitches=False,
                ),
            )
        return missing, result

    try:
        missing, result = await get_instance(hass).async_add_executor_job(read)
    except Exception:  # The recorder raises database errors of its own.
        _LOGGER.warning("Could not read long-term statistics", exc_info=True)
        return None
    if report_missing and missing:
        _LOGGER.warning(
            "No long-term statistics for %s; inputs need a state class to keep them",
            ", ".join(missing),
        )
    return result
