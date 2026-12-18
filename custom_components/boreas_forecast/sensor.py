"""Heating forecast and learned building parameter sensors."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from math import isfinite
from typing import override

from homeassistant.components.sensor import (
    DOMAIN as SENSOR_DOMAIN,
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.const import (
    PERCENTAGE,
    EntityCategory,
    UnitOfEnergy,
    UnitOfPower,
    UnitOfTemperature,
    UnitOfTime,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.typing import StateType
from homeassistant.util import dt as dt_util

from .const import QUARTER, QUARTER_HOURS, Mode, quarter_start
from .coordinator import COP_DAYS, BoreasConfigEntry, BoreasData
from .entity import BoreasEntity, async_remove_stale
from .model import (
    DesignLoad,
    PowerForecast,
    Thermal,
    forecast_rows,
    watts,
)
from .solar import SOLAR_ELEVATIONS, solar_facades, solar_surfaces
from .spread import DAY_AHEAD, LEADS

PARALLEL_UPDATES = 0

# Outdoor temperatures where heat pumps are rated, so the COP compares with datasheets.
_RATING_POINTS = {"at_minus_15_c": -15, "at_minus_7_c": -7, "at_2_c": 2, "at_7_c": 7}
_PEAK_HOURS = timedelta(hours=24)
# From no weather response yet to a balance point and delay validated on the
# last two weeks.
LEARNING_STATUSES = ["collecting", "learning", "learned", "validated"]


@dataclass(frozen=True, kw_only=True)
class BoreasSensorDescription(SensorEntityDescription):
    """Describe a coordinator-backed sensor."""

    value_fn: Callable[[BoreasData], StateType]
    attr_fn: Callable[[BoreasData], dict[str, object] | None]


def _round(value: float, digits: int) -> float:
    return round(value, digits) + 0.0


def _round_optional(value: float | None, digits: int) -> float | None:
    return None if value is None else _round(value, digits)


def _watts_optional(kw: float | None) -> float | None:
    return None if kw is None else watts(kw)


def _local(at: datetime) -> str:
    return dt_util.as_local(at).isoformat()


def _forecast_attributes(forecast: PowerForecast) -> dict[str, object] | None:
    if not forecast:
        return None
    return {"forecast": forecast_rows(forecast, dt_util.get_default_time_zone())}


def _power_description(
    key: str,
    value: Callable[[BoreasData], float | None],
    attributes: Callable[[BoreasData], dict[str, object] | None],
    entity_category: EntityCategory | None = None,
) -> BoreasSensorDescription:
    """Describe a sensor of power in W."""
    return BoreasSensorDescription(
        key=key,
        native_unit_of_measurement=UnitOfPower.WATT,
        suggested_display_precision=0,
        device_class=SensorDeviceClass.POWER,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=entity_category,
        value_fn=value,
        attr_fn=attributes,
    )


def _energy_description(
    key: str,
    value: Callable[[BoreasData], float | None],
    attributes: Callable[[BoreasData], dict[str, object] | None],
    precision: int,
) -> BoreasSensorDescription:
    """Describe a sensor of energy in kWh."""
    # Forecast energy is not a meter, so it keeps no long-term statistics.
    return BoreasSensorDescription(
        key=key,
        native_unit_of_measurement=UnitOfEnergy.KILO_WATT_HOUR,
        suggested_display_precision=precision,
        device_class=SensorDeviceClass.ENERGY,
        value_fn=value,
        attr_fn=attributes,
    )


def _temperature_description(
    key: str,
    value: Callable[[BoreasData], float | None],
    attributes: Callable[[BoreasData], dict[str, object] | None],
    entity_category: EntityCategory | None = None,
) -> BoreasSensorDescription:
    """Describe a sensor of temperature in °C."""
    return BoreasSensorDescription(
        key=key,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        suggested_display_precision=1,
        device_class=SensorDeviceClass.TEMPERATURE,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=entity_category,
        value_fn=value,
        attr_fn=attributes,
    )


def _power_attributes(
    data: BoreasData,
    current: Callable[[BoreasData], float | None],
    measured: Callable[[BoreasData], bool],
    forecast: Callable[[BoreasData], PowerForecast],
    *,
    attribute: bool,
) -> dict[str, object] | None:
    attributes: dict[str, object] = {}
    if current(data) is not None:
        attributes["measured"] = measured(data)
    if attribute and (rows := _forecast_attributes(forecast(data))):
        attributes.update(rows)
    return attributes or None


def _power(
    key: str,
    current: Callable[[BoreasData], float | None],
    measured: Callable[[BoreasData], bool],
    forecast: Callable[[BoreasData], PowerForecast],
    *,
    attribute: bool,
) -> BoreasSensorDescription:
    """Describe a power sensor, with its forecast as an attribute if enabled."""
    return _power_description(
        key,
        lambda d: _watts_optional(current(d)),
        partial(
            _power_attributes,
            current=current,
            measured=measured,
            forecast=forecast,
            attribute=attribute,
        ),
    )


def _clock(hours: float | None) -> str | None:
    if hours is None:
        return None
    minutes = round(hours * 60)
    return f"{minutes // 60 % 24:02d}:{minutes % 60:02d}"


def _external_attributes(
    data: BoreasData, *, attribute: bool
) -> dict[str, object] | None:
    """What the heater holds and is expected to do, and how it saves heating."""
    attributes: dict[str, object] = {}
    if (heater := data.forecast.heater) is not None:
        attributes.update(
            {
                # kWh still to come above the cold reading, on the sensor's scale.
                "stored_heat": _round_optional(heater.stored, 1),
                "plan": heater.mode.value,
                "next_firing": None
                if heater.next_firing is None
                else _local(heater.next_firing),
                "firing_chance": {
                    day.isoformat(): round(chance * 100)
                    for day, chance in heater.chances
                },
                "firings_per_week": _round_optional(heater.firings_per_week, 1),
                "usual_firing_time": _clock(heater.usual_time),
                "firing_time_spread": _round_optional(heater.time_spread, 1),
                "usual_peak": _watts_optional(heater.usual_peak),
                "time_to_peak": _round_optional(heater.time_to_peak, 2),
                "half_cooling_time": _round_optional(heater.half_time, 1),
                "cold_reading": watts(heater.floor),
            }
        )
    if (thermal := _thermal(data)) is not None:
        # Hours the later part of the heat lags the reading.
        attributes["room_heat_delay"] = thermal.fire_delay
    if gains := data.forecast.summary.fire_gains:
        saving = sum(gains)
        attributes["saving_per_kw"] = _round(saving, 2)
        # Learned gains that cancel out save nothing to take a share of.
        attributes["fire_delayed_share"] = (
            _round(gains[1] / saving * 100, 1) if saving > 0 else None
        )
    if attribute and (forecast := _forecast_attributes(data.forecast.external)):
        attributes.update(forecast)
    return attributes or None


def _local_day(now: datetime, ahead: int) -> tuple[datetime, datetime]:
    """The local day so many days from now."""
    day = dt_util.as_local(now).date() + timedelta(days=ahead)
    return (
        dt_util.start_of_local_day(day),
        dt_util.start_of_local_day(day + timedelta(days=1)),
    )


def _energy(
    forecast: PowerForecast, start: datetime, end: datetime, gaps: bool = False
) -> float | None:
    """kWh over a span the quarters reach the end of, and fill unless gaps."""
    # In UTC, so a day with a clock change expects its real number of quarters.
    start, end = dt_util.as_utc(start), dt_util.as_utc(end)
    last = end - QUARTER
    if start > last or last not in forecast:
        return None
    total = 0.0
    at = start
    while at < end:
        kw = forecast.get(at)
        if kw is None:
            if not gaps:
                return None
        else:
            total += kw
        at += QUARTER
    return total * QUARTER_HOURS


def _energy_today(data: BoreasData) -> float | None:
    """Heating electricity measured since midnight and forecast for the rest."""
    if data.measured_today is None:
        return None
    _, end = _local_day(data.now, 0)
    rest = _energy(data.forecast.power, quarter_start(data.now), end)
    return None if rest is None else _round(data.measured_today + rest, 2)


def _energy_today_attributes(data: BoreasData) -> dict[str, object] | None:
    if data.measured_today is None:
        return None
    return {"measured": _round(data.measured_today, 2)}


def _energy_tomorrow(data: BoreasData) -> float | None:
    return _round_optional(_energy(data.forecast.power, *_local_day(data.now, 1)), 2)


def _energy_tomorrow_attributes(data: BoreasData) -> dict[str, object] | None:
    if not data.forecast.heat:
        return None
    day = _local_day(data.now, 1)
    return {"heat_demand": _round_optional(_energy(data.forecast.heat, *day), 2)}


def _peak(data: BoreasData) -> tuple[datetime, float] | None:
    """The highest heating power forecast for the next 24 hours, and when."""
    forecast = data.forecast.power
    if not forecast:
        return None
    at = quarter_start(data.now)
    end = at + _PEAK_HOURS
    best: tuple[datetime, float] | None = None
    while at < end:
        if (kw := forecast.get(at)) is not None and (best is None or kw > best[1]):
            best = (at, kw)
        at += QUARTER
    return best


def _peak_attributes(data: BoreasData) -> dict[str, object] | None:
    peak = _peak(data)
    return None if peak is None else {"at": _local(peak[0])}


def _now(data: BoreasData, forecast: PowerForecast) -> float | None:
    return _watts_optional(forecast.get(quarter_start(data.now)))


def _solar_attributes(data: BoreasData) -> dict[str, object] | None:
    # Heat the roof and walls soaked up earlier, released now.
    stored = _now(data, data.forecast.stored_solar)
    return None if stored is None else {"stored": stored}


def _solar_today(data: BoreasData) -> float | None:
    # Quarters measured late are still missing, so gaps are allowed.
    day = _local_day(data.now, 0)
    return _round_optional(_energy(data.forecast.solar, *day, gaps=True), 2)


def _solar_today_attributes(data: BoreasData) -> dict[str, object] | None:
    if not data.forecast.solar:
        return None
    day = _local_day(data.now, 1)
    return {"tomorrow": _round_optional(_energy(data.forecast.solar, *day), 2)}


def _thermal(data: BoreasData) -> Thermal | None:
    thermal = data.forecast.summary.thermal
    return thermal if thermal.learned else None


def _learned(data: BoreasData) -> dict[str, object]:
    summary = data.forecast.summary
    return {"validated": summary.thermal.validated, "data_days": summary.days}


def _effective(data: BoreasData) -> float | None:
    """The outdoor temperature as heating feels it: the delayed share lags."""
    forecast = data.forecast
    temperature, summary = forecast.temperature, forecast.summary
    if _thermal(data) is None or temperature is None:
        return None
    share = summary.delayed_share or 0.0
    smoothed = temperature if forecast.smoothed is None else forecast.smoothed
    return _round(temperature + share * (smoothed - temperature), 1)


def _effective_attributes(data: BoreasData) -> dict[str, object] | None:
    forecast = data.forecast
    if _thermal(data) is None or forecast.temperature is None:
        return None
    return {
        "outdoor": _round(forecast.temperature, 1),
        "delayed": _round_optional(forecast.smoothed, 1),
    }


def _balance(data: BoreasData) -> float | None:
    # Until the history has hours on both sides of it, or heat output shows
    # where heating fades out, the default is a guess.
    thermal = _thermal(data)
    if thermal and (thermal.balance_learned or thermal.balance_estimated):
        return thermal.balance
    return None


def _balance_attributes(data: BoreasData) -> dict[str, object]:
    thermal = data.forecast.summary.thermal
    return {**_learned(data), "estimated": thermal.balance_estimated}


def _lag(data: BoreasData) -> float | None:
    lag = data.forecast.summary.average_lag
    return None if _thermal(data) is None or lag is None else _round(lag, 1)


def _lag_attributes(data: BoreasData) -> dict[str, object]:
    attributes = _learned(data)
    share = data.forecast.summary.delayed_share
    if _thermal(data) is not None and share is not None:
        attributes["delayed_share"] = _round(share * 100, 1)
    return attributes


def _per_degree(data: BoreasData) -> float | None:
    # Until the weather varied enough, the attributes hold the estimate.
    summary = data.forecast.summary
    if summary.w_per_k is None or not summary.w_per_k_learned:
        return None
    return _round(summary.w_per_k, 1)


def _per_degree_attributes(data: BoreasData, *, cold: bool) -> dict[str, object] | None:
    summary = data.forecast.summary
    if summary.immediate_w_per_k is None:
        return None
    # The parts add up to the state, which is per kelvin in the usual wind.
    attributes: dict[str, object] = {
        "immediate_w_per_k": _round(summary.immediate_w_per_k, 1),
        "delayed_w_per_k": _round(summary.delayed_w_per_k or 0.0, 1),
        "wind_w_per_k": _round(summary.wind_w_per_k, 1),
    }
    if cold:
        attributes["cold_w_per_k"] = _round(summary.cold_w_per_k, 1)
    if (error := summary.w_per_k_error) is not None and isfinite(error):
        attributes["standard_error"] = _round(error, 1)
    if summary.mean_wind is not None:
        attributes["mean_wind_speed"] = _round(summary.mean_wind, 1)
    if summary.solar_gains:
        # Watts saved in full sun on each wall, by the sun's elevation in degrees.
        attributes["solar_gain"] = {
            facade: {
                f"{elevation:g}": round(kw * 1000)
                for elevation, kw in zip(SOLAR_ELEVATIONS, gains, strict=True)
            }
            for facade, gains in zip(
                solar_facades(summary.southern), summary.solar_gains, strict=True
            )
        }
    if summary.stored_gains:
        # Watts saved per surface in full sun, released over the sun delay.
        attributes["stored_solar_gain"] = {
            surface: round(kw * 1000)
            for surface, kw in zip(
                solar_surfaces(summary.southern), summary.stored_gains, strict=True
            )
        }
    attributes["data_days"] = summary.days
    return attributes


def _design(data: BoreasData) -> DesignLoad | None:
    """The design load, once heating per kelvin is learned."""
    forecast = data.forecast
    return forecast.design if forecast.summary.w_per_k_learned else None


def _design_load(data: BoreasData) -> float | None:
    design = _design(data)
    return _watts_optional(None if design is None else design.kw)


def _design_attributes(data: BoreasData) -> dict[str, object] | None:
    design = _design(data)
    if design is None:
        return None
    attributes: dict[str, object] = {
        "design_temperature": _round(design.temperature, 1),
        "peak": watts(design.peak),
    }
    if design.power is not None and design.cop is not None:
        attributes["electricity"] = watts(design.power)
        attributes["cop"] = _round(design.cop, 2)
    return attributes


def _design_temperature(data: BoreasData) -> float | None:
    return None if data.coldest is None else _round(data.coldest[0], 1)


def _design_temperature_attributes(data: BoreasData) -> dict[str, object] | None:
    if data.coldest is None:
        return None
    return {"seen_at": _local(dt_util.utc_from_timestamp(data.coldest[1]))}


def _expected_cop(data: BoreasData) -> float | None:
    cop, temperature = data.forecast.summary.cop, data.forecast.temperature
    if cop is None or temperature is None:
        return None
    return _round(cop.at(temperature), 2)


def _cop_attributes(data: BoreasData) -> dict[str, object] | None:
    summary, temperature = data.forecast.summary, data.forecast.temperature
    if (cop := summary.cop) is None:
        return None
    attributes: dict[str, object] = {
        key: _round(cop.at(at), 2) for key, at in _RATING_POINTS.items()
    }
    if (water := summary.water_cop) is not None and temperature is not None:
        attributes["hot_water"] = _round(water.at(temperature), 2)
    attributes["data_days"] = summary.days
    return attributes


def _measured_cop_attributes(data: BoreasData) -> dict[str, object]:
    return {
        f"last_{days}_days": _round_optional(data.measured_cop.get(days), 2)
        for days in COP_DAYS[1:]
    }


def _status(data: BoreasData) -> str:
    summary = data.forecast.summary
    if summary.immediate_w_per_k is None:
        return "collecting"
    if not summary.thermal.learned or not summary.w_per_k_learned:
        return "learning"
    return "validated" if summary.thermal.validated else "learned"


def _status_attributes(data: BoreasData, *, heat: bool) -> dict[str, object]:
    coverage = data.coverage
    attributes: dict[str, object] = {
        "complete_hours": coverage.get("complete", 0),
        "electricity_hours": coverage.get("electricity", 0),
    }
    if heat:
        attributes["heat_output_hours"] = coverage.get("heat_output", 0)
    attributes.update(
        {
            "temperature_hours": coverage.get("temperature", 0),
            # Left out while heating stood idle with external heat on.
            "external_heat_hours": coverage.get("external_heat", 0),
            "data_days": data.forecast.summary.days,
            "statistics_read": data.statistics_read,
            "past_weather_read": data.past_weather_read,
        }
    )
    if (heater := data.forecast.heater) is not None:
        attributes["firings_seen"] = heater.firings
    return attributes


def _forecast_error(data: BoreasData) -> float | None:
    errors = data.errors
    return None if errors is None else _round_optional(errors.hourly[DAY_AHEAD], 1)


def _forecast_error_attributes(data: BoreasData) -> dict[str, object] | None:
    errors = data.errors
    if errors is None:
        return None
    return {
        "daily_error": _round_optional(errors.daily, 1),
        "scored_days": errors.days,
        "hours": errors.hours,
        "measured_kwh": _round_optional(errors.measured_kwh, 2),
        "forecast_kwh": _round_optional(errors.forecast_kwh, 2),
        "mean_absolute_error_w": _watts_optional(errors.mean_absolute_error_kw),
        "hourly_error_by_lead": {
            f"{lead * QUARTER_HOURS:g} h": _round_optional(error, 1)
            for lead, error in zip(LEADS, errors.hourly, strict=True)
        },
    }


def _forecast_bias(data: BoreasData) -> float | None:
    errors = data.errors
    return None if errors is None else _round_optional(errors.bias, 1)


def _forecast_bias_attributes(data: BoreasData) -> dict[str, object] | None:
    errors = data.errors
    if errors is None or not errors.hours:
        return None
    return {
        "hours": errors.hours,
        "daily_bias_kwh": _round_optional(errors.daily_bias_kwh, 2),
    }


def _forecast_skill(data: BoreasData) -> float | None:
    errors = data.errors
    return None if errors is None else _round_optional(errors.skill, 1)


def _forecast_skill_attributes(data: BoreasData) -> dict[str, object] | None:
    errors = data.errors
    if errors is None or not errors.baseline_hours:
        return None
    return {
        "hours": errors.baseline_hours,
        "baseline_mean_absolute_error_w": _watts_optional(
            errors.baseline_mean_absolute_error_kw
        ),
    }


def _forecast_deviation(data: BoreasData) -> float | None:
    deviation = data.deviation
    if deviation is None:
        return None
    return watts(deviation.measured_kw - deviation.forecast_kw)


def _forecast_deviation_attributes(data: BoreasData) -> dict[str, object] | None:
    deviation = data.deviation
    if deviation is None:
        return None
    start = dt_util.utc_from_timestamp(deviation.start)
    return {
        "measured_heating_w": watts(deviation.measured_kw),
        "forecast_heating_w": watts(deviation.forecast_kw),
        "window_start": _local(start),
        "window_end": _local(start + QUARTER),
    }


def _percentage_description(
    key: str,
    value: Callable[[BoreasData], float | None],
    attributes: Callable[[BoreasData], dict[str, object] | None],
) -> BoreasSensorDescription:
    return BoreasSensorDescription(
        key=key,
        native_unit_of_measurement=PERCENTAGE,
        suggested_display_precision=1,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        value_fn=value,
        attr_fn=attributes,
    )


def _per_degree_description(key: str, *, cold: bool) -> BoreasSensorDescription:
    return BoreasSensorDescription(
        key=key,
        native_unit_of_measurement="W/K",
        suggested_display_precision=0,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        value_fn=_per_degree,
        attr_fn=partial(_per_degree_attributes, cold=cold),
    )


def _design_description(key: str) -> BoreasSensorDescription:
    return _power_description(
        key, _design_load, _design_attributes, EntityCategory.DIAGNOSTIC
    )


def _hours_description(
    key: str,
    value: Callable[[BoreasData], float | None],
    attributes: Callable[[BoreasData], dict[str, object] | None],
    precision: int,
) -> BoreasSensorDescription:
    return BoreasSensorDescription(
        key=key,
        native_unit_of_measurement=UnitOfTime.HOURS,
        suggested_display_precision=precision,
        device_class=SensorDeviceClass.DURATION,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        value_fn=value,
        attr_fn=attributes,
    )


_ENERGY_TODAY = _energy_description(
    "heating_energy_today", _energy_today, _energy_today_attributes, 1
)
_ENERGY_TOMORROW = _energy_description(
    "heating_energy_tomorrow", _energy_tomorrow, _energy_tomorrow_attributes, 1
)
_PEAK_POWER = _power_description(
    "peak_heating_power",
    lambda d: _watts_optional(peak[1] if (peak := _peak(d)) else None),
    _peak_attributes,
)
_SOLAR_SAVING = _power_description(
    "solar_saving", lambda d: _now(d, d.forecast.solar), _solar_attributes
)
_SOLAR_TODAY = _energy_description(
    "solar_saving_today", _solar_today, _solar_today_attributes, 2
)
_EFFECTIVE_TEMPERATURE = _temperature_description(
    "effective_outdoor_temperature", _effective, _effective_attributes
)
_MEASURED_COP = BoreasSensorDescription(
    key="measured_cop",
    suggested_display_precision=2,
    state_class=SensorStateClass.MEASUREMENT,
    value_fn=lambda d: _round_optional(d.measured_cop.get(COP_DAYS[0]), 2),
    attr_fn=_measured_cop_attributes,
)
_BALANCE_POINT = _temperature_description(
    "balance_point", _balance, _balance_attributes, EntityCategory.DIAGNOSTIC
)
# With heat output the house's heat loss is known; otherwise only the electricity,
# which also rises as a heat pump's COP falls in the cold.
_HEAT_LOSS = _per_degree_description("heat_loss_per_degree", cold=False)
_ELECTRICITY_PER_DEGREE = _per_degree_description(
    "heating_electricity_per_degree", cold=True
)
_THERMAL_LAG = _hours_description("thermal_lag", _lag, _lag_attributes, 1)
# The time constant of the delayed share of heating only.
_TIME_CONSTANT = _hours_description(
    "thermal_time_constant",
    lambda d: thermal.delay if (thermal := _thermal(d)) else None,
    _learned,
    0,
)
# Mean hours sun on the roof and walls takes to reach the rooms; 0 while the
# sun saves heating only as it shines.
_SUN_DELAY = _hours_description(
    "sun_delay",
    lambda d: thermal.sun_delay if (thermal := _thermal(d)) else None,
    _learned,
    0,
)
_DESIGN_HEAT_LOAD = _design_description("design_heat_load")
_DESIGN_HEATING_POWER = _design_description("design_heating_power")
_DESIGN_TEMPERATURE = _temperature_description(
    "design_temperature",
    _design_temperature,
    _design_temperature_attributes,
    EntityCategory.DIAGNOSTIC,
)
_EXPECTED_COP = BoreasSensorDescription(
    key="expected_cop",
    suggested_display_precision=2,
    state_class=SensorStateClass.MEASUREMENT,
    entity_category=EntityCategory.DIAGNOSTIC,
    value_fn=_expected_cop,
    attr_fn=_cop_attributes,
)
_FORECAST_ERROR = _percentage_description(
    "forecast_error", _forecast_error, _forecast_error_attributes
)
_FORECAST_BIAS = _percentage_description(
    "forecast_bias", _forecast_bias, _forecast_bias_attributes
)
_FORECAST_SKILL = _percentage_description(
    "forecast_skill", _forecast_skill, _forecast_skill_attributes
)
_FORECAST_DEVIATION = _power_description(
    "forecast_deviation",
    _forecast_deviation,
    _forecast_deviation_attributes,
    EntityCategory.DIAGNOSTIC,
)


def _learning_status(heat: bool) -> BoreasSensorDescription:
    return BoreasSensorDescription(
        key="learning_status",
        device_class=SensorDeviceClass.ENUM,
        options=LEARNING_STATUSES,
        entity_category=EntityCategory.DIAGNOSTIC,
        value_fn=_status,
        attr_fn=partial(_status_attributes, heat=heat),
    )


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BoreasConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add the sensors for the configured inputs, removing those of other inputs."""
    coordinator = entry.runtime_data
    settings = coordinator.settings
    heat = coordinator.mode is Mode.HEAT
    # Only a heating meter measures heating on its own.
    metered = coordinator.mode is not Mode.HOUSEHOLD
    attribute = settings.get("forecast_attribute", False)
    power = partial(_power, attribute=attribute)
    descriptions = [
        power(
            "heating_power",
            lambda d: d.power_kw,
            lambda d: d.power_measured,
            lambda d: d.forecast.power,
        )
    ]
    if heat:
        descriptions.append(
            power(
                "heat_demand",
                lambda d: d.heat_kw,
                lambda d: d.heat_measured,
                lambda d: d.forecast.heat,
            )
        )
    if settings.get("external_heat"):
        descriptions.append(
            _power_description(
                "external_heat_forecast",
                lambda d: _watts_optional(d.external_kw),
                partial(_external_attributes, attribute=attribute),
            )
        )
    if metered:
        descriptions.append(_ENERGY_TODAY)
    descriptions.extend(
        (
            _ENERGY_TOMORROW,
            _PEAK_POWER,
            _SOLAR_SAVING,
            _SOLAR_TODAY,
            _EFFECTIVE_TEMPERATURE,
            _BALANCE_POINT,
            _HEAT_LOSS if heat else _ELECTRICITY_PER_DEGREE,
            _THERMAL_LAG,
            _TIME_CONSTANT,
            _SUN_DELAY,
            _DESIGN_HEAT_LOAD if heat else _DESIGN_HEATING_POWER,
            _DESIGN_TEMPERATURE,
            _learning_status(heat),
        )
    )
    if heat:
        descriptions.extend((_MEASURED_COP, _EXPECTED_COP))
    if metered:
        descriptions.extend(
            (_FORECAST_ERROR, _FORECAST_BIAS, _FORECAST_SKILL, _FORECAST_DEVIATION)
        )
    entities = [BoreasSensor(entry, description) for description in descriptions]
    async_remove_stale(
        hass, entry, SENSOR_DOMAIN, {entity.unique_id for entity in entities}
    )
    async_add_entities(entities)


class BoreasSensor(BoreasEntity, SensorEntity):
    """Expose a coordinator-backed value and optional attributes."""

    # Large and nested attributes would fill the database with each change.
    _unrecorded_attributes = frozenset(
        {
            "forecast",
            "firing_chance",
            "solar_gain",
            "stored_solar_gain",
            "hourly_error_by_lead",
        }
    )
    entity_description: BoreasSensorDescription

    @property
    @override
    def native_value(self) -> StateType:
        return self.entity_description.value_fn(self.coordinator.data)

    @property
    @override
    def extra_state_attributes(self) -> dict[str, object] | None:
        return self.entity_description.attr_fn(self.coordinator.data)
