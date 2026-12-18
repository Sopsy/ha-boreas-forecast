"""Heating forecast and learned building parameter sensors."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import override

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.const import (
    EntityCategory,
    UnitOfPower,
    UnitOfTemperature,
    UnitOfTime,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import dt as dt_util

from .const import Mode
from .coordinator import BoreasConfigEntry, BoreasData
from .entity import BoreasEntity
from .model import (
    SOLAR_ELEVATIONS,
    SOLAR_FACADES,
    SOLAR_SURFACES,
    PowerForecast,
    Thermal,
    forecast_rows,
    watts,
)

PARALLEL_UPDATES = 0

# Outdoor temperatures where heat pumps are rated, so the COP compares with datasheets.
_RATING_POINTS = {"at_minus_15_c": -15, "at_minus_7_c": -7, "at_2_c": 2, "at_7_c": 7}


@dataclass(frozen=True, kw_only=True)
class BoreasSensorDescription(SensorEntityDescription):
    """Describe a coordinator-backed sensor."""

    value_fn: Callable[[BoreasData], float | None]
    attr_fn: Callable[[BoreasData], dict[str, object] | None]


def _forecast_attributes(forecast: PowerForecast) -> dict[str, object] | None:
    if not forecast:
        return None
    return {"forecast": forecast_rows(forecast, dt_util.get_default_time_zone())}


def _no_attributes(_data: BoreasData) -> None:
    return None


def _power(
    key: str,
    current: Callable[[BoreasData], float | None],
    forecast: Callable[[BoreasData], PowerForecast],
    *,
    attribute: bool,
) -> BoreasSensorDescription:
    """Describe a power sensor, with its forecast as an attribute if enabled."""
    return BoreasSensorDescription(
        key=key,
        native_unit_of_measurement=UnitOfPower.WATT,
        suggested_display_precision=0,
        device_class=SensorDeviceClass.POWER,
        state_class=SensorStateClass.MEASUREMENT,
        value_fn=lambda d: watts(kw) if (kw := current(d)) is not None else None,
        attr_fn=(
            (lambda d: _forecast_attributes(forecast(d)))
            if attribute
            else _no_attributes
        ),
    )


def _learned(data: BoreasData) -> dict[str, object]:
    summary = data.forecast.summary
    return {"validated": summary.thermal.validated, "data_days": summary.days}


def _thermal(data: BoreasData) -> Thermal | None:
    thermal = data.forecast.summary.thermal
    return thermal if thermal.learned else None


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


def _delay_attributes(data: BoreasData) -> dict[str, object]:
    summary = data.forecast.summary
    attributes = _learned(data)
    # The delay is the time constant of the delayed share only.
    share, lag = summary.delayed_share, summary.average_lag
    if summary.thermal.learned and share is not None and lag is not None:
        attributes["delayed_share"] = round(share * 100, 1)
        attributes["average_lag"] = round(lag, 1)
    if summary.thermal.learned:
        # Mean hours sun on the roof and walls takes to reach the rooms; 0 while
        # the sun saves heating only as it shines.
        attributes["sun_delay"] = summary.thermal.sun_delay
    return attributes


def _per_degree(data: BoreasData) -> float | None:
    per_degree = data.forecast.summary.w_per_k
    return None if per_degree is None else round(per_degree, 1)


def _per_degree_attributes(data: BoreasData, *, cold: bool) -> dict[str, object] | None:
    summary = data.forecast.summary
    if summary.immediate_w_per_k is None:
        return None
    # The parts add up to the state, which is per kelvin in the usual wind.
    attributes: dict[str, object] = {
        "immediate_w_per_k": round(summary.immediate_w_per_k, 1),
        "delayed_w_per_k": round(summary.delayed_w_per_k or 0.0, 1),
        "wind_w_per_k": round(summary.wind_w_per_k, 1),
    }
    if cold:
        attributes["cold_w_per_k"] = round(summary.cold_w_per_k, 1)
    if summary.mean_wind is not None:
        attributes["mean_wind_speed"] = round(summary.mean_wind, 1)
    if summary.solar_gains:
        # Watts saved in full sun on each wall, by the sun's elevation in degrees.
        attributes["solar_gain"] = {
            facade: {
                f"{elevation:g}": round(kw * 1000)
                for elevation, kw in zip(SOLAR_ELEVATIONS, gains, strict=True)
            }
            for facade, gains in zip(SOLAR_FACADES, summary.solar_gains, strict=True)
        }
    if summary.stored_gains:
        # Watts saved per surface in full sun, released over the sun delay.
        attributes["stored_solar_gain"] = {
            surface: round(kw * 1000)
            for surface, kw in zip(SOLAR_SURFACES, summary.stored_gains, strict=True)
        }
    attributes["data_days"] = summary.days
    return attributes


def _expected_cop(data: BoreasData) -> float | None:
    cop, temperature = data.forecast.summary.cop, data.forecast.temperature
    if cop is None or temperature is None:
        return None
    return round(cop.at(temperature), 2)


def _cop_attributes(data: BoreasData) -> dict[str, object] | None:
    summary, temperature = data.forecast.summary, data.forecast.temperature
    if (cop := summary.cop) is None:
        return None
    attributes: dict[str, object] = {
        key: round(cop.at(at), 2) for key, at in _RATING_POINTS.items()
    }
    if (water := summary.water_cop) is not None and temperature is not None:
        attributes["hot_water"] = round(water.at(temperature), 2)
    attributes["data_days"] = summary.days
    return attributes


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


_BALANCE_POINT = BoreasSensorDescription(
    key="balance_point",
    native_unit_of_measurement=UnitOfTemperature.CELSIUS,
    suggested_display_precision=1,
    device_class=SensorDeviceClass.TEMPERATURE,
    state_class=SensorStateClass.MEASUREMENT,
    entity_category=EntityCategory.DIAGNOSTIC,
    value_fn=_balance,
    attr_fn=_balance_attributes,
)
# With heat output the house's heat loss is known; otherwise only the electricity,
# which also rises as a heat pump's COP falls in the cold.
_HEAT_LOSS = _per_degree_description("heat_loss_per_degree", cold=False)
_ELECTRICITY_PER_DEGREE = _per_degree_description(
    "heating_electricity_per_degree", cold=True
)
_THERMAL_DELAY = BoreasSensorDescription(
    key="thermal_delay",
    native_unit_of_measurement=UnitOfTime.HOURS,
    suggested_display_precision=0,
    device_class=SensorDeviceClass.DURATION,
    state_class=SensorStateClass.MEASUREMENT,
    entity_category=EntityCategory.DIAGNOSTIC,
    value_fn=lambda d: thermal.delay if (thermal := _thermal(d)) else None,
    attr_fn=_delay_attributes,
)
_EXPECTED_COP = BoreasSensorDescription(
    key="expected_cop",
    suggested_display_precision=2,
    state_class=SensorStateClass.MEASUREMENT,
    entity_category=EntityCategory.DIAGNOSTIC,
    value_fn=_expected_cop,
    attr_fn=_cop_attributes,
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
    power = partial(_power, attribute=settings.get("forecast_attribute", False))
    descriptions = [
        power("heating_power", lambda d: d.power_kw, lambda d: d.forecast.power),
        _BALANCE_POINT,
        _HEAT_LOSS if heat else _ELECTRICITY_PER_DEGREE,
        _THERMAL_DELAY,
    ]
    if heat:
        descriptions.extend(
            (
                power("heat_demand", lambda d: d.heat_kw, lambda d: d.forecast.heat),
                _EXPECTED_COP,
            )
        )
    if settings.get("external_heat"):
        descriptions.append(
            power(
                "external_heat_forecast",
                lambda d: d.external_kw,
                lambda d: d.forecast.external,
            )
        )
    entities = [BoreasSensor(entry, description) for description in descriptions]
    registry = er.async_get(hass)
    current = {entity.unique_id for entity in entities}
    for registered in er.async_entries_for_config_entry(registry, entry.entry_id):
        if registered.unique_id not in current:
            registry.async_remove(registered.entity_id)
    async_add_entities(entities)


class BoreasSensor(BoreasEntity, SensorEntity):
    """Expose a coordinator-backed value and optional attributes."""

    _unrecorded_attributes = frozenset({"forecast"})
    entity_description: BoreasSensorDescription

    @property
    @override
    def native_value(self) -> float | None:
        return self.entity_description.value_fn(self.coordinator.data)

    @property
    @override
    def extra_state_attributes(self) -> dict[str, object] | None:
        return self.entity_description.attr_fn(self.coordinator.data)
