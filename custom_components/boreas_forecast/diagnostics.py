"""Provide diagnostics without exporting configuration or measured values."""

from typing import Literal, TypedDict

from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import HomeAssistant, valid_entity_id

from .const import ENTITY_INPUTS
from .coordinator import BoreasConfigEntry

type InputStatus = Literal[
    "not_configured", "invalid_reference", "missing_state", "unavailable", "available"
]
type UpdateStatus = Literal["not_started", "pending", "failed", "succeeded"]


class BoreasDiagnostics(TypedDict):
    """Allowlisted and JSON-serializable integration diagnostics."""

    entry_state: str
    update_status: UpdateStatus
    mode: str | None
    history_days: int
    stored_hours: int
    stored_quarters: int
    # Hours of history with each input, with all the model needs, and of
    # those, with external heat, which the weather fit leaves out.
    history_hours: dict[str, int]
    statistics_read: bool
    # The Open-Meteo archive's sunshine, wind and temperature with them.
    past_weather_read: bool
    forecast_quarters: int
    forecast_attribute: bool
    # Forecasts scored against measured heating at each lead, for the range.
    scored_forecasts: list[int]
    balance_point_learned: bool
    balance_point_estimated: bool
    balance_point_validated: bool
    solar_gain_learned: bool
    # Sun heat the roof and walls release later, and its delay in hours.
    stored_solar_gain_learned: bool
    sun_delay: int
    # Firings of the external heat seen lately, the hours its later part lags
    # its reading, and how firings to come are expected.
    firings_seen: int
    fire_delay: int
    fireplace_plan: str | None
    cop_learned: bool
    input_state_availability: dict[str, InputStatus]


def _input_status(hass: HomeAssistant, entity_id: object) -> InputStatus:
    if entity_id is None:
        return "not_configured"
    if not isinstance(entity_id, str) or not valid_entity_id(entity_id):
        return "invalid_reference"
    state = hass.states.get(entity_id)
    if state is None:
        return "missing_state"
    if state.state in (STATE_UNKNOWN, STATE_UNAVAILABLE):
        return "unavailable"
    return "available"


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: BoreasConfigEntry
) -> BoreasDiagnostics:
    """Report statuses and model maturity, never raw readings."""
    # What is reported before the coordinator learned anything.
    diagnostics: BoreasDiagnostics = {
        "entry_state": entry.state.value,
        "update_status": "not_started",
        "mode": None,
        "history_days": 0,
        "stored_hours": 0,
        "stored_quarters": 0,
        "history_hours": {},
        "statistics_read": False,
        "past_weather_read": False,
        "forecast_quarters": 0,
        "forecast_attribute": bool(entry.data.get("forecast_attribute")),
        "scored_forecasts": [],
        "balance_point_learned": False,
        "balance_point_estimated": False,
        "balance_point_validated": False,
        "solar_gain_learned": False,
        "stored_solar_gain_learned": False,
        "sun_delay": 0,
        "firings_seen": 0,
        "fire_delay": 0,
        "fireplace_plan": None,
        "cop_learned": False,
        "input_state_availability": {
            key: _input_status(hass, entry.data.get(key)) for key in ENTITY_INPUTS
        },
    }
    if not hasattr(entry, "runtime_data"):
        return diagnostics
    coordinator = entry.runtime_data
    diagnostics.update(
        {
            "mode": coordinator.mode.value,
            "stored_hours": len(coordinator.profile.hours),
            "stored_quarters": len(coordinator.profile.quarters),
            "statistics_read": coordinator.statistics_read,
            "past_weather_read": coordinator.past_weather_read,
        }
    )
    if entry.data.get("external_heat"):
        diagnostics["fireplace_plan"] = coordinator.fireplace_plan.value
    if coordinator.spread is not None:
        diagnostics["scored_forecasts"] = coordinator.spread.scored
    data = coordinator.data_or_none
    if data is not None:
        # As the last update counted them, off the event loop, even if a later
        # one failed; before the first, nothing is counted yet.
        diagnostics["history_hours"] = dict(data.coverage)
    if not coordinator.last_update_success:
        diagnostics["update_status"] = "failed"
    elif data is None:
        diagnostics["update_status"] = "pending"
    else:
        forecast = data.forecast
        summary = forecast.summary
        thermal = summary.thermal
        diagnostics.update(
            {
                "update_status": "succeeded",
                "forecast_quarters": len(forecast.power),
                "history_days": summary.days,
                "balance_point_learned": thermal.learned and thermal.balance_learned,
                "balance_point_estimated": (
                    thermal.learned and thermal.balance_estimated
                ),
                "balance_point_validated": thermal.validated,
                "solar_gain_learned": bool(summary.solar_gains),
                "stored_solar_gain_learned": bool(summary.stored_gains),
                "sun_delay": thermal.sun_delay,
                "fire_delay": thermal.fire_delay,
                "firings_seen": (
                    0 if forecast.heater is None else forecast.heater.firings
                ),
                "cop_learned": summary.cop is not None,
            }
        )
    return diagnostics
