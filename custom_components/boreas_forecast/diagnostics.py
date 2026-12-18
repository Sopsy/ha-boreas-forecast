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
    statistics_read: bool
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
    update_status: UpdateStatus = "not_started"
    mode = None
    history_days = hours = quarters = forecast_quarters = 0
    learned = estimated = validated = solar = stored = cop = statistics = False
    sun_delay = 0
    scored: list[int] = []
    if hasattr(entry, "runtime_data"):
        coordinator = entry.runtime_data
        mode = coordinator.mode.value
        hours = len(coordinator.profile.hours)
        quarters = len(coordinator.profile.quarters)
        statistics = coordinator.imported is not None
        if coordinator.spread is not None:
            scored = coordinator.spread.scored
        data = coordinator.data_or_none
        if not coordinator.last_update_success:
            update_status = "failed"
        elif data is None:
            update_status = "pending"
        else:
            update_status = "succeeded"
            forecast_quarters = len(data.forecast.power)
            summary = data.forecast.summary
            history_days = summary.days
            learned = summary.thermal.learned and summary.thermal.balance_learned
            estimated = summary.thermal.learned and summary.thermal.balance_estimated
            validated = summary.thermal.validated
            solar = bool(summary.solar_gains)
            stored = bool(summary.stored_gains)
            sun_delay = summary.thermal.sun_delay
            cop = summary.cop is not None
    return {
        "entry_state": entry.state.value,
        "update_status": update_status,
        "mode": mode,
        "history_days": history_days,
        "stored_hours": hours,
        "stored_quarters": quarters,
        "statistics_read": statistics,
        "forecast_quarters": forecast_quarters,
        "forecast_attribute": bool(entry.data.get("forecast_attribute")),
        "scored_forecasts": scored,
        "balance_point_learned": learned,
        "balance_point_estimated": estimated,
        "balance_point_validated": validated,
        "solar_gain_learned": solar,
        "stored_solar_gain_learned": stored,
        "sun_delay": sun_delay,
        "cop_learned": cop,
        "input_state_availability": {
            key: _input_status(hass, entry.data.get(key)) for key in ENTITY_INPUTS
        },
    }
