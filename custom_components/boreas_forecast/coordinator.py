"""Read Home Assistant inputs and fit the heating model off the event loop."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from typing import TypedDict, cast, override

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import CoreState, HomeAssistant, State, callback
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.event import async_track_utc_time_change
from homeassistant.helpers.start import async_at_started
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from homeassistant.util import dt as dt_util

from .archive import async_read_weather
from .const import (
    DOMAIN,
    ENTITY_INPUTS,
    QUARTER,
    WEATHER_HISTORY,
    BoreasSettings,
    EntityInput,
    Mode,
    Weather,
    entry_mode,
    quarter_start,
)
from .meter import (
    LiveAverage,
    MeterRate,
    async_track_meter,
    energy_kwh,
    heat_kw,
    irradiance_wm2,
    power_kw,
)
from .model import HeatingForecast, HeatingProfile, ModelSummary, Row
from .quarters import LivePower, PendingQuarter, QuarterCollector, QuarterEnergy
from .spread import Bounds, ForecastSpread, SpreadStorage
from .statistics import async_read_history
from .storage import DelayedStore
from .weather import SunCalibration, TemperatureOffset, WeatherInputs

_LOGGER = logging.getLogger(__name__)
_SAVE_DELAY = timedelta(hours=1).total_seconds()
_RATE_WINDOW = timedelta(minutes=15)
_SOLAR_HISTORY = QUARTER + timedelta(minutes=20)
_HORIZON = timedelta(days=4)
# Meters and the history column they fill.
_METERS: tuple[tuple[EntityInput, str], ...] = (
    ("heating_energy", "kw"),
    ("heat_energy", "heat"),
    ("hot_water_energy", "water"),
)
# History columns cleared when their inputs change; kw starts a new history.
_COLUMNS = ("temperature", "sunshine", "wind", "fire", "heat", "water")
# Columns long-term statistics and the weather archive can fill.
_STATISTICS = ("kw", "temperature", "sunshine", "wind", "fire", "heat", "water")
_NO_STATISTICS = "no_statistics"

type BoreasConfigEntry = ConfigEntry[BoreasCoordinator]
type Scope = dict[str, object]


class HistoryStorage(TypedDict):
    """The learned history and the inputs it was measured with."""

    scope: Scope
    # The scope of the statistics columns when they were last read.
    imported: Scope | None
    sun_calibration: SunCalibration
    temperature_offset: TemperatureOffset
    hours: Sequence[Row]
    quarters: Sequence[Row]
    spread: SpreadStorage | None


@dataclass(frozen=True, slots=True)
class BoreasData:
    """The forecast and the current heating, measured where possible, in kW."""

    forecast: HeatingForecast
    power_kw: float | None
    heat_kw: float | None
    external_kw: float | None
    # How far measured heating power strayed from the forecast, by lead.
    bounds: Bounds = ()


def _space_electricity(
    electricity: float,
    space: float,
    water: float,
    summary: ModelSummary,
    temperature: float | None,
) -> float:
    """Heating's share of the electricity; hot water's is the household's."""
    if water and summary.cop and summary.water_cop and temperature is not None:
        space_electricity = space / summary.cop.at(temperature)
        needed = space_electricity + water / summary.water_cop.at(temperature)
        return electricity * space_electricity / needed
    output = space + water
    return electricity * space / output if output > 0 else 0.0


def history_scope(settings: BoreasSettings, mode: Mode) -> Scope:
    """The inputs each history column depends on."""
    weather = settings["weather"]
    sensor = settings.get("outdoor_temperature")
    return {
        "kw": (
            [
                "household_power",
                settings.get("household_power"),
                settings.get("invert_household_power", False),
            ]
            if mode is Mode.HOUSEHOLD
            else ["heating_energy", settings.get("heating_energy")]
        ),
        # Statistics and live quarters both come from the sensor when there is one.
        "temperature": sensor or weather,
        "sunshine": [
            weather,
            settings.get("solar_irradiance"),
            settings.get("pv_power"),
            settings.get("invert_pv_power", False),
        ],
        "wind": weather,
        "fire": [
            settings.get("external_heat"),
            settings.get("invert_external_heat", False),
        ],
        "heat": settings.get("heat_energy"),
        "water": settings.get("hot_water_energy"),
        # How much the sensor reads above the forecast.
        "offset": [sensor, weather],
    }


class BoreasCoordinator(DataUpdateCoordinator[BoreasData]):
    """Learn heating from complete quarters and forecast it every five minutes."""

    config_entry: BoreasConfigEntry

    def __init__(self, hass: HomeAssistant, entry: BoreasConfigEntry) -> None:
        """Prepare the readers for the configured inputs."""
        super().__init__(
            hass, _LOGGER, config_entry=entry, name=entry.title, always_update=False
        )
        settings = self.settings = cast("BoreasSettings", dict(entry.data))
        self.mode = entry_mode(settings)
        self.weather = WeatherInputs(
            hass, settings["weather"], settings.get("outdoor_temperature")
        )
        self.profile = HeatingProfile(
            dt_util.get_default_time_zone(),
            self.mode,
            location=(hass.config.latitude, hass.config.longitude),
        )
        # Household mode has no measured heating to score its forecast with.
        self.spread = None if self.mode is Mode.HOUSEHOLD else ForecastSpread()
        self._scope = history_scope(settings, self.mode)
        self.imported: Scope | None = None
        # The full history is rewritten on every save, so batch the learned quarters.
        self._store = DelayedStore(hass, entry, self._history_data, _SAVE_DELAY)
        self._rates = {
            key: MeterRate(_RATE_WINDOW) for key, _ in _METERS if settings.get(key)
        }
        self._meters = {key: QuarterEnergy() for key in self._rates}
        self._fire_id = settings.get("external_heat")
        # Live power sensors: tracker, entity, reader, and history column.
        self._live: list[
            tuple[LivePower, str, Callable[[State | None], float | None], str]
        ] = []
        if self.mode is Mode.HOUSEHOLD:
            self._live.append(
                (LivePower(), settings["household_power"], self._read_household, "kw")
            )
        if self._fire_id:
            self._live.append((LivePower(), self._fire_id, self._read_fire, "fire"))
        self._live_irradiance = LiveAverage(_SOLAR_HISTORY, timedelta(minutes=10))
        self._live_pv = LiveAverage(_SOLAR_HISTORY, timedelta(minutes=5))
        self._collector = QuarterCollector(
            {source for *_, source in self._live}
            | {source for key, source in _METERS if key in self._rates}
        )
        self._quarter: datetime | None = None
        self._missing: set[EntityInput] | None = None

    @override
    async def _async_setup(self) -> None:
        await self._async_restore()
        hass, entry, settings = self.hass, self.config_entry, self.settings
        for key, source in _METERS:
            if entity_id := settings.get(key):
                async_track_meter(
                    hass,
                    entry,
                    entity_id,
                    energy_kwh,
                    partial(self._observe_meter, key, source),
                )
        for live, entity_id, read, source in self._live:
            async_track_meter(
                hass, entry, entity_id, read, partial(self._observe_live, live, source)
            )
        if entity_id := settings.get("solar_irradiance"):
            async_track_meter(
                hass, entry, entity_id, irradiance_wm2, self._live_irradiance.observe
            )
        if entity_id := settings.get("pv_power"):
            async_track_meter(
                hass, entry, entity_id, self._read_pv, self._live_pv.observe
            )

    @callback
    def async_start_listeners(self) -> None:
        """Refresh on five-minute UTC boundaries and read statistics once started."""
        entry = self.config_entry

        async def refresh(_now: datetime) -> None:
            await self.async_refresh()

        entry.async_on_unload(
            async_track_utc_time_change(
                self.hass, refresh, minute=range(0, 60, 5), second=0
            )
        )
        entry.async_on_unload(async_at_started(self.hass, self._start_import))

    @callback
    def _start_import(self, hass: HomeAssistant) -> None:
        # Reading two years of statistics must not delay startup.
        self.config_entry.async_create_background_task(
            hass, self._async_import_history(), f"{self.name} statistics"
        )

    def _statistics_scope(self) -> Scope:
        return {key: self._scope[key] for key in _STATISTICS}

    async def _async_import_history(self) -> None:
        """Fill the history from statistics once per configuration of the inputs.

        The weather archive fills in the sunshine and wind, which have no
        statistics, and the temperature without a sensor. Only unknown values
        are filled, so after a change only the columns that were cleared are
        read back. Without the archive, the next start tries again.
        """
        wanted = self._statistics_scope()
        if self.imported == wanted:
            return
        settings = self.settings
        now = dt_util.utcnow()
        end = now.replace(minute=0, second=0, microsecond=0)
        past = await async_read_weather(
            self.hass,
            end - WEATHER_HISTORY,
            end,
            irradiance=bool(settings.get("solar_irradiance")),
        )
        if past is None and not settings.get("outdoor_temperature"):
            # Weather entities have no statistics, so nothing has a temperature.
            ir.async_delete_issue(self.hass, DOMAIN, _NO_STATISTICS)
            return
        rows = await async_read_history(
            self.hass, settings, self.mode, end, past, self.weather.pv_scale()
        )
        if rows is None:
            return
        if not rows:
            # Without rows the read is retried on the next start.
            ir.async_create_issue(
                self.hass,
                DOMAIN,
                _NO_STATISTICS,
                is_fixable=False,
                severity=ir.IssueSeverity.WARNING,
                translation_key=_NO_STATISTICS,
                config_entry_id=self.config_entry.entry_id,
            )
            return
        ir.async_delete_issue(self.hass, DOMAIN, _NO_STATISTICS)
        if past is not None:
            self.imported = wanted
        self._store.schedule()
        if added := self.profile.merge(rows, now):
            _LOGGER.info("Learned from %s hours of long-term statistics", added)
            await self.async_request_refresh()

    async def _async_restore(self) -> None:
        zone, scope = self.profile.zone, self._scope
        stored = await self._store.async_load()
        # A new measurement of heating starts a new history.
        if stored is not None and stored["scope"]["kw"] == scope["kw"]:
            old = stored["scope"]
            stale = {column for column in _COLUMNS if old[column] != scope[column]}
            self.profile = HeatingProfile(
                zone,
                self.mode,
                (Row._make(row).cleared(stale) for row in stored["hours"]),
                (Row._make(row).cleared(stale) for row in stored["quarters"]),
                self.profile.location,
            )
            self.imported = stored["imported"]
            # Other heat meters measure another share of the electricity.
            spread = stored["spread"]
            if self.spread is not None and spread and not stale & {"heat", "water"}:
                self.spread = ForecastSpread(spread)
            if "sunshine" not in stale:
                self.weather.calibration = cast(
                    "SunCalibration", tuple(stored["sun_calibration"])
                )
            if old["offset"] == scope["offset"]:
                self.weather.offset = tuple(
                    (total, weight) for total, weight in stored["temperature_offset"]
                )
        if (
            self.profile.prune(dt_util.utcnow())
            or stored is None
            or stored["scope"] != scope
        ):
            self._store.schedule()

    def _history_data(self) -> HistoryStorage:
        # Serialized in a thread, so copy the lists that keep changing.
        return {
            "scope": self._scope,
            "imported": self.imported,
            "sun_calibration": self.weather.calibration,
            "temperature_offset": self.weather.offset,
            "hours": self.profile.hours.copy(),
            "quarters": self.profile.quarters.copy(),
            "spread": None if self.spread is None else self.spread.stored(),
        }

    def _read_household(self, state: State | None) -> float | None:
        return power_kw(
            state, invert=self.settings.get("invert_household_power", False)
        )

    def _read_fire(self, state: State | None) -> float | None:
        return heat_kw(state, invert=self.settings.get("invert_external_heat", False))

    def _read_pv(self, state: State | None) -> float | None:
        return power_kw(state, invert=self.settings.get("invert_pv_power", False))

    def _last_report(self, key: EntityInput) -> datetime | None:
        entity_id = self.settings.get(key)
        state = self.hass.states.get(entity_id) if entity_id else None
        return state.last_reported if state else None

    @callback
    def _observe_meter(
        self,
        key: EntityInput,
        source: str,
        at: datetime,
        kwh: float | None,
        _previous_report: datetime | None,
    ) -> None:
        self._rates[key].observe(at, kwh)
        self._collector.add(source, self._meters[key].observe(at, kwh), at)
        self._settle(at)

    @callback
    def _observe_live(
        self,
        live: LivePower,
        source: str,
        _at: datetime,
        kw: float | None,
        _previous_report: datetime | None,
    ) -> None:
        # Refreshes carry readings forward to now, so keep the clock monotonic.
        now = dt_util.utcnow()
        self._collector.add(source, live.observe(now, kw), now)
        self._settle(now)

    @callback
    def _advance(self, now: datetime) -> None:
        """Carry live readings to now, so quarters end without a state change."""
        for live, entity_id, read, source in self._live:
            reading = read(self.hass.states.get(entity_id))
            self._collector.add(source, live.observe(now, reading), now)
        self._settle(now)

    @callback
    def _settle(self, now: datetime) -> None:
        """Record the weather of a finished quarter and learn complete ones."""
        current = quarter_start(now)
        if self._quarter is None or current > self._quarter:
            if self._quarter is not None:
                previous = current - QUARTER
                self._collector.set_weather(
                    previous.timestamp(), self._observed_weather(previous)
                )
            self._quarter = current
        learned = False
        for start, pending in self._collector.complete(now):
            if (row := self._row(start, pending)) is not None:
                self.profile.add(row)
                learned = True
                if self.spread is not None and (kw := self._published(row)) is not None:
                    self.spread.measured(start, kw)
        if learned:
            self.profile.prune(now)
            self._store.schedule()

    def _observed_weather(self, start: datetime) -> Weather:
        end = start + QUARTER
        return self.weather.observed(
            start + QUARTER / 2,
            self._live_irradiance.average(
                end, self._last_report("solar_irradiance"), QUARTER
            ),
            self._live_pv.average(end, self._last_report("pv_power"), QUARTER),
        )

    @staticmethod
    def _row(start: float, pending: PendingQuarter) -> Row | None:
        values = pending.values
        if (kw := values.get("kw")) is None:
            return None
        return Row(
            start,
            kw,
            *(pending.weather or Weather()),
            values.get("fire"),
            values.get("heat"),
            values.get("water"),
        )

    def _published(self, row: Row) -> float | None:
        """Heating power over a learned quarter, as the forecast describes it."""
        if self.mode is Mode.ELECTRICITY:
            return row.kw
        water = row.water if "hot_water_energy" in self._rates else 0.0
        if row.heat is None or water is None or (data := self.data_or_none) is None:
            return None
        return _space_electricity(
            row.kw, row.heat, water, data.forecast.summary, row.temperature
        )

    def _measured(
        self, now: datetime, forecast: HeatingForecast
    ) -> tuple[float | None, float | None]:
        """Prefer metered heating now, and fall back to the model."""
        current = quarter_start(now)
        power, heat = forecast.power.get(current), forecast.heat.get(current)
        if self.mode is Mode.HOUSEHOLD:
            return power, None
        electricity = self._rates["heating_energy"].rate(now)
        if self.mode is Mode.ELECTRICITY:
            return power if electricity is None else electricity, None
        space = self._rates["heat_energy"].rate(now)
        water = (
            self._rates["hot_water_energy"].rate(now)
            if "hot_water_energy" in self._rates
            else 0.0
        )
        if electricity is None or space is None or water is None:
            return power, heat if space is None else space
        return _space_electricity(
            electricity, space, water, forecast.summary, forecast.temperature
        ), space

    @callback
    def _check_inputs(self) -> None:
        """Raise a repair issue for each input entity that no longer exists."""
        missing = {
            key
            for key in ENTITY_INPUTS
            if (entity_id := self.settings.get(key))
            and self.hass.states.get(entity_id) is None
        }
        if missing == self._missing:
            return
        self._missing = missing
        for key in ENTITY_INPUTS:
            issue_id = f"missing_{key}"
            if key in missing:
                ir.async_create_issue(
                    self.hass,
                    DOMAIN,
                    issue_id,
                    is_fixable=False,
                    severity=ir.IssueSeverity.WARNING,
                    translation_key="missing_input",
                    translation_placeholders={"entity_id": self.settings[key]},
                    config_entry_id=self.config_entry.entry_id,
                )
            else:
                ir.async_delete_issue(self.hass, DOMAIN, issue_id)

    @override
    async def _async_update_data(self) -> BoreasData:
        now = dt_util.utcnow()
        self._advance(now)
        # Entities of other integrations may still be loading before that.
        if self.hass.state is CoreState.running:
            self._check_inputs()
        await self.weather.async_refresh(now)
        now = dt_util.utcnow()
        fire = (
            self._read_fire(self.hass.states.get(self._fire_id))
            if self._fire_id
            else None
        )
        forecast = await self.hass.async_add_executor_job(
            self.profile.snapshot().forecast,
            now,
            now + _HORIZON,
            self.weather.weather_at(now),
            fire,
        )
        if self.spread is None:
            bounds: Bounds = ()
        else:
            self.spread.issue(quarter_start(now), forecast.power)
            bounds = self.spread.bounds
        power, heat = self._measured(now, forecast)
        return BoreasData(forecast, power, heat, fire, bounds)
