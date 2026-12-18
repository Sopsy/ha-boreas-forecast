"""Read Home Assistant inputs and fit the heating model off the event loop."""

import logging
from bisect import bisect_left
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, tzinfo
from functools import partial
from typing import TypedDict, cast, override

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_CORE_CONFIG_UPDATE, EVENT_HOMEASSISTANT_STOP
from homeassistant.core import (
    CALLBACK_TYPE,
    CoreState,
    Event,
    HomeAssistant,
    State,
    callback,
)
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.event import async_call_later, async_track_utc_time_change
from homeassistant.helpers.start import async_at_started
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from homeassistant.util import dt as dt_util

from .archive import ARCHIVE_DIGITS, async_read_weather
from .const import (
    DOMAIN,
    ENTITY_INPUTS,
    HOUR_SECONDS,
    METER_INPUTS,
    QUARTER,
    QUARTER_HOURS,
    QUARTER_SECONDS,
    ROUTINE_HISTORY,
    WEATHER_HISTORY,
    BoreasSettings,
    EntityInput,
    FireplacePlan,
    Mode,
    Weather,
    entry_mode,
    quarter_start,
)
from .heat_source import FiringPlan
from .helpers import local_date, local_midnight, previous_local_day
from .meter import (
    LiveAverage,
    MeterRate,
    async_track_meter,
    energy_kwh,
    heat_kw,
    irradiance_wm2,
    power_kw,
    wind_ms,
)
from .model import (
    HeatingForecast,
    HeatingProfile,
    ModelSummary,
    Row,
    WeatherLookup,
)
from .quarters import LivePower, PendingQuarter, QuarterCollector, QuarterEnergy
from .recent import async_read_recent
from .spread import (
    Bounds,
    ForecastDeviation,
    ForecastErrors,
    ForecastSpread,
    SpreadStorage,
)
from .statistics import HistoryResult, async_read_history
from .storage import DelayedStore
from .weather import SunCalibration, TemperatureOffset, WeatherInputs, WindCalibration

_LOGGER = logging.getLogger(__name__)
_SAVE_DELAY = timedelta(hours=1).total_seconds()
_RATE_WINDOW = timedelta(minutes=15)
_SOLAR_HISTORY = QUARTER + timedelta(minutes=20)
_WIND_AGE = timedelta(minutes=30)
_CLOCK_SKEW = timedelta(seconds=1)
# Meters and the history column they fill.
_METERS: tuple[tuple[EntityInput, str], ...] = tuple(
    zip(METER_INPUTS, ("kw", "heat", "water"), strict=True)
)
# History columns cleared when their inputs change; kw starts a new history.
_COLUMNS = ("temperature", "sunshine", "wind", "fire", "heat", "water")
# Columns long-term statistics and the weather archive can fill.
_STATISTICS = ("kw", "temperature", "sunshine", "wind", "fire", "heat", "water")
_NO_STATISTICS = "no_statistics"
_NO_PAST_WEATHER = "no_past_weather"
_PENDING_OFFSET = "pending_offset"
# An incomplete import is tried again after these delays, then daily.
_RETRIES = (timedelta(hours=1), timedelta(hours=6), timedelta(days=1))
# Merges into a copy of the history before merging into it on the event loop.
_MERGES = 3
# Days the measured COP is reported over.
COP_DAYS = (1, 7, 30, 365)

type BoreasConfigEntry = ConfigEntry[BoreasCoordinator]
type Scope = dict[str, object]


class HistoryStorage(TypedDict):
    """The learned history and the inputs it was measured with."""

    scope: Scope
    # The scope of the statistics columns when they were last read.
    imported: Scope | None
    sun_calibration: SunCalibration
    temperature_offset: TemperatureOffset
    wind_calibration: WindCalibration
    hours: Sequence[Row]
    quarters: Sequence[Row]
    spread: SpreadStorage | None
    # The coldest hourly mean temperature seen and its hour, counted from a
    # time on, the design temperature it was last reset with, and whether it
    # still restarts at the current temperature, as clearing that one does.
    coldest: tuple[float, float] | None
    coldest_since: float
    design_temperature: float | None
    coldest_from_now: bool
    # How firings to come are expected, and firings planned by Unix start and
    # size relative to the usual one.
    fireplace_plan: str
    planned_firings: Sequence[tuple[float, float]]


@dataclass(frozen=True, slots=True)
class BoreasData:
    """The forecast and the current heating, measured where possible, in kW."""

    forecast: HeatingForecast
    power_kw: float | None
    heat_kw: float | None
    external_kw: float | None
    # How far measured heating power strayed from the forecast, by lead.
    bounds: Bounds
    now: datetime
    # Heating electricity in kWh from local midnight to the current quarter.
    measured_today: float | None
    # Hours of history with each input, as HeatingProfile.coverage.
    coverage: Mapping[str, int]
    # Heat output per electricity over each of COP_DAYS.
    measured_cop: Mapping[int, float | None]
    errors: ForecastErrors | None
    deviation: ForecastDeviation | None
    # The coldest hourly mean °C seen, and when.
    coldest: tuple[float, float] | None
    statistics_read: bool
    past_weather_read: bool
    power_measured: bool = False
    heat_measured: bool = False


@dataclass(frozen=True, slots=True)
class _Learned:
    forecast: HeatingForecast
    coverage: Mapping[str, int]
    coldest: tuple[float, float] | None
    measured_cop: Mapping[int, float | None]


def _colder(
    found: tuple[float, float] | None, record: tuple[float, float] | None
) -> tuple[float, float] | None:
    """The coldest hour found if it is colder than the record, else the record."""
    if found is not None and (record is None or found[0] < record[0]):
        return found
    return record


def _resolve_coldest(
    found: tuple[float, float] | None,
    record: tuple[float, float] | None,
    *,
    from_now: bool,
    current: float | None,
    stamp: float,
) -> tuple[float, float] | None:
    """Resolve the coldest record, seeding from current temperature if reset."""
    if from_now and record is None and current is not None:
        record = current, stamp
    return _colder(found, record)


def _learn(
    profile: HeatingProfile,
    now: datetime,
    end: datetime,
    weather: WeatherLookup,
    fire: float | None,
    record: tuple[float, float] | None,
    since: float,
    plan: FiringPlan,
    *,
    coldest_from_now: bool = False,
) -> _Learned:
    """Forecast, at the coldest hour seen since a time or the record if colder."""
    found = profile.coldest(now, since)
    current_temp = (
        weather(quarter_start(now) + QUARTER / 2).temperature
        if coldest_from_now and record is None
        else None
    )
    coldest = _resolve_coldest(
        found,
        record,
        from_now=coldest_from_now,
        current=current_temp,
        stamp=now.timestamp(),
    )
    design = None if coldest is None else coldest[0]
    return _Learned(
        profile.forecast(now, end, weather, fire, design, plan),
        profile.coverage(now),
        found,
        profile.measured_cop(now, COP_DAYS) if profile.mode is Mode.HEAT else {},
    )


def _restored(
    zone: tzinfo,
    mode: Mode,
    stored: HistoryStorage,
    stale: Collection[str],
    location: tuple[float, float] | None,
    now: datetime,
) -> tuple[HeatingProfile, bool]:
    """The stored history, pruned and without the columns whose inputs changed."""
    profile = HeatingProfile(
        zone,
        mode,
        (Row._make(row).cleared(stale) for row in stored["hours"]),
        (Row._make(row).cleared(stale) for row in stored["quarters"]),
        location,
    )
    return profile, profile.prune(now)


def _space_electricity(
    electricity: float,
    space: float,
    water: float,
    summary: ModelSummary,
    temperature: float | None,
) -> float:
    """Heating's share of the electricity when hot water is also running."""
    if summary.cop and summary.water_cop and temperature is not None:
        space_electricity = space / summary.cop.at(temperature)
        needed = space_electricity + water / summary.water_cop.at(temperature)
        return electricity * space_electricity / needed
    return electricity * space / (space + water)


def history_scope(
    settings: BoreasSettings,
    mode: Mode,
    location: tuple[float, float] | None = None,
) -> Scope:
    """The inputs each history column depends on."""
    weather = settings["weather"]
    sensor = settings.get("outdoor_temperature")
    wind = settings.get("wind_speed")
    place = (
        None
        if location is None
        else [round(location[0], ARCHIVE_DIGITS), round(location[1], ARCHIVE_DIGITS)]
    )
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
        "temperature": sensor or [weather, place],
        "sunshine": [
            weather,
            settings.get("solar_irradiance"),
            settings.get("pv_power"),
            settings.get("invert_pv_power", False),
            place,
        ],
        # Statistics and live quarters both come from the wind sensor when there is one.
        "wind": wind or [weather, place],
        "fire": [
            settings.get("external_heat"),
            settings.get("invert_external_heat", False),
        ],
        "heat": settings.get("heat_energy"),
        "water": settings.get("hot_water_energy"),
        # How much the sensors read relative to the forecast.
        "offset": [sensor, weather],
        "wind_offset": [wind, weather],
    }


class BoreasCoordinator(DataUpdateCoordinator[BoreasData]):
    """Learn heating from complete quarters and forecast it every five minutes."""

    config_entry: BoreasConfigEntry

    def __init__(self, hass: HomeAssistant, entry: BoreasConfigEntry) -> None:
        """Prepare the readers for the configured inputs."""
        super().__init__(hass, _LOGGER, config_entry=entry, name=entry.title)
        settings = self.settings = cast("BoreasSettings", dict(entry.data))
        self.mode = entry_mode(settings)
        self.weather = WeatherInputs(
            hass,
            settings["weather"],
            settings.get("outdoor_temperature"),
            settings.get("wind_speed"),
        )
        self.profile = HeatingProfile(
            dt_util.get_default_time_zone(),
            self.mode,
            location=(hass.config.latitude, hass.config.longitude),
        )
        # Household mode has no measured heating to score its forecast with.
        self.spread = None if self.mode is Mode.HOUSEHOLD else ForecastSpread()
        self._scope = history_scope(settings, self.mode, self.profile.location)
        self.imported: Scope | None = None
        self._failed_imports = 0
        self._retry: CALLBACK_TYPE | None = None
        # The full history is rewritten on every save, so batch the learned quarters.
        self._store = DelayedStore(hass, entry, self._history_data, _SAVE_DELAY)
        self._rates = {
            key: MeterRate(_RATE_WINDOW) for key, _ in _METERS if settings.get(key)
        }
        self._meters = {key: QuarterEnergy() for key in self._rates}
        self._fire_id = settings.get("external_heat")
        self._read_fire = partial(
            heat_kw, invert=settings.get("invert_external_heat", False)
        )
        # Live power sensors: tracker, entity, reader, and history column.
        self._live: list[
            tuple[LivePower, str, Callable[[State | None], float | None], str]
        ] = []
        if self.mode is Mode.HOUSEHOLD:
            read_household = partial(
                power_kw, invert=settings.get("invert_household_power", False)
            )
            self._live.append(
                (LivePower(), settings["household_power"], read_household, "kw")
            )
        if self._fire_id:
            self._live.append((LivePower(), self._fire_id, self._read_fire, "fire"))
        self._live_irradiance = LiveAverage(_SOLAR_HISTORY, timedelta(minutes=10))
        self._live_pv = LiveAverage(_SOLAR_HISTORY, timedelta(minutes=5))
        self._live_wind = LiveAverage(_SOLAR_HISTORY, _WIND_AGE)
        self._collector = QuarterCollector(
            {source for *_, source in self._live}
            | {source for key, source in _METERS if key in self._rates}
        )
        self._quarter: datetime | None = None
        self._missing: set[EntityInput] | None = None
        # The coldest hourly mean °C and its hour, from hours since a time on.
        self.coldest: tuple[float, float] | None = None
        self._coldest_since = 0.0
        # Cleared design temperature, which restarts it at the current one.
        self._coldest_from_now = False
        self.fireplace_plan = FireplacePlan.AUTO
        self._planned: tuple[tuple[float, float], ...] = ()
        self._pending_scores: list[Row] = []
        self._shutting_down = False

    @override
    async def async_shutdown(self) -> None:
        """Mark shutdown before cancelling scheduled refreshes."""
        self._shutting_down = True
        await super().async_shutdown()

    @override
    async def _async_setup(self) -> None:
        await self._async_restore()
        # Past quarters before startup were never observed live; ignore them
        # in the collector while keeping initial readings as anchors.
        self._quarter = quarter_start(dt_util.utcnow())
        self._collector.start_from(self._quarter)
        hass, entry, settings = self.hass, self.config_entry, self.settings
        if entity_id := settings.get("solar_irradiance"):
            async_track_meter(
                hass, entry, entity_id, irradiance_wm2, self._live_irradiance.observe
            )
        if entity_id := settings.get("pv_power"):
            read_pv = partial(power_kw, invert=settings.get("invert_pv_power", False))
            async_track_meter(hass, entry, entity_id, read_pv, self._live_pv.observe)
        if entity_id := settings.get("wind_speed"):
            async_track_meter(hass, entry, entity_id, wind_ms, self._live_wind.observe)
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

    @callback
    def async_start_listeners(self) -> None:
        """Refresh on five-minute UTC boundaries and read statistics once started."""
        entry = self.config_entry

        async def refresh(_now: datetime) -> None:
            if self.hass.is_stopping:
                return
            # This holds the lock requested refreshes take too, so they never
            # overlap and an older one never overwrites a newer result.
            await self.async_refresh()

        @callback
        def stop(_event: Event) -> None:
            self._cancel_retry()

        @callback
        def core_config_updated(_event: Event) -> None:
            if self.hass.is_stopping:
                return
            zone = dt_util.get_default_time_zone()
            location = (self.hass.config.latitude, self.hass.config.longitude)
            if zone != self.profile.zone or location != self.profile.location:
                self.hass.config_entries.async_schedule_reload(entry.entry_id)

        entry.async_on_unload(
            async_track_utc_time_change(
                self.hass, refresh, minute=range(0, 60, 5), second=0
            )
        )
        entry.async_on_unload(async_at_started(self.hass, self._start_import))
        entry.async_on_unload(
            self.hass.bus.async_listen(EVENT_CORE_CONFIG_UPDATE, core_config_updated)
        )
        entry.async_on_unload(
            self.hass.bus.async_listen(EVENT_HOMEASSISTANT_STOP, stop)
        )
        entry.async_on_unload(self._cancel_retry)

    @callback
    def _start_import(self, hass: HomeAssistant) -> None:
        # Reading two years of statistics must not delay startup.
        self.config_entry.async_create_background_task(
            hass, self._async_import_history(), f"{self.name} statistics"
        )

    @callback
    def _retry_import(self, _now: datetime) -> None:
        self._retry = None
        if not self.hass.is_stopping:
            self._start_import(self.hass)

    @callback
    def _cancel_retry(self) -> None:
        if self._retry is not None:
            self._retry()
            self._retry = None

    @callback
    def _import_incomplete(self) -> None:
        """Try the import again later, waiting longer after each failure."""
        if self.hass.is_stopping:
            return
        delay = _RETRIES[min(self._failed_imports, len(_RETRIES) - 1)]
        self._failed_imports += 1
        self._retry = async_call_later(self.hass, delay, self._retry_import)

    def _statistics_scope(self) -> Scope:
        return {key: self._scope[key] for key in _STATISTICS}

    @property
    def statistics_read(self) -> bool:
        """Whether statistics have been read for the current inputs."""
        wanted = self._statistics_scope()
        return self.imported in (
            wanted,
            {**wanted, _NO_PAST_WEATHER: True},
            {**wanted, _PENDING_OFFSET: True},
        )

    @property
    def past_weather_read(self) -> bool:
        """Whether the weather archive filled the statistics of these inputs."""
        return self.imported == self._statistics_scope()

    @callback
    def _raise_issue(
        self,
        issue_id: str,
        *,
        translation_key: str | None = None,
        placeholders: dict[str, str] | None = None,
    ) -> None:
        ir.async_create_issue(
            self.hass,
            DOMAIN,
            issue_id,
            is_fixable=False,
            severity=ir.IssueSeverity.WARNING,
            translation_key=translation_key or issue_id,
            translation_placeholders=placeholders,
            config_entry_id=self.config_entry.entry_id,
        )

    async def _async_import_history(self) -> None:
        """Read the statistics, and try again later if that was incomplete."""
        try:
            complete = await self._async_read_statistics()
        except Exception:
            _LOGGER.exception("Reading the statistics failed")
            complete = False
        if complete:
            self._failed_imports = 0
        else:
            self._import_incomplete()

    def _backfill_starts(self) -> tuple[set[float], set[float]]:
        """Hour and quarter starts of existing rows missing optional columns."""
        hours: set[float] = {row.start for row in self.profile.hours if None in row[2:]}
        quarters: set[float] = set()
        for row in self.profile.quarters:
            if None in row[2:]:
                quarters.add(row.start)
                hours.add(row.start - row.start % HOUR_SECONDS)
        return hours, quarters

    async def _async_fetch_recorder(
        self, now: datetime, end: datetime, past: Mapping[float, Weather] | None
    ) -> tuple[HistoryResult | None, HistoryResult | None]:
        """Read long-term statistics and recent states, sharing calibrations."""
        hass, settings = self.hass, self.settings
        pv_scale = self.weather.pv_scale()
        backfill_hours, backfill_quarters = self._backfill_starts()
        # Missing statistics are reported on the first attempt, not each retry.
        history = await async_read_history(
            hass,
            settings,
            self.mode,
            end,
            past,
            pv_scale,
            report_missing=self._failed_imports == 0,
            backfill=backfill_hours or None,
        )
        recent = await async_read_recent(
            hass,
            settings,
            self.mode,
            quarter_start(now),
            past,
            pv_scale or (history.pv_scale if history is not None else None),
            offset=history.offset if history is not None else None,
            wind_scale=history.wind_scale if history is not None else None,
            usual=history.usual if history is not None else None,
            backfill=backfill_quarters or None,
        )
        if (
            history is not None
            and history.rebuild is not None
            and recent is not None
            and (
                (history.pending_offset and recent.offset is not None)
                or (history.wind_scale is None and recent.wind_scale is not None)
            )
        ):
            # A temperature or wind sensor without long-term statistics can
            # still calibrate the archive from its recent recorder states.
            history = await hass.async_add_executor_job(
                partial(
                    history.rebuild,
                    pv_scale=pv_scale or history.pv_scale or recent.pv_scale,
                    offset=recent.offset if history.offset is None else history.offset,
                    wind_scale=(
                        recent.wind_scale
                        if history.wind_scale is None
                        else history.wind_scale
                    ),
                )
            )
        return history, recent

    async def _async_read_statistics(self) -> bool:
        """Fill the history from statistics once per configuration of the inputs.

        Long-term statistics are read first so their 2-year PV scale and
        sensor-to-archive temperature offset are shared with recent states;
        recent states still merge first so recent days keep quarter-hour
        detail. Without 24 h of archive overlap or while the archive is
        unreachable, the import is retried until complete.
        """
        wanted = self._statistics_scope()
        if self.imported == wanted:
            return True
        hass, settings = self.hass, self.settings
        if "recorder" not in hass.config.components:
            return True
        now = dt_util.utcnow()
        end = now.replace(minute=0, second=0, microsecond=0)
        past = await async_read_weather(
            hass,
            end - WEATHER_HISTORY,
            end,
            irradiance=bool(settings.get("solar_irradiance")),
        )
        if past is None:
            self._raise_issue(_NO_PAST_WEATHER)
            if not settings.get("outdoor_temperature"):
                # Weather entities have no statistics, so nothing has a temperature.
                ir.async_delete_issue(hass, DOMAIN, _NO_STATISTICS)
                return False
            if self.imported == {**wanted, _NO_PAST_WEATHER: True}:
                # Already learned without past weather; wait for the archive.
                return False
        else:
            ir.async_delete_issue(hass, DOMAIN, _NO_PAST_WEATHER)
        history, recent = await self._async_fetch_recorder(now, end, past)
        learned = 0
        if recent is not None:
            if recent.rows:
                learned += await self._async_merge(recent.rows, QUARTER_SECONDS)
            if recent.backfill:
                learned += await self._async_merge(
                    recent.backfill, QUARTER_SECONDS, fill_only=True
                )
        if learned:
            _LOGGER.info("Learned from %s quarters of recent states", learned)
            self._store.schedule()
        if history is None:
            if learned:
                await self.async_refresh()
            return False
        pending_offset = history.pending_offset or (
            recent is not None and recent.pending_offset
        )
        has_any = bool(
            history.rows
            or history.backfill
            or (recent is not None and (recent.rows or recent.backfill))
        )
        if not has_any:
            if recent is None:
                return False
            if pending_offset:
                ir.async_delete_issue(hass, DOMAIN, _NO_STATISTICS)
                return False
            # Without rows the read is retried on the next start.
            self._raise_issue(_NO_STATISTICS)
            return past is not None
        ir.async_delete_issue(hass, DOMAIN, _NO_STATISTICS)
        history_rows = history.rows
        history_backfill = history.backfill
        if recent is None:
            # Keep the quarter window clear until recent states succeed, so flat
            # hourly means do not block quarter-hour detail on retry.
            cutoff = end.timestamp() - ROUTINE_HISTORY.total_seconds()
            history_rows = [row for row in history_rows if row.start < cutoff]
            history_backfill = [row for row in history_backfill if row.start < cutoff]
        added = (
            await self._async_merge(history_rows, HOUR_SECONDS) if history_rows else 0
        )
        if history_backfill:
            added += await self._async_merge(
                history_backfill, HOUR_SECONDS, fill_only=True
            )
        previous_imported = self.imported
        # Only mark read when recent states also succeeded, so a failed recent
        # query is retried instead of forfeiting quarter-hour detail.
        if recent is not None:
            if past is None:
                self.imported = {**wanted, _NO_PAST_WEATHER: True}
            elif pending_offset:
                self.imported = {**wanted, _PENDING_OFFSET: True}
            else:
                self.imported = wanted
        changed_scope = self.imported != previous_imported
        if added or changed_scope:
            self._store.schedule()
        if added:
            _LOGGER.info("Learned from %s hours of long-term statistics", added)
        elif not learned:
            _LOGGER.info("Statistics and recent states added no history")
        if learned or added or changed_scope:
            await self.async_refresh()
        return recent is not None and past is not None and not pending_offset

    async def _async_merge(
        self, rows: Sequence[Row], period: float, *, fill_only: bool = False
    ) -> int:
        """Merge rows into a copy of the history in the executor, then use it.

        Changes to the history on the event loop meanwhile are missing from
        the copy, so it is merged again if there were any. Now is taken as
        each merge starts, as rows newer than it are dropped.
        """
        for _ in range(_MERGES):
            revision = self.profile.revision
            merged = self.profile.snapshot()
            job = (
                partial(merged.merge, rows, dt_util.utcnow(), period, fill_only=True)
                if fill_only
                else partial(merged.merge, rows, dt_util.utcnow(), period)
            )
            added = await self.hass.async_add_executor_job(job)
            if self.profile.revision == revision:
                self.profile = merged
                return added
        # Quarters keep arriving during each merge, so merge into the history
        # itself; that blocks the event loop once but loses nothing.
        if fill_only:
            return self.profile.merge(rows, dt_util.utcnow(), period, fill_only=True)
        return self.profile.merge(rows, dt_util.utcnow(), period)

    async def _async_restore(self) -> None:
        zone, scope = self.profile.zone, self._scope
        stored = await self._store.async_load()
        stale: set[str] = set()
        pruned = False
        if stored is not None:
            old = stored["scope"]
            stale = {column for column in _COLUMNS if old[column] != scope[column]}
            # A new measurement of heating starts a new history.
            if old["kw"] == scope["kw"]:
                # Two years of rows would hold up the event loop.
                self.profile, pruned = await self.hass.async_add_executor_job(
                    _restored,
                    zone,
                    self.mode,
                    stored,
                    stale,
                    self.profile.location,
                    dt_util.utcnow(),
                )
                self.imported = stored["imported"]
                # Other heat meters measure another share of the electricity.
                if self.spread is not None and not stale & {"heat", "water"}:
                    self.spread = ForecastSpread(stored["spread"])
            # The weather calibrations don't depend on how heating is measured.
            if "sunshine" not in stale:
                self.weather.calibration = cast(
                    "SunCalibration", tuple(stored["sun_calibration"])
                )
            if old["wind_offset"] == scope["wind_offset"]:
                self.weather.wind_calibration = cast(
                    "WindCalibration", tuple(stored["wind_calibration"])
                )
            if old["offset"] == scope["offset"]:
                self.weather.offset = tuple(
                    (total, weight) for total, weight in stored["temperature_offset"]
                )
            self.fireplace_plan = FireplacePlan(stored["fireplace_plan"])
            self._planned = tuple(
                (float(start), float(size)) for start, size in stored["planned_firings"]
            )
        reset = self._restore_coldest(
            stored, temperature_changed="temperature" in stale
        )
        if pruned or stored is None or stored["scope"] != scope or reset:
            self._store.schedule()

    def _restore_coldest(
        self, stored: HistoryStorage | None, *, temperature_changed: bool = False
    ) -> bool:
        """Keep the coldest hour seen, unless the design temperature or sensor changed.

        Setting it starts the record at it, and clearing it at the current
        temperature; replacing the temperature sensor drops its stale record.
        Colder hours after that lower it. Returns whether reset.
        """
        manual = self.settings.get("design_temperature")
        applied = None
        if stored is not None:
            applied = stored["design_temperature"]
            if (record := stored["coldest"]) is not None:
                self.coldest = (float(record[0]), float(record[1]))
            self._coldest_since = stored["coldest_since"]
            self._coldest_from_now = stored["coldest_from_now"]
        if manual != applied:
            self._coldest_since = dt_util.utcnow().timestamp()
            self.coldest = None if manual is None else (manual, self._coldest_since)
            self._coldest_from_now = manual is None
            return True
        if temperature_changed and manual is None:
            self.coldest = None
            self._coldest_since = 0.0
            self._coldest_from_now = False
            return True
        return False

    @callback
    def _update_coldest(
        self, now: datetime, found: tuple[float, float] | None, current: float | None
    ) -> None:
        coldest = _resolve_coldest(
            found,
            self.coldest,
            from_now=self._coldest_from_now,
            current=current,
            stamp=now.timestamp(),
        )
        if coldest != self.coldest:
            self.coldest = coldest
            self._coldest_from_now = False
            self._store.schedule()

    def _history_data(self) -> HistoryStorage:
        # Serialized in a thread, so copy the lists that keep changing.
        return {
            "scope": self._scope,
            "imported": self.imported,
            "sun_calibration": self.weather.calibration,
            "temperature_offset": self.weather.offset,
            "wind_calibration": self.weather.wind_calibration,
            "hours": self.profile.hours.copy(),
            "quarters": self.profile.quarters.copy(),
            "spread": None if self.spread is None else self.spread.stored(),
            "coldest": self.coldest,
            "coldest_since": self._coldest_since,
            "design_temperature": self.settings.get("design_temperature"),
            "coldest_from_now": self._coldest_from_now,
            "fireplace_plan": self.fireplace_plan.value,
            "planned_firings": self._planned,
        }

    @property
    def firing_plan(self) -> FiringPlan:
        """How firings to come are expected, and those planned."""
        return FiringPlan(self.fireplace_plan, self._planned)

    async def async_set_fireplace_plan(self, plan: FireplacePlan) -> None:
        """Expect firings by the learned habit, daily, or none but planned ones."""
        self.fireplace_plan = plan
        await self._async_plan_changed()

    async def async_plan_firing(self, start: datetime, size: float) -> None:
        """Plan a firing for its local day, or none there with size 0.

        It replaces any planned for that day; plans of past days are dropped.
        """
        zone = self.profile.zone
        day = local_date(start.timestamp(), zone)
        today = local_date(dt_util.utcnow().timestamp(), zone)
        kept = [
            (at, planned)
            for at, planned in self._planned
            if (planned_day := local_date(at, zone)) >= today and planned_day != day
        ]
        self._planned = tuple(sorted([*kept, (start.timestamp(), size)]))
        await self._async_plan_changed()

    async def _async_plan_changed(self) -> None:
        # A plan is set by hand, so it is saved and refreshed at once.
        await self._store.async_save_now()
        await self.async_refresh()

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
        meter = self._meters[key]
        # Energy since the last change or pending glitch recovery is not settled yet.
        self._collector.add(source, meter.observe(at, kwh), meter.through or at)
        self._settle(at)

    @callback
    def _record_live(
        self, live: LivePower, source: str, now: datetime, kw: float | None
    ) -> None:
        self._collector.add(source, live.observe(now, kw), now)
        self._settle(now)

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
        self._record_live(live, source, dt_util.utcnow(), kw)

    @callback
    def _advance(self, now: datetime) -> None:
        """Carry readings to now, so quarters end without a state change."""
        current = quarter_start(now)
        rewound = self._quarter is not None and self._quarter - now > _CLOCK_SKEW
        if rewound:
            # Backward clock step: rewind so future quarters do not wedge collection.
            self._quarter = current
            self._collector.rewind(current)
        for live, entity_id, read, source in self._live:
            self._record_live(live, source, now, read(self.hass.states.get(entity_id)))
        # Meters may only report changes, so silence while valid is no use.
        for key, source in _METERS:
            if key in self._rates:
                state = self.hass.states.get(self.settings[key])
                # Tolerate sub-second state-clock skew without letting a stale
                # pre-rewind timestamp pull collection back into the future.
                at = (
                    state.last_reported
                    if not rewound
                    and state
                    and timedelta() < state.last_reported - now <= _CLOCK_SKEW
                    else now
                )
                self._observe_meter(key, source, at, energy_kwh(state), None)

    @callback
    def _settle(self, now: datetime) -> None:
        """Record the weather of a finished quarter and learn complete ones."""
        if (
            self._quarter is not None
            and now < self._quarter + QUARTER
            and not self._collector.has_pending
        ):
            return
        current = quarter_start(now)
        dirty = False
        if self._quarter is None or current > self._quarter:
            if self._quarter is not None:
                # The readings now describe only the quarter that just ended.
                # Earlier ones skipped while nothing ran were never seen, so
                # they complete with the weather unknown rather than with
                # readings and calibrations from another time.
                previous = current - QUARTER
                before = (
                    self.weather.calibration,
                    self.weather.offset,
                    self.weather.wind_calibration,
                )
                self._collector.set_weather(
                    previous.timestamp(), self._observed_weather(previous)
                )
                if (
                    self.weather.calibration,
                    self.weather.offset,
                    self.weather.wind_calibration,
                ) != before:
                    dirty = True
            self._quarter = current
        for start, pending in self._collector.complete(now):
            if (row := self._row(start, pending)) is not None:
                self.profile.add(row)
                dirty = True
                if self.spread is not None:
                    if (
                        self.data_or_none is None
                        and self.mode is Mode.HEAT
                        and "hot_water_energy" in self._rates
                    ):
                        # Defer scoring until the first update learns COP curves so
                        # hot-water splits work for both the quarter and its baseline.
                        self._pending_scores.append(row)
                    elif (kw := self._published(row)) is not None:
                        self.spread.measured(
                            start, kw, self._previous_day_published(start)
                        )
        if dirty:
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
            self._live_wind.average(end, self._last_report("wind_speed"), QUARTER),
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

    def _published(self, row: Row, summary: ModelSummary | None = None) -> float | None:
        """Heating power over a learned quarter, as the forecast describes it."""
        if self.mode is Mode.ELECTRICITY or "hot_water_energy" not in self._rates:
            return row.kw
        if row.water == 0:
            return row.kw
        if summary is None and (data := self.data_or_none) is not None:
            summary = data.forecast.summary
        if row.heat is None or row.water is None or summary is None:
            return None
        return _space_electricity(row.kw, row.heat, row.water, summary, row.temperature)

    def _previous_day_published(
        self, start: float, summary: ModelSummary | None = None
    ) -> float | None:
        """Published heating power at the same local quarter a day earlier."""
        previous = previous_local_day(start, self.profile.zone)
        if previous is None:
            return None
        quarters = self.profile.quarters
        index = bisect_left(quarters, previous, key=lambda row: row.start)
        if index >= len(quarters) or quarters[index].start != previous:
            return None
        return self._published(quarters[index], summary)

    def _today(self, now: datetime, summary: ModelSummary) -> float | None:
        """Heating electricity in kWh from local midnight to the current quarter.

        Quarters not learned yet, as a meter reports late, and learned ones
        without heating's share of the electricity count as forecast.
        """
        if self.spread is None:
            return None
        zone = self.profile.zone
        midnight = local_midnight(local_date(now.timestamp(), zone), zone).timestamp()
        quarters = self.profile.quarters
        first = bisect_left(quarters, midnight, key=lambda row: row.start)
        learned = {row.start: row for row in quarters[first:]}
        current = quarter_start(now).timestamp()
        total = 0.0
        start = midnight
        while start < current:
            row = learned.get(start)
            kw = None if row is None else self._published(row, summary)
            if kw is None:
                kw = self.spread.issued_now(start)
            total += (kw or 0.0) * QUARTER_HOURS
            start += QUARTER_SECONDS
        return total

    def _measured(
        self, now: datetime, read_at: datetime, forecast: HeatingForecast
    ) -> tuple[float | None, float | None, bool, bool]:
        """Prefer heating metered at a time, and fall back to the model now."""
        current = quarter_start(now)
        power, heat = forecast.power.get(current), forecast.heat.get(current)
        if self.mode is Mode.HOUSEHOLD:
            return power, None, False, False
        electricity = self._rates["heating_energy"].rate(read_at)
        if self.mode is Mode.ELECTRICITY:
            if electricity is None:
                return power, None, False, False
            return electricity, None, True, False
        space = self._rates["heat_energy"].rate(read_at)
        water = (
            self._rates["hot_water_energy"].rate(read_at)
            if "hot_water_energy" in self._rates
            else 0.0
        )
        heat_measured = space is not None
        if heat_measured:
            heat = space
        if electricity is not None and water == 0:
            # Without hot water, all of the electricity heats the house.
            return electricity, heat, True, heat_measured
        if electricity is None or space is None or water is None:
            return power, heat, False, heat_measured
        return (
            _space_electricity(
                electricity, space, water, forecast.summary, forecast.temperature
            ),
            space,
            True,
            True,
        )

    @callback
    def _check_inputs(self) -> None:
        """Raise a repair issue for each active input entity that no longer exists."""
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
                self._raise_issue(
                    issue_id,
                    translation_key="missing_input",
                    placeholders={"entity_id": self.settings[key]},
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
        if self._shutting_down and (previous := self.data_or_none) is not None:
            return previous
        now = dt_util.utcnow()
        fire = (
            self._read_fire(self.hass.states.get(self._fire_id))
            if self._fire_id
            else None
        )
        learned = await self.hass.async_add_executor_job(
            partial(
                _learn,
                self.profile.snapshot(),
                now,
                self.weather.forecast_end(now),
                self.weather.weather_at(now),
                fire,
                self.coldest,
                self._coldest_since,
                self.firing_plan,
                coldest_from_now=self._coldest_from_now,
            )
        )
        forecast = learned.forecast
        self._update_coldest(now, learned.coldest, forecast.temperature)
        errors = None
        deviation = None
        if self.spread is None:
            bounds: Bounds = ()
        else:
            if self._pending_scores:
                for pending_row in self._pending_scores:
                    if (
                        kw := self._published(pending_row, forecast.summary)
                    ) is not None:
                        self.spread.measured(
                            pending_row.start,
                            kw,
                            self._previous_day_published(
                                pending_row.start, forecast.summary
                            ),
                        )
                self._pending_scores.clear()
                self._store.schedule()
            current = quarter_start(now)
            if self.spread.issue(current, forecast.power):
                self._store.schedule()
            bounds = self.spread.bounds
            errors = self.spread.errors(self.profile.zone, current)
            deviation = self.spread.deviation(current)
        # Meters report while the model runs, and a rate is only read at or
        # after the last report, so they are read now.
        power, heat, power_measured, heat_measured = self._measured(
            now, dt_util.utcnow(), forecast
        )
        return BoreasData(
            forecast=forecast,
            power_kw=power,
            heat_kw=heat,
            external_kw=fire,
            bounds=bounds,
            now=now,
            measured_today=self._today(now, forecast.summary),
            coverage=learned.coverage,
            measured_cop=learned.measured_cop,
            errors=errors,
            deviation=deviation,
            coldest=self.coldest,
            statistics_read=self.statistics_read,
            past_weather_read=self.past_weather_read,
            power_measured=power_measured,
            heat_measured=heat_measured,
        )
