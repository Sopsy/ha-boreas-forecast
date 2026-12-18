"""Test how the coordinator measures heating, learns quarters, and refreshes."""

import asyncio
import threading
from collections.abc import Callable, Coroutine, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from homeassistant.config_entries import ConfigEntries
from homeassistant.const import EVENT_CORE_CONFIG_UPDATE, EVENT_HOMEASSISTANT_STOP
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import issue_registry as ir
from homeassistant.util import dt as dt_util

from custom_components.boreas_forecast import coordinator as coordinator_module
from custom_components.boreas_forecast.const import (
    DOMAIN,
    QUARTER,
    EntityInput,
    FireplacePlan,
    Mode,
)
from custom_components.boreas_forecast.coordinator import (
    BoreasCoordinator,
    BoreasData,
    _Learned,
)
from custom_components.boreas_forecast.model import (
    CopCurve,
    HeatingForecast,
    HeatingProfile,
    ModelSummary,
    Row,
    Thermal,
)
from custom_components.boreas_forecast.statistics import HistoryResult
from tests.common import NOW, ZONE, async_add_entry, boreas_data, config_entry
from tests.conftest import Retries

pytestmark = pytest.mark.usefixtures("helsinki")

FLAT = CopCurve(((0.0, 3.0),), 0.0)
WATER = CopCurve(((0.0, 2.0),), 0.0)
ELECTRICITY = {"heating_energy": "sensor.electricity"}
SPACE = {**ELECTRICITY, "heat_energy": "sensor.heat"}
HEAT = {**SPACE, "hot_water_energy": "sensor.water"}


def boreas(hass: HomeAssistant, settings: Mapping[str, object]) -> BoreasCoordinator:
    return BoreasCoordinator(
        hass, config_entry({"weather": "weather.local", **settings})
    )


def summary(water: CopCurve | None = WATER) -> ModelSummary:
    return ModelSummary(Thermal(), None, None, 12, FLAT, water)


def forecast(water: CopCurve | None = WATER) -> HeatingForecast:
    """1 kW of electricity and 4 kW of heat now, at 0 °C."""
    return HeatingForecast({NOW: 1.0}, {NOW: 4.0}, {}, 0.0, summary(water))


async def async_importing(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> BoreasCoordinator:
    """A coordinator whose import reads three recent hours of statistics."""
    await ir.async_load(hass)
    hass.config_entries = ConfigEntries(hass, {})
    monkeypatch.setattr(dt_util, "utcnow", lambda: NOW)
    hass.config.components.add("recorder")
    electricity = boreas(hass, ELECTRICITY)
    await async_add_entry(hass, electricity.config_entry)
    end = NOW.replace(minute=0, second=0, microsecond=0)
    rows = [Row((end - timedelta(hours=hours)).timestamp(), 2.0) for hours in (6, 5, 4)]

    async def recent(*_args: object, **_kwargs: object) -> HistoryResult:
        return HistoryResult([])

    async def statistics(*_args: object, **_kwargs: object) -> HistoryResult:
        return HistoryResult(rows)

    async def update() -> BoreasData:
        return boreas_data(forecast())

    monkeypatch.setattr(coordinator_module, "async_read_recent", recent)
    monkeypatch.setattr(coordinator_module, "async_read_history", statistics)
    monkeypatch.setattr(electricity, "_async_update_data", update)
    return electricity


def metered(coordinator: BoreasCoordinator, key: EntityInput, kw: float) -> None:
    """Meter readings each quarter of the hour up to NOW, at a steady kW."""
    rate = coordinator._rates[key]
    for quarter in range(5):
        rate.observe(NOW - (4 - quarter) * QUARTER, kw * quarter / 4)


@pytest.mark.asyncio
async def test_hot_water_electricity_follows_the_learned_cops(
    hass: HomeAssistant,
) -> None:
    heat = boreas(hass, HEAT)
    assert heat.mode is Mode.HEAT
    # Until the meters report, the forecast stands in.
    assert heat._measured(NOW, NOW, forecast()) == (1.0, 4.0, False, False)
    metered(heat, "heat_energy", 6.0)
    # Heat output is measured, but its electricity not yet.
    power, measured_heat, power_measured, heat_measured = heat._measured(
        NOW, NOW, forecast()
    )
    assert power == 1.0
    assert measured_heat == pytest.approx(6.0)
    assert (power_measured, heat_measured) == (False, True)
    metered(heat, "heating_energy", 3.0)
    metered(heat, "hot_water_energy", 2.0)

    power, measured_heat, power_measured, heat_measured = heat._measured(
        NOW, NOW, forecast()
    )

    # Space heating needs 6/3 = 2 kW and hot water 2/2 = 1 kW of the 3 kW.
    assert power == pytest.approx(2.0)
    assert measured_heat == pytest.approx(6.0)
    assert (power_measured, heat_measured) == (True, True)
    # Without a hot water COP, the electricity is split by heat output.
    power, measured_heat, power_measured, heat_measured = heat._measured(
        NOW, NOW, forecast(water=None)
    )
    assert power == pytest.approx(2.25)
    assert measured_heat == pytest.approx(6.0)
    assert (power_measured, heat_measured) == (True, True)


@pytest.mark.asyncio
async def test_without_hot_water_heating_is_the_metered_electricity_or_the_forecast(
    hass: HomeAssistant,
) -> None:
    space = boreas(hass, SPACE)
    metered(space, "heating_energy", 3.0)
    # The heat meter has not reported, so the forecast heat stands in.
    power, heat, power_measured, heat_measured = space._measured(NOW, NOW, forecast())
    assert power == pytest.approx(3.0)
    assert heat == 4.0
    assert (power_measured, heat_measured) == (True, False)

    electricity = boreas(hass, ELECTRICITY)
    assert electricity._measured(NOW, NOW, forecast()) == (1.0, None, False, False)
    metered(electricity, "heating_energy", 3.0)
    power, heat, power_measured, heat_measured = electricity._measured(
        NOW, NOW, forecast()
    )
    assert power == pytest.approx(3.0)
    assert heat is None
    assert (power_measured, heat_measured) == (True, False)

    household = boreas(hass, {"household_power": "sensor.house"})
    assert household.mode is Mode.HOUSEHOLD
    assert household._measured(NOW, NOW, forecast()) == (1.0, None, False, False)


@pytest.mark.asyncio
async def test_a_meter_report_while_the_model_learns_keeps_the_measured_power(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = NOW
    monkeypatch.setattr(dt_util, "utcnow", lambda: now)
    electricity = boreas(hass, ELECTRICITY)
    metered(electricity, "heating_energy", 3.0)
    hass.states.async_set(
        "sensor.electricity",
        "3.0",
        {"unit_of_measurement": "kWh"},
        timestamp=NOW.timestamp(),
    )

    async def report() -> None:
        electricity._observe_meter("heating_energy", "kw", now, 3.0, None)

    def learn(*_args: object, **_kwargs: object) -> _Learned:
        nonlocal now
        # The meter reports every second, so also while the model runs.
        now += timedelta(seconds=1)
        asyncio.run_coroutine_threadsafe(report(), hass.loop).result()
        return _Learned(forecast(), {}, None, {})

    monkeypatch.setattr(coordinator_module, "_learn", learn)

    data = await electricity._async_update_data()

    # The forecast is of the time the model ran, the meter is read after it.
    assert data.now == NOW
    assert data.power_kw == pytest.approx(3.0)


@pytest.mark.asyncio
async def test_learned_quarters_are_scored_as_the_published_heating_power(
    hass: HomeAssistant,
) -> None:
    start = NOW.timestamp()
    electricity = boreas(hass, ELECTRICITY)
    assert electricity._published(Row(start, 3.0)) == 3.0

    heat = boreas(hass, HEAT)
    row = Row(start, 3.0, 0.0, heat=6.0, water=2.0)
    # Before the first forecast there is no COP to split the electricity with.
    assert heat._published(row) is None
    assert heat._published(row, summary()) == pytest.approx(2.0)
    heat.data = boreas_data(forecast())
    assert heat._published(row) == pytest.approx(2.0)
    assert heat._published(row._replace(water=None)) is None
    assert heat._published(row._replace(heat=None)) is None
    # When no hot water was used in the quarter, all electricity heats the house.
    assert heat._published(row._replace(water=0.0)) == 3.0
    assert heat._published(row._replace(heat=None, water=0.0)) == 3.0
    # Without a hot water meter, all of the electricity heats the house.
    space = boreas(hass, SPACE)
    assert space._published(row._replace(water=None), summary()) == 3.0


@pytest.mark.asyncio
async def test_quarters_without_a_known_heating_share_count_as_forecast(
    hass: HomeAssistant,
) -> None:
    heat = boreas(hass, HEAT)
    assert heat.spread is not None
    midnight = datetime(2026, 1, 20, tzinfo=ZONE)
    quarters = [midnight + index * QUARTER for index in range(5)]
    # The day before does not count.
    heat.profile.add(Row((midnight - QUARTER).timestamp(), 9.0, 0.0, heat=9.0, water=0))
    heat.profile.add(Row(quarters[0].timestamp(), 3.0, 0.0, heat=6.0, water=2.0))
    # The heat meter missed this quarter, so heating's share of it is unknown.
    heat.profile.add(Row(quarters[1].timestamp(), 3.0, 0.0, water=2.0))
    for start, kw in zip(quarters[1:3], (1.2, 0.8), strict=True):
        heat.spread.issue(start, {start: kw})

    today = heat._today(quarters[4] + timedelta(minutes=5), summary())

    # 2 kW measured, 1.2 kW forecast for the quarter without its share, 0.8 kW
    # forecast for the one not learned yet, and nothing known of the last.
    assert today == pytest.approx((2.0 + 1.2 + 0.8) / 4)


@pytest.mark.asyncio
async def test_energy_today_counts_from_local_midnight_when_clocks_turn_back(
    hass: HomeAssistant,
) -> None:
    electricity = boreas(hass, ELECTRICITY)
    # Clocks turn back from 04:00 to 03:00, so the local day has 25 hours.
    assert datetime(2026, 10, 25, tzinfo=ZONE) == datetime(2026, 10, 24, 21, tzinfo=UTC)
    now = datetime(2026, 10, 25, 2, 35, tzinfo=UTC)
    assert now.astimezone(ZONE).hour == 4
    start = datetime(2026, 10, 24, 20, 45, tzinfo=UTC)
    while start < now:
        electricity.profile.add(Row(start.timestamp(), 1.0))
        start += QUARTER

    # 1 kW over the 5.5 hours since local midnight, though clocks moved 4.5.
    assert electricity._today(now, summary()) == pytest.approx(5.5)


@pytest.mark.asyncio
async def test_energy_today_counts_from_local_midnight_when_clocks_turn_forward(
    hass: HomeAssistant,
) -> None:
    electricity = boreas(hass, ELECTRICITY)
    # Clocks turn forward from 03:00 to 04:00, so the local day has 23 hours.
    assert datetime(2027, 3, 28, tzinfo=ZONE) == datetime(2027, 3, 27, 22, tzinfo=UTC)
    now = datetime(2027, 3, 28, 3, 35, tzinfo=UTC)
    assert now.astimezone(ZONE).hour == 6
    start = datetime(2027, 3, 27, 21, 45, tzinfo=UTC)
    while start < now:
        electricity.profile.add(Row(start.timestamp(), 1.0))
        start += QUARTER

    # 1 kW over the 5.5 hours since local midnight, though clocks moved 6.5.
    assert electricity._today(now, summary()) == pytest.approx(5.5)


@pytest.mark.asyncio
async def test_quarters_skipped_while_nothing_ran_have_no_weather(
    hass: HomeAssistant,
) -> None:
    hass.states.async_set(
        "weather.local", "cloudy", {"temperature": -5.0, "temperature_unit": "°C"}
    )
    electricity = boreas(hass, ELECTRICITY)
    start = datetime(2026, 1, 20, 12, tzinfo=UTC)
    electricity._observe_meter("heating_energy", "kw", start, 10.0, None)
    # Nothing ran for over an hour, then the meter reports what was used.
    later = start + timedelta(minutes=65)
    electricity._observe_meter("heating_energy", "kw", later, 11.3, None)

    quarters = electricity.profile.quarters
    assert [row.start for row in quarters] == [
        (start + index * QUARTER).timestamp() for index in range(4)
    ]
    assert [row.kw for row in quarters] == [1.2] * 4
    # The readings now describe only the quarter that just ended. The earlier
    # ones are learned with the weather unknown, which the archive fills in,
    # rather than with today's readings.
    assert [row.temperature for row in quarters] == [None, None, None, -5.0]
    assert all(row.sunshine is None and row.wind is None for row in quarters[:3])


@pytest.mark.asyncio
async def test_clearing_the_design_temperature_survives_a_restart(
    hass: HomeAssistant,
) -> None:
    designed = boreas(hass, {**ELECTRICITY, "design_temperature": -30.0})
    assert designed._restore_coldest(None)
    cleared = boreas(hass, ELECTRICITY)
    assert cleared._restore_coldest(designed._history_data())
    assert cleared.coldest is None

    # Home Assistant restarts before the current temperature is known.
    restarted = boreas(hass, ELECTRICITY)
    assert not restarted._restore_coldest(cleared._history_data())
    restarted._update_coldest(NOW, None, -5.0)

    assert restarted.coldest == (-5.0, NOW.timestamp())


@pytest.mark.asyncio
async def test_quarters_learned_while_statistics_merge_are_kept(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    electricity = await async_importing(hass, monkeypatch)
    start = dt_util.utcnow().replace(minute=0, second=0, microsecond=0)
    start -= timedelta(hours=3)
    merge = HeatingProfile.merge
    merges = 0

    async def meter() -> None:
        electricity._observe_meter("heating_energy", "kw", start, 10.0, None)
        later = start + timedelta(minutes=65)
        electricity._observe_meter("heating_energy", "kw", later, 11.3, None)

    def merge_while_metering(profile: HeatingProfile, *args: Any) -> int:
        nonlocal merges
        merges += 1
        if merges == 1:
            # The meter reports while the first copy merges in the executor.
            asyncio.run_coroutine_threadsafe(meter(), hass.loop).result()
        return merge(profile, *args)

    monkeypatch.setattr(HeatingProfile, "merge", merge_while_metering)

    await electricity._async_import_history()

    # The copy missed the metered quarters, so it was merged again.
    assert merges == 2
    learned = {row.start: row.kw for row in electricity.profile.quarters}
    live = [(start + index * QUARTER).timestamp() for index in range(4)]
    assert [learned.get(quarter) for quarter in live] == [1.2] * 4
    # Each hour of statistics fills its four quarters.
    assert len(learned) == 4 + 3 * 4
    assert electricity.past_weather_read
    await electricity.async_shutdown()


@pytest.mark.asyncio
async def test_a_failed_merge_reads_the_statistics_again_later(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    retries: Retries,
) -> None:
    electricity = await async_importing(hass, monkeypatch)
    # Repairs are raised for a config entry Home Assistant knows.
    hass.config_entries = ConfigEntries(hass, {})
    await async_add_entry(hass, electricity.config_entry)

    def fail(*_args: object) -> int:
        raise ValueError("broken row")

    monkeypatch.setattr(HeatingProfile, "merge", fail)

    await electricity._async_import_history()

    assert "Reading the statistics failed" in caplog.text
    assert electricity.imported is None
    assert [delay for delay, _ in retries] == [timedelta(hours=1)]

    # The archive doesn't answer either, and without a temperature sensor
    # nothing has a past temperature, so the second attempt reads nothing.
    async def read_weather(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(coordinator_module, "async_read_weather", read_weather)
    caplog.clear()
    await electricity._async_import_history()
    assert "Reading the statistics failed" not in caplog.text
    assert ir.async_get(hass).async_get_issue(DOMAIN, "no_past_weather")
    assert electricity.imported is None
    assert [delay for delay, _ in retries] == [timedelta(hours=1), timedelta(hours=6)]


@pytest.mark.asyncio
async def test_unloading_during_the_merge_reads_the_statistics_again(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    electricity = await async_importing(hass, monkeypatch)
    merge = HeatingProfile.merge
    merging, release, merged = threading.Event(), threading.Event(), threading.Event()

    def held_merge(profile: HeatingProfile, *args: Any) -> int:
        merging.set()
        release.wait()
        try:
            return merge(profile, *args)
        finally:
            merged.set()

    monkeypatch.setattr(HeatingProfile, "merge", held_merge)
    entry = electricity.config_entry
    electricity._start_import(hass)
    await hass.async_add_executor_job(merging.wait)

    # Unloading cancels the import while the merge runs.
    await entry._async_process_on_unload(hass)
    release.set()
    # The merge still finishes, and an import left running would use it.
    await hass.async_add_executor_job(merged.wait)
    await hass.async_block_till_done(wait_background_tasks=True)

    assert electricity.imported is None
    assert electricity.profile.quarters == []


@pytest.mark.asyncio
async def test_timer_and_requested_refreshes_never_overlap(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    timers: list[Callable[[datetime], Coroutine[Any, Any, None]]] = []

    def track(
        _hass: HomeAssistant,
        action: Callable[[datetime], Coroutine[Any, Any, None]],
        **_time: object,
    ) -> Callable[[], None]:
        timers.append(action)
        return lambda: None

    monkeypatch.setattr(coordinator_module, "async_track_utc_time_change", track)
    electricity = boreas(hass, ELECTRICITY)
    electricity.async_start_listeners()
    (timer,) = timers
    runs: list[int] = []
    requested, release = asyncio.Event(), asyncio.Event()

    async def update() -> BoreasData:
        run = len(runs)
        runs.append(run)
        if run == 0:
            requested.set()
            await release.wait()
        return boreas_data(forecast(), measured_today=run)

    monkeypatch.setattr(electricity, "_async_update_data", update)
    request = hass.async_create_task(electricity.async_request_refresh())
    await requested.wait()

    # The timer waits for the requested refresh under way, so the newer
    # result is the one kept.
    refresh = hass.async_create_task(timer(NOW))
    await asyncio.sleep(0)
    assert runs == [0]
    release.set()
    await asyncio.gather(request, refresh)
    assert runs == [0, 1]
    assert electricity.data.measured_today == 1
    await electricity.async_shutdown()


@pytest.mark.asyncio
async def test_without_recorder_import_skips_archive_and_schedules_no_retries(
    hass: HomeAssistant,
    retries: Retries,
    weather_archive: list[tuple[object, ...]],
) -> None:
    electricity = boreas(hass, ELECTRICITY)

    await electricity._async_import_history()

    assert weather_archive == []
    assert retries == []
    assert not electricity.statistics_read


@pytest.mark.asyncio
async def test_setup_with_stale_meter_report_does_not_stamp_past_weather(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dt_util, "utcnow", lambda: NOW)
    stale = NOW - timedelta(hours=3)
    hass.states.async_set(
        "sensor.electricity",
        "10.0",
        {"unit_of_measurement": "kWh"},
        timestamp=stale.timestamp(),
    )
    electricity = boreas(hass, ELECTRICITY)
    observed: list[datetime] = []

    def record_weather(start: datetime) -> object:
        observed.append(start)
        return electricity.weather.observed(start, None, None)

    monkeypatch.setattr(electricity, "_observed_weather", record_weather)

    await electricity._async_setup()

    assert observed == []
    assert electricity._quarter == NOW

    # Pre-startup meter advance must not overwrite restored weather-enriched quarters.
    restored = Row((NOW - 2 * QUARTER).timestamp(), 2.0, -5.0, 0.3)
    electricity.profile.add(restored)
    electricity._advance(NOW)
    assert electricity.profile.quarters == [restored]

    # A backward clock step rewinds _quarter and collector so collection resumes,
    # even when a quiet meter's state.last_reported is still in the pre-step future.
    future_report = NOW + timedelta(minutes=25)
    hass.states.async_set(
        "sensor.electricity",
        "10.0",
        {"unit_of_measurement": "kWh"},
        timestamp=future_report.timestamp(),
    )
    observed.clear()
    earlier = NOW - timedelta(hours=1)
    electricity._advance(earlier)
    assert electricity._quarter == earlier
    assert observed == []
    # Subsequent 5-minute refreshes also stay at the post-step clock.
    electricity._advance(earlier + timedelta(minutes=5))
    assert electricity._quarter == earlier
    assert observed == []

    # A brief drop-to-0 glitch does not finalize pending quarters before recovery.
    t0 = earlier
    electricity._observe_meter("heating_energy", "kw", t0, 100.0, None)
    electricity._observe_meter("heating_energy", "kw", t0 + QUARTER, 101.0, t0)
    electricity._observe_meter(
        "heating_energy", "kw", t0 + 2 * QUARTER, 101.0, t0 + QUARTER
    )
    glitch_at = t0 + 2 * QUARTER + timedelta(minutes=1)
    electricity._observe_meter("heating_energy", "kw", glitch_at, 0.0, t0 + 2 * QUARTER)
    electricity._observe_meter(
        "heating_energy",
        "kw",
        glitch_at + timedelta(seconds=1),
        102.0,
        glitch_at,
    )
    assert any(
        row.start == (t0 + QUARTER).timestamp() for row in electricity.profile.quarters
    )
    await electricity.async_shutdown()


@pytest.mark.asyncio
async def test_plan_changes_refresh_immediately_and_prune_past_days(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dt_util, "utcnow", lambda: NOW)
    electricity = boreas(hass, ELECTRICITY)
    refreshes = 0

    async def refresh() -> None:
        nonlocal refreshes
        refreshes += 1

    monkeypatch.setattr(electricity, "async_refresh", refresh)
    yesterday = (NOW - timedelta(days=1)).timestamp()
    tomorrow = NOW + timedelta(days=1)
    electricity._planned = ((yesterday, 1.0),)

    await electricity.async_set_fireplace_plan(FireplacePlan.DAILY)
    await electricity.async_plan_firing(tomorrow, 0.75)

    assert refreshes == 2
    assert electricity.firing_plan.planned == ((tomorrow.timestamp(), 0.75),)
    await electricity.async_shutdown()


@pytest.mark.asyncio
async def test_replacing_temperature_sensor_resets_coldest_record(
    hass: HomeAssistant,
) -> None:
    old = boreas(hass, {**ELECTRICITY, "outdoor_temperature": "sensor.old"})
    old.coldest = (-28.0, NOW.timestamp())
    stored = old._history_data()

    replaced = boreas(hass, {**ELECTRICITY, "outdoor_temperature": "sensor.new"})
    assert replaced._restore_coldest(stored, temperature_changed=True)
    assert replaced.coldest is None
    assert not replaced._coldest_from_now


@pytest.mark.asyncio
async def test_check_inputs_reports_only_missing_configured_inputs(
    hass: HomeAssistant,
) -> None:
    await ir.async_load(hass)
    hass.config_entries = ConfigEntries(hass, {})
    electricity = boreas(hass, {**ELECTRICITY, "pv_power": "sensor.missing"})
    await async_add_entry(hass, electricity.config_entry)
    hass.states.async_set("weather.local", "cloudy", {"temperature": 0.0})
    hass.states.async_set("sensor.electricity", "10.0", {"unit_of_measurement": "kWh"})

    electricity._check_inputs()

    issues = ir.async_get(hass)
    assert issues.async_get_issue(DOMAIN, "missing_pv_power") is not None
    assert issues.async_get_issue(DOMAIN, "missing_heating_energy") is None


@pytest.mark.asyncio
async def test_shutdown_mid_refresh_returns_previous_data(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    electricity = boreas(hass, ELECTRICITY)
    previous = boreas_data(forecast(), measured_today=2.5)
    electricity.data = previous

    async def shutdown_during_weather(_now: datetime) -> None:
        await electricity.async_shutdown()

    monkeypatch.setattr(electricity.weather, "async_refresh", shutdown_during_weather)
    assert await electricity._async_update_data() is previous


@pytest.mark.asyncio
async def test_timers_skip_work_when_hass_is_stopping(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    timers: list[Callable[[datetime], Coroutine[Any, Any, None]]] = []

    def track(
        _hass: HomeAssistant,
        action: Callable[[datetime], Coroutine[Any, Any, None]],
        **_time: object,
    ) -> Callable[[], None]:
        timers.append(action)
        return lambda: None

    monkeypatch.setattr(coordinator_module, "async_track_utc_time_change", track)
    electricity = boreas(hass, ELECTRICITY)
    electricity.async_start_listeners()
    (timer,) = timers
    refreshed = 0

    async def refresh() -> None:
        nonlocal refreshed
        refreshed += 1

    monkeypatch.setattr(electricity, "async_refresh", refresh)
    hass.set_state(CoreState.stopping)

    await timer(NOW)
    electricity._import_incomplete()
    electricity._retry_import(NOW)

    assert refreshed == 0
    assert electricity._retry is None
    # Firing EVENT_HOMEASSISTANT_STOP then unloading must not log an unknown-listener error.
    caplog.clear()
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STOP)
    await hass.async_block_till_done()
    await electricity.config_entry._async_process_on_unload(hass)
    await electricity.async_shutdown()
    assert "Unable to remove unknown job listener" not in caplog.text


@pytest.mark.asyncio
async def test_subsecond_last_reported_skew_across_boundary_does_not_rewind(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dt_util, "utcnow", lambda: NOW)
    electricity = boreas(hass, ELECTRICITY)
    await electricity._async_setup()
    # Meter's last_reported is 0.4 s into the next quarter while utcnow is 0.2 s before.
    next_q = NOW + QUARTER
    hass.states.async_set(
        "sensor.electricity",
        "10.0",
        {"unit_of_measurement": "kWh"},
        timestamp=(next_q + timedelta(milliseconds=400)).timestamp(),
    )
    electricity._advance(next_q - timedelta(milliseconds=200))
    assert electricity._quarter == next_q
    # A tick 0.1 s later (still within _CLOCK_SKEW) does NOT rewind _quarter.
    electricity._advance(next_q - timedelta(milliseconds=100))
    assert electricity._quarter == next_q
    await electricity.async_shutdown()


@pytest.mark.asyncio
async def test_failed_recent_read_retries_instead_of_marking_import_done(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch, retries: Retries
) -> None:
    await ir.async_load(hass)
    hass.config_entries = ConfigEntries(hass, {})
    monkeypatch.setattr(dt_util, "utcnow", lambda: NOW)
    hass.config.components.add("recorder")
    electricity = boreas(hass, ELECTRICITY)
    await async_add_entry(hass, electricity.config_entry)

    async def update() -> BoreasData:
        return boreas_data(forecast())

    monkeypatch.setattr(electricity, "_async_update_data", update)

    old_row = Row((NOW - timedelta(days=70)).timestamp(), 3.0, -5.0)
    recent_row = Row((NOW - timedelta(hours=5)).timestamp(), 2.0, -3.0)

    async def recent_failed(*_args: object, **_kwargs: object) -> None:
        return None

    async def history_ok(*_args: object, **_kwargs: object) -> HistoryResult:
        return HistoryResult([old_row, recent_row])

    monkeypatch.setattr(coordinator_module, "async_read_recent", recent_failed)
    monkeypatch.setattr(coordinator_module, "async_read_history", history_ok)

    # Recent DB failure merges only hours older than the quarter window so flat
    # hourly values never block quarter-hour detail on retry, and retries.
    await electricity._async_import_history()
    assert electricity.imported is None
    assert len(electricity.profile.hours) == 1
    assert electricity.profile.quarters == []
    assert [delay for delay, _ in retries] == [timedelta(hours=1)]

    # Empty history with recent=None retries without falsely raising no_statistics.
    async def history_empty(*_args: object, **_kwargs: object) -> HistoryResult:
        return HistoryResult([])

    monkeypatch.setattr(coordinator_module, "async_read_history", history_empty)
    await electricity._async_import_history()
    assert ir.async_get(hass).async_get_issue(DOMAIN, "no_statistics") is None
    assert len(retries) == 2

    # Recent rows learned while history failed still trigger a refresh and retry.
    async def recent_ok(*_args: object, **_kwargs: object) -> HistoryResult:
        return HistoryResult([Row((NOW - QUARTER).timestamp(), 1.5, -2.0)])

    async def history_failed(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(coordinator_module, "async_read_recent", recent_ok)
    monkeypatch.setattr(coordinator_module, "async_read_history", history_failed)
    await electricity._async_import_history()
    assert len(retries) == 3

    # Partial rows with pending_offset record partial scope and schedule retry.
    async def history_partial(*_args: object, **_kwargs: object) -> HistoryResult:
        return HistoryResult([recent_row], pending_offset=True)

    monkeypatch.setattr(coordinator_module, "async_read_history", history_partial)
    await electricity._async_import_history()
    assert electricity.statistics_read and not electricity.past_weather_read
    assert len(retries) == 4
    await electricity.async_shutdown()


@pytest.mark.asyncio
async def test_merge_falls_back_to_event_loop_after_repeated_contention(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dt_util, "utcnow", lambda: NOW)
    electricity = boreas(hass, ELECTRICITY)
    merge = HeatingProfile.merge
    calls = 0

    def contending(profile: HeatingProfile, *args: Any) -> int:
        nonlocal calls
        calls += 1
        if calls <= 3:
            # Bump the live profile revision while each executor merge runs.
            electricity.profile.add(Row(NOW.timestamp() - 900 * calls, 1.0))
        return merge(profile, *args)

    monkeypatch.setattr(HeatingProfile, "merge", contending)

    added = await electricity._async_merge([Row(NOW.timestamp() - 3600, 2.0)], 900)

    assert calls == 4
    assert added == 1


@pytest.mark.asyncio
async def test_pending_offset_retries_and_recent_offset_calibrates_history(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch, retries: Retries
) -> None:
    await ir.async_load(hass)
    hass.config_entries = ConfigEntries(hass, {})
    monkeypatch.setattr(dt_util, "utcnow", lambda: NOW)
    hass.config.components.add("recorder")
    coordinator = boreas(
        hass,
        {
            **ELECTRICITY,
            "outdoor_temperature": "sensor.outdoor",
            "wind_speed": "sensor.wind",
        },
    )
    await async_add_entry(hass, coordinator.config_entry)

    async def update() -> BoreasData:
        return boreas_data(forecast())

    monkeypatch.setattr(coordinator, "_async_update_data", update)

    # First attempt: sensor lacks 24 h archive overlap -> pending_offset triggers retry.
    async def history_pending(*_args: object, **_kwargs: object) -> HistoryResult:
        return HistoryResult([], pending_offset=True)

    async def recent_pending(*_args: object, **_kwargs: object) -> HistoryResult:
        return HistoryResult([], pending_offset=True)

    monkeypatch.setattr(coordinator_module, "async_read_history", history_pending)
    monkeypatch.setattr(coordinator_module, "async_read_recent", recent_pending)

    await coordinator._async_import_history()
    assert coordinator.imported is None
    assert not ir.async_get(hass).async_get_issue(DOMAIN, "no_statistics")
    assert [delay for delay, _ in retries] == [timedelta(hours=1)]

    # Second attempt: temperature and wind sensors lack long-term statistics, so
    # history attaches rebuild(); recent calibrations rebuild history in-memory
    # without issuing a second long-term statistics query.
    end = dt_util.utcnow().replace(minute=0, second=0, microsecond=0)
    history_reads = 0
    rebuilt_with: list[tuple[float | None, float | None]] = []
    row = Row((end - timedelta(hours=5)).timestamp(), 2.0, -3.0, wind=2.0)

    def rebuild(
        *,
        pv_scale: float | None = None,
        offset: float | None = None,
        wind_scale: float | None = None,
    ) -> HistoryResult:
        del pv_scale
        rebuilt_with.append((offset, wind_scale))
        return HistoryResult([row], offset=offset, wind_scale=wind_scale)

    async def history_calibrated(*_args: object, **_kwargs: object) -> HistoryResult:
        nonlocal history_reads
        history_reads += 1
        return HistoryResult([], pending_offset=True, rebuild=rebuild)

    async def recent_calibrated(*_args: object, **_kwargs: object) -> HistoryResult:
        return HistoryResult([], offset=1.5, wind_scale=0.6)

    monkeypatch.setattr(coordinator_module, "async_read_history", history_calibrated)
    monkeypatch.setattr(coordinator_module, "async_read_recent", recent_calibrated)

    await coordinator._async_import_history()
    assert history_reads == 1
    assert rebuilt_with == [(1.5, 0.6)]
    assert coordinator.statistics_read
    assert len(retries) == 1
    await coordinator.async_shutdown()


@pytest.mark.asyncio
async def test_core_config_update_reloads_only_on_zone_or_location_change(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    hass.config_entries = ConfigEntries(hass, {})
    electricity = boreas(hass, ELECTRICITY)
    electricity.async_start_listeners()
    reloaded: list[str] = []
    monkeypatch.setattr(
        hass.config_entries,
        "async_schedule_reload",
        lambda entry_id: reloaded.append(entry_id),
    )

    # Unchanged timezone and coordinates do not reload.
    hass.bus.async_fire(EVENT_CORE_CONFIG_UPDATE)
    await hass.async_block_till_done()
    assert reloaded == []

    # Location change schedules reload and invalidates the archive scope.
    old_scope = electricity._statistics_scope()
    hass.config.latitude = -33.9
    hass.bus.async_fire(EVENT_CORE_CONFIG_UPDATE)
    await hass.async_block_till_done()
    assert reloaded == [electricity.config_entry.entry_id]
    moved = boreas(hass, ELECTRICITY)
    assert moved._statistics_scope() != old_scope
    await moved.async_shutdown()

    # Timezone change schedules reload too.
    dt_util.set_default_time_zone(UTC)
    hass.bus.async_fire(EVENT_CORE_CONFIG_UPDATE)
    await hass.async_block_till_done()
    assert len(reloaded) == 2

    # Stopping suppresses reload.
    hass.set_state(CoreState.stopping)
    hass.config.longitude = 18.4
    hass.bus.async_fire(EVENT_CORE_CONFIG_UPDATE)
    await hass.async_block_till_done()
    assert len(reloaded) == 2
    await electricity.config_entry._async_process_on_unload(hass)
    await electricity.async_shutdown()


@pytest.mark.asyncio
async def test_reconfigured_optional_input_backfills_live_history_without_target_stats(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    await ir.async_load(hass)
    hass.config_entries = ConfigEntries(hass, {})
    monkeypatch.setattr(dt_util, "utcnow", lambda: NOW)
    hass.config.components.add("recorder")
    coordinator = boreas(
        hass, {**ELECTRICITY, "outdoor_temperature": "sensor.new_outdoor"}
    )
    await async_add_entry(hass, coordinator.config_entry)
    old_h = (
        (NOW - timedelta(days=70))
        .replace(minute=0, second=0, microsecond=0)
        .timestamp()
    )
    recent_q = (NOW - timedelta(hours=2)).timestamp()
    # Existing live-learned rows whose temperature column was cleared on reconfigure.
    coordinator.profile.hours.append(Row(old_h, 2.0, None))
    coordinator.profile.quarters.append(Row(recent_q, 1.5, None))
    seen_backfills: list[object] = []

    async def read_history(
        *_args: object, backfill=None, **_kwargs: object
    ) -> HistoryResult:
        seen_backfills.append(backfill)
        return HistoryResult([], backfill=[Row(old_h, 0.0, -7.0)])

    async def read_recent(
        *_args: object, backfill=None, **_kwargs: object
    ) -> HistoryResult:
        seen_backfills.append(backfill)
        return HistoryResult([], backfill=[Row(recent_q, 0.0, -4.0)])

    async def update() -> BoreasData:
        return boreas_data(forecast())

    monkeypatch.setattr(coordinator_module, "async_read_history", read_history)
    monkeypatch.setattr(coordinator_module, "async_read_recent", read_recent)
    monkeypatch.setattr(coordinator, "_async_update_data", update)

    await coordinator._async_import_history()

    assert coordinator.profile.hours == [Row(old_h, 2.0, -7.0)]
    assert coordinator.profile.quarters == [Row(recent_q, 1.5, -4.0)]
    assert ir.async_get(hass).async_get_issue(DOMAIN, "no_statistics") is None
    assert coordinator.statistics_read
    assert old_h in seen_backfills[0]  # type: ignore[operator]
    assert recent_q in seen_backfills[1]  # type: ignore[operator]
    await coordinator.async_shutdown()


@pytest.mark.asyncio
async def test_previous_day_baseline_handles_missing_hot_water_and_dst_gaps(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    heat = boreas(hass, HEAT)
    heat.data = boreas_data(forecast())
    start = NOW.timestamp()
    # No yesterday quarter -> None.
    assert heat._previous_day_published(start) is None
    # Yesterday with hot water splits to space heating electricity (2.0 kW of 3.0 kW).
    yesterday = (NOW - timedelta(days=1)).timestamp()
    heat.profile.add(Row(yesterday, 3.0, 0.0, heat=6.0, water=2.0))
    assert heat._previous_day_published(start) == pytest.approx(2.0)
    # Spring-forward gap yesterday (2026-03-30 03:15 Helsinki -> 2026-03-29 03:15 missing).
    gap = datetime(2026, 3, 30, 3, 15, tzinfo=ZONE).timestamp()
    assert heat._previous_day_published(gap) is None
    await heat.async_shutdown()

    # On the first refresh after restart (data_or_none is None), hot-water quarters
    # defer scoring until _learn() produces COP curves so both measured and baseline split.
    restarted = boreas(hass, HEAT)
    assert restarted.spread is not None
    quarter = NOW - QUARTER
    prev = quarter - timedelta(days=1)
    restarted.profile.add(Row(prev.timestamp(), 3.0, 0.0, heat=6.0, water=2.0))
    restarted.spread.issue(quarter - timedelta(days=1), {quarter: 1.5})
    restarted.spread.issue(quarter, {quarter: 1.5})
    monkeypatch.setattr(dt_util, "utcnow", lambda: NOW)
    monkeypatch.setattr(
        coordinator_module,
        "_learn",
        lambda *_a, **_k: _Learned(forecast(), {}, None, {}),
    )
    # Settle a quarter with hot water running (3 kW elec, 6 kW heat, 2 kW water)
    # before the first update so scoring defers until _learn() produces COP curves.
    restarted._observe_meter("heating_energy", "kw", quarter, 10.0, None)
    restarted._observe_meter("heat_energy", "heat", quarter, 20.0, None)
    restarted._observe_meter("hot_water_energy", "water", quarter, 5.0, None)
    restarted._observe_meter("heating_energy", "kw", NOW, 10.75, None)
    restarted._observe_meter("heat_energy", "heat", NOW, 21.5, None)
    restarted._observe_meter("hot_water_energy", "water", NOW, 5.5, None)
    assert len(restarted._pending_scores) == 1
    # Also queue a row without heat output while hot water ran -> skipped cleanly.
    restarted._pending_scores.append(
        Row((NOW - 2 * QUARTER).timestamp(), 3.0, 0.0, water=2.0)
    )

    data = await restarted._async_update_data()
    assert restarted._pending_scores == []
    assert restarted.spread.stored()["baselines"] == [2.0]
    assert data.deviation is not None
    # With temperature=None on the settled quarter (no weather sensor), split by
    # heat share: 3.0 * 6 / (6 + 2) = 2.25 kW.
    assert data.deviation.measured_kw == pytest.approx(2.25)
    await restarted.async_shutdown()
