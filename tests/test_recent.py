"""Tests for learning quarter-hours from the recorder's recent states."""

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import Mock

import pytest
from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import State

from custom_components.boreas_forecast import recent
from custom_components.boreas_forecast.const import BoreasSettings, Mode, Weather
from custom_components.boreas_forecast.model import Row
from custom_components.boreas_forecast.recent import async_read_recent
from custom_components.boreas_forecast.statistics import HistoryResult

END = datetime(2026, 12, 19, 12, tzinfo=UTC)
# The recorder keeps a day, so the states are read from here.
BEGIN = (END - timedelta(days=1)).timestamp()
HOUR = 3600
SETTINGS: BoreasSettings = {
    "weather": "weather.home",
    "outdoor_temperature": "sensor.outdoor",
    "heating_energy": "sensor.heating",
    "heat_energy": "sensor.heat",
    "external_heat": "sensor.fire",
    "wind_speed": "sensor.wind",
}
UNITS = {
    "sensor.outdoor": "°F",
    "sensor.heating": "kWh",
    # A heat meter in megajoules: 3.6 MJ is 1 kWh.
    "sensor.heat": "MJ",
    "sensor.fire": "W",
    # A unit no wind speed has, so it is not read.
    "sensor.wind": "W",
    "sensor.coarse": "kWh",
    "sensor.house": "kW",
    "sensor.sun": "W/m²",
    "sensor.power": "W",
}
STATES = {
    "sensor.heating": [
        (BEGIN, "100.0"),
        (BEGIN + 900, "100.25"),
        (BEGIN + 1800, "100.5"),
        # An outage leaves its quarters out.
        (BEGIN + 2700, "unavailable"),
        (BEGIN + 3600, "101.0"),
        (BEGIN + 4500, "101.25"),
        # A reset starts the meter again.
        (BEGIN + 5400, "1.0"),
        (BEGIN + 6300, "1.25"),
        (BEGIN + 7200, "unavailable"),
    ],
    "sensor.heat": [
        (BEGIN, "360"),
        (BEGIN + 900, "363.6"),
        (BEGIN + 1800, "367.2"),
        # Energy between changes up to three hours apart is spread evenly.
        (BEGIN + 4500, "370.8"),
        (BEGIN + 5400, "unavailable"),
    ],
    "sensor.outdoor": [(BEGIN, "23"), (BEGIN + 1800, "32"), (BEGIN + 2250, "41")],
    "sensor.fire": [(BEGIN, "0")],
}
# A meter, the past weather for the temperature, and a fireplace sensor whose
# reports show when Home Assistant ran.
METER: BoreasSettings = {
    "weather": "weather.home",
    "heating_energy": "sensor.coarse",
    "external_heat": "sensor.fire",
}
WEATHER = {BEGIN + HOUR * hour: Weather(0.0) for hour in range(24)}


def at(hours: float) -> float:
    return BEGIN + hours * HOUR


def reports(first: float, last: float) -> list[tuple[float, str]]:
    """A different reading every half hour, from the first hour until the last."""
    halves = range(round(first * 2), round(last * 2))
    return [(at(half / 2), str(half)) for half in halves]


def quarters(first: float, last: float, kw: float) -> dict[float, float]:
    """The same kW for each quarter from the first hour until the last."""
    return {first + index / 4: kw for index in range(round((last - first) * 4))}


def by_hour(result: HistoryResult | None) -> dict[float, float]:
    """Each learned quarter's kW, by its start in hours."""
    assert result is not None
    return {(row.start - BEGIN) / HOUR: row.kw for row in result.rows}


def recorded_hass() -> Mock:
    hass = Mock()
    hass.config.components = {"recorder"}
    hass.config.latitude, hass.config.longitude = 60.2, 25.0
    hass.states.get = lambda entity_id: (
        State(entity_id, "1", {"unit_of_measurement": UNITS[entity_id]})
        if entity_id in UNITS
        else None
    )
    return hass


class Recorder:
    """States read as the recorder gives them, and the days it keeps."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.keep_days = 1
        self.oldest_ts: float | None = None
        self.sessions = 0

    @contextmanager
    def session_scope(self, *, hass=None, read_only: bool = False):
        assert hass is not None and read_only is True
        self.sessions += 1
        yield f"session-{self.sessions}"

    def significant(self, _hass, session, start, end, entity_ids, **kwargs):
        assert session == f"session-{self.sessions}"
        self.calls.append(((start, end, list(entity_ids)), kwargs))
        begin, stop = start.timestamp(), end.timestamp()
        minimal = kwargs.get("minimal_response", False)
        result: dict[str, list[dict[str, Any]]] = {}
        for entity_id in entity_ids:
            changes = STATES.get(entity_id, [])
            rows = [
                {"s": state, "lu": at} for at, state in changes if begin < at < stop
            ]
            # HA's _get_start_time_state_stmt uses strict last_updated_ts < start_time_ts.
            earlier = [state for at, state in changes if at < begin]
            if kwargs["include_start_time_state"] and earlier:
                rows.insert(0, {"s": earlier[-1], "lu": begin})
            if minimal and len(rows) > 1:
                deduped = [rows[0]]
                for item in rows[1:]:
                    if item["s"] != deduped[-1]["s"]:
                        deduped.append(item)
                rows = deduped
            if rows:
                result[entity_id] = rows
        return result

    async def run(self, job):
        return job()


@pytest.fixture
def recorder(monkeypatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(recent, "session_scope", recorder.session_scope)
    monkeypatch.setattr(
        recent, "get_significant_states_with_session", recorder.significant
    )
    monkeypatch.setattr(
        recent,
        "get_instance",
        lambda _hass: Mock(
            keep_days=recorder.keep_days,
            states_manager=Mock(oldest_ts=recorder.oldest_ts),
            async_add_executor_job=recorder.run,
        ),
    )
    return recorder


async def learn_meter(
    monkeypatch: pytest.MonkeyPatch,
    meter: list[tuple[float, str]],
    fire: list[tuple[float, str]] | None = None,
    settings: BoreasSettings = METER,
) -> HistoryResult | None:
    """Learn from a meter, while the fireplace sensor reports all day or as given."""
    monkeypatch.setitem(STATES, "sensor.coarse", meter)
    monkeypatch.setitem(STATES, "sensor.fire", reports(0, 24) if fire is None else fire)
    return await async_read_recent(
        recorded_hass(), settings, Mode.ELECTRICITY, END, WEATHER
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_days", [1, 2])
async def test_reads_quarters_of_meters_without_statistics(
    recorder: Recorder, keep_days: int
) -> None:
    # Kept for two days, the first changes are at the start of the second.
    recorder.keep_days = keep_days

    result = await async_read_recent(recorded_hass(), SETTINGS, Mode.HEAT, END)

    assert result is not None
    rows = result.rows
    assert [row.start for row in rows] == [BEGIN, BEGIN + 900, BEGIN + 3600]
    assert [row.kw for row in rows] == pytest.approx([1.0] * 3)
    assert [row.heat for row in rows] == pytest.approx([4.0, 4.0, 4 / 3])
    assert {row.water for row in rows} == {None}


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
async def test_sensors_are_read_in_their_units_beside_the_past_weather() -> None:
    weather = {BEGIN: Weather(-4.0, 0.3, 4.0)}

    result = await async_read_recent(recorded_hass(), SETTINGS, Mode.HEAT, END, weather)

    assert result is not None
    rows = result.rows
    # The sensor's temperature, and the hour's past sunshine.
    assert [row[2:6] for row in rows] == [
        (-5.0, 0.3, None, 0.0),
        (-5.0, 0.3, None, 0.0),
        (5.0, None, None, 0.0),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_days", [1, 2])
async def test_each_day_is_read_in_one_batched_query(
    recorder: Recorder, keep_days: int
) -> None:
    recorder.keep_days = keep_days

    await async_read_recent(recorded_hass(), SETTINGS, Mode.HEAT, END)

    # All configured entities are fetched together, one day at a time, quietly.
    (start, end, ids), options = recorder.calls[-1]
    assert (start.timestamp(), end) == (BEGIN - 1, END + timedelta(seconds=1))
    assert set(ids) == {
        "sensor.outdoor",
        "sensor.heating",
        "sensor.heat",
        "sensor.fire",
    }
    assert options == {
        "include_start_time_state": keep_days == 1,
        "significant_changes_only": True,
        "minimal_response": True,
        "no_attributes": True,
        "compressed_state_format": True,
    }
    assert len(recorder.calls) == keep_days
    # All daily chunks share one read-only database session.
    assert recorder.sessions == 1


@pytest.mark.asyncio
async def test_chunk_overlap_deduplicates_and_keep_days_caps_at_routine_history(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A change at BEGIN - 0.5 falls in the 1-second overlap between day 1 and day 2.
    recorder.keep_days = 100
    monkeypatch.setitem(
        STATES,
        "sensor.house",
        [(BEGIN - 1800, "1"), (BEGIN - 0.5, "2"), (BEGIN + 1800, "unavailable")],
    )
    monkeypatch.setitem(STATES, "sensor.fire", reports(-1, 24))
    settings: BoreasSettings = {
        "weather": "weather.home",
        "household_power": "sensor.house",
        "external_heat": "sensor.fire",
        # Missing state is skipped cleanly.
        "wind_speed": "sensor.missing",
    }
    weather = {BEGIN + HOUR * hour: Weather(0.0) for hour in range(-2, 24)}

    result = await async_read_recent(
        recorded_hass(), settings, Mode.HOUSEHOLD, END, weather
    )

    assert result is not None
    # Capped at ROUTINE_HISTORY (56 days), not 100 days.
    assert len(recorder.calls) == 56
    assert by_hour(result)[-0.25] == pytest.approx(1.0, abs=0.01)
    assert by_hour(result)[0.0] == pytest.approx(2.0)

    # Missing required target entity returns None so the import retries once loaded.
    assert (
        await async_read_recent(
            recorded_hass(),
            {"weather": "weather.home", "heating_energy": "sensor.missing"},
            Mode.ELECTRICITY,
            END,
        )
        is None
    )
    # Present entity with an unreadable unit queries nothing and returns empty rows.
    monkeypatch.setitem(UNITS, "sensor.heating", "%")
    calls_before = len(recorder.calls)
    empty = await async_read_recent(
        recorded_hass(),
        {"weather": "weather.home", "heating_energy": "sensor.heating"},
        Mode.ELECTRICITY,
        END,
    )
    assert empty == HistoryResult([])
    assert len(recorder.calls) == calls_before


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
async def test_household_power_is_time_weighted_and_inverted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(STATES, "sensor.house", [(BEGIN, "-1"), (BEGIN + 450, "-3")])
    settings: BoreasSettings = {
        **SETTINGS,
        "household_power": "sensor.house",
        "invert_household_power": True,
    }

    result = await async_read_recent(recorded_hass(), settings, Mode.HOUSEHOLD, END)

    assert result is not None
    assert result.rows[:2] == [
        Row(BEGIN, 2.0, -5.0, None, None, 0.0),
        Row(BEGIN + 900, 3.0, -5.0, None, None, 0.0),
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
@pytest.mark.parametrize(
    ("fire", "expected"),
    [
        pytest.param(
            reports(0, 24), {0.0: 2.0, **quarters(0.25, 24, 3.0)}, id="running"
        ),
        # Nothing reported from 4 to 10 o'clock, as if Home Assistant was down.
        pytest.param(
            reports(0, 4.5) + reports(10, 24),
            {0.0: 2.0, **quarters(0.25, 4, 3.0), **quarters(10, 24, 3.0)},
            id="outage",
        ),
    ],
)
async def test_values_held_are_known_while_home_assistant_runs(
    monkeypatch: pytest.MonkeyPatch,
    fire: list[tuple[float, str]],
    expected: dict[float, float],
) -> None:
    monkeypatch.setitem(STATES, "sensor.house", [(at(0), "1"), (at(0.125), "3")])
    monkeypatch.setitem(STATES, "sensor.fire", fire)
    settings: BoreasSettings = {
        "weather": "weather.home",
        "household_power": "sensor.house",
        "external_heat": "sensor.fire",
    }

    rows = await async_read_recent(
        recorded_hass(), settings, Mode.HOUSEHOLD, END, WEATHER
    )

    # The power held is known until now, except while no input reported.
    assert by_hour(rows) == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
async def test_external_heat_is_idle_by_its_readings_as_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 60 W for ten minutes, then readings within 50 W, which are idle.
    fire = [(at(0), "60"), (at(1 / 6), "0"), *reports(0.5, 24)]
    monkeypatch.setitem(STATES, "sensor.house", [(at(0), "1")])
    monkeypatch.setitem(STATES, "sensor.fire", fire)
    settings: BoreasSettings = {
        "weather": "weather.home",
        "household_power": "sensor.house",
        "external_heat": "sensor.fire",
    }

    result = await async_read_recent(
        recorded_hass(), settings, Mode.HOUSEHOLD, END, WEATHER
    )

    # As live, the first quarter's mean is kept, though below 50 W.
    assert result is not None
    assert [row.fire for row in result.rows[:3]] == pytest.approx([0.04, 0.0, 0.0])


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
async def test_meters_unchanged_for_two_hours_used_nothing_as_live_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A whole-kWh meter, idle for five and a half hours, steps twice and then
    # goes offline.
    meter = [(at(0), "10"), (at(5.5), "11"), (at(6), "12"), (at(6.25), "unavailable")]

    rows = await learn_meter(monkeypatch, meter)

    # The recorder keeps no readings of an unchanged total, but a live meter is
    # read again after two hours and used nothing until then. The next kWh is
    # spread over the 90 minutes since, and the last over half an hour.
    assert by_hour(rows) == pytest.approx(
        {**quarters(0, 4, 0.0), **quarters(4, 5.5, 2 / 3), **quarters(5.5, 6, 2.0)}
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
@pytest.mark.parametrize(
    ("meter", "expected"),
    [
        # Unavailable an hour after it last settled, that hour is not known.
        pytest.param(
            [(at(0), "10"), (at(5), "unavailable")],
            quarters(0, 4, 0.0),
            id="unavailable",
        ),
        # A reset starts the meter again, which then settles every two hours.
        pytest.param(
            [(at(0), "10"), (at(5), "2"), (at(5.5), "2.5")],
            {
                **quarters(0, 4, 0.0),
                **quarters(5, 5.5, 1.0),
                **quarters(5.5, 23.5, 0.0),
            },
            id="reset",
        ),
        # Idle since before the window, it settles from the window's start.
        pytest.param(
            [(at(-3), "10"), (at(5), "unavailable")],
            quarters(0, 4, 0.0),
            id="idle at the start",
        ),
    ],
)
async def test_idle_meters_settle_every_two_hours_until_they_change(
    monkeypatch: pytest.MonkeyPatch,
    meter: list[tuple[float, str]],
    expected: dict[float, float],
) -> None:
    assert by_hour(await learn_meter(monkeypatch, meter)) == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
@pytest.mark.parametrize(
    ("fire", "expected"),
    [
        # Settled from the window's start every two hours, the energy since it
        # last settled is pending, as it is for the live meter.
        pytest.param(reports(0, 24), quarters(0, 22, 0.0), id="running"),
        pytest.param([(at(-5), "0")], {}, id="silent"),
        pytest.param([], {}, id="never recorded"),
    ],
)
async def test_a_meter_changed_before_the_window_is_idle_only_while_others_report(
    monkeypatch: pytest.MonkeyPatch,
    fire: list[tuple[float, str]],
    expected: dict[float, float],
) -> None:
    rows = await learn_meter(monkeypatch, [(at(-30), "10")], fire)

    assert by_hour(rows) == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
@pytest.mark.parametrize(
    ("meter", "fire", "expected"),
    [
        # Back within three hours of its last reading, the meter spreads the
        # energy over the outage rather than settling idle before it.
        pytest.param(
            [(at(0), "10"), (at(2.75), "12.75"), (at(3), "unavailable")],
            reports(0, 1) + reports(3, 24),
            quarters(0, 2.75, 1.0),
            id="spread",
        ),
        # Idle until 4 o'clock, then nothing reported until 10: the meter is
        # restarted, rather than reading idle through the outage and the
        # energy used then crammed into its last two hours.
        pytest.param(
            [(at(0), "10"), (at(10.5), "13"), (at(11), "13.5"), (at(12), "14")],
            reports(0, 4.5) + reports(10, 24),
            {
                **quarters(0, 4, 0.0),
                **quarters(10.5, 11, 1.0),
                **quarters(11, 12, 0.5),
                **quarters(12, 22, 0.0),
            },
            id="restart",
        ),
    ],
)
async def test_an_outage_is_neither_idle_nor_a_spike(
    monkeypatch: pytest.MonkeyPatch,
    meter: list[tuple[float, str]],
    fire: list[tuple[float, str]],
    expected: dict[float, float],
) -> None:
    rows = await learn_meter(monkeypatch, meter, fire)

    assert by_hour(rows) == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
@pytest.mark.parametrize(
    ("meter", "expected"),
    [
        pytest.param(
            [(at(0), "10"), (at(3), "13"), (at(3.5), "unavailable")],
            quarters(0, 3, 1.0),
            id="three hours",
        ),
        pytest.param(
            [(at(0), "10"), (at(3.25), "13.25"), (at(3.75), "14"), (at(4), "nan")],
            quarters(3.25, 3.75, 1.5),
            id="longer",
        ),
    ],
)
async def test_a_meter_alone_spreads_a_pause_up_to_three_hours(
    monkeypatch: pytest.MonkeyPatch,
    meter: list[tuple[float, str]],
    expected: dict[float, float],
) -> None:
    # Without another input, the meter's silence may be an outage, so it is
    # never read as idle, and a longer pause restarts it.
    settings: BoreasSettings = {
        "weather": "weather.home",
        "heating_energy": "sensor.coarse",
    }

    rows = await learn_meter(monkeypatch, meter, settings=settings)

    assert by_hour(rows) == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
async def test_readings_live_sensors_reject_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = [
        (at(0), "10"),
        (at(0.25), "10.25"),
        (at(0.5), "10.5"),
        # A negative total is no reading, as live, rather than a new start.
        (at(0.75), "-1"),
        (at(1), "10.75"),
        (at(1.25), "11"),
        (at(1.5), "unavailable"),
    ]
    # Beyond 2000 W/m² is no sunshine.
    sun = [(at(0), "500"), (at(0.25), "2500"), (at(0.5), "600")]
    monkeypatch.setitem(STATES, "sensor.sun", sun)
    settings: BoreasSettings = {**METER, "solar_irradiance": "sensor.sun"}

    result = await learn_meter(monkeypatch, meter, settings=settings)

    assert result is not None
    assert [(row.start, row.kw, row.sunshine) for row in result.rows] == [
        (at(0), 1.0, 0.5),
        (at(0.25), 1.0, None),
        (at(1), 1.0, 0.6),
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
@pytest.mark.parametrize(
    "meter",
    [
        # Zero for two seconds across a quarter-hour, then back.
        pytest.param(
            [(at(0), "1000"), (at(0.25) - 1, "0"), (at(0.25) + 1, "1000")],
            id="glitch",
        ),
        # A watt-hour less for a moment.
        pytest.param(
            [(at(0), "1000"), (at(0.25), "1000.25"), (at(0.375), "1000.249")],
            id="dip",
        ),
    ],
)
async def test_neither_a_dip_nor_a_brief_drop_resets_a_meter(
    monkeypatch: pytest.MonkeyPatch, meter: list[tuple[float, str]]
) -> None:
    rest = [(at(0.5), "1000.5"), (at(0.75), "unavailable")]

    rows = await learn_meter(monkeypatch, meter + rest)

    assert by_hour(rows) == pytest.approx(quarters(0, 0.5, 1.0))


@pytest.mark.asyncio
async def test_inputs_sharing_an_entity_are_each_read_from_it(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(STATES, "sensor.power", [(at(0), "2000"), (at(1), "-")])
    monkeypatch.setitem(STATES, "sensor.outdoor", reports(0, 24))
    settings: BoreasSettings = {
        "weather": "weather.home",
        "outdoor_temperature": "sensor.outdoor",
        "household_power": "sensor.power",
        "external_heat": "sensor.power",
    }

    result = await async_read_recent(recorded_hass(), settings, Mode.HOUSEHOLD, END)

    assert result is not None
    assert [(row.start, row.kw, row.fire) for row in result.rows] == [
        (at(hours), 2.0, 2.0) for hours in (0, 0.25, 0.5, 0.75)
    ]
    # Once for both, in the single batched query for the day.
    assert len(recorder.calls) == 1
    assert recorder.calls[0][0][2].count("sensor.power") == 1


@pytest.mark.asyncio
async def test_only_inputs_in_units_live_sensors_take_are_read(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Power is read in W or kW, and irradiance in W/m².
    for entity_id, unit in (
        ("sensor.house", "MW"),
        ("sensor.sun", "kW"),
        ("sensor.outdoor", "%"),
    ):
        monkeypatch.setitem(UNITS, entity_id, unit)
    settings: BoreasSettings = {
        **SETTINGS,
        "household_power": "sensor.house",
        "solar_irradiance": "sensor.sun",
    }

    result = await async_read_recent(recorded_hass(), settings, Mode.HOUSEHOLD, END)
    assert result is not None
    assert result.rows == []
    assert recorder.calls[0][0][2] == ["sensor.fire"]


@pytest.mark.asyncio
async def test_without_recorder_or_database_nothing_is_read(
    recorder, monkeypatch, caplog
) -> None:
    hass = recorded_hass()
    hass.config.components = set()
    assert await async_read_recent(hass, SETTINGS, Mode.HEAT, END) is None
    assert recorder.calls == []

    def broken(*_args, **_kwargs):
        raise RuntimeError("database is locked")

    hass.config.components = {"recorder"}
    monkeypatch.setattr(recent, "get_significant_states_with_session", broken)
    assert await async_read_recent(hass, SETTINGS, Mode.HEAT, END) is None
    assert "Could not read the recorder's recent states" in caplog.text


@pytest.mark.asyncio
async def test_oldest_ts_clamps_window_and_unitless_unavailable_target_retries(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Young DB: keep_days=30, but oldest_ts is 6 hours before END -> 1 query, not 30.
    recorder.keep_days = 30
    recorder.oldest_ts = END.timestamp() - 6 * HOUR + 123.0
    monkeypatch.setitem(
        STATES, "sensor.house", [(END.timestamp() - 6 * HOUR + 123.0, "2")]
    )
    monkeypatch.setitem(STATES, "sensor.fire", reports(18, 24))
    settings: BoreasSettings = {
        "weather": "weather.home",
        "household_power": "sensor.house",
        "external_heat": "sensor.fire",
    }
    res = await async_read_recent(
        recorded_hass(), settings, Mode.HOUSEHOLD, END, WEATHER
    )
    assert res is not None
    assert len(recorder.calls) == 1
    assert recorder.sessions == 1
    assert len(res.rows) == 23

    # DB whose oldest state is already at or after END issues zero SQL queries.
    recorder.calls.clear()
    recorder.oldest_ts = END.timestamp() + 10.0
    empty = await async_read_recent(
        recorded_hass(), settings, Mode.HOUSEHOLD, END, WEATHER
    )
    assert empty == HistoryResult([])
    assert recorder.calls == []

    # Transiently unavailable/unknown required target without a unit returns None
    # so the import retries once the sensor initializes; with a unit it still reads.
    recorder.oldest_ts = None
    for state_val in (STATE_UNAVAILABLE, STATE_UNKNOWN):
        hass = recorded_hass()
        hass.states.get = lambda entity_id, sv=state_val: (
            State(entity_id, sv, {})
            if entity_id == "sensor.heating"
            else State(entity_id, "1", {"unit_of_measurement": UNITS[entity_id]})
            if entity_id in UNITS
            else None
        )
        assert (
            await async_read_recent(
                hass,
                {"weather": "weather.home", "heating_energy": "sensor.heating"},
                Mode.ELECTRICITY,
                END,
                WEATHER,
            )
            is None
        )

    # Unavailable target WITH a known unit still reads recorder history cleanly.
    hass_with_unit = recorded_hass()
    hass_with_unit.states.get = lambda entity_id: (
        State(entity_id, STATE_UNAVAILABLE, {"unit_of_measurement": "kWh"})
        if entity_id == "sensor.heating"
        else State(entity_id, "1", {"unit_of_measurement": UNITS[entity_id]})
        if entity_id in UNITS
        else None
    )
    assert (
        await async_read_recent(
            hass_with_unit,
            {"weather": "weather.home", "heating_energy": "sensor.heating"},
            Mode.ELECTRICITY,
            END,
            WEATHER,
        )
        is not None
    )


def test_means_handles_long_none_gaps_same_timestamp_and_backward_step() -> None:
    means = recent._Means()
    # Same-timestamp transition from None -> valid at quarter start covers the quarter.
    means.add(BEGIN, None)
    means.add(BEGIN, 2.0)
    means.add(BEGIN + 900, 4.0)
    # Multi-day None gap skips in O(1) without emitting quarters.
    means.add(BEGIN + 1200, None)
    means.add(BEGIN + 900 * 100, 3.0)
    # Backward timestamp resets cleanly.
    means.add(BEGIN + 900 * 99, 5.0)
    means.add(BEGIN + 900 * 100, None)
    out = means.values([])
    assert out == {BEGIN: 2.0, BEGIN + 900 * 99: 5.0}


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorder")
async def test_exact_end_boundary_and_same_timestamp_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A meter reporting right on the exact END quarter boundary completes the
    # final quarter (23:45..24:00), while readings past END are excluded.
    meter = [
        (at(23.5), "10.0"),
        (at(23.75), "10.25"),
        (at(24.0), "10.75"),
        (at(24.0) + 0.5, "99.0"),
    ]
    rows = await learn_meter(monkeypatch, meter)
    assert by_hour(rows) == pytest.approx({23.5: 1.0, 23.75: 2.0})

    # Two distinct state updates sharing the exact same timestamp inside a chunk
    # keep the newer value rather than silently dropping it.
    monkeypatch.setitem(
        STATES,
        "sensor.house",
        [(at(0), "1.0"), (at(0), "3.0"), (at(0.5), "unavailable")],
    )
    monkeypatch.setitem(STATES, "sensor.fire", reports(0, 24))
    settings: BoreasSettings = {
        "weather": "weather.home",
        "household_power": "sensor.house",
        "external_heat": "sensor.fire",
    }
    res = await async_read_recent(
        recorded_hass(), settings, Mode.HOUSEHOLD, END, WEATHER
    )
    assert by_hour(res) == pytest.approx({0.0: 3.0, 0.25: 3.0})
