"""Learn quarter-hours from the recorder's recent states.

Long-term statistics are hourly, and only kept for sensors with a state
class. The recorder keeps every state change of any sensor for its purge
window, so the last days are read from there in quarter-hours.

Live sensors are read again as time passes, so a value held is known while
Home Assistant runs. The recorder keeps nothing while it is down, so a
stretch every input read was silent through, each for over two hours, may
be an outage: nothing held through it is learned.
"""

import logging
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime, timedelta
from functools import reduce
from math import inf
from typing import Any, cast

from homeassistant.components.recorder.history import (
    get_significant_states_with_session,
)
from homeassistant.const import (
    ATTR_UNIT_OF_MEASUREMENT,
    COMPRESSED_STATE_LAST_UPDATED,
    COMPRESSED_STATE_STATE,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers.recorder import get_instance, session_scope
from homeassistant.util import dt as dt_util

from .const import (
    METER_INPUTS,
    QUARTER_HOURS,
    QUARTER_SECONDS,
    ROUTINE_HISTORY,
    BoreasSettings,
    EntityInput,
    Mode,
    Weather,
)
from .meter import QUIET, READERS, bind_input
from .quarters import QuarterEnergy, QuarterValue
from .statistics import HistoryResult, build_history, recorded_inputs

_LOGGER = logging.getLogger(__name__)
# Read a day at a time, so a sensor reporting every second stays small. The
# recorder leaves out a change at the very start of a period, so each day is
# read from a second earlier, skipping the changes already read.
_CHUNK = timedelta(days=1)
_OVERLAP = timedelta(seconds=1)
_QUIET_SECONDS = QUIET.total_seconds()

type Read = Callable[[str], float | None]
# Unix seconds from and to.
type Stretch = tuple[float, float]


def _overlaps(outages: Sequence[Stretch], begin: float, end: float) -> bool:
    """Whether Home Assistant may have been down between begin and end."""
    # The first outage ending after begin; later ones start later.
    index = bisect_right(outages, begin, key=lambda outage: outage[1])
    return index < len(outages) and outages[index][0] < end


def _common(first: Sequence[Stretch], second: Sequence[Stretch]) -> list[Stretch]:
    """The stretches within both, each in time order."""
    both: list[Stretch] = []
    i = j = 0
    while i < len(first) and j < len(second):
        begin = max(first[i][0], second[j][0])
        end = min(first[i][1], second[j][1])
        if begin < end:
            both.append((begin, end))
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return both


class _Means:
    """Time-weighted quarter means of a value held until it changes.

    Live readings are carried forward at every refresh, so the value held is
    read again at each quarter-hour, and the quarters are completed as live.
    """

    def __init__(self) -> None:
        self._held: tuple[float, float | None] | None = None
        self._complete = False
        self._weighted = 0.0
        self._means: dict[float, float] = {}

    def add(self, at: float, value: float | None) -> None:
        previous = self._held
        self._held = at, value
        if previous is None or at < previous[0]:
            self._complete = at % QUARTER_SECONDS == 0 and value is not None
            self._weighted = 0.0
            return
        prev, held = previous
        q = prev - prev % QUARTER_SECONDS
        if at == prev:
            if prev == q and self._weighted == 0.0:
                self._complete = value is not None
            return
        q_end = q + QUARTER_SECONDS
        if held is None:
            if at >= q_end:
                self._complete = at % QUARTER_SECONDS == 0 and value is not None
                self._weighted = 0.0
            else:
                self._complete = False
            return
        if at < q_end:
            self._weighted += held * (at - prev)
            return
        if self._complete:
            self._means[q] = (self._weighted + held * (q_end - prev)) / QUARTER_SECONDS
        q_next = q_end
        while q_next + QUARTER_SECONDS <= at:
            self._means[q_next] = held
            q_next += QUARTER_SECONDS
        self._complete = True
        self._weighted = held * (at - q_next)

    def values(self, outages: Sequence[Stretch]) -> dict[float, float]:
        """The means of the quarters the values covered, but no outage."""
        return {
            start: mean
            for start, mean in self._means.items()
            if not _overlaps(outages, start, start + QUARTER_SECONDS)
        }


class _Energy:
    """Quarter energies of a cumulative meter, split as the live meter splits them.

    The recorder keeps only changes, while live meters are also read as time
    passes, so a total held for two hours is read again then: the meter used
    nothing until then. It is not read again into an outage, so a change after
    one is spread over the pause up to MAX_SPREAD, or restarts the meter.
    """

    def __init__(self) -> None:
        # Changes are few, so they wait until the outages are known.
        self._changes: list[tuple[float, float | None]] = []

    def add(self, at: float, kwh: float | None) -> None:
        self._changes.append((at, kwh))

    def values(self, outages: Sequence[Stretch]) -> dict[float, float]:
        """The energy of each quarter the meter was spread over."""
        meter = QuarterEnergy()
        quarters: list[QuarterValue] = []
        held: float | None = None
        for at, kwh in self._changes:
            when = dt_util.utc_from_timestamp(at)
            while (
                (settled := meter.settled) is not None
                and when - settled > QUIET
                and not _overlaps(
                    outages, settled.timestamp(), (settled + QUIET).timestamp()
                )
            ):
                quarters += meter.observe(settled + QUIET, held)
            quarters += meter.observe(when, kwh)
            held = kwh
        return {start: kw * QUARTER_HOURS for start, kw in quarters if kw is not None}


def _read_all(
    hass: HomeAssistant,
    readers: Mapping[EntityInput, tuple[str, Read]],
    start: datetime,
    end: datetime,
) -> dict[str, list[dict[str, float]]]:
    """Read all entities together a day at a time, and turn states into quarters."""
    series: dict[EntityInput, _Energy | _Means] = {
        key: _Energy() if key in METER_INPUTS else _Means() for key in readers
    }
    inputs: defaultdict[str, list[EntityInput]] = defaultdict(list)
    for key, (entity_id, _read) in readers.items():
        inputs[entity_id].append(key)
    entity_ids = list(inputs)
    if not entity_ids or start >= end:
        return {}
    begin, finish = start.timestamp(), end.timestamp()
    last = dict.fromkeys(entity_ids, -inf)
    # The state held at the start was recorded earlier, so it shows nothing.
    heard = dict.fromkeys(entity_ids, begin)
    silences: dict[str, list[Stretch]] = {entity_id: [] for entity_id in entity_ids}
    cursor = start
    with session_scope(hass=hass, read_only=True) as session:
        while cursor < end:
            stop = min(end, cursor + _CHUNK)
            # Recorder filters with strict < end_time_ts; extend the final chunk
            # so readings right on the quarter/hour end boundary are included.
            query_end = stop + _OVERLAP if stop == end else stop
            states = get_significant_states_with_session(
                hass,
                session,
                cursor - _OVERLAP,
                query_end,
                entity_ids,
                include_start_time_state=cursor == start,
                significant_changes_only=True,
                minimal_response=True,
                no_attributes=True,
                compressed_state_format=True,
            )
            for entity_id, keys in inputs.items():
                # Compressed, each state is its value and when it was last updated.
                rows = cast("list[dict[str, Any]]", states.get(entity_id, []))
                prev_chunk = last[entity_id]
                max_at = prev_chunk
                seen = heard[entity_id]
                silent = silences[entity_id]
                for row in rows:
                    at = row[COMPRESSED_STATE_LAST_UPDATED]
                    if at <= prev_chunk or at > finish:
                        continue
                    # The state at the start holds from the start, not a second earlier.
                    clamped = max(at, begin)
                    if clamped - seen > _QUIET_SECONDS:
                        silent.append((seen, clamped))
                    seen = max(seen, clamped)
                    state = row[COMPRESSED_STATE_STATE]
                    for key in keys:
                        series[key].add(clamped, readers[key][1](state))
                    if at > max_at:
                        max_at = at
                last[entity_id] = max_at
                heard[entity_id] = seen
            cursor = stop
    for entity_id, silent in silences.items():
        if finish - heard[entity_id] > _QUIET_SECONDS:
            silent.append((heard[entity_id], finish))
    # With a single input, nothing tells its own silence from an outage, so
    # nothing held through it is learned.
    outages = reduce(_common, silences.values())
    quarters: dict[str, list[dict[str, float]]] = {}
    for key, values in series.items():
        # The last state holds until the end, and nothing is known after it. A
        # meter's energy since it last settled is pending, as it is live, and
        # the live meter takes over from there.
        values.add(finish, None)
        kind = "change" if key in METER_INPUTS else "mean"
        quarters[key] = [
            {"start": quarter, kind: value}
            for quarter, value in sorted(values.values(outages).items())
        ]
    return quarters


async def async_read_recent(
    hass: HomeAssistant,
    settings: BoreasSettings,
    mode: Mode,
    end: datetime,
    weather: Mapping[float, Weather] | None = None,
    pv_scale: float | None = None,
    offset: float | None = None,
    wind_scale: float | None = None,
    usual: Mapping[EntityInput, float] | None = None,
    backfill: Collection[float] | None = None,
) -> HistoryResult | None:
    """Read the quarters of the recorder's state history, or None if that failed.

    Units are those the sensors report now, and states are read as live ones.
    """
    if (inputs := recorded_inputs(hass, settings, mode)) is None:
        return None
    required: tuple[EntityInput, ...] = (
        ("household_power",)
        if mode is Mode.HOUSEHOLD
        else ("heating_energy", "heat_energy")
        if mode is Mode.HEAT
        else ("heating_energy",)
    )
    for key in required:
        if (entity_id := inputs.get(key)) is None:
            continue
        state = hass.states.get(entity_id)
        if state is None or (
            state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN)
            and state.attributes.get(ATTR_UNIT_OF_MEASUREMENT) is None
        ):
            return None
    options: Mapping[str, object] = settings
    readers: dict[EntityInput, tuple[str, Read]] = {}
    for key, entity_id in inputs.items():
        if (state := hass.states.get(entity_id)) is None:
            continue
        unit = state.attributes.get(ATTR_UNIT_OF_MEASUREMENT)
        if READERS[key].reads(unit):
            invert = bool(options.get(f"invert_{key}"))
            readers[key] = entity_id, bind_input(key, unit, invert=invert)
    instance = get_instance(hass)
    start = end - min(ROUTINE_HISTORY, timedelta(days=instance.keep_days))
    # The states were inverted as they were read, so they are not again.
    learned: BoreasSettings = {
        **settings,
        "invert_household_power": False,
        "invert_external_heat": False,
        "invert_pv_power": False,
    }
    location = hass.config.latitude, hass.config.longitude

    def read() -> HistoryResult:
        since = start
        oldest = instance.states_manager.oldest_ts
        if (
            oldest is not None
            and (aligned := oldest - oldest % QUARTER_SECONDS) > start.timestamp()
        ):
            since = dt_util.utc_from_timestamp(aligned)
        states = _read_all(hass, readers, since, end)
        return build_history(
            states,
            learned,
            mode,
            weather,
            pv_scale,
            location,
            period=QUARTER_SECONDS,
            offset=offset,
            wind_scale=wind_scale,
            usual=usual,
            backfill=backfill,
        )

    try:
        return await instance.async_add_executor_job(read)
    except Exception:  # The recorder raises database errors of its own.
        _LOGGER.warning("Could not read the recorder's recent states", exc_info=True)
        return None
