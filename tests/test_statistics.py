"""Tests for learning from long-term statistics."""

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Literal
from unittest.mock import Mock

import numpy as np
import pytest
from homeassistant.components.recorder.statistics import StatisticsRow

from custom_components.boreas_forecast import statistics
from custom_components.boreas_forecast.const import (
    QUARTER_SECONDS,
    BoreasSettings,
    Mode,
    Weather,
)
from custom_components.boreas_forecast.model import Row
from custom_components.boreas_forecast.solar import sun_heights
from custom_components.boreas_forecast.statistics import (
    async_read_history,
    build_history,
)


def history_rows(*args, **kwargs) -> list[Row]:
    return build_history(*args, **kwargs).rows


END = datetime(2026, 12, 7, 6, tzinfo=UTC)
HOUR = END.timestamp() - 3600
SETTINGS: BoreasSettings = {
    "weather": "weather.home",
    "outdoor_temperature": "sensor.outdoor",
    "household_power": "sensor.house",
    "heating_energy": "sensor.heating",
    "heat_energy": "sensor.heat",
    "hot_water_energy": "sensor.water",
    "external_heat": "sensor.fire",
}


def rows(
    kind: Literal["mean", "change"], values: Mapping[float, float | None]
) -> list[StatisticsRow]:
    if kind == "mean":
        return [{"start": start, "mean": value} for start, value in values.items()]
    return [{"start": start, "change": value} for start, value in values.items()]


def test_household_rows_need_power_and_temperature_and_read_external_heat() -> None:
    hours = [HOUR - 3600 * i for i in range(3)]
    # Keyed by input, as two inputs may share an entity.
    data = {
        "outdoor_temperature": rows("mean", dict.fromkeys(hours[:2], -5.0)),
        "household_power": rows(
            "mean", {hours[0]: -3.0, hours[1]: None, hours[2]: -1.0}
        ),
        # Inverted, and readings within 50 W are idle.
        "external_heat": rows("mean", {hours[0]: -0.04}),
    }
    settings: BoreasSettings = {
        **SETTINGS,
        "invert_household_power": True,
        "invert_external_heat": True,
    }

    assert history_rows(data, settings, Mode.HOUSEHOLD) == [
        Row(hours[0], 3.0, -5.0, fire=0.0)
    ]
    data["external_heat"] = rows("mean", {hours[0]: -2.0})
    assert history_rows(data, settings, Mode.HOUSEHOLD)[0].fire == 2.0


def test_heat_pump_rows_need_heat_output_and_skip_meter_resets() -> None:
    hours = [HOUR - 3600 * i for i in range(4)]
    data = {
        "outdoor_temperature": rows("mean", dict.fromkeys(hours, 0.0)),
        "heating_energy": rows(
            "change", {hours[0]: 1.0, hours[1]: -50.0, hours[2]: 1.0, hours[3]: 1.0}
        ),
        "heat_energy": rows("change", {hours[0]: 3.0, hours[2]: -1.0, hours[3]: 3.0}),
        "hot_water_energy": rows("change", {hours[0]: 0.5, hours[3]: float("nan")}),
    }

    assert history_rows(data, SETTINGS, Mode.HEAT) == [
        Row(hours[3], 1.0, 0.0, heat=3.0),
        Row(hours[0], 1.0, 0.0, heat=3.0, water=0.5),
    ]
    data["hot_water_energy"] = rows("change", {hours[0]: -0.5})
    assert [row.start for row in history_rows(data, SETTINGS, Mode.HEAT)] == [hours[3]]


def test_hours_a_meter_glitch_inflated_are_skipped(caplog) -> None:
    hours = [HOUR - 3600 * i for i in range(48)]
    heating = {start: 1.0 + i % 3 for i, start in enumerate(hours)}
    heat = {start: 3 * kw for start, kw in heating.items()}
    # A meter that briefly read 0 counts its whole total as one hour's use,
    # while a backup heater's cold hour stays below ten times the usual high.
    heating[hours[10]] = 12_000.0
    heating[hours[20]] = 25.0
    heat[hours[20]] = 75.0
    heat[hours[30]] = 36_000.0
    data = {
        "outdoor_temperature": rows("mean", dict.fromkeys(hours, 0.0)),
        "heating_energy": rows("change", heating),
        "heat_energy": rows("change", heat),
        # Without a day of use, thermal output allows up to 50 kW (COPx electric)
        # before flagging a meter-reset glitch.
        "hot_water_energy": rows(
            "change", {hours[0]: 1.5, hours[1]: 25.0, hours[40]: 51.0}
        ),
    }

    learned = history_rows(data, SETTINGS, Mode.HEAT)

    assert {row.start for row in learned} == set(hours) - {
        hours[10],
        hours[30],
        hours[40],
    }
    assert "Skipped 1 hour(s) of sensor.heating statistics" in caplog.text
    # Recent states also filter out meter glitch spikes (scaled to kW), while
    # a passed 2-year `usual` baseline protects a large meter with <24 h recent use.
    quarters = [HOUR - QUARTER_SECONDS * i for i in range(48)]
    q_data = {
        "outdoor_temperature": rows("mean", dict.fromkeys(quarters, 0.0)),
        "heating_energy": rows(
            "change",
            {start: 1000.0 if i == 10 else 0.25 for i, start in enumerate(quarters)},
        ),
        "heat_energy": rows(
            "change",
            {start: 15.0 if i == 0 else 0.75 for i, start in enumerate(quarters)},
        ),
    }
    q_learned = history_rows(
        q_data,
        SETTINGS,
        Mode.HEAT,
        period=QUARTER_SECONDS,
        usual={"heat_energy": 8.0},
    )
    # 15 kWh/15m = 60 kW > 50 kW floor, kept because 10 * usual (80 kW) > 60 kW.
    assert len(q_learned) == 47
    assert "Skipped 1 quarter(s) of sensor.heating recent states" in caplog.text


def test_the_archive_fills_temperatures_before_the_sensor_on_its_scale() -> None:
    hours = [HOUR - 3600 * i for i in range(72)]
    true = {start: float(i % 7 - 3) for i, start in enumerate(hours)}
    # The sensor's statistics cover the last 30 hours, 1.5 K above the archive.
    data = {
        "outdoor_temperature": rows(
            "mean", {start: true[start] for start in hours[:30]}
        ),
        "heating_energy": rows("change", dict.fromkeys(hours, 1.0)),
    }
    weather = {start: Weather(true[start] - 1.5) for start in hours}

    learned = history_rows(data, SETTINGS, Mode.ELECTRICITY, weather)

    expected = [true[start] for start in reversed(hours)]
    assert [row.temperature for row in learned] == pytest.approx(expected)
    # With less than a day of both, earlier hours wait for overlap (pending_offset).
    data["outdoor_temperature"] = rows("mean", dict.fromkeys(hours[:20], 0.0))
    partial = build_history(data, SETTINGS, Mode.ELECTRICITY, weather)
    assert len(partial.rows) == 20
    assert partial.pending_offset
    assert partial.offset is None
    # Skipped rows (negative kw, missing heat output in Mode.HEAT, glitches)
    # must NOT set pending_offset.
    skipped_data = {
        "outdoor_temperature": rows("mean", {}),
        "heating_energy": rows(
            "change", {hours[0]: -5.0, hours[1]: 5000.0, hours[2]: 1.0}
        ),
        "heat_energy": rows("change", {}),
    }
    skipped = build_history(skipped_data, SETTINGS, Mode.HEAT, weather)
    assert skipped.rows == []
    assert not skipped.pending_offset
    # Implausible temperature statistics (-999 °C) are ignored and never skew offset.
    corrupt = {start: true[start] for start in hours[:30]}
    corrupt[hours[0]] = -999.0
    data["outdoor_temperature"] = rows("mean", corrupt)
    cleaned = build_history(data, SETTINGS, Mode.ELECTRICITY, weather)
    assert not cleaned.pending_offset
    assert cleaned.offset == pytest.approx(1.5)
    # Quarters from recent states need a day of them, against hourly weather.
    quarters = [HOUR - QUARTER_SECONDS * i for i in range(120)]
    archive = {start - start % 3600: Weather(0.5) for start in quarters}
    data = {
        "outdoor_temperature": rows("mean", dict.fromkeys(quarters[:96], 2.0)),
        "heating_energy": rows("change", dict.fromkeys(quarters, 0.25)),
    }
    learned = history_rows(
        data, SETTINGS, Mode.ELECTRICITY, archive, period=QUARTER_SECONDS
    )
    assert [row.temperature for row in learned] == [2.0] * 120
    data["outdoor_temperature"] = rows("mean", dict.fromkeys(quarters[:95], 2.0))
    learned = history_rows(
        data, SETTINGS, Mode.ELECTRICITY, archive, period=QUARTER_SECONDS
    )
    assert len(learned) == 95


def test_sunshine_comes_from_irradiance_then_solar_power_then_past_weather() -> None:
    hours = [HOUR - 3600 * i for i in range(3)]
    data = {
        "outdoor_temperature": rows("mean", dict.fromkeys(hours, 0.0)),
        "heating_energy": rows("change", dict.fromkeys(hours, 1.0)),
        "solar_irradiance": rows("mean", {hours[0]: 500.0}),
        "pv_power": rows("mean", {hours[0]: -9.0, hours[1]: -2.0}),
    }
    settings: BoreasSettings = {
        **SETTINGS,
        "solar_irradiance": "sensor.irradiance",
        "pv_power": "sensor.pv",
        "invert_pv_power": True,
    }
    weather = {hours[2]: Weather(5.0, 0.1, 3.0), hours[1]: Weather(5.0, 0.3, 4.0)}

    # The sensor's temperature wins over the past weather's.
    assert history_rows(data, settings, Mode.ELECTRICITY, weather, 0.2) == [
        Row(hours[2], 1.0, 0.0, 0.1, 3.0),
        Row(hours[1], 1.0, 0.0, 0.4, 4.0),
        Row(hours[0], 1.0, 0.0, 0.5),
    ]
    # Without a sensor, the past weather's temperature stands in.
    del settings["outdoor_temperature"]
    assert history_rows(data, settings, Mode.ELECTRICITY, weather) == [
        Row(hours[2], 1.0, 5.0, 0.1, 3.0),
        Row(hours[1], 1.0, 5.0, 0.3, 4.0),
    ]


def test_wind_comes_from_the_sensor_and_the_archive_on_its_scale() -> None:
    hours = [HOUR - 3600 * i for i in range(200)]
    sensor = dict.fromkeys(hours[:-10], 1.5)
    data = {
        "outdoor_temperature": rows("mean", dict.fromkeys(hours, 0.0)),
        "heating_energy": rows("change", dict.fromkeys(hours, 1.0)),
        # The sensor's statistics start ten hours after the archive's.
        "wind_speed": rows("mean", sensor),
    }
    weather = {start: Weather(None, None, 3.0) for start in hours}
    settings: BoreasSettings = {**SETTINGS, "wind_speed": "sensor.wind"}

    learned = history_rows(data, settings, Mode.ELECTRICITY, weather)

    # The sheltered sensor reads half the archive, which fills earlier hours
    # on its scale, and returns wind_scale so recent states can reuse it.
    res = build_history(data, settings, Mode.ELECTRICITY, weather)
    assert res.wind_scale == pytest.approx(0.5)
    assert {row.wind for row in res.rows} == {1.5}
    assert len(res.rows) == 200
    # An explicit wind_scale applies even without 168 h of overlap.
    few = {start: Weather(None, None, 3.0) for start in hours[-20:]}
    assert build_history(data, settings, Mode.ELECTRICITY, few, wind_scale=0.5).rows[
        0
    ].wind == pytest.approx(1.5)
    learned = history_rows(data, settings, Mode.ELECTRICITY, few)
    assert [row.wind for row in learned[:10]] == [None] * 10
    assert learned[-1].wind == 1.5
    # Extreme or zero wind scales are clamped / rejected, and implausible speeds dropped.
    stuck = {**data, "wind_speed": rows("mean", dict.fromkeys(hours[:-10], 0.0))}
    assert history_rows(stuck, settings, Mode.ELECTRICITY, weather)[0].wind is None
    high = {
        **data,
        "wind_speed": rows(
            "mean", {**dict.fromkeys(hours[:-10], 30.0), hours[0]: 200.0}
        ),
    }
    assert history_rows(high, settings, Mode.ELECTRICITY, weather)[
        0
    ].wind == pytest.approx(9.0)
    # Without the sensor, the archive's wind is used as it is.
    del settings["wind_speed"]
    assert history_rows(data, settings, Mode.ELECTRICITY, weather)[0].wind == 3.0


def test_solar_power_without_a_calibration_matches_the_clearest_hours() -> None:
    location = (60.2, 25.0)
    # Spring, when the sun climbs high enough to place a clear sky.
    spring = datetime(2026, 4, 1, tzinfo=UTC).timestamp()
    starts = spring - 3600 * np.arange(20 * 24, dtype=np.float64)
    heights = sun_heights(starts + 1800, location)
    clear = np.random.default_rng(1).choice([0.3, 0.6, 1.0], len(starts))
    pv = 4 * clear * np.maximum(0, heights)
    data = {
        "outdoor_temperature": rows("mean", dict.fromkeys(starts.tolist(), 0.0)),
        "heating_energy": rows("change", dict.fromkeys(starts.tolist(), 1.0)),
        "pv_power": rows("mean", dict(zip(starts.tolist(), pv.tolist(), strict=True))),
    }
    settings: BoreasSettings = {**SETTINGS, "pv_power": "sensor.pv"}

    learned = history_rows(data, settings, Mode.ELECTRICITY, location=location)

    sunshine = np.array([row.sunshine for row in learned])
    expected = (clear * np.maximum(0, heights))[::-1]
    assert sunshine == pytest.approx(expected, abs=0.002)
    # A few hours of sun place no clear sky, so the past weather stands in.
    few = {**data, "pv_power": rows("mean", {spring: 2.0})}
    weather = {spring: Weather(0.0, 0.2)}
    late = history_rows(few, settings, Mode.ELECTRICITY, weather, location=location)
    assert late[-1].sunshine == 0.2


@pytest.mark.asyncio
async def test_reads_hourly_statistics_through_the_recorder(
    monkeypatch, caplog
) -> None:
    hass = Mock()
    hass.config.components = {"recorder"}
    hass.config.latitude, hass.config.longitude = 60.2, 25.0
    calls = []

    async def run(function):
        return function()

    def read(*args, **kwargs):
        calls.append((args, kwargs))
        return {
            "sensor.outdoor": rows("mean", {HOUR - 3600: 0.0, HOUR: 0.0}),
            # First row anchors the cumulative counter; only the contiguous hour is kept.
            "sensor.heating": rows("change", {HOUR - 3600: 999.0, HOUR: 1.0}),
        }

    monkeypatch.setattr(
        statistics, "get_instance", lambda _hass: Mock(async_add_executor_job=run)
    )
    monkeypatch.setattr(statistics, "statistics_during_period", read)

    settings: BoreasSettings = {
        **SETTINGS,
        "pv_power": "sensor.pv",
        "wind_speed": "sensor.wind",
    }
    samples = await async_read_history(
        hass,
        settings,
        Mode.ELECTRICITY,
        END,
        {HOUR: Weather(5.0, 0.3, 2.0)},
        report_missing=True,
    )

    # Too few hours compare the wind sensor with the archive to scale it,
    # so rebuild is attached to allow recalibrating from recent states without
    # a second database query.
    assert samples is not None
    assert samples.rows == [Row(HOUR, 1.0, 0.0, 0.3)]
    assert samples.rebuild is not None
    rebuilt = samples.rebuild(wind_scale=0.5)
    assert rebuilt.rows == [Row(HOUR, 1.0, 0.0, 0.3, 1.0)]
    # Inputs without statistics are named, as they leave hours out.
    assert (
        "No long-term statistics for sensor.fire, sensor.heat, sensor.pv, "
        "sensor.water, sensor.wind" in caplog.text
    )
    ((args, kwargs),) = calls
    assert args == (hass,)
    assert kwargs == {
        "start_time": END - timedelta(days=730) - timedelta(hours=1),
        "end_time": END,
        "statistic_ids": {
            "sensor.outdoor",
            "sensor.fire",
            "sensor.heating",
            "sensor.heat",
            "sensor.water",
            "sensor.pv",
            "sensor.wind",
        },
        "period": "hour",
        "units": {
            "energy": "kWh",
            "power": "kW",
            "speed": "m/s",
            "temperature": "°C",
        },
        "types": {"mean", "change"},
    }
    caplog.clear()
    await async_read_history(hass, SETTINGS, Mode.HOUSEHOLD, END, report_missing=False)
    assert calls[1][1]["statistic_ids"] == {
        "sensor.outdoor",
        "sensor.fire",
        "sensor.house",
    }
    # Retries leave out the warning already given.
    assert "No long-term statistics" not in caplog.text

    # Multi-hour gaps in cumulative statistics drop the gap-spanning change row,
    # and an explicit offset fills archive temperatures directly.
    gap_hours = [HOUR - 3600 * offset for offset in (4, 3, 1, 0)]

    def read_with_gap(*_args, **_kwargs):
        return {
            "sensor.outdoor": rows("mean", {gap_hours[3]: 0.0}),
            "sensor.heating": [
                {"start": gap_hours[0], "change": 1.0},
                {"start": gap_hours[1], "change": 1.0},
                {"start": gap_hours[1] + 3600, "change": None},
                {"start": gap_hours[2], "change": 5.0},
                {"start": gap_hours[3], "change": 1.0},
            ],
        }

    monkeypatch.setattr(statistics, "statistics_during_period", read_with_gap)
    gapped = await async_read_history(
        hass,
        SETTINGS,
        Mode.ELECTRICITY,
        END,
        {start: Weather(-2.0) for start in gap_hours},
        report_missing=False,
        offset=1.5,
    )
    assert gapped is not None
    # gap_hours[0] anchors the series, gap_hours[2] spanned a 2-hour gap (5.0 kWh)
    # and was dropped; only contiguous anchored hours are kept.
    assert [row.start for row in gapped.rows] == [
        gap_hours[1],
        gap_hours[3],
    ]
    assert gapped.rows[0].temperature == pytest.approx(-0.5)


@pytest.mark.asyncio
async def test_without_recorder_or_database_nothing_is_read(
    monkeypatch, caplog
) -> None:
    hass = Mock()
    hass.config.components = set()
    assert (
        await async_read_history(hass, SETTINGS, Mode.HEAT, END, report_missing=True)
        is None
    )

    async def fail(*_args):
        raise RuntimeError("database is locked")

    hass.config.components = {"recorder"}
    monkeypatch.setattr(
        statistics, "get_instance", lambda _hass: Mock(async_add_executor_job=fail)
    )
    assert (
        await async_read_history(hass, SETTINGS, Mode.HEAT, END, report_missing=True)
        is None
    )
    assert "Could not read long-term statistics" in caplog.text


def test_backfill_fills_optional_columns_without_primary_statistics_and_no_dup_glitch_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    hours = [HOUR - 3600 * i for i in range(4)]
    # Primary heating meter has no long-term statistics, while outdoor temperature,
    # wind, irradiance, heat, and hot water do.
    data = {
        "outdoor_temperature": rows("mean", {hours[0]: -2.0, hours[1]: -3.0}),
        "wind_speed": rows("mean", {hours[0]: 4.0}),
        "solar_irradiance": rows("mean", {hours[1]: 300.0}),
        "heat_energy": rows("change", {hours[0]: 3.0, hours[1]: -1.0}),
        "hot_water_energy": rows("change", {hours[0]: 0.5, hours[2]: 1000.0}),
    }
    weather = {hours[2]: Weather(-5.0, 0.2, 2.0), hours[3]: Weather(None, None, None)}
    settings: BoreasSettings = {
        **SETTINGS,
        "wind_speed": "sensor.wind",
        "solar_irradiance": "sensor.irradiance",
    }
    caplog.clear()
    res = build_history(
        data,
        settings,
        Mode.HEAT,
        weather,
        backfill=hours,
        log_glitches=True,
    )
    assert res.rows == []
    # hours[2] awaits archive offset (only 2h overlap < 24h) but still gets
    # irradiance sunshine; hours[3] has no data.
    assert res.pending_offset
    assert res.backfill == [
        Row(hours[2], 0.0, None, 0.2),
        Row(hours[1], 0.0, -3.0, 0.3),
        Row(hours[0], 0.0, -2.0, None, 4.0, None, 3.0, 0.5),
    ]
    assert "Skipped 1 hour(s) of sensor.water" in caplog.text
    # Suppressing glitch logs on rebuild avoids duplicate warnings.
    caplog.clear()
    rebuilt = build_history(
        data,
        settings,
        Mode.HEAT,
        weather,
        offset=1.0,
        backfill=hours,
        log_glitches=False,
    )
    assert "Skipped" not in caplog.text
    assert rebuilt.backfill == [
        Row(hours[2], 0.0, -4.0, 0.2),
        Row(hours[1], 0.0, -3.0, 0.3),
        Row(hours[0], 0.0, -2.0, None, 4.0, None, 3.0, 0.5),
    ]
    assert rebuilt.backfill[0].temperature == pytest.approx(-4.0)
