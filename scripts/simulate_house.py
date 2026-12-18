"""Check learning and forecast accuracy on a simulated house with known physics.

The house loses heat partly at once and partly through a slow mass, gains sun
through south windows, loses more in the wind, and is heated by a heat pump
whose COP falls in the cold. A second house adds a household base load and an
evening fireplace. The model learns their history and forecasts each next day
from perfect weather, walking forward a day at a time.

    python scripts/simulate_house.py [--root CHECKOUT] [--json OUT] [--seed SEED]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

ZONE = ZoneInfo("Europe/Helsinki")
LOCATION = (60.2, 24.9)
START = datetime(2026, 9, 1, tzinfo=UTC)
QUARTER = 900.0
HOUR = 3600.0
# Forecasts are issued at local midnight over these days, for the next local day.
WINDOWS = {
    "autumn (DST change)": (date(2026, 10, 22), 8),
    "winter": (date(2027, 1, 12), 8),
}
END = datetime(2027, 1, 21, tzinfo=UTC)

# The house: balance point, heat loss at once and through a mass, its lag.
BALANCE = 15.0
INDOOR = 21.0
UA_NOW = 0.08
UA_MASS = 0.12
MASS_HOURS = 24.0
# Extra infiltration per m/s of wind, in kW per kelvin below indoors.
WIND_UA = 0.0025
# Effective south window area in m², and the fireplace's share heating rooms.
WINDOWS_M2 = 3.0
FIRE_SHARE = 0.8


def cop(temperature: np.ndarray) -> np.ndarray:
    """The heat pump's COP by outdoor temperature."""
    return np.clip(2.9 + 0.075 * temperature, 1.6, 4.5)


def _ar(rng: np.random.Generator, n: int, keep: float, scale: float) -> np.ndarray:
    values = np.zeros(n)
    noise = rng.normal(0, scale, n)
    for i in range(1, n):
        values[i] = keep * values[i - 1] + noise[i]
    return values


def _sun(stamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sine of the sun's elevation and its azimuth from north, roughly."""
    day = (stamps / 86400.0) % 365.2422
    declination = np.radians(23.44) * np.sin(2 * np.pi * (day - 79.0) / 365.2422)
    solar_hours = (stamps / 3600.0 + LOCATION[1] / 15.0) % 24.0
    angle = np.radians(15.0 * (solar_hours - 12.0))
    latitude = np.radians(LOCATION[0])
    height = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(
        declination
    ) * np.cos(angle)
    azimuth = np.pi + np.arctan2(
        np.sin(angle),
        np.cos(angle) * np.sin(latitude) - np.tan(declination) * np.cos(latitude),
    )
    return height, azimuth


@dataclass
class House:
    """Quarter-hour truth: weather, heating heat and electricity, fire reading."""

    stamps: np.ndarray
    temperature: np.ndarray
    sunshine: np.ndarray
    wind: np.ndarray
    heat: np.ndarray
    electricity: np.ndarray
    measured: np.ndarray
    fire: np.ndarray | None
    # Electricity in kW the weather alone calls for, before sun and fire.
    weather_kw: np.ndarray


def simulate(seed: int, household: bool) -> House:
    rng = np.random.default_rng(seed)
    n = int((END - START).total_seconds() // QUARTER)
    stamps = START.timestamp() + QUARTER * np.arange(n)
    days = (stamps - stamps[0]) / 86400.0
    day_index = days.astype(int)
    local = [datetime.fromtimestamp(s, ZONE) for s in stamps]
    local_hour = np.array([t.hour + t.minute / 60 for t in local])
    weekend = np.array([t.weekday() >= 5 for t in local])

    n_days = day_index[-1] + 1
    season = 3.5 + 8.5 * np.cos(2 * np.pi * (days + 244 - 200) / 365.0)
    swing = _ar(rng, n_days, 0.8, 2.8)[day_index]
    cloud = np.clip(0.55 + _ar(rng, n_days, 0.6, 0.3), 0, 1)[day_index]
    clear = np.clip(1 - cloud + rng.normal(0, 0.05, n), 0, 1)
    diurnal = (1.5 + 2.5 * clear) * np.sin(2 * np.pi * (local_hour - 9) / 24)
    temperature = season + swing + diurnal + _ar(rng, n, 0.97, 0.15)
    wind = np.clip(3.5 * np.exp(_ar(rng, n, 0.995, 0.03)), 0, 25)

    height, azimuth = _sun(stamps + QUARTER / 2)
    up = np.maximum(height, 0.0)
    sunshine = clear * up
    air_mass = 1 / np.maximum(up, 0.05)
    beam = np.where(up > 0, 1000 * clear * np.exp(-0.25 * air_mass), 0.0)
    elevation_cos = np.sqrt(1 - np.minimum(1, up**2))
    facing = np.maximum(0, np.cos(azimuth - np.pi)) * elevation_cos
    diffuse = 80 * up * (1.5 - clear)
    solar_kw = WINDOWS_M2 * (beam * facing + 0.5 * diffuse) / 1000

    keep = np.exp(-QUARTER / 3600 / MASS_HOURS)
    mass = np.empty(n)
    mass[0] = temperature[0]
    for i in range(1, n):
        mass[i] = temperature[i] + (mass[i - 1] - temperature[i]) * keep

    fire = None
    fire_kw = np.zeros(n)
    if household:
        fire = np.zeros(n)
        floor, level, firing = 0.1, 0.1, -1
        daily = np.array([temperature[day_index == d].mean() for d in range(n_days)])
        start_hour = {
            d: 18.0 + rng.normal(0, 0.6)
            for d in range(n_days)
            if rng.random() < np.clip(0.25 + 0.06 * (4 - daily[d]), 0.1, 0.9)
        }
        for i in range(n):
            d = day_index[i]
            if d in start_hour and abs(local_hour[i] - start_hour[d]) < 0.125:
                firing = 6
            if firing > 0:
                level += (3.2 - level) * 0.4
                firing -= 1
            else:
                level = floor + (level - floor) * np.exp(-0.12 / 4)
            fire[i] = level + rng.normal(0, 0.02)
        fire_kw = FIRE_SHARE * np.maximum(0.0, fire - floor)

    weather = (
        UA_NOW * (BALANCE - temperature)
        + UA_MASS * (BALANCE - mass)
        + WIND_UA * wind * (INDOOR - temperature)
    )
    heat = np.maximum(0.0, weather - solar_kw - fire_kw)
    electricity = heat / cop(temperature)
    measured = electricity * (1 + rng.normal(0, 0.05, n)) + rng.normal(0, 0.03, n)
    if household:
        base = 0.35 + 0.25 * np.exp(-(((local_hour - 7.5) / 1.0) ** 2))
        base += np.where(weekend, 0.5, 0.35) * np.exp(-(((local_hour - 19) / 2) ** 2))
        measured = measured + base + rng.normal(0, 0.15, n)
    measured = np.maximum(0.0, measured)
    return House(
        stamps,
        temperature,
        sunshine,
        wind,
        heat,
        electricity,
        measured,
        fire,
        np.maximum(0.0, weather) / cop(temperature),
    )


class Lookup:
    """Perfect weather at any time."""

    def __init__(self, house: House, weather_cls: type) -> None:
        self._house = house
        self._weather = weather_cls

    def _index(self, at: datetime) -> int:
        i = int((at.timestamp() - self._house.stamps[0]) // QUARTER)
        return min(max(i, 0), len(self._house.stamps) - 1)

    def __call__(self, at: datetime) -> Any:
        i, house = self._index(at), self._house
        return self._weather(
            float(house.temperature[i]), float(house.sunshine[i]), float(house.wind[i])
        )

    def temperature(self, at: datetime) -> float | None:
        return float(self._house.temperature[self._index(at)])


def _rows(
    model: ModuleType, house: House, first: int, last: int, *, include_heat: bool
) -> list[Any]:
    rows = []
    for i in range(first, last):
        rows.append(
            model.Row(
                start=float(house.stamps[i]),
                kw=float(house.measured[i]),
                temperature=float(house.temperature[i]),
                sunshine=float(house.sunshine[i]),
                wind=float(house.wind[i]),
                fire=None if house.fire is None else float(house.fire[i]),
                heat=float(house.heat[i]) if include_heat else None,
            )
        )
    return rows


def run(root: Path, name: str, mode_name: str, seed: int) -> dict[str, Any]:
    sys.path.insert(0, str(root))
    try:
        from custom_components.boreas_forecast import model
        from custom_components.boreas_forecast.const import Mode, Weather

        household = mode_name == "household"
        include_heat = mode_name == "heat"
        house = simulate(seed, household)
        mode = Mode(mode_name)
        lookup = Lookup(house, Weather)
        profile = model.HeatingProfile(ZONE, mode, location=LOCATION)
        index = {float(s): i for i, s in enumerate(house.stamps)}
        learned_to = 0
        results: dict[str, Any] = {"house": name, "windows": {}}
        timing = 0.0
        summary = None
        for window, (first_day, count) in WINDOWS.items():
            errors = []
            for offset in range(count):
                day = first_day + timedelta(days=offset)
                now = datetime(day.year, day.month, day.day, tzinfo=ZONE).astimezone(
                    UTC
                )
                next_day = day + timedelta(days=1)
                end = datetime(
                    next_day.year, next_day.month, next_day.day, tzinfo=ZONE
                ).astimezone(UTC)
                upto = index[now.timestamp()]
                stop = index[end.timestamp()]
                for row in _rows(
                    model, house, learned_to, upto, include_heat=include_heat
                ):
                    profile.add(row)
                profile.prune(now)
                learned_to = upto
                fire = None if house.fire is None else float(house.fire[upto - 1])
                began = time.perf_counter()
                forecast = profile.forecast(now, end, lookup, fire, None, None)
                timing += time.perf_counter() - began
                summary = forecast.summary
                predicted = np.array(
                    [
                        forecast.power.get(datetime.fromtimestamp(s, UTC), np.nan)
                        for s in house.stamps[upto:stop]
                    ]
                )
                truth = house.electricity[upto:stop]
                errors.append((predicted, truth))
            predicted = np.concatenate([p for p, _ in errors])
            truth = np.concatenate([t for _, t in errors])
            missing = int(np.isnan(predicted).sum())
            known = ~np.isnan(predicted)
            daily = [
                abs(np.nansum(p) - t.sum()) / t.sum() * 100
                for p, t in errors
                if t.sum()
            ]
            hourly = None
            if not missing:
                hourly_error = (predicted - truth).reshape(-1, 4).mean(axis=1)
                hourly = float(np.abs(hourly_error).mean() * 1000)
            results["windows"][window] = {
                "quarter_mae_w": float(np.abs(predicted - truth)[known].mean() * 1000),
                "quarter_rmse_w": float(
                    np.sqrt(((predicted - truth)[known] ** 2).mean()) * 1000
                ),
                "hourly_mae_w": hourly,
                "bias_w": float((predicted - truth)[known].mean() * 1000),
                "daily_energy_error_pct": (
                    float(np.mean(daily)) if daily else float("nan")
                ),
                "mean_truth_w": float(truth.mean() * 1000),
                "missing_quarters": missing,
            }
        assert summary is not None
        stamp = house.stamps[learned_to - 1]
        heating = house.temperature[:learned_to] < BALANCE
        weights = 2 ** ((house.stamps[:learned_to] - stamp) / (180 * 86400.0))
        degrees = (BALANCE - house.temperature[:learned_to]) * heating
        weather_target = (
            house.weather_kw[:learned_to] * cop(house.temperature[:learned_to])
            if include_heat
            else house.weather_kw[:learned_to]
        )
        true_w_per_k = (
            1000
            * (weights * weather_target * heating).sum()
            / (weights * degrees).sum()
        )
        thermal = summary.thermal
        results["learned"] = {
            "balance": thermal.balance,
            "delay": thermal.delay,
            "learned": thermal.learned,
            "w_per_k": summary.w_per_k,
            "immediate_w_per_k": summary.immediate_w_per_k,
            "delayed_w_per_k": summary.delayed_w_per_k,
            "wind_w_per_k": summary.wind_w_per_k,
            "cold_w_per_k": summary.cold_w_per_k,
            "w_per_k_error": summary.w_per_k_error,
            "w_per_k_learned": summary.w_per_k_learned,
        }
        results["truth"] = {
            "balance": BALANCE,
            "delay": MASS_HOURS,
            "w_per_k": float(true_w_per_k),
        }
        results["forecast_seconds"] = timing
        return results
    finally:
        if str(root) in sys.path:
            sys.path.remove(str(root))
        for loaded in [m for m in sys.modules if m.startswith("custom_components")]:
            del sys.modules[loaded]


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def _print(results: list[dict[str, Any]]) -> None:
    for result in results:
        print(
            f"\n== {result['house']}  ({result['forecast_seconds']:.1f} s forecasting)"
        )
        for window, metrics in result["windows"].items():
            hourly_mae = (
                float("nan")
                if metrics["hourly_mae_w"] is None
                else metrics["hourly_mae_w"]
            )
            print(
                f"  {window:<22} quarter MAE {metrics['quarter_mae_w']:6.1f} W"
                f"  RMSE {metrics['quarter_rmse_w']:6.1f} W"
                f"  hourly MAE {hourly_mae:6.1f} W"
                f"  bias {metrics['bias_w']:+6.1f} W"
                f"  daily energy {metrics['daily_energy_error_pct']:5.1f} %"
                f"  (mean {metrics['mean_truth_w']:.0f} W,"
                f" missing {metrics['missing_quarters']})"
            )
        learned, truth = result["learned"], result["truth"]
        print(
            f"  learned balance {learned['balance']} (true {truth['balance']}),"
            f" delay {learned['delay']} h (true {truth['delay']:.0f} h)"
        )
        print(
            f"  W/K total {_fmt(learned['w_per_k'])} (true {truth['w_per_k']:.1f}):"
            f" immediate {_fmt(learned['immediate_w_per_k'])},"
            f" delayed {_fmt(learned['delayed_w_per_k'])},"
            f" wind {_fmt(learned['wind_w_per_k'])},"
            f" cold {_fmt(learned['cold_w_per_k'])};"
            f" error {_fmt(learned['w_per_k_error'])},"
            f" learned {learned['w_per_k_learned']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    parser.add_argument("--json", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    results = [
        run(args.root.resolve(), "heat pump (electricity)", "electricity", args.seed),
        run(args.root.resolve(), "heat pump (heat output)", "heat", args.seed),
        run(args.root.resolve(), "household + fireplace", "household", args.seed + 1),
    ]
    _print(results)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
