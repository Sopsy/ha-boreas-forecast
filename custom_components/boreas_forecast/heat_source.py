"""Learn how a fireplace or other external heat source reduces heating."""

from collections import defaultdict
from statistics import median

import numpy as np

from .const import QUARTER

_STEP = QUARTER.total_seconds()

# Thermal kW by quarter start, oldest first, up to the current quarter.
type HeatHistory = dict[float, float]
type HeatFeatures = tuple[float, float]
type HeatGroup = tuple[int, bool, int | None, int | None]
type HeatRow = tuple[float, HeatGroup, float, float]


def heat_features(history: HeatHistory, stamp: float) -> HeatFeatures | None:
    """Use current heat and the average of the two preceding quarters."""
    if (
        (current := history.get(stamp)) is not None
        and (previous := history.get(stamp - _STEP)) is not None
        and (prior := history.get(stamp - 2 * _STEP)) is not None
    ):
        return current, (previous + prior) / 2
    return None


def fit_heat(history: HeatHistory, rows: list[HeatRow]) -> HeatFeatures:
    """Fit only heating reductions, comparing active and idle readings in context."""
    if sum(kw > 0 and history.get(at - _STEP) == 0 for at, kw in history.items()) < 3:
        return 0.0, 0.0

    groups: dict[HeatGroup, list[tuple[float, float, float, float]]] = defaultdict(list)
    for stamp, group, weight, heating in rows:
        if (features := heat_features(history, stamp)) is not None:
            groups[group].append((weight, heating, *features))

    design, targets = [], []
    active = idle = 0
    for rows_in_group in groups.values():
        data = np.asarray(rows_in_group, dtype=np.float64)
        weights, heating = data[:, :2].T
        inputs = data[:, 2:]
        on = int(np.count_nonzero(inputs.any(axis=1)))
        off = len(data) - on
        if not on or not off:
            continue
        active += on
        idle += off
        scale = np.sqrt(weights)
        design.append(
            (inputs - np.average(inputs, axis=0, weights=weights)) * scale[:, None]
        )
        targets.append((np.average(heating, weights=weights) - heating) * scale)

    if min(active, idle) < 8:
        return 0.0, 0.0
    # Least squares with ridge rows 2·I and zero targets, limited to reductions.
    inputs = np.vstack(design)
    gram = inputs.T @ inputs + 4 * np.eye(2)
    moment = inputs.T @ np.concatenate(targets)
    fit = np.linalg.solve(gram, moment)
    if fit.min() < 0:
        # The optimum then keeps the one input that reduces the error the most.
        single = np.maximum(moment, 0) / np.diag(gram)
        fit = np.where(np.arange(2) == np.argmax(single * moment), single, 0.0)
    direct, delayed = fit
    return float(direct), float(delayed)


def predict_burn(
    history: HeatHistory, stamp: float, current: float, steps: int
) -> list[float]:
    """Follow similar points in earlier burns up to the requested horizon.

    In each earlier burn, the quarter closest to now in output and in its
    change from the quarter before is the match, if it is within the
    tolerance. Only burns that ended before the latest idle reading count,
    so the burn under way never matches itself. The five closest matches
    are continued, and their median is the forecast while more than half of
    them have data; a burn that went idle continues at zero.
    """
    previous = history.get(stamp - _STEP)
    if not current or previous is None or steps <= 0:
        return []

    slope = current - previous
    tolerance = max(0.5, current / 2)
    matches: list[tuple[float, float]] = []
    # Only observed idle separates the current burn from older readings.
    earlier: int | None = None
    best: tuple[float, float] | None = None
    for at, kw in history.items():
        prior = history.get(at - _STEP)
        following = history.get(at + _STEP)
        if kw and prior is not None and following is not None:
            distance = abs(current - kw) + abs(slope - (kw - prior))
            if distance <= tolerance and (best is None or distance < best[0]):
                best = distance, at
        if best is not None and not following:
            matches.append(best)
            best = None
        if not kw:
            earlier = len(matches)
    if earlier is None:
        return []

    curves = []
    for _, at in sorted(matches[:earlier])[:5]:
        continuation = []
        for step in range(1, steps + 1):
            power = history.get(at + step * _STEP)
            if power is None:
                break
            if power == 0:
                continuation.extend([0.0] * (steps + 1 - step))
                break
            continuation.append(power)
        curves.append(continuation)

    result = []
    for step in range(steps):
        powers = [curve[step] for curve in curves if step < len(curve)]
        if len(powers) * 2 <= len(curves):
            break
        result.append(median(powers))
    return result


def heating_reduction(
    history: HeatHistory,
    stamp: float,
    forecast: list[float],
    response: HeatFeatures,
    steps: int,
) -> dict[float, float]:
    """Apply the learned response from the current quarter, including the cooldown.

    The forecast starts with the current quarter; unobserved earlier quarters
    count as idle.
    """
    if not forecast or not any(response) or steps < 0:
        return {}
    direct, delayed = response
    curve = [
        history.get(stamp - 2 * _STEP, 0.0),
        history.get(stamp - _STEP, 0.0),
        *forecast,
        0.0,
        0.0,
    ]
    return {
        stamp + i * _STEP: direct * curve[i + 2]
        + delayed * (curve[i] + curve[i + 1]) / 2
        for i in range(min(steps + 1, len(forecast) + 2))
    }
