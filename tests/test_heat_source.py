"""Test how burns of an external heat source and their heating reductions are learned."""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime

import pytest

from custom_components.boreas_forecast.const import QUARTER
from custom_components.boreas_forecast.heat_source import (
    HeatGroup,
    HeatHistory,
    HeatRow,
    fit_heat,
    heat_features,
    heating_reduction,
    predict_burn,
)

STEP = QUARTER.total_seconds()
MONDAY = datetime(2026, 12, 7, 6, tzinfo=UTC)
GROUP: HeatGroup = (0, True, None, None)
BURN = (0, 0, 1, 3, 6, 3, 1, 0, 0, 0)


def history_of(heat: Sequence[float]) -> HeatHistory:
    return {i * STEP: float(kw) for i, kw in enumerate(heat)}


def rows_of(
    heat: Sequence[float],
    effect: tuple[float, float],
    base: Callable[[int], float] = lambda _: 4,
    group: Callable[[int], HeatGroup] = lambda _: GROUP,
) -> list[HeatRow]:
    return [
        (
            i * STEP,
            group(i),
            1.0,
            base(i) + effect[0] * heat[i] + effect[1] * (heat[i - 1] + heat[i - 2]) / 2,
        )
        for i in range(2, len(heat))
    ]


def test_heat_features_need_the_two_preceding_quarters() -> None:
    history = history_of((1, 3, 6))
    assert heat_features(history, 2 * STEP) == (6, 2)
    assert heat_features(history, STEP) is None
    assert heat_features(history, 3 * STEP) is None
    del history[0]
    assert heat_features(history, 2 * STEP) is None


@pytest.mark.parametrize(
    ("effect", "expected"),
    [
        ((-0.5, -0.2), (0.493, 0.199)),
        # Heat that adds heating teaches no reduction for that input.
        ((0.5, -0.4), (0, 0.199)),
        ((-0.3, 0.6), (0.108, 0)),
        ((0.5, 0.2), (0, 0)),
    ],
)
def test_heat_fit_learns_only_heating_reductions(effect, expected) -> None:
    heat = BURN * 8
    assert fit_heat(history_of(heat), rows_of(heat, effect)) == pytest.approx(
        expected, abs=1e-3
    )


@pytest.mark.parametrize(
    ("heat", "learns"),
    [
        pytest.param((*BURN * 2, 0, 0, 0, 0), False, id="two-fires"),
        pytest.param(BURN * 3, False, id="seven-idle-quarters"),
        pytest.param((*BURN * 3, 0), True, id="three-fires-eight-idle-quarters"),
    ],
)
def test_heat_fit_needs_three_fires_and_eight_active_and_idle_quarters(
    heat, learns
) -> None:
    expected = pytest.approx((0.49, 0.2), abs=0.02) if learns else (0, 0)
    assert fit_heat(history_of(heat), rows_of(heat, (-0.5, -0.2))) == expected


def test_heat_fit_compares_active_and_idle_quarters_in_the_same_context() -> None:
    # Fires burn every other day; the days without one use more for another reason.
    heat = (*BURN, *(0,) * 10) * 4

    def fire_day(i: int) -> int:
        return i // len(BURN) % 2

    rows = rows_of(heat, (0, 0), base=lambda i: 4 + 2 * fire_day(i))
    assert max(fit_heat(history_of(heat), rows)) > 0.1
    in_context = rows_of(
        heat,
        (0, 0),
        base=lambda i: 4 + 2 * fire_day(i),
        group=lambda i: (fire_day(i), True, None, None),
    )
    assert fit_heat(history_of(heat), in_context) == (0, 0)


def test_burn_continuation_stops_at_a_gap_and_excludes_the_current_burn():
    now = MONDAY.timestamp()
    current_burn = {now - 900 * i: power for i, power in enumerate((1, 6, 3, 1), 1)}
    assert predict_burn(current_burn, now, 3, 192) == []
    old = now - 86400
    earlier_burn = {old: 0, old + 900: 1, old + 1800: 3, old + 2700: 6, old + 4500: 2}
    assert predict_burn({**earlier_burn, **current_burn}, now, 3, 192) == []
    earlier_burn[old + 5400] = 0
    assert predict_burn({**earlier_burn, **current_burn}, now, 3, 192) == [6]


def test_burn_continuation_takes_the_median_of_earlier_burns() -> None:
    now = MONDAY.timestamp()
    history: HeatHistory = {}
    for days_ago, (peak, tail) in zip((3, 2, 1), ((6, 2), (4, 2), (5, 1)), strict=True):
        start = now - days_ago * 86400
        for i, power in enumerate((0, 1, 3, peak, tail, 0)):
            history[start + i * STEP] = power
    history[now - STEP] = 1
    assert predict_burn(history, now, 3, 3) == [5, 2, 0]


def test_heating_reduction_starts_with_the_current_quarter_and_cools_down():
    now = MONDAY.timestamp()
    history = {now - STEP: 2.0}
    # The forecast starts with the current output.
    assert heating_reduction(history, now, [4, 2], (0.5, 0.25), 4) == {
        now: 0.5 * 4 + 0.25 * (0 + 2) / 2,
        now + STEP: 0.5 * 2 + 0.25 * (2 + 4) / 2,
        now + 2 * STEP: 0.25 * (4 + 2) / 2,
        now + 3 * STEP: 0.25 * (2 + 0) / 2,
    }
    assert heating_reduction(history, now, [4, 2], (0.5, 0.25), 1) == {
        now: 2.25,
        now + STEP: 1.75,
    }
    # Unobserved earlier quarters count as idle.
    assert heating_reduction({}, now, [4], (0, 0.5), 4) == {
        now: 0,
        now + STEP: 1,
        now + 2 * STEP: 1,
    }
    for forecast, response, steps in (
        ([], (0.5, 0.25), 4),
        ([4, 2], (0, 0), 4),
        ([4, 2], (0.5, 0.25), -1),
    ):
        assert heating_reduction(history, now, forecast, response, steps) == {}
