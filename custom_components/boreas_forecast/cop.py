"""Heat pump COP curve learning by outdoor temperature."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isnan, nan

import numpy as np
from numpy.typing import NDArray

from .const import DAY_SECONDS
from .helpers import Array, recency

# Heating below this many kW stood idle.
_IDLE = 0.05
_COP_BAND = 2.0
_COP_HOURS = 8
# Recent hours count most, so the COP follows changes such as a new heat curve.
# Within a band only: bands without recent hours keep their older ones.
_COP_HALF_LIFE = 7 * DAY_SECONDS
# Hours of data the line through all bands is worth in each band, so a band
# follows its own hours from the first one.
_COP_PRIOR = 1.0

type InversePrior = tuple[float, float | None]


@dataclass(frozen=True, slots=True)
class CopCurve:
    """Learned heat pump COP by outdoor temperature."""

    points: tuple[tuple[float, float], ...]
    # COP lost per kelvin below the coldest band.
    slope: float
    # The points' temperatures and COPs, to interpolate between.
    _temps: Array = field(init=False, repr=False, compare=False)
    _cops: Array = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        temps, cops = np.array(self.points, dtype=np.float64).reshape(-1, 2).T
        object.__setattr__(self, "_temps", temps)
        object.__setattr__(self, "_cops", cops)

    def at(self, temperature: float) -> float:
        """Interpolate between bands, extend into the cold, and never go below 1.

        Unknown where the temperature is.
        """
        if isnan(temperature):
            return nan
        temps, cops = self._temps, self._cops
        if temperature <= temps[0]:
            cop = float(cops[0]) - self.slope * (float(temps[0]) - temperature)
        else:
            cop = float(np.interp(temperature, temps, cops))
        return max(1.0, cop)

    def at_array(self, temperatures: Array) -> Array:
        """Vectorized COP lookup matching at() for each element."""
        temps, cops = self._temps, self._cops
        cold = float(cops[0]) - self.slope * (float(temps[0]) - temperatures)
        interp = np.interp(temperatures, temps, cops)
        values = np.where(temperatures <= temps[0], cold, interp)
        return np.where(np.isnan(temperatures), np.nan, np.maximum(1.0, values))


def _eff_size(weights: Array) -> float:
    total = float(weights.sum())
    return total * total / float(weights @ weights)


def _inverse_cops(
    space: Array,
    water: Array,
    electricity: Array,
    weights: Array,
    prior: InversePrior | None = None,
) -> tuple[float | None, float | None]:
    """Electricity per kW of space heating and hot water in these hours.

    Uses weighted least squares, as electricity is the sum of the two outputs
    divided by their COPs. With a prior, both are pulled towards it with the
    weight of _COP_PRIOR hours, scaled by each component's effective sample
    size so old hours do not dilute recent ones.
    """
    total_weight = float(weights.sum())
    n_eff = _eff_size(weights)
    weights = weights * (n_eff / total_weight)
    used = float(weights @ electricity)
    if not water.any():
        heat = float(weights @ space)
        if prior is None:
            return used / heat, None
        strength = _COP_PRIOR * heat / n_eff
        return (used + strength * prior[0]) / (heat + strength), prior[1]
    if not space.any():
        water_heat = float(weights @ water)
        if prior is None:
            return None, used / water_heat
        if prior[1] is None:
            return prior[0], used / water_heat
        strength = _COP_PRIOR * water_heat / n_eff
        return prior[0], (used + strength * prior[1]) / (water_heat + strength)
    ratio = used / float(weights @ (space + water))
    target = np.array(
        [ratio, ratio]
        if prior is None
        else [prior[0], ratio if prior[1] is None else prior[1]]
    )
    inputs = np.column_stack([space, water])
    gram = inputs.T @ (inputs * weights[:, None])
    eff = np.array([_eff_size(weights[space > 0]), _eff_size(weights[water > 0])])
    strengths = np.maximum(_COP_PRIOR * np.diag(gram) / eff, np.finfo(np.float64).tiny)
    space_inverse, water_inverse = np.linalg.solve(
        gram + np.diag(strengths),
        inputs.T @ (weights * electricity) + strengths * target,
    )
    return float(space_inverse), float(water_inverse)


def _plausible(inverse: float) -> bool:
    # A ratio no heat pump reaches says more about the meters.
    return 1 / 8 <= inverse <= 1 / 0.8


def _cop_line(
    points: Sequence[tuple[float, float, float]],
) -> tuple[float, float] | None:
    """COP at 0 °C and its rise per kelvin, through the COPs of the bands."""
    if not points:
        return None
    temps, cops, weights = np.asarray(points, dtype=np.float64).T
    total = float(weights.sum())
    mean_t = float(weights @ temps) / total
    mean_c = float(weights @ cops) / total
    dt = temps - mean_t
    var_t = float(weights @ (dt * dt))
    if var_t > 0:
        slope = float(weights @ (dt * (cops - mean_c))) / var_t
        # A heat pump's COP never rises in the cold.
        if slope >= 0:
            return mean_c - slope * mean_t, slope
    return mean_c, 0.0


def _inverse_at(line: tuple[float, float], temperature: float) -> float:
    intercept, slope = line
    # Resistive backup keeps a system's COP at 1 or more.
    return 1 / min(8.0, max(1.0, intercept + slope * temperature))


def _heat_output(heat: Array, water: Array) -> tuple[NDArray[np.bool_], Array]:
    """Rows whose hot water the meter covers, and their heat output with it.

    Once any row has hot water, the meter covers it, and rows without a
    reading may hide its electricity.
    """
    with_water = np.isfinite(water)
    return with_water | ~with_water.any(), heat + np.where(with_water, water, 0.0)


def _cop_curves(
    starts: Array,
    temperature: Array,
    electricity: Array,
    space: Array,
    raw_water: Array,
    stamp: float,
) -> tuple[CopCurve | None, CopCurve | None]:
    """Space heating and hot water COP by outdoor temperature.

    Each 2 K band of outdoor temperature has a COP from its first hour on,
    pulled towards the line through all bands until its own hours outweigh
    it. So the curve follows new temperatures and recent changes, such as a
    new heat curve, at once, and the line's slope extends it into the cold.
    """
    covered, output = _heat_output(space, raw_water)
    water = np.where(np.isfinite(raw_water), raw_water, 0.0)
    use = (
        np.isfinite(temperature)
        & np.isfinite(electricity)
        & np.isfinite(space)
        & (electricity >= _IDLE)
        & (space >= 0)
        & (water >= 0)
        & (output > 0)
        & covered
    )
    if np.count_nonzero(use) < _COP_HOURS:
        return None, None
    temperature = temperature[use]
    electricity = electricity[use]
    space, water = space[use], water[use]
    weights = recency(starts[use], stamp, _COP_HALF_LIFE)
    # Sort once by 2 K band so each band is a contiguous O(1) slice.
    bands = np.floor(temperature / _COP_BAND)
    order = np.argsort(bands, kind="stable")
    bands = bands[order]
    temperature, electricity = temperature[order], electricity[order]
    space, water, weights = space[order], water[order], weights[order]
    splits = np.flatnonzero(np.diff(bands)) + 1
    edges = np.concatenate(([0], splits, [len(bands)]))
    slices = [slice(int(edges[i]), int(edges[i + 1])) for i in range(len(edges) - 1)]
    # Each band's COP applies at the mean temperature of its hours.
    middles = [float(np.average(temperature[s], weights=weights[s])) for s in slices]

    def inverses(
        part: slice, prior: InversePrior | None = None
    ) -> tuple[float | None, float | None]:
        return _inverse_cops(
            space[part], water[part], electricity[part], weights[part], prior
        )

    own = [inverses(s) for s in slices]
    overall = inverses(slice(None))
    lines: list[tuple[float, float] | None] = []
    for which, active in enumerate((space > 0, water > 0)):
        known: list[tuple[float, float, float]] = []
        for s, middle, band in zip(slices, middles, own, strict=True):
            if (inverse := band[which]) is not None and _plausible(inverse):
                band_weights = weights[s][active[s]]
                known.append((middle, 1 / inverse, _eff_size(band_weights)))
        line = _cop_line(known)
        if line is None and (inverse := overall[which]) is not None:
            line = (1 / inverse, 0.0) if _plausible(inverse) else None
        lines.append(line)
    space_line, water_line = lines
    if space_line is None:
        return None, None
    points: tuple[list[tuple[float, float]], list[tuple[float, float]]] = ([], [])
    for s, middle in zip(slices, middles, strict=True):
        prior = (
            _inverse_at(space_line, middle),
            None if water_line is None else _inverse_at(water_line, middle),
        )
        shrunk_space, shrunk_water = inverses(s, prior)
        if space[s].any() and shrunk_space is not None and _plausible(shrunk_space):
            points[0].append((middle, 1 / shrunk_space))
        if water[s].any() and shrunk_water is not None and _plausible(shrunk_water):
            points[1].append((middle, 1 / shrunk_water))
    if not points[0]:
        return None, None
    water_curve = None
    if water_line is not None and points[1]:
        water_curve = CopCurve(tuple(points[1]), water_line[1])
    return CopCurve(tuple(points[0]), space_line[1]), water_curve
