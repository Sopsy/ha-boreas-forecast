"""Within-group sign-constrained ridge regression and thermal lag search."""

from collections.abc import Callable, Mapping, Sequence
from math import inf, isfinite, sqrt

import numpy as np
from numpy.typing import NDArray

from .helpers import Array
from .solar import (
    SOLAR_ELEVATIONS,
    SOLAR_FACADES,
    SOLAR_SURFACES,
    SunPosition,
    _windows,
)

# Column indices of Row arrays used by the regression problem.
_TEMPERATURE, _SUNSHINE, _WIND, _FIRE = 2, 3, 4, 5

DEFAULT_BALANCE = 18.0
_COOLING_START = 22.0
# A new balance point and delay must explain the history this much better.
_THERMAL_MARGIN = 0.01
# Choices this close are ties the history cannot settle; the one nearest the
# default wins.
_THERMAL_TIE = 0.001
# Squared errors below this share of the target's own are rounding, and tie.
_EXACT = 1e-9

_WINDOW = 7
_WINDOWS = range(_WINDOW, _WINDOW + len(SOLAR_FACADES) * len(SOLAR_ELEVATIONS))
_STORES = slice(_WINDOWS.stop, _WINDOWS.stop + len(SOLAR_SURFACES))
_FIRE_NOW = _STORES.stop
_FIRE_LATER = _FIRE_NOW + 1

# Features: immediate and delayed heating, cooling, sunshine while heating and
# while cooling, wind while heating, the falling COP of a heat pump in the cold,
# sunshine through windows while heating by facade and sun elevation, sun heat
# released later through the roof and walls while heating, and external heat
# at once and later while heating.
# Immediate heating is barely shrunk, so the terms that resemble it only take
# what it cannot explain.
_RIDGE = np.array(
    [
        0.01,
        8.0,
        8.0,
        4.0,
        4.0,
        4.0,
        8.0,
        *[0.1] * len(_WINDOWS),
        *[0.1] * len(SOLAR_SURFACES),
        0.1,
        0.1,
    ]
)
_HEATING, _DELAYED, _COOLING, _SUN_HEATING, _SUN_COOLING, _WIND_TERM, _COLD = range(7)
# Each facade's gains are also pulled towards those at the neighbouring
# elevations, so elevations the history lacks follow the nearest it has.
_SMOOTHING = 1.0
# Tens of kelvins below the balance point where the falling COP starts to show.
# Starting it nearer lets the curve blur where heating starts, and further
# leaves too little of the curve to learn.
_COLD_START = 1.0
# Colder or windier weather never reduces heating, hotter or sunnier weather
# above the cooling threshold never reduces cooling, and sun through windows,
# sun heat the roof and walls release, and external heat never add to heating.
# Sunshine on the ground while heating may, where sunny weather is colder.
_NON_NEGATIVE = (
    _HEATING,
    _DELAYED,
    _COOLING,
    _SUN_COOLING,
    _WIND_TERM,
    _COLD,
)
_SUN_TERMS = (*_WINDOWS, *range(_STORES.start, _STORES.stop))
_NON_POSITIVE = (*_SUN_TERMS, _FIRE_NOW, _FIRE_LATER)
# What the sun saves while heating: on the ground, through windows, and later
# through the roof and walls.
_SOLAR = [_SUN_HEATING, *_SUN_TERMS]
_FIRE_TERMS = [_FIRE_NOW, _FIRE_LATER]

_SUN_SCALE = 0.3
# Solar gain offsets heating fully once it is 3 K below the balance point.
_SUN_GATE = 0.3
_WIND_SCALE = 5.0


def _gate(temperature: Array, balance: float) -> Array:
    """How much of a heat gain offsets heating: all of it once it is needed."""
    return np.minimum(1, np.maximum(0, balance - temperature) / 10 / _SUN_GATE)


def _delayed(smooth: Array, balance: float) -> Array:
    return np.maximum(0, balance - smooth) / 10


def _cold(heating: Array) -> Array:
    """Extra electricity as the COP falls, from _COLD_START below the balance point.

    Heating just below the balance point stays a straight line, so the kink
    where heating starts still places the balance point.
    """
    return heating * np.maximum(0, heating - _COLD_START)


def _cold_beyond(seen: float | Array, heating: Array) -> Array:
    """The cold feature continued along its tangent beyond the heating seen."""
    slope = np.where(seen > _COLD_START, 2 * seen - _COLD_START, 0.0)
    return _cold(np.asarray(seen, dtype=np.float64)) + slope * (heating - seen)


def _design(
    temperature: Array,
    smooth: Array,
    sunshine: Array,
    wind: Array,
    windows: Array,
    balance: float,
    delayed: bool,
    curved: bool,
    stored: Array | None = None,
    fire: Array | None = None,
    fire_later: Array | None = None,
    bounds: tuple[float, float] | None = None,
) -> Array:
    """Features in the order of _RIDGE, NaN where sunshine or wind is unknown.

    Windows is the sunshine on the walls from _windows, and stored the sun
    heat the roof and walls release, from _released. Fire is the external
    heat reading above a cold heater's, NaN where unknown, and fire later
    the part of it that lags, from _lagging. When bounds=(low, high) is
    given for forecasting, cooling clamps above high and the falling COP
    continues along its tangent below low.
    """
    heating = np.maximum(0, balance - temperature) / 10
    cool_temp = temperature if bounds is None else np.minimum(temperature, bounds[1])
    cooling = np.maximum(0, cool_temp - _COOLING_START) / 10
    shine = sunshine / _SUN_SCALE
    gate = np.minimum(1.0, heating / _SUN_GATE)
    zeros = np.zeros_like(heating)
    if curved:
        cold = _cold(heating)
        if bounds is not None and (colder := temperature < bounds[0]).any():
            seen = max(0.0, balance - bounds[0]) / 10
            cold[colder] = _cold_beyond(seen, heating[colder])
    else:
        cold = zeros
    return np.column_stack(
        [
            heating,
            _delayed(smooth, balance) if delayed else zeros,
            cooling,
            shine * gate,
            shine * np.minimum(1, cooling / _SUN_GATE),
            heating * wind / _WIND_SCALE,
            cold,
            windows / _SUN_SCALE * gate[:, None],
            np.zeros((len(temperature), len(SOLAR_SURFACES)))
            if stored is None
            else stored / _SUN_SCALE * gate[:, None],
            zeros if fire is None else fire * gate,
            zeros if fire_later is None else fire_later * gate,
        ]
    )


class _Groups:
    """Weighted means within groups, vectorized over contiguous sorted groups.

    When constructed with already-sorted group labels (as `_Problem` does),
    centering an entire 2D block is a single `np.add.reduceat` pass without
    per-column Python loops or scatter/gather `bincount`s.
    """

    def __init__(self, groups: NDArray[np.int64], weights: Array) -> None:
        self._n = len(groups)
        self._sorted = self._n <= 1 or bool((groups[1:] >= groups[:-1]).all())
        if self._sorted:
            self._order: NDArray[np.intp] | None = None
            self._inv_order: NDArray[np.intp] | None = None
            sorted_groups = groups
            sorted_weights = weights
        else:
            order = np.argsort(groups, kind="stable")
            inv_order = np.empty(self._n, dtype=np.intp)
            inv_order[order] = np.arange(self._n)
            self._order = order
            self._inv_order = inv_order
            sorted_groups = groups[order]
            sorted_weights = weights[order]
        self.weights = sorted_weights
        self._scale = np.sqrt(sorted_weights)
        if self._n:
            change = np.flatnonzero(np.diff(sorted_groups)) + 1
            self._splits: NDArray[np.intp] = np.concatenate(([0], change))
            self._counts: NDArray[np.intp] = np.diff(np.append(self._splits, self._n))
            totals = np.add.reduceat(sorted_weights, self._splits)
            self._inv_totals = np.divide(
                1.0, totals, out=np.zeros_like(totals), where=totals > 0
            )
            # Singleton groups have zero within-group variation; zero them
            # explicitly so (w * x) * (1 / w) rounding never creates ~1e-16 noise.
            self._scale_multi = np.where(
                np.repeat(self._counts > 1, self._counts), self._scale, 0.0
            )
            self._group_idx = np.repeat(
                np.arange(len(self._splits), dtype=np.intp), self._counts
            )
        else:
            self._splits = np.empty(0, dtype=np.intp)
            self._counts = np.empty(0, dtype=np.intp)
            self._inv_totals = np.empty(0, dtype=np.float64)
            self._scale_multi = np.empty(0, dtype=np.float64)
            self._group_idx = np.empty(0, dtype=np.intp)
        total_weight = float(sorted_weights.sum())
        self._sqrt_weight = sqrt(total_weight)
        self._inv_sqrt_weight = (
            1.0 / self._sqrt_weight if self._sqrt_weight > 0 else 0.0
        )
        # Cache (weighed, inv_totals, scale_multi, total_w) per finiteness mask.
        self._mask_cache: dict[bytes, tuple[Array, Array, Array, float]] = {}

    def mask_stats(
        self, known: NDArray[np.bool_]
    ) -> tuple[Array, Array, Array, float] | None:
        """Precomputed group stats for a finiteness mask, or None when all finite."""
        if bool(known.all()):
            return None
        return self._mask_stats(known)

    def _mask_stats(
        self, known: NDArray[np.bool_]
    ) -> tuple[Array, Array, Array, float]:
        key = known.tobytes()
        if (cached := self._mask_cache.get(key)) is not None:
            return cached
        weighed = np.where(known, self.weights, 0.0)
        totals = np.add.reduceat(weighed, self._splits)
        inv_totals = np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 0)
        known_counts = np.add.reduceat(known.astype(np.int64), self._splits)
        scale_multi = np.where(
            known & (known_counts > 1)[self._group_idx], self._scale, 0.0
        )
        stats = (weighed, inv_totals, scale_multi, float(weighed.sum()))
        self._mask_cache[key] = stats
        return stats

    def center_sorted(
        self,
        values: Array,
        known: NDArray[np.bool_] | None = None,
        stats: tuple[Array, Array, Array, float] | None = None,
    ) -> Array:
        """Center already-sorted 1D or 2D values with an optional known mask."""
        if not self._n or (values.ndim == 2 and not values.shape[1]):
            return np.zeros_like(values)
        if stats is None:
            if values.ndim == 1:
                means: Array = (
                    np.add.reduceat(self.weights * values, self._splits)
                    * self._inv_totals
                )
                return (values - means[self._group_idx]) * self._scale_multi
            means = (
                np.add.reduceat(values * self.weights[:, None], self._splits, axis=0)
                * self._inv_totals[:, None]
            )
            return (values - means[self._group_idx]) * self._scale_multi[:, None]
        assert known is not None
        weighed, inv_totals, scale_multi, _ = stats
        if values.ndim == 1:
            clean = np.where(known, values, 0.0)
            means = np.add.reduceat(weighed * clean, self._splits) * inv_totals
            return (clean - means[self._group_idx]) * scale_multi
        clean = np.where(known[:, None], values, 0.0)
        means = (
            np.add.reduceat(clean * weighed[:, None], self._splits, axis=0)
            * inv_totals[:, None]
        )
        return (clean - means[self._group_idx]) * scale_multi[:, None]

    def level_sorted(
        self,
        values: Array,
        known: NDArray[np.bool_] | None = None,
        stats: tuple[Array, Array, Array, float] | None = None,
    ) -> float:
        """Weighted mean of already-sorted 1D values with an optional known mask."""
        if not self._n:
            return 0.0
        if stats is None:
            return float(self.weights @ values) * self._inv_sqrt_weight
        assert known is not None
        weighed, _, _, total = stats
        if not total > 0.0:
            return 0.0
        return float(weighed @ np.where(known, values, 0.0)) / total * self._sqrt_weight

    def levels_sorted(
        self,
        columns: Array,
        known: NDArray[np.bool_] | None = None,
        stats: tuple[Array, Array, Array, float] | None = None,
    ) -> Array:
        """Weighted mean of already-sorted 2D columns with an optional known mask."""
        if not self._n or not columns.shape[1]:
            return np.zeros(columns.shape[1])
        if stats is None:
            return (self.weights @ columns) * self._inv_sqrt_weight
        assert known is not None
        weighed, _, _, total = stats
        if not total > 0.0:
            return np.zeros(columns.shape[1])
        return (
            (weighed @ np.where(known[:, None], columns, 0.0))
            / total
            * self._sqrt_weight
        )

    def _center_1d_sorted(self, values: Array) -> Array:
        known = np.isfinite(values)
        return self.center_sorted(values, known, self.mask_stats(known))

    def _center_2d_sorted(self, values: Array) -> Array:
        if not values.shape[1]:
            return np.zeros_like(values)
        finite = np.isfinite(values)
        if finite.all():
            return self.center_sorted(values)
        if bool(np.all(finite == finite[:, :1])):
            known = finite[:, 0]
            return self.center_sorted(values, known, self._mask_stats(known))
        out = np.zeros_like(values)
        for col in np.flatnonzero(np.any(values, axis=0, where=finite)):
            out[:, col] = self._center_1d_sorted(values[:, col])
        return out

    def centered(self, values: Array) -> Array:
        """Scaled changes from the group means, zero where unknown, per column."""
        if not self._n:
            return np.zeros_like(values)
        if self._order is not None:
            sorted_vals = values[self._order]
            result = (
                self._center_1d_sorted(sorted_vals)
                if values.ndim == 1
                else self._center_2d_sorted(sorted_vals)
            )
            assert self._inv_order is not None
            return result[self._inv_order]
        if values.ndim == 1:
            return self._center_1d_sorted(values)
        return self._center_2d_sorted(values)

    def _level_sorted(self, values: Array) -> float:
        if np.isfinite(values).all():
            return float(self.weights @ values) * self._inv_sqrt_weight
        known = np.isfinite(values)
        weighed, _, _, total = self._mask_stats(known)
        if not total > 0.0:
            return 0.0
        return float(weighed @ np.where(known, values, 0.0)) / total * self._sqrt_weight

    def level(self, values: Array) -> float:
        """The weighted mean of the known values, as if over all weights."""
        if not self._n:
            return 0.0
        if self._order is not None:
            values = values[self._order]
        return self._level_sorted(values)

    def levels(self, columns: Array) -> Array:
        """Vectorized level() for every column of a 2D array."""
        if not self._n or not columns.shape[1]:
            return np.zeros(columns.shape[1])
        if self._order is not None:
            columns = columns[self._order]
        finite = np.isfinite(columns)
        if finite.all():
            return (self.weights @ columns) * self._inv_sqrt_weight
        if bool(np.all(finite == finite[:, :1])):
            known = finite[:, 0]
            weighed, _, _, total = self._mask_stats(known)
            if not total > 0.0:
                return np.zeros(columns.shape[1])
            return (
                (weighed @ np.where(known[:, None], columns, 0.0))
                / total
                * self._sqrt_weight
            )
        return np.array(
            [self._level_sorted(columns[:, i]) for i in range(columns.shape[1])]
        )


def _penalty() -> Array:
    """The ridge, and the smoothing of window gains across elevations."""
    penalty = np.diag(_RIDGE)
    knots = len(SOLAR_ELEVATIONS)
    for first in range(_WINDOW, _WINDOWS.stop, knots):
        for low in range(first, first + knots - 1):
            step = np.zeros(len(_RIDGE))
            step[low], step[low + 1] = -1.0, 1.0
            penalty += _SMOOTHING * np.outer(step, step)
    return penalty


_PENALTY = _penalty()
_SIGN = np.zeros(len(_RIDGE), dtype=np.int8)
_SIGN[list(_NON_NEGATIVE)] = 1
_SIGN[list(_NON_POSITIVE)] = -1


_KKT_TOL = 1e-10


def _kkt_polish(
    system: Array,
    b: Array,
    signs: NDArray[np.int8],
    active: NDArray[np.bool_],
    x: Array,
) -> Array:
    """Verify KKT dual optimality and re-enter variables via Lawson-Hanson steps."""
    tol = _KKT_TOL * max(1.0, float(np.max(np.abs(b))))
    x = x.copy()
    active = active.copy()
    for _ in range(2 * len(b)):
        dropped = ~active & (signs != 0)
        if not dropped.any():
            break
        grad = system @ x - b
        dual = np.where(dropped, signs * grad, 0.0)
        enter = int(dual.argmin())
        if dual[enter] >= -tol:
            break
        active[enter] = True
        while True:
            idx = np.flatnonzero(active)
            z = np.zeros_like(x)
            z[idx] = np.linalg.solve(system[np.ix_(idx, idx)], b[idx])
            viol = active & (signs * z < 0.0)
            if not viol.any():
                x = z
                break
            bad = np.flatnonzero(viol)
            denom = x[bad] - z[bad]
            ratios = np.where(
                denom != 0.0, x[bad] / np.where(denom != 0.0, denom, 1.0), 0.0
            )
            step_idx = int(ratios.argmin())
            x += float(ratios[step_idx]) * (z - x)
            drop = viol & (signs * x <= 1e-12)
            drop[bad[step_idx]] = True
            active[drop] = False
            x[drop] = 0.0
    return x


def _solve_from_inv(
    inv: Array,
    b: Array,
    cols: NDArray[np.intp],
    width: int,
    *,
    copy: bool = True,
    system: Array | None = None,
) -> Array:
    """Enforce sign constraints via O(k^2) Schur downdates plus KKT re-entry check."""
    x = inv @ b
    if not np.isfinite(x).all():
        return np.zeros(width)
    orig_signs = _SIGN[cols]
    signs = orig_signs.copy()
    copied = not copy
    dropped_any = False
    for _ in range(len(cols)):
        viol = signs * x
        drop = int(viol.argmin())
        if not (viol[drop] < 0.0):
            break
        diag = float(inv[drop, drop])
        if not (diag > 0.0):
            return np.zeros(width)
        if not copied:
            inv = inv.copy()
            copied = True
        dropped_any = True
        signs[drop] = 0
        col = inv[:, drop].copy()
        scaled = col / diag
        x -= x[drop] * scaled
        x[drop] = 0.0
        inv -= col[:, None] * scaled
        inv[drop, :] = 0.0
        inv[:, drop] = 0.0
    if dropped_any and system is not None:
        active = (orig_signs == 0) | (signs != 0)
        x = _kkt_polish(system, b, orig_signs, active, x)
    coefficients = np.zeros(width)
    coefficients[cols] = x
    return coefficients


def _block_schur_solve(
    inv0: Array,
    cols0: NDArray[np.intp],
    gram: Array,
    moments: Array,
    delay: int,
) -> Array:
    """Solve normal equations from cached delay=0 inverse via block-Schur update."""
    if not delay:
        sub0 = np.ix_(cols0, cols0)
        return _solve_from_inv(
            inv0, moments[cols0], cols0, len(_RIDGE), system=gram[sub0] + _PENALTY[sub0]
        )
    u = gram[cols0, _DELAYED]
    d = float(gram[_DELAYED, _DELAYED]) + float(_RIDGE[_DELAYED])
    v = inv0 @ u
    denom = d - float(u @ v)
    cols = np.append(cols0, _DELAYED)
    sub = np.ix_(cols, cols)
    system = gram[sub] + _PENALTY[sub]
    if not (denom > 0) or not isfinite(denom):
        inv = np.linalg.inv(system)
    else:
        s = 1.0 / denom
        n0 = len(cols0)
        inv = np.empty((n0 + 1, n0 + 1))
        sv = -s * v
        inv[:n0, :n0] = inv0 - v[:, None] * sv
        inv[:n0, n0] = sv
        inv[n0, :n0] = sv
        inv[n0, n0] = s
    return _solve_from_inv(
        inv, moments[cols], cols, len(_RIDGE), copy=False, system=system
    )


def _batch_schur_solve(
    inv0: Array,
    cols0: NDArray[np.intp],
    b0: Array,
    U: Array,
    d_diag: Array,
    b_d: Array,
    system0: Array | None = None,
) -> Array | None:
    """Solve all non-zero delays in one vectorized Schur-downdate batch.

    Returns compact coefficients of shape (len(d_diag), len(cols0) + 1), or
    None if any Schur complement denominator is non-positive or non-finite.
    """
    n0 = len(cols0)
    n_delays = len(d_diag)
    V = inv0 @ U
    d_pen = d_diag + float(_RIDGE[_DELAYED])
    denoms = d_pen - np.einsum("ij,ij->j", U, V)
    if not ((denoms > 0.0) & np.isfinite(denoms)).all():
        return None
    s = 1.0 / denoms
    vt = V.T
    sv = -s[:, None] * vt
    cur_inv = np.empty((n_delays, n0 + 1, n0 + 1))
    cur_inv[:, :n0, :n0] = inv0 - vt[:, :, None] * sv[:, None, :]
    cur_inv[:, :n0, n0] = sv
    cur_inv[:, n0, :n0] = sv
    cur_inv[:, n0, n0] = s
    x0 = inv0 @ b0
    xd = s * (b_d - vt @ b0)
    cur_X = np.empty((n_delays, n0 + 1))
    cur_X[:, :n0] = x0 - xd[:, None] * vt
    cur_X[:, n0] = xd
    signs1 = np.empty(n0 + 1, dtype=np.int8)
    signs1[:n0] = _SIGN[cols0]
    signs1[n0] = _SIGN[_DELAYED]
    cur_sg = np.broadcast_to(signs1, (n_delays, n0 + 1)).copy()
    X_out = np.empty_like(cur_X)
    sg_out = cur_sg.copy()
    idx = np.arange(n_delays)
    bad = ~np.isfinite(cur_X).all(axis=1)
    if bad.any():
        cur_X[bad] = 0.0
        cur_sg[bad] = 0
    while True:
        viol = cur_sg * cur_X
        r = np.arange(cur_X.shape[0])
        drops = viol.argmin(axis=1)
        todo = viol[r, drops] < 0.0
        if not todo.any():
            break
        if not todo.all():
            X_out[idx[~todo]] = cur_X[~todo]
            sg_out[idx[~todo]] = cur_sg[~todo]
            idx = idx[todo]
            cur_inv = cur_inv[todo]
            cur_X = cur_X[todo]
            cur_sg = cur_sg[todo]
            drops = drops[todo]
            r = np.arange(cur_X.shape[0])
        cols = cur_inv[r, :, drops]
        diags = cols[r, drops]
        bad_diag = ~(diags > 0.0)
        if bad_diag.any():
            cur_X[bad_diag] = 0.0
            cur_sg[bad_diag] = 0
            diags = np.where(bad_diag, 1.0, diags)
        sc = cols / diags[:, None]
        cur_X -= cur_X[r, drops, None] * sc
        cur_X[r, drops] = 0.0
        cur_inv -= cols[:, :, None] * sc[:, None, :]
        cur_inv[r, drops, :] = 0.0
        cur_inv[r, :, drops] = 0.0
        cur_sg[r, drops] = 0
    X_out[idx] = cur_X
    sg_out[idx] = cur_sg
    if system0 is not None:
        dropped = (signs1 != 0) & (sg_out == 0)
        if dropped.any():
            X0 = X_out[:, :n0]
            Xd = X_out[:, n0]
            grad = np.empty_like(X_out)
            grad[:, :n0] = X0 @ system0 + Xd[:, None] * U.T - b0
            grad[:, n0] = np.einsum("ij,ji->i", X0, U) + Xd * d_pen - b_d
            dual = np.where(dropped, signs1 * grad, 0.0)
            b_inf = np.maximum(
                1.0,
                np.maximum(
                    float(np.max(np.abs(b0))) if n0 else 0.0,
                    np.abs(b_d),
                ),
            )
            need_polish = np.flatnonzero(dual.min(axis=1) < -_KKT_TOL * b_inf)
            for j in need_polish.tolist():
                system = np.empty((n0 + 1, n0 + 1))
                system[:n0, :n0] = system0
                system[:n0, n0] = U[:, j]
                system[n0, :n0] = U[:, j]
                system[n0, n0] = d_pen[j]
                rhs = np.empty(n0 + 1)
                rhs[:n0] = b0
                rhs[n0] = b_d[j]
                active = (signs1 == 0) | (sg_out[j] != 0)
                X_out[j] = _kkt_polish(system, rhs, signs1, active, X_out[j])
    return X_out


class _Problem:
    """Weighted least squares on the changes within groups of hours.

    Rows are sorted once by group so every column/block centers via contiguous
    `np.add.reduceat`. Compact per-balance normal products (`gram`, `moments`,
    and feature `levels`) are cached so `level=True` (rank-1 update), refined
    balance sweeps, and batched delay searches avoid recomputing features.
    """

    def __init__(
        self,
        groups: NDArray[np.int64],
        weights: Array,
        hours: Array,
        target: int,
        smooth: Callable[[int], Array],
        released: Callable[[int], Array],
        lagged: Callable[[int], Array],
        sun: SunPosition | None,
        walls: Array,
        curved: bool,
        level: bool = False,
    ) -> None:
        order = np.argsort(groups, kind="stable")
        self._order = order
        self._groups = _Groups(groups[order], weights[order])
        self._level = level
        sorted_hours = hours[order]
        self._hours = sorted_hours
        self._smooth_raw = smooth
        self._released_raw = released
        self._lagged_raw = lagged
        self._smooth_cache: dict[int, Array] = {}
        self._released_cache: dict[int, Array] = {}
        self._lagged_cache: dict[int, Array] = {}

        raw_target = sorted_hours[:, target]
        self._raw_target_sq = float(self._groups.weights @ (raw_target * raw_target))
        self._target0 = self._groups.centered(raw_target)
        self._target_level = self._groups.level(raw_target)
        self._target_sq0 = float(self._target0 @ self._target0)

        fire = sorted_hours[:, _FIRE]
        self._fire = bool(np.any(fire, where=np.isfinite(fire)))
        self._sun = sun
        self._sun_scaled = sorted_hours[:, _SUNSHINE] / _SUN_SCALE
        self._wind_scaled = sorted_hours[:, _WIND] / _WIND_SCALE
        # Precompute finiteness masks once; balance-point gates are always finite.
        self._sun_known = np.isfinite(self._sun_scaled)
        self._sun_stats = self._groups.mask_stats(self._sun_known)
        self._wind_known = np.isfinite(self._wind_scaled)
        self._wind_stats = self._groups.mask_stats(self._wind_known)
        self._fire_known = np.isfinite(fire)
        self._fire_stats = (
            self._groups.mask_stats(self._fire_known) if self._fire else None
        )

        sorted_sun = None if sun is None else (sun[0][order], sun[1][order])
        window_scaled = _windows(walls[order], sorted_sun) / _SUN_SCALE
        self._active_windows = (
            np.flatnonzero(
                np.any(window_scaled, axis=0, where=np.isfinite(window_scaled))
            )
            if sun is not None
            else np.empty(0, dtype=np.intp)
        )
        self._window_scaled = window_scaled[:, self._active_windows]
        # Track which 7-knot solar facades have any observed knot; completely
        # unobserved facades are decoupled with zero RHS and pruned from solves.
        knots = len(SOLAR_ELEVATIONS)
        self._active_facades = tuple(
            bool(
                np.any(
                    (self._active_windows >= f * knots)
                    & (self._active_windows < (f + 1) * knots)
                )
            )
            for f in range(len(SOLAR_FACADES))
        )
        self._curved = curved
        cooling = np.maximum(0, sorted_hours[:, _TEMPERATURE] - _COOLING_START) / 10
        sun_cooling = self._sun_scaled * np.minimum(1, cooling / _SUN_GATE)
        self._cooling_col = self._groups.centered(cooling)
        self._cooling_level = self._groups.level(cooling)
        self._sun_cooling_col = self._groups.centered(sun_cooling)
        self._sun_cooling_level = self._groups.level(sun_cooling)

        # Compact caches (KB-sized) shared across level=False and level=True.
        self._base_stats: dict[float, tuple[NDArray[np.intp], Array, Array, Array]] = {}
        self._last_sub: tuple[float, NDArray[np.intp], Array] | None = None
        self._stores_stats: dict[tuple[float, int], tuple[Array, Array, Array]] = {}
        self._last_stores: tuple[tuple[float, int], Array] | None = None
        self._later_stats: dict[tuple[float, int], tuple[Array, float, float]] = {}
        self._last_later: tuple[tuple[float, int], Array] | None = None
        # Cached delayed-column normal products per (balance, delay, sun_delay, fire_delay),
        # and lag-independent base products per (balance, delay).
        self._delay_base: dict[tuple[float, int], tuple[Array, float, float]] = {}
        self._last_delay: tuple[tuple[float, int], Array] | None = None
        self._delay_prods: dict[
            tuple[float, int, int, int], tuple[Array, float, float]
        ] = {}
        self._inv_cache: dict[
            tuple[float, int, int, bool], tuple[NDArray[np.intp], Array]
        ] = {}

    @property
    def _target_sq(self) -> float:
        if not self._level:
            return self._target_sq0
        return self._target_sq0 + self._target_level * self._target_level

    @property
    def _exact(self) -> float:
        return _EXACT * self._target_sq

    def has_variance(self) -> bool:
        """Whether the centered target has non-trivial variance above rounding."""
        return self._target_sq > _EXACT * self._raw_target_sq

    def _smooth(self, delay: int) -> Array:
        if (arr := self._smooth_cache.get(delay)) is None:
            arr = self._smooth_raw(delay)[self._order]
            self._smooth_cache[delay] = arr
        return arr

    def _released(self, sun_delay: int) -> Array:
        if (arr := self._released_cache.get(sun_delay)) is None:
            arr = self._released_raw(sun_delay)[self._order]
            self._released_cache[sun_delay] = arr
        return arr

    def _lagged(self, fire_delay: int) -> Array:
        if (arr := self._lagged_cache.get(fire_delay)) is None:
            arr = self._lagged_raw(fire_delay)[self._order]
            self._lagged_cache[fire_delay] = arr
        return arr

    def _build_sub(self, balance: float) -> tuple[NDArray[np.intp], Array, Array]:
        """Build centered active base columns and their level vector."""
        hours = self._hours
        groups = self._groups
        temperature = hours[:, _TEMPERATURE]
        heating = np.maximum(0, balance - temperature) / 10
        gate = np.minimum(1.0, heating / _SUN_GATE)
        levels = np.zeros(len(_RIDGE))
        sun_raw = self._sun_scaled * gate
        wind_raw = heating * self._wind_scaled
        if self._curved:
            cold_raw = _cold(heating)
            finite_block = np.column_stack([heating, cold_raw])
            finite_centered = groups.center_sorted(finite_block)
            finite_levels = groups.levels_sorted(finite_block)
            heating_col, cold_col = finite_centered[:, 0], finite_centered[:, 1]
            levels[_HEATING], levels[_COLD] = (
                float(finite_levels[0]),
                float(finite_levels[1]),
            )
        else:
            heating_col = groups.center_sorted(heating)
            cold_col = None
            levels[_HEATING] = groups.level_sorted(heating)
        cols: list[Array] = [
            heating_col,
            self._cooling_col,
            groups.center_sorted(sun_raw, self._sun_known, self._sun_stats),
            self._sun_cooling_col,
            groups.center_sorted(wind_raw, self._wind_known, self._wind_stats),
        ]
        levels[_COOLING] = self._cooling_level
        levels[_SUN_HEATING] = groups.level_sorted(
            sun_raw, self._sun_known, self._sun_stats
        )
        levels[_SUN_COOLING] = self._sun_cooling_level
        levels[_WIND_TERM] = groups.level_sorted(
            wind_raw, self._wind_known, self._wind_stats
        )
        used = [_HEATING, _COOLING, _SUN_HEATING, _SUN_COOLING, _WIND_TERM]
        if cold_col is not None:
            cols.append(cold_col)
            used.append(_COLD)
        if len(self._active_windows):
            win_raw = self._window_scaled * gate[:, None]
            cols.append(groups.center_sorted(win_raw, self._sun_known, self._sun_stats))
            window_cols = _WINDOW + self._active_windows
            levels[window_cols] = groups.levels_sorted(
                win_raw, self._sun_known, self._sun_stats
            )
            used.extend(window_cols.tolist())
        if self._fire:
            fire_raw = hours[:, _FIRE] * gate
            cols.append(
                groups.center_sorted(fire_raw, self._fire_known, self._fire_stats)
            )
            levels[_FIRE_NOW] = groups.level_sorted(
                fire_raw, self._fire_known, self._fire_stats
            )
            used.append(_FIRE_NOW)
        idx = np.array(used, dtype=np.intp)
        sub = np.column_stack(cols)
        return idx, sub, levels

    def _base_sub(self, balance: float) -> tuple[NDArray[np.intp], Array]:
        if self._last_sub is not None and self._last_sub[0] == balance:
            return self._last_sub[1], self._last_sub[2]
        idx, sub, levels = self._build_sub(balance)
        self._last_sub = balance, idx, sub
        if balance not in self._base_stats:
            gram = np.zeros((len(_RIDGE), len(_RIDGE)))
            gram[np.ix_(idx, idx)] = sub.T @ sub
            moments = np.zeros(len(_RIDGE))
            moments[idx] = sub.T @ self._target0
            self._base_stats[balance] = idx, gram, moments, levels
        return idx, sub

    def _base(self, balance: float) -> tuple[NDArray[np.intp], Array, Array, Array]:
        if (stats := self._base_stats.get(balance)) is None:
            self._base_sub(balance)
            stats = self._base_stats[balance]
        return stats

    def _stored_matrix(self, balance: float, sun_delay: int) -> Array:
        key = balance, sun_delay
        if self._last_stores is not None and self._last_stores[0] == key:
            return self._last_stores[1]
        gate = _gate(self._hours[:, _TEMPERATURE], balance)
        raw = self._released(sun_delay) / _SUN_SCALE * gate[:, None]
        columns = self._groups.centered(raw)
        self._last_stores = key, columns
        if key not in self._stores_stats:
            idx, sub = self._base_sub(balance)
            products = np.zeros((len(_RIDGE), len(SOLAR_SURFACES)))
            products[idx] = sub.T @ columns
            products[_STORES] = columns.T @ columns
            self._stores_stats[key] = (
                products,
                columns.T @ self._target0,
                self._groups.levels(raw),
            )
        return columns

    def _stored_stats(
        self, balance: float, sun_delay: int
    ) -> tuple[Array, Array, Array]:
        key = balance, sun_delay
        if (stats := self._stores_stats.get(key)) is None:
            self._stored_matrix(balance, sun_delay)
            stats = self._stores_stats[key]
        return stats

    def _later_vector(self, balance: float, fire_delay: int) -> Array:
        key = balance, fire_delay
        if self._last_later is not None and self._last_later[0] == key:
            return self._last_later[1]
        gate = _gate(self._hours[:, _TEMPERATURE], balance)
        raw = self._lagged(fire_delay) * gate
        column = self._groups.centered(raw)
        self._last_later = key, column
        if key not in self._later_stats:
            idx, sub = self._base_sub(balance)
            products = np.zeros(len(_RIDGE))
            products[idx] = column @ sub
            products[_FIRE_LATER] = float(column @ column)
            self._later_stats[key] = (
                products,
                float(column @ self._target0),
                self._groups.level(raw),
            )
        return column

    def _later_stats_for(
        self, balance: float, fire_delay: int
    ) -> tuple[Array, float, float]:
        key = balance, fire_delay
        if (stats := self._later_stats.get(key)) is None:
            self._later_vector(balance, fire_delay)
            stats = self._later_stats[key]
        return stats

    def _active(self, delay: int, sun_delay: int, fire_delay: int) -> NDArray[np.bool_]:
        active = np.ones(len(_RIDGE), dtype=bool)
        active[_DELAYED] = delay > 0
        active[_COLD] = self._curved
        active[_WINDOWS] = False
        if self._sun is not None:
            knots = len(SOLAR_ELEVATIONS)
            for facade, has_data in enumerate(self._active_facades):
                if has_data:
                    first = _WINDOW + facade * knots
                    active[first : first + knots] = True
        # Without the sun's position, only the roof's sunshine is known.
        active[_STORES] = sun_delay > 0 and self._sun is not None
        active[_STORES.start] = sun_delay > 0
        active[_FIRE_NOW] = self._fire
        active[_FIRE_LATER] = self._fire and fire_delay > 0
        return active

    def _base_normal(
        self, balance: float, sun_delay: int, fire_delay: int, *, level: bool
    ) -> tuple[Array, Array, Array]:
        """Normal equations without _DELAYED (and feature level vector)."""
        _, gram0, moments0, levels0 = self._base(balance)
        gram = gram0.copy()
        moments = moments0.copy()
        levels = levels0.copy() if level else levels0
        if sun_delay:
            s_prods, s_toward, s_levels = self._stored_stats(balance, sun_delay)
            gram[:, _STORES] = s_prods
            gram[_STORES, :] = s_prods.T
            moments[_STORES] = s_toward
            if level:
                levels[_STORES] = s_levels
        if fire_delay:
            f_prods, f_toward, f_level = self._later_stats_for(balance, fire_delay)
            if sun_delay:
                f_prods = f_prods.copy()
                f_prods[_STORES] = self._later_vector(
                    balance, fire_delay
                ) @ self._stored_matrix(balance, sun_delay)
            gram[_FIRE_LATER, :] = gram[:, _FIRE_LATER] = f_prods
            moments[_FIRE_LATER] = f_toward
            if level:
                levels[_FIRE_LATER] = f_level
        if level:
            gram += np.outer(levels, levels)
            moments += self._target_level * levels
        return gram, moments, levels

    def _inv0(
        self,
        balance: float,
        sun_delay: int,
        fire_delay: int,
        gram: Array,
        *,
        level: bool,
    ) -> tuple[NDArray[np.intp], Array]:
        key = balance, sun_delay, fire_delay, level
        if (cached := self._inv_cache.get(key)) is None:
            cols0 = np.flatnonzero(self._active(0, sun_delay, fire_delay))
            sub0 = np.ix_(cols0, cols0)
            inv0 = np.linalg.inv(gram[sub0] + _PENALTY[sub0])
            cached = cols0, inv0
            self._inv_cache[key] = cached
        return cached

    def _delay_col(self, balance: float, delay: int) -> Array:
        key = balance, delay
        if self._last_delay is not None and self._last_delay[0] == key:
            return self._last_delay[1]
        raw = _delayed(self._smooth(delay), balance)
        col = self._groups.centered(raw)
        self._last_delay = key, col
        if key not in self._delay_base:
            idx, sub = self._base_sub(balance)
            prods = np.zeros(len(_RIDGE))
            prods[idx] = col @ sub
            prods[_DELAYED] = float(col @ col)
            self._delay_base[key] = (
                prods,
                float(col @ self._target0),
                self._groups.level(raw),
            )
        return col

    def _delay_products(
        self, balance: float, delay: int, sun_delay: int, fire_delay: int
    ) -> tuple[Array, float, float]:
        key = balance, delay, sun_delay, fire_delay
        if (cached := self._delay_prods.get(key)) is not None:
            return cached
        base_key = balance, delay
        col: Array | None = None
        if (base := self._delay_base.get(base_key)) is None:
            col = self._delay_col(balance, delay)
            base = self._delay_base[base_key]
        base_prods, toward, d_level = base
        if sun_delay or fire_delay:
            if col is None:
                col = self._delay_col(balance, delay)
            prods = base_prods.copy()
            if sun_delay:
                prods[_STORES] = col @ self._stored_matrix(balance, sun_delay)
            if fire_delay:
                prods[_FIRE_LATER] = float(
                    col @ self._later_vector(balance, fire_delay)
                )
        else:
            prods = base_prods
        res = prods, toward, d_level
        self._delay_prods[key] = res
        return res

    def batch_errors(
        self,
        balance: float,
        delays: Sequence[int],
        sun_delay: int,
        fire_delay: int,
        *,
        level: bool | None = None,
    ) -> dict[int, float]:
        """Compute self-fit errors across multiple delays in one batched dgemm."""
        use_level = self._level if level is None else level
        gram_base, moments_base, levels_base = self._base_normal(
            balance, sun_delay, fire_delay, level=use_level
        )
        cols0, inv0 = self._inv0(
            balance, sun_delay, fire_delay, gram_base, level=use_level
        )
        missing = [
            d
            for d in delays
            if d and (balance, d, sun_delay, fire_delay) not in self._delay_prods
        ]
        if missing:
            idx, sub = self._base_sub(balance)
            raw_mat = np.column_stack(
                [_delayed(self._smooth(d), balance) for d in missing]
            )
            d_mat = self._groups.centered(raw_mat)
            d_levels = self._groups.levels(raw_mat)
            sub_dots = sub.T @ d_mat
            d_sq = np.einsum("ij,ij->j", d_mat, d_mat)
            d_y = d_mat.T @ self._target0
            store_dots = (
                self._stored_matrix(balance, sun_delay).T @ d_mat if sun_delay else None
            )
            later_dots = (
                self._later_vector(balance, fire_delay) @ d_mat if fire_delay else None
            )
            for j, d in enumerate(missing):
                base_prods = np.zeros(len(_RIDGE))
                base_prods[idx] = sub_dots[:, j]
                base_prods[_DELAYED] = float(d_sq[j])
                toward = float(d_y[j])
                d_level = float(d_levels[j])
                self._delay_base.setdefault((balance, d), (base_prods, toward, d_level))
                if store_dots is not None or later_dots is not None:
                    prods = base_prods.copy()
                    if store_dots is not None:
                        prods[_STORES] = store_dots[:, j]
                    if later_dots is not None:
                        prods[_FIRE_LATER] = float(later_dots[j])
                else:
                    prods = base_prods
                self._delay_prods[(balance, d, sun_delay, fire_delay)] = (
                    prods,
                    toward,
                    d_level,
                )
        target_sq = (
            self._target_sq0 + self._target_level * self._target_level
            if use_level
            else self._target_sq0
        )
        exact = _EXACT * target_sq
        n0 = len(cols0)
        sub0 = np.ix_(cols0, cols0)
        G0 = gram_base[sub0]
        system0 = G0 + _PENALTY[sub0]
        b0 = moments_base[cols0]
        out: dict[int, float] = {}
        if 0 in delays:
            x0 = _solve_from_inv(inv0, b0, cols0, len(_RIDGE), system=system0)[cols0]
            out[0] = max(exact, float(target_sq - 2.0 * (x0 @ b0) + x0 @ (G0 @ x0)))
        nz = [d for d in delays if d]
        if nz:
            n_nz = len(nz)
            U = np.empty((n0, n_nz))
            d_diag = np.empty(n_nz)
            b_d = np.empty(n_nz)
            l0 = levels_base[cols0] if use_level else None
            for j, d in enumerate(nz):
                d_prods, d_toward, d_level = self._delay_prods[
                    (balance, d, sun_delay, fire_delay)
                ]
                if l0 is not None:
                    U[:, j] = d_prods[cols0] + d_level * l0
                    d_diag[j] = float(d_prods[_DELAYED]) + d_level * d_level
                    b_d[j] = d_toward + self._target_level * d_level
                else:
                    U[:, j] = d_prods[cols0]
                    d_diag[j] = float(d_prods[_DELAYED])
                    b_d[j] = d_toward
            X = _batch_schur_solve(inv0, cols0, b0, U, d_diag, b_d, system0)
            if X is None:
                for d in nz:
                    out[d] = self.error(
                        balance, d, sun_delay, fire_delay, level=use_level
                    )
            else:
                X0 = X[:, :n0]
                Xd = X[:, n0]
                errs = (
                    target_sq
                    - 2.0 * (X0 @ b0 + Xd * b_d)
                    + np.einsum("ij,ij->i", X0, X0 @ G0)
                    + 2.0 * Xd * np.einsum("ij,ji->i", X0, U)
                    + Xd * Xd * d_diag
                )
                for j, d in enumerate(nz):
                    out[d] = max(exact, float(errs[j]))
        return out

    def _normal(
        self,
        balance: float,
        delay: int,
        sun_delay: int,
        fire_delay: int,
        *,
        level: bool | None = None,
    ) -> tuple[Array, Array]:
        use_level = self._level if level is None else level
        gram, moments, levels = self._base_normal(
            balance, sun_delay, fire_delay, level=use_level
        )
        if delay:
            d_prods, d_toward, d_level = self._delay_products(
                balance, delay, sun_delay, fire_delay
            )
            if use_level:
                col_vec = d_prods + d_level * levels
                col_vec[_DELAYED] = d_prods[_DELAYED] + d_level * d_level
                gram[_DELAYED, :] = gram[:, _DELAYED] = col_vec
                moments[_DELAYED] = d_toward + self._target_level * d_level
            else:
                gram[_DELAYED, :] = gram[:, _DELAYED] = d_prods
                moments[_DELAYED] = d_toward
        return gram, moments

    def _full_design(
        self,
        balance: float,
        delay: int,
        sun_delay: int,
        fire_delay: int,
        *,
        level: bool | None = None,
    ) -> Array:
        use_level = self._level if level is None else level
        idx, sub = self._base_sub(balance)
        n = len(self._target0)
        design = np.zeros((n + int(use_level), len(_RIDGE)))
        design[:n, idx] = sub
        if delay:
            design[:n, _DELAYED] = self._delay_col(balance, delay)
        if sun_delay:
            design[:n, _STORES] = self._stored_matrix(balance, sun_delay)
        if fire_delay:
            design[:n, _FIRE_LATER] = self._later_vector(balance, fire_delay)
        if use_level:
            _, _, _, levels0 = self._base(balance)
            design[n] = levels0
            if delay:
                design[n, _DELAYED] = self._delay_base[(balance, delay)][2]
            if sun_delay:
                design[n, _STORES] = self._stored_stats(balance, sun_delay)[2]
            if fire_delay:
                design[n, _FIRE_LATER] = self._later_stats_for(balance, fire_delay)[2]
        return design

    def fit(
        self,
        balance: float,
        delay: int,
        sun_delay: int,
        fire_delay: int,
        *,
        level: bool | None = None,
    ) -> Array:
        use_level = self._level if level is None else level
        gram, moments = self._normal(
            balance, delay, sun_delay, fire_delay, level=use_level
        )
        cols0, inv0 = self._inv0(balance, sun_delay, fire_delay, gram, level=use_level)
        fitted = _block_schur_solve(inv0, cols0, gram, moments, delay)
        # Re-solve surviving columns directly so sequential Schur downdates
        # leave exact zeros on uncoupled zero-data blocks (e.g. solar knots),
        # re-solving if rounding flips a surviving variable's sign.
        used = np.flatnonzero(fitted)
        while used.size:
            sub = np.ix_(used, used)
            solved = np.linalg.solve(gram[sub] + _PENALTY[sub], moments[used])
            bad = _SIGN[used] * solved < 0.0
            if not bad.any():
                fitted = np.zeros(len(_RIDGE))
                fitted[used] = solved
                return fitted
            used = used[~bad]
        return np.zeros(len(_RIDGE))

    def error(
        self,
        balance: float,
        delay: int,
        sun_delay: int,
        fire_delay: int,
        coefficients: Array | None = None,
        *,
        level: bool | None = None,
    ) -> float:
        use_level = self._level if level is None else level
        if coefficients is None:
            gram, moments = self._normal(
                balance, delay, sun_delay, fire_delay, level=use_level
            )
            cols0, inv0 = self._inv0(
                balance, sun_delay, fire_delay, gram, level=use_level
            )
            fitted = _block_schur_solve(inv0, cols0, gram, moments, delay)
            target_sq = (
                self._target_sq0 + self._target_level * self._target_level
                if use_level
                else self._target_sq0
            )
            return max(
                _EXACT * target_sq,
                float(target_sq - 2 * fitted @ moments + fitted @ gram @ fitted),
            )
        design = self._full_design(
            balance, delay, sun_delay, fire_delay, level=use_level
        )
        target = (
            np.append(self._target0, self._target_level) if use_level else self._target0
        )
        return float(np.sum((target - design @ coefficients) ** 2))

    def deviation(
        self,
        balance: float,
        delay: int,
        sun_delay: int,
        fire_delay: int,
        coefficients: Array,
        combination: Array,
        days: NDArray[np.int64],
    ) -> float:
        """The standard error of a combination of the fitted coefficients.

        The errors of hours within a day are alike, so each local day of the
        hours counts once: their summed errors spread it. A level is no hour,
        so it spreads none.
        """
        design = self._full_design(balance, delay, sun_delay, fire_delay)
        target_vec = (
            np.append(self._target0, self._target_level)
            if self._level
            else self._target0
        )
        residuals = target_vec - design @ coefficients
        used = np.flatnonzero(coefficients)
        ordered_days = days[self._order]
        day_order = np.argsort(ordered_days, kind="stable")
        sorted_days = ordered_days[day_order]
        splits = (
            np.concatenate(([0], np.flatnonzero(np.diff(sorted_days)) + 1))
            if len(sorted_days)
            else np.empty(0, dtype=np.intp)
        )
        count = len(splits)
        if count < 2 or not used.size:
            return inf
        inputs = design[:, used]
        hours = len(ordered_days)
        row_scores = inputs[:hours] * residuals[:hours, None]
        scores = np.add.reduceat(row_scores[day_order], splits, axis=0)
        # QR + tiny k×k SVD yields exact singular values and right singular
        # vectors without materializing the (N, k) U matrix or squaring kappa.
        r_mat = np.linalg.qr(inputs, mode="r")
        _, singular, vt = np.linalg.svd(r_mat, full_matrices=False)
        tol = max(inputs.shape) * np.finfo(np.float64).eps * singular[0]
        keep = singular > tol
        if not keep.any():
            return inf
        target = combination[used]
        basis = vt[keep]
        projected = basis @ target
        target_norm = float(np.linalg.norm(target))
        if (
            target_norm > 0
            and float(np.linalg.norm(target - basis.T @ projected)) > 1e-6 * target_norm
        ):
            return inf
        spread = scores @ (basis.T @ (projected / (singular[keep] ** 2)))
        return sqrt(count / (count - 1) * float(spread @ spread))


def _near(error: float, best: float, share: float) -> bool:
    """Whether an error is within a share of the best."""
    return error <= best + share * best


def _tied_best(errors: Mapping[tuple[float, int], float]) -> tuple[float, int]:
    """The best balance point and delay, nearest the default among ties."""
    best = min(errors.values())
    return min(
        (pair for pair, error in errors.items() if _near(error, best, _THERMAL_TIE)),
        key=lambda pair: (abs(pair[0] - DEFAULT_BALANCE), pair[1]),
    )


def _refine(error: Callable[[int], float], delays: Sequence[int], delay: int) -> int:
    """Narrow a delay down to the hour between its neighbours on the grid.

    None is shorter than the grid's first after zero, as hourly history
    cannot tell it from heating without delay. A delay must explain the
    history clearly better than none, by _THERMAL_MARGIN, or its delayed
    part is too small to matter.
    """
    shortest = delays[1] if len(delays) > 1 else 0
    index = delays.index(delay)
    low, high = delays[max(index - 1, 0)], delays[min(index + 1, len(delays) - 1)]
    while trial := {
        hours
        for hours in ((low + delay) // 2, (delay + high + 1) // 2)
        if hours >= shortest
    } - {low, delay, high}:
        points = sorted({low, delay, high, *trial})
        delay = min(points, key=lambda hours: (error(hours), hours))
        index = points.index(delay)
        low, high = points[max(index - 1, 0)], points[min(index + 1, len(points) - 1)]
    if delay and _near(error(0), error(delay), _THERMAL_MARGIN):
        return 0
    return delay


def _lag(trial: Callable[[int], float], lags: Sequence[int], previous: int) -> int:
    """The best lag of external heat or stored sun heat, narrowed down.

    Like the delay, it must explain the history clearly better than none, as
    an imperfect fit of the sun through windows often leaves a little for
    it, and a heater whose reading follows its surface has none. The previous
    one stays unless the new one is clearly better.
    """
    best = _refine(trial, lags, min(lags, key=lambda hours: (trial(hours), hours)))
    if previous and _near(trial(previous), trial(best), _THERMAL_MARGIN):
        return previous
    return best
