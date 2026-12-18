"""Solar geometry, facade irradiance, and thermal release convolution."""

from math import ceil, exp

import numpy as np
from numpy.typing import NDArray

from .const import DAY_SECONDS, HOUR_SECONDS, LOW_SUN
from .helpers import Array, hat_basis

# Sine of the sun's elevation, and its azimuth in radians east of north.
type SunPosition = tuple[Array, Array]

# 2000-01-01 12:00 UTC, the epoch of the solar position formulas.
_J2000 = 946728000.0
# Windows facing east, south (north in the Southern Hemisphere), and west;
# one between them gets some of both.
SOLAR_FACADES = ("east", "south", "west")
SOLAR_FACADES_SOUTH = ("east", "north", "west")
_FACADES_NORTH = np.radians([90.0, 180.0, 270.0])
_FACADES_SOUTH = np.radians([90.0, 0.0, 270.0])
# Sun elevations in degrees where the gain through each facade's windows is
# learned, linear between them, as trees and buildings shade the low sun and
# eaves the high sun.
SOLAR_ELEVATIONS = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0)
_SOLAR_ELEVATION_KNOTS = np.array(SOLAR_ELEVATIONS, dtype=np.float64)
# Sun on the roof and walls warms their mass, which passes the heat to the
# rooms hours later, while sun through windows warms them at once.
SOLAR_SURFACES = ("roof", *SOLAR_FACADES)
SOLAR_SURFACES_SOUTH = ("roof", *SOLAR_FACADES_SOUTH)
# Released heat is followed for this many delays, after which little is left.
RELEASE_SPAN = 5


def is_southern(location: tuple[float, float] | None) -> bool:
    """Whether a location lies in the Southern Hemisphere."""
    return location is not None and location[0] < 0


def solar_facades(southern: bool = False) -> tuple[str, ...]:
    """Facade names for the hemisphere: equator-facing wall is south or north."""
    return SOLAR_FACADES_SOUTH if southern else SOLAR_FACADES


def solar_surfaces(southern: bool = False) -> tuple[str, ...]:
    """Roof and wall names for the hemisphere."""
    return SOLAR_SURFACES_SOUTH if southern else SOLAR_SURFACES


def _sun_position(times: Array, location: tuple[float, float]) -> SunPosition:
    """Where the sun is at Unix times, from the almanac's formulas."""
    latitude, longitude = np.radians(location)
    days = (times - _J2000) / DAY_SECONDS
    anomaly = np.radians(357.528 + 0.9856003 * days)
    ecliptic = np.radians(
        280.460
        + 0.9856474 * days
        + 1.915 * np.sin(anomaly)
        + 0.020 * np.sin(2 * anomaly)
    )
    obliquity = np.radians(23.439 - 4e-7 * days)
    declination = np.arcsin(np.sin(obliquity) * np.sin(ecliptic))
    ascension = np.arctan2(np.cos(obliquity) * np.sin(ecliptic), np.cos(ecliptic))
    sidereal = np.radians(280.46061837 + 360.98564736629 * days)
    hour_angle = sidereal + longitude - ascension
    height: Array = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(
        declination
    ) * np.cos(hour_angle)
    azimuth: Array = np.pi + np.arctan2(
        np.sin(hour_angle),
        np.cos(hour_angle) * np.sin(latitude) - np.tan(declination) * np.cos(latitude),
    )
    return height, azimuth


def sun_heights(times: Array, location: tuple[float, float]) -> Array:
    """Sine of the sun's elevation at Unix times."""
    return _sun_position(times, location)[0]


def apparent_sun_heights(times: Array, location: tuple[float, float]) -> Array:
    """Sine of the refraction-corrected sun elevation, 0 when below horizon."""
    height = sun_heights(times, location)
    elevation = np.degrees(np.arcsin(np.clip(height, -1.0, 1.0)))
    high = elevation > 5.0
    mid = ~high & (elevation > -0.575)
    te = np.tan(np.radians(np.where(high, elevation, 5.0)))
    inv = 1.0 / te
    inv2 = inv * inv
    refract_high = (
        58.1 * inv - 0.07 * inv * inv2 + 0.000086 * inv * inv2 * inv2
    ) / 3600.0
    refract_mid = (
        1735.0
        + elevation
        * (-518.2 + elevation * (103.4 + elevation * (-12.79 + elevation * 0.711)))
    ) / 3600.0
    refraction = np.where(
        elevation >= 85.0,
        0.0,
        np.where(high, refract_high, np.where(mid, refract_mid, 0.0)),
    )
    apparent = elevation + refraction
    up = apparent > 0.0
    return np.where(up, np.sin(np.radians(np.where(up, apparent, 0.0))), 0.0)


def _next_smooth(size: int) -> int:
    """Smallest even 5-smooth FFT length (2^a * 3^b * 5^c) at least size."""
    if size <= 2:
        return 2
    best = 1 << (size - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            quotient = (size + p35 - 1) // p35
            p2 = 2 if quotient <= 2 else 1 << (quotient - 1).bit_length()
            candidate = p2 * p35
            if candidate < best:
                best = candidate
                if best == size:
                    return best
            p35 *= 3
        p5 *= 5
    return best


def _elevation_shares(height: Array) -> Array:
    """How much each of SOLAR_ELEVATIONS stands for the sun's, linear between."""
    degrees = np.degrees(np.arcsin(np.clip(height, -1, 1)))
    return hat_basis(degrees, _SOLAR_ELEVATION_KNOTS)


def _walls(sunshine: Array, sun: SunPosition | None, southern: bool = False) -> Array:
    """Sunshine on walls facing east, equator (south/north), and west.

    Low winter sun gives walls more than the flat ground the sunshine
    describes, once the longer path through the air is accounted for.
    """
    facades = _FACADES_SOUTH if southern else _FACADES_NORTH
    if sun is None:
        return np.zeros((len(sunshine), len(facades)))
    height, azimuth = sun
    up = height > LOW_SUN
    clear = np.minimum(1, sunshine / np.where(up, height, 1.0))
    beam = 0.7 ** (1 / np.maximum(height, LOW_SUN)) ** 0.678
    facing = clear * beam * np.sqrt(1 - np.minimum(1, height**2))
    walls = facing[:, None] * np.maximum(0, np.cos(azimuth[:, None] - facades))
    return np.where(
        np.isfinite(sunshine)[:, None], np.where(up[:, None], walls, 0.0), np.nan
    )


def _windows(walls: Array, sun: SunPosition | None) -> Array:
    """Sunshine on walls facing east, south/north, and west, by sun elevation.

    Takes the sunshine on the walls, from _walls. Each column is a facade at
    one of SOLAR_ELEVATIONS.
    """
    size = len(SOLAR_FACADES) * len(SOLAR_ELEVATIONS)
    if sun is None:
        return np.zeros((len(walls), size))
    shares = _elevation_shares(sun[0])
    return (walls[:, :, None] * shares[:, None, :]).reshape(-1, size)


def _surfaces(sunshine: Array, walls: Array) -> Array:
    """Sunshine on each of SOLAR_SURFACES: the roof gets the flat ground's.

    Takes the sunshine on the walls, from _walls.
    """
    return np.column_stack([sunshine, walls])


def _erlang_cdf(times: Array, rate: float, stages: int) -> Array:
    """Continuous Erlang CDF of order 1 or 2 at non-negative lag times."""
    x = rate * times
    if stages == 2:
        return 1.0 - (1.0 + x) * np.exp(-x)
    return 1.0 - np.exp(-x)


def _kernel(delay: int, step: float, stages: int, size: int) -> tuple[Array, float]:
    """Discrete release kernel truncated to size, and its untruncated horizon sum.

    Integrates the continuous Erlang CDF over midpoint-centered lag bins
    ``[max(0, (k - 0.5) * step), (k + 0.5) * step]`` so hourly training and
    quarter-hour forecasting share the same physical mean release lag.
    """
    rate = stages / (delay * HOUR_SECONDS)
    horizon = ceil(RELEASE_SPAN * delay * HOUR_SECONDS / step)
    edges = np.maximum(0.0, (np.arange(min(size, horizon + 1) + 1) - 0.5) * step)
    kernel = np.diff(_erlang_cdf(edges, rate, stages))
    x_end = rate * (horizon + 0.5) * step
    full_sum = 1.0 - (1.0 + x_end) * exp(-x_end) if stages == 2 else 1.0 - exp(-x_end)
    return kernel, full_sum


class _Convolver:
    """Reuse the grid spectrum when testing multiple release delays on one series."""

    def __init__(
        self, starts: Array, values: Array, step: float, max_delay: int, stages: int
    ) -> None:
        self._surfaces = values.shape[1]
        self._step = step
        self._stages = stages
        self._count = len(starts)
        self._index: NDArray[np.int64] = np.rint((starts - starts[0]) / step).astype(
            np.int64
        )
        self._size = int(self._index[-1]) + 1
        max_horizon = ceil(RELEASE_SPAN * max_delay * HOUR_SECONDS / step)
        max_kernel = min(self._size, max_horizon + 1)
        self._length = _next_smooth(self._size + max_kernel - 1)
        known = np.isfinite(values)
        # Share one weight column whenever all surfaces have the same mask
        # (e.g. solar surfaces or batched fireplace scenarios).
        shared = self._surfaces > 1 and bool(np.all(known == known[:, :1]))
        weight_cols = 1 if shared else self._surfaces
        grid = np.zeros((self._size, self._surfaces + weight_cols))
        grid[self._index, : self._surfaces] = np.where(known, values, 0.0)
        grid[self._index, self._surfaces :] = known[:, :1] if shared else known
        self._spectrum = np.fft.rfft(grid, self._length, axis=0)

    def __call__(self, delay: int) -> Array:
        if not delay:
            return np.zeros((self._count, self._surfaces))
        kernel, full_sum = _kernel(delay, self._step, self._stages, self._size)
        weighed = np.fft.irfft(
            self._spectrum * np.fft.rfft(kernel, self._length)[:, None],
            self._length,
            axis=0,
        )[self._index]
        totals, weights = weighed[:, : self._surfaces], weighed[:, self._surfaces :]
        enough = weights >= 0.5 * full_sum
        return np.where(enough, totals / np.where(enough, weights, 1.0), np.nan)


def _released(
    starts: Array, sunshine: Array, delay: int, step: float, stages: int = 2
) -> Array:
    """Sun heat that the roof and walls release a mean of delay hours later.

    It passes two exponential stages in a row, as through a heavy wall: little
    arrives at once, most hours later, and the rest fades over a day or more.
    With one stage, as from a heater's surface, most arrives soon and the rest
    fades. Takes rows every step seconds, with gaps and NaN where unknown;
    each release is the mean of the known sunshine it weighs, and unknown
    where that is less than half of it. Without a delay, none is released
    later.
    """
    if not delay or not len(starts):
        return np.zeros((len(starts), sunshine.shape[1]))
    return _Convolver(starts, sunshine, step, delay, stages)(delay)


def _lagging(starts: Array, fire: Array, delay: int, step: float) -> Array:
    """The part of external heat that lags, as a heater's surface releases it."""
    return _released(starts, fire[:, None], delay, step, 1)[:, 0]
