"""Render the Boreas Forecast brand images from one shared geometry.

Emblem: a snowflake of six branched arms with short spikes between them, a
transparent gap ring and a disc with a house cut-out, the same layout as the
Helios Forecast sun. Writes the HA brand PNGs (4x supersampled, LANCZOS) and
``docs/boreas-forecast-logo.svg``. Usage: ``python scripts/render_brand.py``.
"""

import math
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
BRAND_DIR = ROOT / "custom_components" / "boreas_forecast" / "brand"
SVG_PATH = ROOT / "docs" / "boreas-forecast-logo.svg"
LIGHT, DARK = "#2a6fb5", "#7db4ec"
SIZE, SS, C = 512, 4, 256.0  # canvas, supersampling factor, centre
DISC_R, GAP_R = 115.0, 129.0
ARMS, R0, TIP = 6, 110.0, 0.9  # arms and spikes start under the gap ring
ARM_R, ARM_W = 230.0, 24.0  # arm tip radius, width
FORK_R, FORK_LEN, FORK_W, FORK_ANGLE = 156.0, 66.0, 20.0, math.radians(60)
SPIKE_R, SPIKE_W = 180.0, 22.0  # short spikes between the arms
HOUSE = (
    ((256, 178), (330, 246), (182, 246)),  # roof
    ((290, 186), (306, 186), (306, 236), (290, 236)),  # chimney
    ((196, 256), (316, 256), (316, 320), (196, 320)),  # walls
)

type Point = tuple[float, float]
type Shape = tuple[bool, float | list[Point]]  # (opaque?, circle radius | polygon)


def polar(r: float, angle: float) -> Point:
    """Return the canvas point at radius ``r`` and ``angle`` around the centre."""
    return C + r * math.cos(angle), C + r * math.sin(angle)


def bar(start: Point, angle: float, length: float, width: float) -> list[Point]:
    """Return a straight bar from ``start`` that ends in a pointed tip."""
    dx, dy = math.cos(angle), math.sin(angle)
    nx, ny = -dy * width / 2, dx * width / 2
    neck = length - width * TIP
    x, y = start
    return [
        (x + nx, y + ny),
        (x + dx * neck + nx, y + dy * neck + ny),
        (x + dx * length, y + dy * length),
        (x + dx * neck - nx, y + dy * neck - ny),
        (x - nx, y - ny),
    ]


def snowflake() -> list[list[Point]]:
    """Return the arm, fork and spike polygons of the snowflake."""
    parts = []
    for k in range(ARMS):
        arm = math.tau * k / ARMS - math.pi / 2  # first arm points straight up
        spike = arm + math.pi / ARMS
        fork = polar(FORK_R, arm)
        parts += [
            bar(polar(R0, arm), arm, ARM_R - R0, ARM_W),
            *(bar(fork, arm + s * FORK_ANGLE, FORK_LEN, FORK_W) for s in (-1, 1)),
            bar(polar(R0, spike), spike, SPIKE_R - R0, SPIKE_W),
        ]
    return parts


def emblem() -> list[Shape]:
    """Return the emblem as ordered mask layers (later layers paint over)."""
    return [
        *((True, p) for p in snowflake()),
        (False, GAP_R),
        (True, DISC_R),
        *((False, [(float(x), float(y)) for x, y in p]) for p in HOUSE),
    ]


def render_mask(shapes: list[Shape]) -> Image.Image:
    """Rasterise the layers into a supersampled alpha mask."""
    mask = Image.new("L", (SIZE * SS, SIZE * SS), 0)
    draw = ImageDraw.Draw(mask)
    for opaque, shape in shapes:
        fill = 255 if opaque else 0
        if isinstance(shape, float):
            lo, hi = (C - shape) * SS, (C + shape) * SS - 1
            draw.ellipse((lo, lo, hi, hi), fill=fill)
        else:
            draw.polygon([(x * SS, y * SS) for x, y in shape], fill=fill)
    return mask


def to_svg(shapes: list[Shape]) -> str:
    """Return an SVG with the same layers expressed as a luminance mask."""

    def num(v: float) -> str:
        return f"{round(v, 1):g}"

    body = []
    for opaque, shape in shapes:
        fill = "#fff" if opaque else "#000"
        if isinstance(shape, float):
            body.append(f'<circle cx="256" cy="256" r="{num(shape)}" fill="{fill}"/>')
        else:
            pts = " ".join(f"{num(x)},{num(y)}" for x, y in shape)
            body.append(f'<polygon points="{pts}" fill="{fill}"/>')
    inner = "\n      ".join(body)
    return f"""<?xml version="1.0" encoding="utf-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
  <title>Boreas Forecast</title>
  <defs>
    <mask id="boreas" maskUnits="userSpaceOnUse" x="0" y="0" width="512" height="512">
      {inner}
    </mask>
  </defs>
  <rect width="512" height="512" fill="{LIGHT}" mask="url(#boreas)"/>
</svg>
"""


def main() -> None:
    shapes = emblem()
    master = render_mask(shapes)
    BRAND_DIR.mkdir(parents=True, exist_ok=True)
    for prefix, colour in (("", LIGHT), ("dark_", DARK)):
        for size, suffix in ((256, ""), (512, "@2x")):
            image = Image.new("RGBA", (size, size), colour)
            image.putalpha(master.resize((size, size), Image.Resampling.LANCZOS))
            for kind in ("icon", "logo"):
                image.save(BRAND_DIR / f"{prefix}{kind}{suffix}.png", optimize=True)
    SVG_PATH.parent.mkdir(parents=True, exist_ok=True)
    SVG_PATH.write_text(to_svg(shapes), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
