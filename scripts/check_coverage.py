"""Enforce Home Assistant's coverage requirements per integration module.

Home Assistant asks for line coverage; branches are held to the same share, so
a branch no test takes counts like a missed line.
"""

from io import StringIO
from pathlib import Path

from coverage import Coverage

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    coverage = Coverage(
        data_file=str(ROOT / ".pytest_cache" / ".coverage"),
        config_file=str(ROOT / "pyproject.toml"),
    )
    coverage.load()
    coverage.report(show_missing=True)
    passed = True
    for module in sorted(
        (ROOT / "custom_components" / "boreas_forecast").rglob("*.py")
    ):
        # Lines and branches together, as the report counts them.
        covered = coverage.report(include=[str(module)], file=StringIO())
        if module.stem == "config_flow" and covered < 100:
            print(f"{module}: needs 100% line and branch coverage")
            passed = False
        elif covered <= 95:
            print(f"{module}: needs more than 95% line and branch coverage")
            passed = False
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
