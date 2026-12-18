"""Enforce Home Assistant's line coverage requirements per integration module."""

from pathlib import Path

from coverage import Coverage


def main() -> int:
    coverage = Coverage()
    coverage.load()
    coverage.report(show_missing=True)
    passed = True
    for module in sorted(Path("custom_components/boreas_forecast").rglob("*.py")):
        _, statements, _, missed, _ = coverage.analysis2(str(module))
        if module.stem == "config_flow" and missed:
            print(f"{module}: needs 100% line coverage")
            passed = False
        elif missed and len(missed) * 20 >= len(statements):
            print(f"{module}: needs more than 95% line coverage")
            passed = False
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
