"""S01 · Periodic and seasonal risk."""

from pathlib import Path

from ruin_theory.lessons._season_ui import lesson

app = lesson(
    "S01",
    Path(__file__).resolve().parents[2] / "notebooks/validation/s01_periodic_risk.ipynb",
)
