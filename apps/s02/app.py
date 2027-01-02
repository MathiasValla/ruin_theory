"""S02 · Time-varying claim size and frequency."""

from pathlib import Path

from ruin_theory.lessons._season_ui import lesson

app = lesson(
    "S02",
    Path(__file__).resolve().parents[2] / "notebooks/validation/s02_seasonal_marks.ipynb",
)
