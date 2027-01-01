"""H06 · Area of the deficit."""

from pathlib import Path

from ruin_theory.lessons._horizon_ui import lesson

app = lesson(
    "H06", Path(__file__).resolve().parents[2] / "notebooks/validation/h06_deficit_area.ipynb"
)
