"""B01 · The adjustment coefficient."""

from pathlib import Path

from ruin_theory.lessons._comparison_ui import lesson

app = lesson(
    "B01",
    Path(__file__).resolve().parents[2] / "notebooks/validation/b01_adjustment_coefficient.ipynb",
)
