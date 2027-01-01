"""H05 · Time below zero."""

from pathlib import Path

from ruin_theory.lessons._horizon_ui import lesson

app = lesson(
    "H05", Path(__file__).resolve().parents[2] / "notebooks/validation/h05_time_below_zero.ipynb"
)
