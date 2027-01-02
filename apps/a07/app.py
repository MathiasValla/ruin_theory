"""A07 · The dual risk model."""

from pathlib import Path

from ruin_theory.lessons._arrival_ui import lesson

app = lesson(
    "A07", Path(__file__).resolve().parents[2] / "notebooks/validation/a07_dual_risk.ipynb"
)
