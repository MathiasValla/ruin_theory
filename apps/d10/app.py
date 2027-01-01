"""D10 · A moving solvency boundary."""

from pathlib import Path

from ruin_theory.lessons._lattice_ui import lesson

app = lesson(
    "D10", Path(__file__).resolve().parents[2] / "notebooks/validation/d10_moving_boundary.ipynb"
)
