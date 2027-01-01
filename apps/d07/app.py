"""D07 · Period-dependent bounds."""

from pathlib import Path

from ruin_theory.lessons._lattice_ui import lesson

app = lesson(
    "D07", Path(__file__).resolve().parents[2] / "notebooks/validation/d07_period_bounds.ipynb"
)
