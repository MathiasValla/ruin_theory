"""D01 · Period-end ruin."""

from pathlib import Path

from ruin_theory.lessons._lattice_ui import lesson

app = lesson(
    "D01", Path(__file__).resolve().parents[2] / "notebooks/validation/d01_period_end.ipynb"
)
