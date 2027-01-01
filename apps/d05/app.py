"""D05 · Interest in discrete time."""

from pathlib import Path

from ruin_theory.lessons._lattice_ui import lesson

app = lesson(
    "D05", Path(__file__).resolve().parents[2] / "notebooks/validation/d05_interest_timing.ipynb"
)
