"""D04 · Ruin bounds by rounding claims."""

from pathlib import Path

from ruin_theory.lessons._lattice_ui import lesson

app = lesson(
    "D04", Path(__file__).resolve().parents[2] / "notebooks/validation/d04_rounding_bounds.ipynb"
)
