"""H02 · The timing of ruin."""

from pathlib import Path

from ruin_theory.lessons._horizon_ui import lesson

app = lesson(
    "H02", Path(__file__).resolve().parents[2] / "notebooks/validation/h02_timing_of_ruin.ipynb"
)
