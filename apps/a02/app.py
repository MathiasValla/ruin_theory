"""A02 · Phase-type claim sizes."""

from pathlib import Path

from ruin_theory.lessons._arrival_ui import lesson

app = lesson(
    "A02", Path(__file__).resolve().parents[2] / "notebooks/validation/a02_phase_type_claims.ipynb"
)
