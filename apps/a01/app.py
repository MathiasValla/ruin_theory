"""A01 · Renewal arrivals."""

from pathlib import Path

from ruin_theory.lessons._arrival_ui import lesson

app = lesson(
    "A01", Path(__file__).resolve().parents[2] / "notebooks/validation/a01_renewal_arrivals.ipynb"
)
