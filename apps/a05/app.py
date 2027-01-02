"""A05 · Counting processes with ordered arrivals."""

from pathlib import Path

from ruin_theory.lessons._arrival_ui import lesson

app = lesson(
    "A05", Path(__file__).resolve().parents[2] / "notebooks/validation/a05_ordered_counts.ipynb"
)
