"""V07 · Interest at a reflecting barrier."""

from pathlib import Path

from ruin_theory.lessons._dividend_ui import lesson

app = lesson(
    "V07",
    Path(__file__).resolve().parents[2] / "notebooks/validation/v07_interest_at_barrier.ipynb",
)
