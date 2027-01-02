"""V01 · Interest on reserves."""

from pathlib import Path

from ruin_theory.lessons._dividend_ui import lesson

app = lesson(
    "V01",
    Path(__file__).resolve().parents[2] / "notebooks/validation/v01_interest_on_reserves.ipynb",
)
