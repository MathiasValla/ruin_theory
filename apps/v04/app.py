"""V04 · A horizontal dividend barrier."""

from pathlib import Path

from ruin_theory.lessons._dividend_ui import lesson

app = lesson(
    "V04", Path(__file__).resolve().parents[2] / "notebooks/validation/v04_horizontal_barrier.ipynb"
)
