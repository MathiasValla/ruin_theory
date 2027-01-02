"""I01 · Secondary losses from one event."""

from pathlib import Path

from ruin_theory.lessons._byclaim_ui import lesson

app = lesson(
    "I01",
    Path(__file__).resolve().parents[2] / "notebooks/validation/i01_secondary_losses.ipynb",
)
