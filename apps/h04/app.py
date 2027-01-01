"""H04 · Discounted penalties at ruin."""

from pathlib import Path

from ruin_theory.lessons._horizon_ui import lesson

app = lesson(
    "H04",
    Path(__file__).resolve().parents[2] / "notebooks/validation/h04_discounted_penalties.ipynb",
)
