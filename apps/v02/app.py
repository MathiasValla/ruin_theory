"""V02 · Reaching a target before ruin."""

from pathlib import Path

from ruin_theory.lessons._arrival_ui import lesson

app = lesson(
    "V02", Path(__file__).resolve().parents[2] / "notebooks/validation/v02_target_before_ruin.ipynb"
)
