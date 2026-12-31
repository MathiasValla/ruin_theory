"""U04 · Run separately or within Ultimate ruin."""

from pathlib import Path

from ruin_theory.lessons._ultimate_ui import lesson

app = lesson(
    "U04", Path(__file__).resolve().parents[2] / "notebooks/validation/u04_initial_reserve.ipynb"
)
