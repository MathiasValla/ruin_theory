"""V03 · Maximum before default and its hazard."""

from pathlib import Path

from ruin_theory.lessons._dividend_ui import lesson

app = lesson(
    "V03",
    Path(__file__).resolve().parents[2] / "notebooks/validation/v03_maximum_before_default.ipynb",
)
