"""A09 · Capital injections."""

from pathlib import Path

from ruin_theory.lessons._arrival_ui import lesson

app = lesson(
    "A09", Path(__file__).resolve().parents[2] / "notebooks/validation/a09_capital_injections.ipynb"
)
