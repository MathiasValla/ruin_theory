"""B05 · Four insurers with the same expected surplus."""

from pathlib import Path

from ruin_theory.lessons._comparison_ui import lesson

app = lesson(
    "B05", Path(__file__).resolve().parents[2] / "notebooks/validation/b05_four_insurers.ipynb"
)
