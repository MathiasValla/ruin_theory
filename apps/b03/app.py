"""B03 · The Cramér–Lundberg approximation."""

from pathlib import Path

from ruin_theory.lessons._comparison_ui import lesson

app = lesson(
    "B03", Path(__file__).resolve().parents[2] / "notebooks/validation/b03_cramer_lundberg.ipynb"
)
